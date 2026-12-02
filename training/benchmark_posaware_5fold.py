from __future__ import annotations

import copy
import json
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.features import build_cnn_features
from app.infer import TraceFentanylClassifier
from preprocess import DIAMOND_CO2_MASK
from training.benchmark_ensemble import (
    _calibrate_threshold_for_recall,
    _eval_breakdown,
    _get_top_cuts,
    _predict_logits,
    _sigmoid,
)
from training.benchmark_posaware import (
    TraceFentanylPosAwareCNN,
    _add_coord_channel,
    _build_tabular_features,
    _tune_blend,
)
from unmix import load_reference_library


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    t0 = time.perf_counter()
    seed = 42
    out_dir = Path("data/cache/ensemble_posaware")
    out_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load("data/cache/bc_preprocessed.npz", allow_pickle=False)
    X_raw = npz["X"]
    y_strip = npz["y_strip"].astype(np.int64)
    y_human = npz["y_ftir_human"].astype(np.int64)

    X_2ch = build_cnn_features(X_raw, savgol_window=11, savgol_polyorder=2)
    X_3ch = _add_coord_channel(X_2ch)
    X_tab = _build_tabular_features(X_2ch)
    assert np.all(X_3ch[:, :2, DIAMOND_CO2_MASK] == 0.0)

    strat_key = y_strip * 2 + np.where(y_human == 1, 1, 0)
    idx = np.arange(len(y_strip))
    idx_train, idx_temp = train_test_split(idx, test_size=0.30, random_state=seed, stratify=strat_key)
    idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=seed, stratify=strat_key[idx_temp])
    idx_dev = np.sort(np.concatenate([idx_train, idx_val]))
    print(f"Dev pool n={len(idx_dev)} | Held-out test n={len(idx_test)}", flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_cnn_logits = np.zeros(len(idx_dev), dtype=np.float64)
    oof_lr_logits = np.zeros(len(idx_dev), dtype=np.float64)
    test_cnn_folds: list[np.ndarray] = []
    test_lr_folds: list[np.ndarray] = []
    fold_models: list[nn.Module] = []
    w_eff_folds: list[np.ndarray] = []
    b_eff_folds: list[float] = []
    fold_stats: list[dict] = []

    test_loader = DataLoader(TensorDataset(torch.from_numpy(X_3ch[idx_test])), batch_size=256)
    mask_t = torch.from_numpy(DIAMOND_CO2_MASK)
    max_epochs = 30
    patience = 7

    for fold_idx, (tr_rel, va_rel) in enumerate(skf.split(idx_dev, strat_key[idx_dev])):
        f_t0 = time.perf_counter()
        _set_seed(seed + fold_idx)
        tr_idx = idx_dev[tr_rel]
        va_idx = idx_dev[va_rel]

        train_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(X_3ch[tr_idx]),
                torch.from_numpy(y_strip[tr_idx].astype(np.float32)),
            ),
            batch_size=128,
            shuffle=True,
        )
        val_loader = DataLoader(TensorDataset(torch.from_numpy(X_3ch[va_idx])), batch_size=256)

        model = TraceFentanylPosAwareCNN()
        y_tr = y_strip[tr_idx]
        n_pos = max(int((y_tr == 1).sum()), 1)
        n_neg = max(int((y_tr == 0).sum()), 1)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos]))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

        best_auroc = -1.0
        best_epoch = 0
        best_state = copy.deepcopy(model.state_dict())
        no_improve = 0

        for epoch in range(1, max_epochs + 1):
            model.train()
            for xb, yb in train_loader:
                if torch.rand(1).item() < 0.5:
                    scale = torch.empty((xb.size(0), 1, 1)).uniform_(0.95, 1.05)
                    xb[:, :2, :] = xb[:, :2, :] * scale
                if torch.rand(1).item() < 0.5:
                    xb[:, :2, :] = xb[:, :2, :] + torch.randn_like(xb[:, :2, :]) * 0.01
                xb[:, :2, mask_t] = 0.0
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(xb).squeeze(-1), yb)
                loss.backward()
                optimizer.step()
            scheduler.step()

            val_logits = _predict_logits(model, val_loader)
            val_auroc = float(roc_auc_score(y_strip[va_idx], _sigmoid(val_logits)))
            if val_auroc > best_auroc + 1e-5:
                best_auroc = val_auroc
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        model.load_state_dict(best_state)
        model.eval()

        oof_cnn_logits[va_rel] = _predict_logits(model, val_loader)
        f_test_cnn = _predict_logits(model, test_loader)
        test_cnn_folds.append(f_test_cnn)
        fold_models.append(model)

        # Fold-aligned Wavenumber-Exact L2 Logistic Regression (C=0.01)
        scaler = StandardScaler()
        X_tr_tab = scaler.fit_transform(X_tab[tr_idx])
        lr_clf = LogisticRegression(C=0.01, class_weight="balanced", max_iter=1000, random_state=seed + fold_idx)
        lr_clf.fit(X_tr_tab, y_tr)

        w_eff = (lr_clf.coef_[0] / scaler.scale_).astype(np.float32)
        b_eff = float(lr_clf.intercept_[0] - np.dot(w_eff, scaler.mean_))
        w_eff_folds.append(w_eff)
        b_eff_folds.append(b_eff)

        oof_lr_logits[va_rel] = X_tab[va_idx] @ w_eff + b_eff
        test_lr_folds.append(X_tab[idx_test] @ w_eff + b_eff)

        torch.save(
            {
                "state_dict": best_state,
                "w_eff": torch.from_numpy(w_eff),
                "b_eff": b_eff,
                "best_val_auroc": best_auroc,
                "best_epoch": best_epoch,
            },
            out_dir / f"fold_{fold_idx}.pt",
        )

        f_test_cnn_auroc = float(roc_auc_score(y_strip[idx_test], _sigmoid(f_test_cnn)))
        f_elapsed = time.perf_counter() - f_t0
        fold_stats.append(
            {
                "fold": fold_idx,
                "best_epoch": best_epoch,
                "val_auroc": round(best_auroc, 4),
                "test_auroc": round(f_test_cnn_auroc, 4),
                "elapsed_s": round(f_elapsed, 1),
            }
        )
        print(
            f"Fold {fold_idx + 1}/5 | best_epoch={best_epoch:02d} | "
            f"fold_val_auroc={best_auroc:.4f} | fold_test_auroc={f_test_cnn_auroc:.4f} | {f_elapsed:.1f}s",
            flush=True,
        )

    y_dev = y_strip[idx_dev]
    oof_cnn_auroc = float(roc_auc_score(y_dev, _sigmoid(oof_cnn_logits)))
    oof_lr_auroc = float(roc_auc_score(y_dev, _sigmoid(oof_lr_logits)))
    best_alpha, oof_blend_auroc = _tune_blend(y_dev, oof_cnn_logits, oof_lr_logits)

    ens_cnn_test_logits = np.stack(test_cnn_folds, axis=0).mean(axis=0)
    ens_lr_test_logits = np.stack(test_lr_folds, axis=0).mean(axis=0)
    ens_blend_test_logits = best_alpha * ens_cnn_test_logits + (1.0 - best_alpha) * ens_lr_test_logits
    oof_blend_logits = best_alpha * oof_cnn_logits + (1.0 - best_alpha) * oof_lr_logits

    ref_names, _, ref_mat = load_reference_library("data/open_library")
    top_cuts_test = _get_top_cuts(X_raw[idx_test], ref_names, ref_mat)
    y_test = y_strip[idx_test]
    y_hum_test = y_human[idx_test]

    clf_v1 = TraceFentanylClassifier("models/model_config.json", backend="auto")
    v1_test_probs = np.array([clf_v1.predict_from_absorbance(X_raw[i]).probability for i in idx_test])

    results = {
        "v1_single": _eval_breakdown(y_test, y_hum_test, top_cuts_test, v1_test_probs, clf_v1.threshold),
    }

    for target in (0.970, 0.975, 0.980):
        thr_cnn = _calibrate_threshold_for_recall(y_dev, _sigmoid(oof_cnn_logits), target)
        results[f"5fold_posaware (r>={target:.3f})"] = _eval_breakdown(
            y_test, y_hum_test, top_cuts_test, _sigmoid(ens_cnn_test_logits), thr_cnn
        )
        results[f"5fold_posaware (r>={target:.3f})"]["threshold"] = round(thr_cnn, 4)

        thr_bl = _calibrate_threshold_for_recall(y_dev, _sigmoid(oof_blend_logits), target)
        results[f"5fold_pos+lr (r>={target:.3f})"] = _eval_breakdown(
            y_test, y_hum_test, top_cuts_test, _sigmoid(ens_blend_test_logits), thr_bl
        )
        results[f"5fold_pos+lr (r>={target:.3f})"]["threshold"] = round(thr_bl, 4)

    # Single-spectrum CPU latency for 5-fold PosAware + folded LogReg
    w_mean = np.mean(np.stack(w_eff_folds, axis=0), axis=0)
    b_mean = float(np.mean(b_eff_folds))
    lat_ms = []
    with torch.no_grad():
        for k in range(20):
            ts = time.perf_counter()
            f2 = build_cnn_features(X_raw[idx_test[k]])
            f3 = torch.from_numpy(_add_coord_channel(f2[None, :, :]))
            cnn_l = float(np.mean([m(f3).item() for m in fold_models]))
            tab = _build_tabular_features(f2[None, :, :])[0]
            lr_l = float(np.dot(tab, w_mean) + b_mean)
            _ = _sigmoid(np.array([best_alpha * cnn_l + (1.0 - best_alpha) * lr_l]))[0]
            lat_ms.append((time.perf_counter() - ts) * 1000.0)

    total_mb = sum((out_dir / f"fold_{k}.pt").stat().st_size for k in range(5)) / (1024 * 1024)
    med_lat_ms = round(statistics.median(lat_ms), 2)

    print(
        f"\nOOF AUROCs (n={len(idx_dev)}) -> PosAware5F={oof_cnn_auroc:.4f} | "
        f"LogReg5F={oof_lr_auroc:.4f} | Blend(a={best_alpha})={oof_blend_auroc:.4f}",
        flush=True,
    )
    print(f"5-fold total .pt size: {total_mb:.2f} MB | Single-spectrum CPU median latency: {med_lat_ms:.2f} ms", flush=True)

    hdr = f"\n{'Model':<28} {'AUROC':>7} {'Sens':>7} {'Spec':>7} {'F1':>7} {'TraceRec':>15} {'NonCaffTrace':>15} {'CaffFPR':>11}"
    print(hdr)
    print("-" * len(hdr))
    for name, m in results.items():
        tr = f"{m['trace_recovered']}/{m['trace_total']} ({m['trace_recovery_rate']:.1%})"
        nc = f"{m['non_caff_trace_recovered']}/{m['non_caff_trace_total']} ({m['non_caff_trace_rate']:.1%})"
        cf = f"{m['caffeine_fp']}/{m['caffeine_neg_total']} ({m['caffeine_fpr']:.1%})"
        print(f"{name:<28} {m['auroc']:>7.4f} {m['sensitivity']:>7.3f} {m['specificity']:>7.3f} {m['f1']:>7.3f} {tr:>15} {nc:>15} {cf:>11}")

    (out_dir / "benchmark_results.json").write_text(
        json.dumps(
            {
                "oof_cnn_auroc": round(oof_cnn_auroc, 4),
                "oof_lr_auroc": round(oof_lr_auroc, 4),
                "oof_blend_auroc": round(oof_blend_auroc, 4),
                "best_alpha": best_alpha,
                "total_pt_mb": round(total_mb, 2),
                "cpu_median_ms": med_lat_ms,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "folds": fold_stats,
                "test": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
