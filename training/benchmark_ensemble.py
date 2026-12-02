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
from scipy.optimize import nnls
from sklearn.metrics import confusion_matrix, f1_score, precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.features import build_cnn_features
from app.infer import TraceFentanylClassifier
from app.model import TraceFentanylCNN
from app.triage import clean_component_name
from preprocess import COMMON_GRID, DIAMOND_CO2_MASK
from unmix import FP_MAX, FP_MIN, load_reference_library


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


@torch.no_grad()
def _predict_logits(model: nn.Module, loader: DataLoader) -> np.ndarray:
    model.eval()
    out = []
    for (xb,) in loader:
        out.append(model(xb).squeeze(-1).numpy())
    return np.concatenate(out, axis=0)


def _calibrate_threshold_for_recall(
    y_true: np.ndarray, probs: np.ndarray, target_recall: float = 0.97
) -> float:
    _, _, thresholds = roc_curve(y_true, probs)
    pos_probs = np.sort(np.unique(probs[y_true == 1]))
    candidates = np.unique(np.concatenate([thresholds[np.isfinite(thresholds)], pos_probs]))
    candidates = np.sort(candidates)[::-1]
    for thr in candidates:
        preds = (probs >= thr).astype(np.int64)
        tp = int(((preds == 1) & (y_true == 1)).sum())
        fn = int(((preds == 0) & (y_true == 1)).sum())
        if (tp / max(tp + fn, 1)) >= target_recall:
            return float(thr)
    return float(pos_probs[0]) if len(pos_probs) else 0.5


def _get_top_cuts(X: np.ndarray, ref_names: list[str], ref_mat: np.ndarray) -> np.ndarray:
    fp_mask = (COMMON_GRID >= FP_MIN) & (COMMON_GRID <= FP_MAX)
    clean_names = [clean_component_name(n) for n in ref_names]
    tops: list[str] = []
    for i in range(len(X)):
        y_fp = X[i, fp_mask].astype(np.float64)
        yn = float(np.linalg.norm(y_fp))
        if yn <= 1e-8:
            tops.append("None")
            continue
        w, _ = nnls(ref_mat, y_fp / yn)
        tops.append(clean_names[int(np.argmax(w))] if w.sum() > 1e-12 else "None")
    return np.asarray(tops)


def _eval_breakdown(
    y_true: np.ndarray,
    y_human: np.ndarray,
    top_cuts: np.ndarray,
    probs: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    preds = (probs >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    sens = float(tp / max(tp + fn, 1))
    spec = float(tn / max(tn + fp, 1))
    prec = float(precision_score(y_true, preds, zero_division=0))
    f1 = float(f1_score(y_true, preds, zero_division=0))
    auroc = float(roc_auc_score(y_true, probs))

    trace_mask = (y_true == 1) & (y_human == 0)
    trace_total = int(trace_mask.sum())
    trace_rec = int((preds[trace_mask] == 1).sum())

    non_caff_mask = trace_mask & (top_cuts != "Caffeine")
    nc_total = int(non_caff_mask.sum())
    nc_rec = int((preds[non_caff_mask] == 1).sum())

    caff_neg_mask = (y_true == 0) & (top_cuts == "Caffeine")
    caff_neg_total = int(caff_neg_mask.sum())
    caff_fp = int((preds[caff_neg_mask] == 1).sum())

    return {
        "n": int(len(y_true)),
        "auroc": round(auroc, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "trace_recovered": trace_rec,
        "trace_total": trace_total,
        "trace_recovery_rate": round(trace_rec / max(trace_total, 1), 4),
        "non_caff_trace_recovered": nc_rec,
        "non_caff_trace_total": nc_total,
        "non_caff_trace_rate": round(nc_rec / max(nc_total, 1), 4),
        "caffeine_fp": caff_fp,
        "caffeine_neg_total": caff_neg_total,
        "caffeine_fpr": round(caff_fp / max(caff_neg_total, 1), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    seed = 42
    out_dir = Path("data/cache/ensemble_v1")
    out_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load("data/cache/bc_preprocessed.npz", allow_pickle=False)
    X_raw = npz["X"]
    y_strip = npz["y_strip"].astype(np.int64)
    y_human = npz["y_ftir_human"].astype(np.int64)

    X_feat = build_cnn_features(X_raw, savgol_window=11, savgol_polyorder=2)
    assert np.all(X_feat[:, :, DIAMOND_CO2_MASK] == 0.0)

    # Identical seed=42 holdout split as v1
    strat_key = y_strip * 2 + np.where(y_human == 1, 1, 0)
    idx = np.arange(len(y_strip))
    idx_train, idx_temp = train_test_split(idx, test_size=0.30, random_state=seed, stratify=strat_key)
    idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=seed, stratify=strat_key[idx_temp])

    idx_dev = np.sort(np.concatenate([idx_train, idx_val]))
    print(f"Dev pool n={len(idx_dev)} | Held-out test n={len(idx_test)}", flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_logits = np.zeros(len(idx_dev), dtype=np.float64)
    test_logits_folds: list[np.ndarray] = []
    fold_models: list[nn.Module] = []
    fold_stats: list[dict] = []

    test_loader = DataLoader(TensorDataset(torch.from_numpy(X_feat[idx_test])), batch_size=256, shuffle=False)
    model_kwargs = {"in_channels": 2, "channels": [32, 64, 96, 128, 160], "dropout": 0.3}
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
                torch.from_numpy(X_feat[tr_idx]),
                torch.from_numpy(y_strip[tr_idx].astype(np.float32)),
            ),
            batch_size=128,
            shuffle=True,
        )
        val_loader = DataLoader(TensorDataset(torch.from_numpy(X_feat[va_idx])), batch_size=256, shuffle=False)

        model = TraceFentanylCNN(**model_kwargs)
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
                    xb = xb * scale
                if torch.rand(1).item() < 0.5:
                    xb = xb + torch.randn_like(xb) * 0.01
                xb[:, :, mask_t] = 0.0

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

        oof_logits[va_rel] = _predict_logits(model, val_loader)
        fold_test_logits = _predict_logits(model, test_loader)
        test_logits_folds.append(fold_test_logits)
        fold_models.append(model)

        ckpt_path = out_dir / f"fold_{fold_idx}.pt"
        torch.save({"state_dict": best_state, "model_kwargs": model_kwargs}, ckpt_path)
        fold_test_auroc = float(roc_auc_score(y_strip[idx_test], _sigmoid(fold_test_logits)))
        fold_elapsed = time.perf_counter() - f_t0
        fold_stats.append(
            {
                "fold": fold_idx,
                "best_epoch": best_epoch,
                "val_auroc": round(best_auroc, 4),
                "test_auroc": round(fold_test_auroc, 4),
                "elapsed_s": round(fold_elapsed, 1),
            }
        )
        print(
            f"Fold {fold_idx + 1}/5 complete | best_epoch={best_epoch:02d} | "
            f"fold_val_auroc={best_auroc:.4f} | fold_test_auroc={fold_test_auroc:.4f} | {fold_elapsed:.1f}s",
            flush=True,
        )

    oof_probs = _sigmoid(oof_logits)
    oof_auroc = float(roc_auc_score(y_strip[idx_dev], oof_probs))
    ens_threshold = _calibrate_threshold_for_recall(y_strip[idx_dev], oof_probs, target_recall=0.97)

    test_logits_arr = np.stack(test_logits_folds, axis=0)  # (5, n_test)
    ens_test_probs = _sigmoid(test_logits_arr.mean(axis=0))
    ens_test_std = _sigmoid(test_logits_arr).std(axis=0)

    ref_names, _, ref_mat = load_reference_library("data/open_library")
    top_cuts_test = _get_top_cuts(X_raw[idx_test], ref_names, ref_mat)

    clf_v1 = TraceFentanylClassifier("models/model_config.json", backend="auto")
    v1_test_probs = np.array([clf_v1.predict_from_absorbance(X_raw[i]).probability for i in idx_test])

    v1_metrics = _eval_breakdown(y_strip[idx_test], y_human[idx_test], top_cuts_test, v1_test_probs, clf_v1.threshold)
    ens_metrics = _eval_breakdown(y_strip[idx_test], y_human[idx_test], top_cuts_test, ens_test_probs, ens_threshold)

    # Single-spectrum CPU latency for 5-fold ensemble (features + 5 forward passes)
    _ = build_cnn_features(X_raw[idx_test[0]])
    lat_ms = []
    with torch.no_grad():
        for k in range(20):
            ts = time.perf_counter()
            feat = build_cnn_features(X_raw[idx_test[k]])
            xt = torch.from_numpy(feat[None, :, :])
            _ = float(np.mean([m(xt).item() for m in fold_models]))
            lat_ms.append((time.perf_counter() - ts) * 1000.0)

    total_mb = sum((out_dir / f"fold_{k}.pt").stat().st_size for k in range(5)) / (1024 * 1024)
    med_lat_ms = round(statistics.median(lat_ms), 2)

    print(
        f"\nOOF AUROC (n={len(idx_dev)}): {oof_auroc:.4f} | Calibrated OOF threshold (>=97% recall): {ens_threshold:.4f}",
        flush=True,
    )
    print(f"5-fold total .pt size: {total_mb:.2f} MB | Single-spectrum CPU median latency: {med_lat_ms:.2f} ms", flush=True)
    print(f"Test mean fold prob std: {float(ens_test_std.mean()):.4f} (p95={float(np.percentile(ens_test_std, 95)):.4f})", flush=True)

    hdr = f"\n{'Model':<18} {'AUROC':>7} {'Sens':>7} {'Spec':>7} {'F1':>7} {'TraceRec':>15} {'NonCaffTrace':>15} {'CaffFPR':>11}"
    print(hdr)
    print("-" * len(hdr))
    for name, m in (("v1 (single)", v1_metrics), ("v1 (5-fold ens)", ens_metrics)):
        tr = f"{m['trace_recovered']}/{m['trace_total']} ({m['trace_recovery_rate']:.1%})"
        nc = f"{m['non_caff_trace_recovered']}/{m['non_caff_trace_total']} ({m['non_caff_trace_rate']:.1%})"
        cf = f"{m['caffeine_fp']}/{m['caffeine_neg_total']} ({m['caffeine_fpr']:.1%})"
        print(f"{name:<18} {m['auroc']:>7.4f} {m['sensitivity']:>7.3f} {m['specificity']:>7.3f} {m['f1']:>7.3f} {tr:>15} {nc:>15} {cf:>11}")

    payload = {
        "oof_auroc": round(oof_auroc, 4),
        "ens_threshold": ens_threshold,
        "v1_threshold": clf_v1.threshold,
        "total_pt_mb": round(total_mb, 2),
        "cpu_median_ms": med_lat_ms,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "folds": fold_stats,
        "test": {"v1_single": v1_metrics, "v1_5fold_ensemble": ens_metrics},
    }
    (out_dir / "benchmark_ensemble_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
