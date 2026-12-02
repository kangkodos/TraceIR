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
from scipy.signal import savgol_filter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.features import _rms_normalize, build_cnn_features
from app.infer import TraceFentanylClassifier
from app.model import ResidualBlock1D, TraceFentanylCNN
from preprocess import COMMON_GRID, DIAMOND_CO2_MASK
from training.benchmark_ensemble import (
    _calibrate_threshold_for_recall,
    _eval_breakdown,
    _get_top_cuts,
    _predict_logits,
    _sigmoid,
)
from unmix import load_reference_library


class TraceFentanylPosAwareCNN(nn.Module):
    """Position-aware 1D-CNN using a CoordConv channel + spatial-bin bottleneck head."""

    def __init__(
        self,
        in_channels: int = 3,
        channels: tuple[int, ...] = (32, 64, 96, 128, 160),
        spatial_bins: int = 56,
        bottleneck_ch: int = 16,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        c0, c1, c2, c3, c4 = channels
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, c0, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(c0),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            ResidualBlock1D(c0, c1, kernel_size=5, stride=2),
            ResidualBlock1D(c1, c2, kernel_size=5, stride=2),
            ResidualBlock1D(c2, c3, kernel_size=5, stride=2),
            ResidualBlock1D(c3, c4, kernel_size=3, stride=2),
        )
        self.spatial_proj = nn.Sequential(
            nn.Conv1d(c4, bottleneck_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(bottleneck_ch),
            nn.ReLU(inplace=True),
            nn.Flatten(start_dim=1),
        )
        head_in = bottleneck_ch * spatial_bins + c4
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.6),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        spatial = self.spatial_proj(x)
        gmax = x.amax(dim=-1)
        return self.head(torch.cat([spatial, gmax], dim=1))


def _add_coord_channel(x_2ch: np.ndarray) -> np.ndarray:
    coord = np.linspace(-1.0, 1.0, x_2ch.shape[-1], dtype=np.float32)
    coord_bc = np.broadcast_to(coord[None, None, :], (x_2ch.shape[0], 1, x_2ch.shape[2])).copy()
    return np.concatenate([x_2ch, coord_bc], axis=1)


def _build_tabular_features(x_2ch: np.ndarray) -> np.ndarray:
    left_mask = COMMON_GRID < 1900.0
    right_mask = COMMON_GRID > 2400.0
    valid_mask = ~DIAMOND_CO2_MASK
    ch0 = x_2ch[:, 0, :]
    ch1 = x_2ch[:, 1, :]
    ch2 = np.zeros_like(ch0, dtype=np.float32)
    ch2[:, left_mask] = savgol_filter(ch0[:, left_mask], 15, 3, deriv=2, axis=-1).astype(np.float32)
    ch2[:, right_mask] = savgol_filter(ch0[:, right_mask], 15, 3, deriv=2, axis=-1).astype(np.float32)
    ch2 = _rms_normalize(ch2, valid_mask)
    return np.concatenate([ch0[:, valid_mask], ch1[:, valid_mask], ch2[:, valid_mask]], axis=1)


def _tune_blend(y_val: np.ndarray, logits_a: np.ndarray, logits_b: np.ndarray) -> tuple[float, float]:
    best_alpha = 0.5
    best_auroc = -1.0
    for alpha in np.linspace(0.05, 0.95, 19):
        probs = _sigmoid(alpha * logits_a + (1.0 - alpha) * logits_b)
        auroc = float(roc_auc_score(y_val, probs))
        if auroc > best_auroc:
            best_auroc = auroc
            best_alpha = float(round(alpha, 2))
    return best_alpha, best_auroc


def main() -> None:
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    npz = np.load("data/cache/bc_preprocessed.npz", allow_pickle=False)
    X_raw = npz["X"]
    y_strip = npz["y_strip"].astype(np.int64)
    y_human = npz["y_ftir_human"].astype(np.int64)

    X_2ch = build_cnn_features(X_raw, savgol_window=11, savgol_polyorder=2)
    X_3ch = _add_coord_channel(X_2ch)
    X_tab = _build_tabular_features(X_2ch)

    strat_key = y_strip * 2 + np.where(y_human == 1, 1, 0)
    idx = np.arange(len(y_strip))
    idx_train, idx_temp = train_test_split(idx, test_size=0.30, random_state=seed, stratify=strat_key)
    idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=seed, stratify=strat_key[idx_temp])

    # 1. Train Position-Aware 1D-CNN
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_3ch[idx_train]), torch.from_numpy(y_strip[idx_train].astype(np.float32))),
        batch_size=128,
        shuffle=True,
    )
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_3ch[idx_val])), batch_size=256)
    test_loader = DataLoader(TensorDataset(torch.from_numpy(X_3ch[idx_test])), batch_size=256)

    pos_model = TraceFentanylPosAwareCNN()
    n_pos_params = sum(p.numel() for p in pos_model.parameters())
    print(f"TraceFentanylPosAwareCNN params={n_pos_params:,}", flush=True)

    y_tr = y_strip[idx_train]
    n_pos = max(int((y_tr == 1).sum()), 1)
    n_neg = max(int((y_tr == 0).sum()), 1)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos]))
    optimizer = torch.optim.AdamW(pos_model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 35
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    mask_t = torch.from_numpy(DIAMOND_CO2_MASK)

    best_auroc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(pos_model.state_dict())
    no_improve = 0

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        pos_model.train()
        for xb, yb in train_loader:
            if torch.rand(1).item() < 0.5:
                scale = torch.empty((xb.size(0), 1, 1)).uniform_(0.95, 1.05)
                xb[:, :2, :] = xb[:, :2, :] * scale
            if torch.rand(1).item() < 0.5:
                xb[:, :2, :] = xb[:, :2, :] + torch.randn_like(xb[:, :2, :]) * 0.01
            xb[:, :2, mask_t] = 0.0
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(pos_model(xb).squeeze(-1), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_logits = _predict_logits(pos_model, val_loader)
        val_auroc = float(roc_auc_score(y_strip[idx_val], _sigmoid(val_logits)))
        mark = ""
        if val_auroc > best_auroc + 1e-5:
            best_auroc = val_auroc
            best_epoch = epoch
            best_state = copy.deepcopy(pos_model.state_dict())
            no_improve = 0
            mark = " *"
        else:
            no_improve += 1
        print(f"PosAware Epoch {epoch:02d}/{epochs} | val_auroc={val_auroc:.4f} | {time.perf_counter()-ep_t0:.1f}s{mark}", flush=True)
        if no_improve >= 8:
            print(f"Early stopping at epoch {epoch} (best={best_epoch}, val_auroc={best_auroc:.4f})", flush=True)
            break

    pos_model.load_state_dict(best_state)
    pos_model.eval()
    pos_pt = Path("data/cache/posaware_v1.pt")
    torch.save({"state_dict": best_state}, pos_pt)
    pos_val_logits = _predict_logits(pos_model, val_loader)
    pos_test_logits = _predict_logits(pos_model, test_loader)

    # 2. Train Wavenumber-Exact L2 Logistic Regression
    scaler = StandardScaler()
    X_tab_tr = scaler.fit_transform(X_tab[idx_train])
    X_tab_va = scaler.transform(X_tab[idx_val])
    X_tab_te = scaler.transform(X_tab[idx_test])

    best_c = 0.2
    best_lr_auroc = -1.0
    best_lr = None
    for c_val in (0.01, 0.05, 0.2, 1.0):
        lr_clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000, random_state=seed)
        lr_clf.fit(X_tab_tr, y_strip[idx_train])
        va_auroc = float(roc_auc_score(y_strip[idx_val], lr_clf.decision_function(X_tab_va)))
        print(f"LogReg C={c_val:<4} | val_auroc={va_auroc:.4f}", flush=True)
        if va_auroc > best_lr_auroc:
            best_lr_auroc = va_auroc
            best_c = c_val
            best_lr = lr_clf

    assert best_lr is not None
    lr_val_logits = best_lr.decision_function(X_tab_va)
    lr_test_logits = best_lr.decision_function(X_tab_te)

    # 3. Baseline v1 single logits
    clf_v1 = TraceFentanylClassifier("models/model_config.json", backend="auto")
    v1_val_logits = np.array([clf_v1.predict_from_absorbance(X_raw[i]).logit for i in idx_val])
    v1_test_logits = np.array([clf_v1.predict_from_absorbance(X_raw[i]).logit for i in idx_test])

    # 4. Evaluate 5-fold v1 ensemble + LogReg (using leak-free OOF logits on idx_val)
    idx_dev = np.sort(np.concatenate([idx_train, idx_val]))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_logits = np.zeros(len(idx_dev), dtype=np.float64)
    ens_test_folds = []
    v1_test_loader = DataLoader(TensorDataset(torch.from_numpy(X_2ch[idx_test])), batch_size=256)
    for k, (_, va_rel) in enumerate(skf.split(idx_dev, strat_key[idx_dev])):
        ckpt = torch.load(f"data/cache/ensemble_v1/fold_{k}.pt", map_location="cpu", weights_only=True)
        m = TraceFentanylCNN(**ckpt["model_kwargs"])
        m.load_state_dict(ckpt["state_dict"])
        vl = DataLoader(TensorDataset(torch.from_numpy(X_2ch[idx_dev[va_rel]])), batch_size=256)
        oof_logits[va_rel] = _predict_logits(m, vl)
        ens_test_folds.append(_predict_logits(m, v1_test_loader))

    dev_pos_map = {orig_i: pos for pos, orig_i in enumerate(idx_dev)}
    ens_val_oof_logits = np.array([oof_logits[dev_pos_map[i]] for i in idx_val])
    ens_test_logits = np.stack(ens_test_folds, axis=0).mean(axis=0)

    # 5. Calibrate all candidates strictly on idx_val (for >= 97% val recall) and score on idx_test
    ref_names, _, ref_mat = load_reference_library("data/open_library")
    top_cuts_test = _get_top_cuts(X_raw[idx_test], ref_names, ref_mat)
    y_val = y_strip[idx_val]
    y_test = y_strip[idx_test]
    y_hum_test = y_human[idx_test]

    results = {}

    # v1 single
    results["v1_single"] = _eval_breakdown(y_test, y_hum_test, top_cuts_test, _sigmoid(v1_test_logits), clf_v1.threshold)

    # PosAware single
    pos_thr = _calibrate_threshold_for_recall(y_val, _sigmoid(pos_val_logits), 0.97)
    results["posaware_single"] = _eval_breakdown(y_test, y_hum_test, top_cuts_test, _sigmoid(pos_test_logits), pos_thr)

    # LogReg standalone
    lr_thr = _calibrate_threshold_for_recall(y_val, _sigmoid(lr_val_logits), 0.97)
    results["wavenum_logreg"] = _eval_breakdown(y_test, y_hum_test, top_cuts_test, _sigmoid(lr_test_logits), lr_thr)

    # Blends
    a_v1_lr, va_auroc_v1_lr = _tune_blend(y_val, v1_val_logits, lr_val_logits)
    thr_v1_lr = _calibrate_threshold_for_recall(y_val, _sigmoid(a_v1_lr * v1_val_logits + (1 - a_v1_lr) * lr_val_logits), 0.97)
    results[f"v1+logreg (a={a_v1_lr})"] = _eval_breakdown(
        y_test, y_hum_test, top_cuts_test, _sigmoid(a_v1_lr * v1_test_logits + (1 - a_v1_lr) * lr_test_logits), thr_v1_lr
    )

    a_pa_lr, va_auroc_pa_lr = _tune_blend(y_val, pos_val_logits, lr_val_logits)
    thr_pa_lr = _calibrate_threshold_for_recall(y_val, _sigmoid(a_pa_lr * pos_val_logits + (1 - a_pa_lr) * lr_val_logits), 0.97)
    results[f"pos+logreg (a={a_pa_lr})"] = _eval_breakdown(
        y_test, y_hum_test, top_cuts_test, _sigmoid(a_pa_lr * pos_test_logits + (1 - a_pa_lr) * lr_test_logits), thr_pa_lr
    )

    a_ens_lr, va_auroc_ens_lr = _tune_blend(y_val, ens_val_oof_logits, lr_val_logits)
    thr_ens_lr = _calibrate_threshold_for_recall(y_val, _sigmoid(a_ens_lr * ens_val_oof_logits + (1 - a_ens_lr) * lr_val_logits), 0.97)
    results[f"5fold+logreg (a={a_ens_lr})"] = _eval_breakdown(
        y_test, y_hum_test, top_cuts_test, _sigmoid(a_ens_lr * ens_test_logits + (1 - a_ens_lr) * lr_test_logits), thr_ens_lr
    )

    # Latency benchmark for PosAware CNN
    lat_pa = []
    with torch.no_grad():
        for k in range(20):
            ts = time.perf_counter()
            f2 = build_cnn_features(X_raw[idx_test[k]])
            f3 = _add_coord_channel(f2[None, :, :])
            _ = pos_model(torch.from_numpy(f3)).item()
            lat_pa.append((time.perf_counter() - ts) * 1000.0)
    pa_mb = round(pos_pt.stat().st_size / (1024 * 1024), 2)
    pa_lat = round(statistics.median(lat_pa), 2)

    print(f"\nVal AUROCs -> v1={roc_auc_score(y_val, _sigmoid(v1_val_logits)):.4f} | PosAware={best_auroc:.4f} | LogReg(C={best_c})={best_lr_auroc:.4f} | v1+LR={va_auroc_v1_lr:.4f} | Pos+LR={va_auroc_pa_lr:.4f} | 5fold+LR={va_auroc_ens_lr:.4f}")
    print(f"PosAware size={pa_mb:.2f} MB | CPU median={pa_lat:.2f} ms")
    hdr = f"\n{'Model':<22} {'AUROC':>7} {'Sens':>7} {'Spec':>7} {'F1':>7} {'TraceRec':>15} {'NonCaffTrace':>15} {'CaffFPR':>11}"
    print(hdr)
    print("-" * len(hdr))
    for name, m in results.items():
        tr = f"{m['trace_recovered']}/{m['trace_total']} ({m['trace_recovery_rate']:.1%})"
        nc = f"{m['non_caff_trace_recovered']}/{m['non_caff_trace_total']} ({m['non_caff_trace_rate']:.1%})"
        cf = f"{m['caffeine_fp']}/{m['caffeine_neg_total']} ({m['caffeine_fpr']:.1%})"
        print(f"{name:<22} {m['auroc']:>7.4f} {m['sensitivity']:>7.3f} {m['specificity']:>7.3f} {m['f1']:>7.3f} {tr:>15} {nc:>15} {cf:>11}")

    Path("data/cache/benchmark_posaware_results.json").write_text(
        json.dumps(
            {
                "posaware_mb": pa_mb,
                "posaware_cpu_ms": pa_lat,
                "posaware_params": n_pos_params,
                "best_logreg_c": best_c,
                "test": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
