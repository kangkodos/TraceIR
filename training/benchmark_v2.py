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
from scipy.signal import savgol_filter
from sklearn.metrics import confusion_matrix, f1_score, precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.features import _rms_normalize, build_cnn_features
from app.infer import TraceFentanylClassifier
from app.model import ResidualBlock1D
from app.triage import clean_component_name
from preprocess import COMMON_GRID, DIAMOND_CO2_MASK, load_and_preprocess
from unmix import FP_MAX, FP_MIN, load_reference_library


class MultiScaleStem1D(nn.Module):
    """Stride-1 multi-scale 1D stem preserving narrow fingerprint bands before pooling."""

    def __init__(self, in_ch: int = 4, branch_ch: int = 16) -> None:
        super().__init__()
        self.b3 = nn.Conv1d(in_ch, branch_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.b7 = nn.Conv1d(in_ch, branch_ch, kernel_size=7, stride=1, padding=3, bias=False)
        self.b15 = nn.Conv1d(in_ch, branch_ch, kernel_size=15, stride=1, padding=7, bias=False)
        self.bn = nn.BatchNorm1d(branch_ch * 3)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([self.b3(x), self.b7(x), self.b15(x)], dim=1)
        return self.pool(self.relu(self.bn(cat)))


class TraceFentanylCNNv2(nn.Module):
    """Compact 4-channel multi-scale 1D-CNN for trace-fentanyl detection."""

    def __init__(self, in_channels: int = 4, dropout: float = 0.35) -> None:
        super().__init__()
        self.stem = MultiScaleStem1D(in_channels, branch_ch=16)  # -> 48 ch
        self.blocks = nn.Sequential(
            ResidualBlock1D(48, 64, kernel_size=5, stride=2),
            ResidualBlock1D(64, 96, kernel_size=5, stride=2),
            ResidualBlock1D(96, 128, kernel_size=5, stride=2),
            ResidualBlock1D(128, 160, kernel_size=3, stride=2),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(160 * 2, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.65),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        pooled = torch.cat([x.mean(dim=-1), x.amax(dim=-1)], dim=1)
        return self.head(pooled)


def build_4ch_features(
    absorbance: np.ndarray,
    non_fent_mat: np.ndarray,
) -> np.ndarray:
    """
    Build 4-channel (..., 4, 1776) float32 features:
      0: RMS-norm absorbance
      1: RMS-norm Savitzky-Golay 1st deriv (w=11, p=2)
      2: RMS-norm Savitzky-Golay 2nd deriv (w=15, p=3)
      3: RMS-norm non-fentanyl NNLS fingerprint residual
    """
    arr = np.asarray(absorbance, dtype=np.float32)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[None, :]

    base_2ch = build_cnn_features(arr, savgol_window=11, savgol_polyorder=2)  # (N, 2, 1776)
    ch0 = base_2ch[:, 0, :]
    ch1 = base_2ch[:, 1, :]

    left_mask = COMMON_GRID < 1900.0
    right_mask = COMMON_GRID > 2400.0
    valid_mask = ~DIAMOND_CO2_MASK
    fp_mask = (COMMON_GRID >= FP_MIN) & (COMMON_GRID <= FP_MAX)

    ch2 = np.zeros_like(ch0, dtype=np.float32)
    ch2[:, left_mask] = savgol_filter(
        ch0[:, left_mask], window_length=15, polyorder=3, deriv=2, axis=-1
    ).astype(np.float32)
    ch2[:, right_mask] = savgol_filter(
        ch0[:, right_mask], window_length=15, polyorder=3, deriv=2, axis=-1
    ).astype(np.float32)
    ch2 = _rms_normalize(ch2, valid_mask)

    ch3 = np.zeros_like(ch0, dtype=np.float32)
    for i in range(len(arr)):
        y_fp = arr[i, fp_mask].astype(np.float64)
        yn = float(np.linalg.norm(y_fp))
        if yn > 1e-8:
            y_unit = y_fp / yn
            w, _ = nnls(non_fent_mat, y_unit)
            res = y_unit - (non_fent_mat @ w)
            ch3[i, fp_mask] = res.astype(np.float32)
    ch3 = _rms_normalize(ch3, valid_mask)

    out = np.stack([ch0, ch1, ch2, ch3], axis=1).astype(np.float32)
    return out[0] if is_1d else out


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
        if w.sum() <= 1e-12:
            tops.append("None")
        else:
            tops.append(clean_names[int(np.argmax(w))])
    return np.asarray(tops)


def _calibrate_threshold_for_recall(y_true: np.ndarray, probs: np.ndarray, target_recall: float = 0.97) -> float:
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

    non_caff_trace_mask = trace_mask & (top_cuts != "Caffeine")
    nc_total = int(non_caff_trace_mask.sum())
    nc_rec = int((preds[non_caff_trace_mask] == 1).sum())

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


@torch.no_grad()
def _predict_probs(model: nn.Module, loader: DataLoader) -> np.ndarray:
    model.eval()
    out = []
    for (xb,) in loader:
        out.append(torch.sigmoid(model(xb).squeeze(-1)).numpy())
    return np.concatenate(out, axis=0)


def main() -> None:
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    t0 = time.perf_counter()
    npz = np.load("data/cache/bc_preprocessed.npz", allow_pickle=False)
    X_raw = npz["X"]
    y_strip = npz["y_strip"].astype(np.int64)
    y_human = npz["y_ftir_human"].astype(np.int64)

    ref_names, fp_wn, ref_mat = load_reference_library("data/open_library")
    fent_cols = [i for i, n in enumerate(ref_names) if "fentanyl" in n.lower()]
    non_fent_cols = [i for i in range(len(ref_names)) if i not in fent_cols]
    non_fent_mat = ref_mat[:, non_fent_cols]

    # Load full-grid fentanyl reference spectra for train-only synthetic trace spike-in
    fent_full_specs = []
    for p in sorted(Path("data/open_library").glob("*Fentanyl*.JDX")):
        s = load_and_preprocess(p)
        v = s.absorbance.astype(np.float32)
        v[DIAMOND_CO2_MASK] = 0.0
        v /= float(np.linalg.norm(v)) + 1e-8
        fent_full_specs.append(v)

    # Exact same seed=42 split as v1
    strat_key = y_strip * 2 + np.where(y_human == 1, 1, 0)
    idx = np.arange(len(y_strip))
    idx_train, idx_temp = train_test_split(idx, test_size=0.30, random_state=seed, stratify=strat_key)
    idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=seed, stratify=strat_key[idx_temp])

    t_prep = time.perf_counter()
    top_cuts_all = _get_top_cuts(X_raw, ref_names, ref_mat)

    # Train-only synthetic Beer-Lambert trace spike-in (1,500 samples from strip-negative train matrices)
    neg_train_idx = idx_train[y_strip[idx_train] == 0]
    rng = np.random.default_rng(seed)
    chosen_neg = rng.choice(neg_train_idx, size=1500, replace=True)
    syn_X = []
    for j in chosen_neg:
        base = X_raw[j].copy()
        base_norm = float(np.linalg.norm(base))
        f_ref = fent_full_specs[int(rng.integers(0, len(fent_full_specs)))]
        shift = int(rng.integers(-1, 2))
        if shift != 0:
            f_ref = np.roll(f_ref, shift)
        alpha = float(rng.uniform(0.008, 0.05)) * max(base_norm, 1e-4)
        mixed = np.clip(base + alpha * f_ref, 0.0, None).astype(np.float32)
        mixed[DIAMOND_CO2_MASK] = 0.0
        syn_X.append(mixed)
    syn_X_arr = np.stack(syn_X, axis=0)

    X_train_all = np.concatenate([X_raw[idx_train], syn_X_arr], axis=0)
    y_train_all = np.concatenate([y_strip[idx_train], np.ones(len(syn_X_arr), dtype=np.int64)])

    w_real = np.ones(len(idx_train), dtype=np.float32)
    w_real[(y_strip[idx_train] == 1) & (y_human[idx_train] == 0)] = 2.5
    w_real[(y_strip[idx_train] == 0) & (top_cuts_all[idx_train] == "Caffeine")] = 1.5
    w_syn = np.full(len(syn_X_arr), 1.5, dtype=np.float32)
    w_train_all = np.concatenate([w_real, w_syn])

    X_train_4ch = build_4ch_features(X_train_all, non_fent_mat)
    X_val_4ch = build_4ch_features(X_raw[idx_val], non_fent_mat)
    X_test_4ch = build_4ch_features(X_raw[idx_test], non_fent_mat)
    assert np.all(X_train_4ch[:, :, DIAMOND_CO2_MASK] == 0.0)
    print(f"Prepared 4-channel features (train={len(X_train_4ch)}, val={len(X_val_4ch)}, test={len(X_test_4ch)}) in {time.perf_counter() - t_prep:.1f}s")

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_train_4ch),
            torch.from_numpy(y_train_all.astype(np.float32)),
            torch.from_numpy(w_train_all),
        ),
        batch_size=128,
        shuffle=True,
    )
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val_4ch)), batch_size=256, shuffle=False)
    test_loader = DataLoader(TensorDataset(torch.from_numpy(X_test_4ch)), batch_size=256, shuffle=False)

    model = TraceFentanylCNNv2(in_channels=4, dropout=0.35)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: TraceFentanylCNNv2 | params={n_params:,}")

    n_pos = max(int((y_train_all == 1).sum()), 1)
    n_neg = max(int((y_train_all == 0).sum()), 1)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos]), reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-4)
    max_epochs = 30
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    mask_t = torch.from_numpy(DIAMOND_CO2_MASK)
    best_auroc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    patience = 8
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tot_loss = 0.0
        n_seen = 0
        for xb, yb, wb in train_loader:
            if torch.rand(1).item() < 0.5:
                scale = torch.empty((xb.size(0), 1, 1)).uniform_(0.95, 1.05)
                xb = xb * scale
            if torch.rand(1).item() < 0.5:
                xb = xb + torch.randn_like(xb) * 0.01
            xb[:, :, mask_t] = 0.0

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb).squeeze(-1)
            loss = (criterion(logits, yb) * wb).mean()
            loss.backward()
            optimizer.step()
            tot_loss += float(loss.item()) * xb.size(0)
            n_seen += xb.size(0)
        scheduler.step()

        val_probs = _predict_probs(model, val_loader)
        val_auroc = float(roc_auc_score(y_strip[idx_val], val_probs))
        marker = ""
        if val_auroc > best_auroc + 1e-5:
            best_auroc = val_auroc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
            marker = " *"
        else:
            no_improve += 1
        print(f"Epoch {epoch:02d}/{max_epochs} | loss={tot_loss/n_seen:.4f} | val_auroc={val_auroc:.4f} | {time.perf_counter()-ep_t0:.1f}s{marker}")
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, val_auroc={best_auroc:.4f})")
            break

    model.load_state_dict(best_state)
    model.eval()

    val_probs_v2 = _predict_probs(model, val_loader)
    thr_v2 = _calibrate_threshold_for_recall(y_strip[idx_val], val_probs_v2, target_recall=0.97)
    test_probs_v2 = _predict_probs(model, test_loader)

    # Evaluate baseline v1 on identical val/test splits
    clf_v1 = TraceFentanylClassifier("models/model_config.json", backend="auto")
    val_probs_v1 = np.array([clf_v1.predict_from_absorbance(X_raw[i]).probability for i in idx_val])
    test_probs_v1 = np.array([clf_v1.predict_from_absorbance(X_raw[i]).probability for i in idx_test])

    v1_val = _eval_breakdown(y_strip[idx_val], y_human[idx_val], top_cuts_all[idx_val], val_probs_v1, clf_v1.threshold)
    v2_val = _eval_breakdown(y_strip[idx_val], y_human[idx_val], top_cuts_all[idx_val], val_probs_v2, thr_v2)
    v1_test = _eval_breakdown(y_strip[idx_test], y_human[idx_test], top_cuts_all[idx_test], test_probs_v1, clf_v1.threshold)
    v2_test = _eval_breakdown(y_strip[idx_test], y_human[idx_test], top_cuts_all[idx_test], test_probs_v2, thr_v2)

    # Single-spectrum CPU latency benchmark (including 4-channel NNLS feature extraction)
    _ = build_4ch_features(X_raw[idx_test[0]], non_fent_mat)
    lat_v2 = []
    with torch.no_grad():
        for k in range(20):
            ts = time.perf_counter()
            feat = build_4ch_features(X_raw[idx_test[k]], non_fent_mat)
            _ = model(torch.from_numpy(feat[None, :, :])).item()
            lat_v2.append((time.perf_counter() - ts) * 1000.0)
    med_lat_v2 = round(statistics.median(lat_v2), 2)
    approx_mb_v2 = round((n_params * 4) / (1024 * 1024), 2)

    print("\n=== HELD-OUT TEST COMPARISON (n=1902, calibrated >=97% val recall) ===")
    print(f"v1 threshold={clf_v1.threshold:.4f} | v2 threshold={thr_v2:.4f} | v2 size={approx_mb_v2:.2f} MB | v2 CPU={med_lat_v2:.2f} ms")
    hdr = f"{'Model':<14} {'AUROC':>7} {'Sens':>7} {'Spec':>7} {'F1':>7} {'TraceRec':>15} {'NonCaffTrace':>15} {'CaffFPR':>11}"
    print(hdr)
    print("-" * len(hdr))
    for name, m in (("v1 (2ch)", v1_test), ("v2 (4ch+debias)", v2_test)):
        tr = f"{m['trace_recovered']}/{m['trace_total']} ({m['trace_recovery_rate']:.1%})"
        nc = f"{m['non_caff_trace_recovered']}/{m['non_caff_trace_total']} ({m['non_caff_trace_rate']:.1%})"
        cf = f"{m['caffeine_fp']}/{m['caffeine_neg_total']} ({m['caffeine_fpr']:.1%})"
        print(f"{name:<14} {m['auroc']:>7.4f} {m['sensitivity']:>7.3f} {m['specificity']:>7.3f} {m['f1']:>7.3f} {tr:>15} {nc:>15} {cf:>11}")

    out_payload = {
        "v1_threshold": clf_v1.threshold,
        "v2_threshold": thr_v2,
        "v2_params": n_params,
        "v2_approx_mb": approx_mb_v2,
        "v2_cpu_median_ms": med_lat_v2,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "val": {"v1": v1_val, "v2": v2_val},
        "test": {"v1": v1_test, "v2": v2_test},
    }
    Path("data/cache/benchmark_v2_results.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
