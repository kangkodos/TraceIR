from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.features import build_cnn_features
from app.model import TraceFentanylCNN
from preprocess import DIAMOND_CO2_MASK


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict[str, float | int]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = float(tp / max(tp + fn, 1))
    specificity = float(tn / max(tn + fp, 1))
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    out: dict[str, float | int] = {
        "n": int(len(y_true)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
    }
    if y_prob is not None:
        out["auroc"] = float(roc_auc_score(y_true, y_prob))
    return out


def _calibrate_threshold_for_recall(
    y_true: np.ndarray, probs: np.ndarray, target_recall: float
) -> float:
    """Return the highest threshold achieving sensitivity >= target_recall on validation."""
    _, tpr, thresholds = roc_curve(y_true, probs)
    pos_probs = np.sort(np.unique(probs[y_true == 1]))
    candidates = np.unique(np.concatenate([thresholds[np.isfinite(thresholds)], pos_probs]))
    candidates = np.sort(candidates)[::-1]

    best_thresh = 0.0
    for thr in candidates:
        preds = (probs >= thr).astype(np.int64)
        tp = int(((preds == 1) & (y_true == 1)).sum())
        fn = int(((preds == 0) & (y_true == 1)).sum())
        recall = tp / max(tp + fn, 1)
        if recall >= target_recall:
            best_thresh = float(thr)
            break
    else:
        # Fallback to lowest positive probability if target_recall == 1.0 edge case
        best_thresh = float(pos_probs[0]) if len(pos_probs) else 0.5
    return best_thresh


def _augment_batch(xb: torch.Tensor, mask_t: torch.Tensor) -> torch.Tensor:
    """Apply mild scale jitter and additive noise on training spectra, keeping mask zeroed."""
    bsz = xb.size(0)
    if torch.rand(1).item() < 0.5:
        scale = torch.empty((bsz, 1, 1), dtype=xb.dtype, device=xb.device).uniform_(0.95, 1.05)
        xb = xb * scale
    if torch.rand(1).item() < 0.5:
        xb = xb + torch.randn_like(xb) * 0.01
    xb[:, :, mask_t] = 0.0
    return xb


@torch.no_grad()
def _predict_probs(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> np.ndarray:
    model.eval()
    probs_list: list[np.ndarray] = []
    for (xb, _) in loader:
        xb = xb.to(device)
        logits = model(xb).squeeze(-1)
        probs_list.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs_list, axis=0)


def _export_onnx(model: nn.Module, onnx_path: Path, n_points: int) -> int:
    model_cpu = copy.deepcopy(model).cpu().eval()
    dummy = torch.randn(1, 2, n_points, dtype=torch.float32)

    last_err: Exception | None = None
    for opset, kwargs in (
        (18, {"dynamo": False}),
        (17, {"dynamo": False}),
        (18, {}),
    ):
        try:
            torch.onnx.export(
                model_cpu,
                dummy,
                str(onnx_path),
                input_names=["spectrum"],
                output_names=["logit"],
                dynamic_axes={"spectrum": {0: "batch"}, "logit": {0: "batch"}},
                opset_version=opset,
                do_constant_folding=True,
                **kwargs,
            )
            # Ensure weights are embedded inside the single .onnx file (no .onnx.data sidecar)
            data_sidecar = Path(f"{onnx_path}.data")
            if data_sidecar.exists():
                proto = onnx.load(str(onnx_path), load_external_data=True)
                onnx.save_model(proto, str(onnx_path), save_as_external_data=False)
                data_sidecar.unlink(missing_ok=True)
            proto = onnx.load(str(onnx_path))
            onnx.checker.check_model(proto)
            return opset
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"ONNX export failed across attempts: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 2-channel 1D-CNN for trace fentanyl detection.")
    parser.add_argument("--cache", default="data/cache/bc_preprocessed.npz")
    parser.add_argument("--out-dir", default="models")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--target-recall", type=float, default=0.97)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.perf_counter()
    _set_seed(args.seed)

    cache_path = Path(args.cache)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load(cache_path, allow_pickle=False)
    X_raw = npz["X"]
    y_strip = npz["y_strip"].astype(np.int64)
    y_ftir_human = npz["y_ftir_human"].astype(np.int64)
    print(f"Loaded cache {cache_path}: X={X_raw.shape}, strip_pos={int(y_strip.sum())}/{len(y_strip)}")

    savgol_window = 11
    savgol_polyorder = 2
    t_feat = time.perf_counter()
    X_feat = build_cnn_features(X_raw, savgol_window=savgol_window, savgol_polyorder=savgol_polyorder)
    assert X_feat.shape == (len(X_raw), 2, X_raw.shape[1])
    assert np.all(X_feat[:, :, DIAMOND_CO2_MASK] == 0.0), "Diamond/CO2 mask was not zeroed!"
    print(f"Built 2-channel features {X_feat.shape} in {time.perf_counter() - t_feat:.2f}s")

    # Composite stratification key preserves both strip class balance and trace-fentanyl subset rate
    strat_key = y_strip * 2 + np.where(y_ftir_human == 1, 1, 0)
    indices = np.arange(len(y_strip))
    idx_train, idx_temp = train_test_split(
        indices, test_size=0.30, random_state=args.seed, stratify=strat_key
    )
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=0.50, random_state=args.seed, stratify=strat_key[idx_temp]
    )
    print(f"Stratified split sizes: train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)}")

    train_ds = TensorDataset(
        torch.from_numpy(X_feat[idx_train]),
        torch.from_numpy(y_strip[idx_train].astype(np.float32)),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_feat[idx_val]),
        torch.from_numpy(y_strip[idx_val].astype(np.float32)),
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_feat[idx_test]),
        torch.from_numpy(y_strip[idx_test].astype(np.float32)),
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_kwargs = {"in_channels": 2, "channels": [32, 64, 96, 128, 160], "dropout": 0.3}
    model = TraceFentanylCNN(**model_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: TraceFentanylCNN | params={n_params:,} | device={device}")

    y_train = y_strip[idx_train]
    n_pos = max(int((y_train == 1).sum()), 1)
    n_neg = max(int((y_train == 0).sum()), 1)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-5
    )

    mask_t = torch.from_numpy(DIAMOND_CO2_MASK).to(device)
    best_auroc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            xb = _augment_batch(xb.to(device), mask_t)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb).squeeze(-1)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * xb.size(0)
            n_seen += xb.size(0)

        scheduler.step()
        train_loss = total_loss / max(n_seen, 1)

        val_probs = _predict_probs(model, val_loader, device)
        val_auroc = float(roc_auc_score(y_strip[idx_val], val_probs))
        ep_sec = time.perf_counter() - ep_t0

        marker = ""
        if val_auroc > best_auroc + 1e-5:
            best_auroc = val_auroc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
            marker = " *"
        else:
            no_improve += 1

        print(
            f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} "
            f"| val_auroc={val_auroc:.4f} | lr={optimizer.param_groups[0]['lr']:.2e} "
            f"| {ep_sec:.1f}s{marker}"
        )
        if no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, val_auroc={best_auroc:.4f})")
            break

    model.load_state_dict(best_state)
    model.eval()

    # Calibrate threshold on validation split for >= target_recall sensitivity
    val_probs = _predict_probs(model, val_loader, device)
    threshold = _calibrate_threshold_for_recall(
        y_strip[idx_val], val_probs, target_recall=args.target_recall
    )
    val_preds = (val_probs >= threshold).astype(np.int64)
    val_metrics = _compute_binary_metrics(y_strip[idx_val], val_preds, val_probs)

    # Evaluate once on held-out test split
    y_test = y_strip[idx_test]
    y_test_human = y_ftir_human[idx_test]
    test_probs = _predict_probs(model, test_loader, device)
    test_preds = (test_probs >= threshold).astype(np.int64)
    test_metrics = _compute_binary_metrics(y_test, test_preds, test_probs)

    # Human FTIR baseline on held-out test samples with recorded human FTIR calls
    human_known = y_test_human >= 0
    human_metrics = _compute_binary_metrics(
        y_test[human_known], y_test_human[human_known], y_prob=None
    )

    # Trace-fentanyl subset: test strip positive, human FTIR technician called negative
    trace_mask = (y_test == 1) & (y_test_human == 0)
    trace_total = int(trace_mask.sum())
    trace_recovered = int((test_preds[trace_mask] == 1).sum())
    trace_recovery_rate = float(trace_recovered / max(trace_total, 1))

    print("\n=== HELD-OUT TEST METRICS (n={}) ===".format(len(y_test)))
    print(f"Calibrated threshold (val sensitivity >= {args.target_recall:.0%}): {threshold:.4f}")
    print(f"{'Model / Evaluator':<24} {'AUROC':>7} {'Sens':>7} {'Spec':>7} {'F1':>7} {'Trace Recov':>13}")
    print("-" * 70)
    print(
        f"{'Human FTIR Technician':<24} {'N/A':>7} "
        f"{human_metrics['sensitivity']:>7.3f} {human_metrics['specificity']:>7.3f} "
        f"{human_metrics['f1']:>7.3f} {'0/0 (0.0%)':>13}"
    )
    print(
        f"{'1D-CNN (calibrated)':<24} {test_metrics['auroc']:>7.4f} "
        f"{test_metrics['sensitivity']:>7.3f} {test_metrics['specificity']:>7.3f} "
        f"{test_metrics['f1']:>7.3f} "
        f"{f'{trace_recovered}/{trace_total} ({trace_recovery_rate:.1%})':>13}"
    )

    # Export artifacts
    pt_path = out_dir / "trace_fentanyl.pt"
    onnx_path = out_dir / "trace_fentanyl.onnx"
    cfg_path = out_dir / "model_config.json"

    feature_config = {
        "n_points": int(X_raw.shape[1]),
        "wavenumber_min": 450.0,
        "wavenumber_max": 4000.0,
        "step_cm1": 2.0,
        "diamond_co2_mask_cm1": [1900.0, 2400.0],
        "channels": ["rms_norm_absorbance", "rms_norm_savgol_1st_deriv"],
        "savgol_window": savgol_window,
        "savgol_polyorder": savgol_polyorder,
    }

    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "model_kwargs": model_kwargs,
            "feature_config": feature_config,
            "threshold": threshold,
        },
        pt_path,
    )
    opset_used = _export_onnx(model, onnx_path, n_points=int(X_raw.shape[1]))

    pt_size_mb = pt_path.stat().st_size / (1024 * 1024)
    onnx_size_mb = onnx_path.stat().st_size / (1024 * 1024)
    assert onnx_size_mb < 5.0, f"ONNX model too large: {onnx_size_mb:.2f} MB"
    assert pt_size_mb < 5.0, f"PyTorch model too large: {pt_size_mb:.2f} MB"

    config_payload = {
        "model_type": "TraceFentanylCNN",
        "model_kwargs": model_kwargs,
        "feature_config": feature_config,
        "artifacts": {
            "onnx_path": "trace_fentanyl.onnx",
            "pt_path": "trace_fentanyl.pt",
            "onnx_opset": opset_used,
            "onnx_size_mb": round(onnx_size_mb, 3),
            "pt_size_mb": round(pt_size_mb, 3),
            "n_params": n_params,
        },
        "training": {
            "seed": args.seed,
            "best_epoch": best_epoch,
            "target_val_recall": args.target_recall,
            "split_counts": {
                "train": int(len(idx_train)),
                "val": int(len(idx_val)),
                "test": int(len(idx_test)),
            },
            "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        },
        "threshold": threshold,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "human_ftir_baseline": human_metrics,
        "trace_fentanyl_recovery": {
            "recovered": trace_recovered,
            "total": trace_total,
            "rate": trace_recovery_rate,
        },
        "guidance": {
            "above_threshold": (
                "Trace fentanyl signature flagged by 1D-CNN — treat as presumptive positive "
                "and confirm with fentanyl immunoassay test strip."
            ),
            "below_threshold": (
                "Not detected above FTIR threshold (~1-3% w/w) — confirm with immunoassay test strip."
            ),
        },
    }
    cfg_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    print(
        f"\nSaved artifacts to {out_dir}/:\n"
        f"  {onnx_path.name} ({onnx_size_mb:.2f} MB, opset {opset_used})\n"
        f"  {pt_path.name} ({pt_size_mb:.2f} MB)\n"
        f"  {cfg_path.name}"
    )


if __name__ == "__main__":
    main()
