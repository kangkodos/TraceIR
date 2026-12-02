from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.features import build_cnn_features, build_posaware_features
from app.infer import TraceFentanylClassifier
from app.model import TraceFentanylPosAwareCNN, TraceFentanylPosAwareEnsemble
from app.ood import SpectralOODGate
from preprocess import COMMON_GRID, DIAMOND_CO2_MASK
from training.benchmark_ensemble import (
    _calibrate_threshold_for_recall,
    _eval_breakdown,
    _get_top_cuts,
    _predict_logits,
    _sigmoid,
)
from training.benchmark_robustness_ood import (
    _apply_conformal_eval,
    _generate_perturbations,
    _synthesize_ood_spectra,
)
from training.calibrate_conformal import evaluate_mondrian
from training.train_1dcnn import _compute_binary_metrics
from unmix import load_reference_library


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _augment_posaware_batch(xb: torch.Tensor, mask_t: torch.Tensor) -> torch.Tensor:
    """On-the-fly ATR-FTIR field augmentation applied only to spectral channels ch0, ch1."""
    out = xb.clone()
    bsz, _, length = out.shape

    # 1. Discrete wavenumber shift in {-2, -1, 0, +1, +2} grid steps (+/- 4, 2, 0 cm^-1)
    choices = torch.tensor([-2, -1, 0, 1, 2], device=out.device, dtype=torch.long)
    probs = torch.tensor([0.10, 0.20, 0.40, 0.20, 0.10], device=out.device)
    deltas = choices[torch.multinomial(probs, num_samples=bsz, replacement=True)]
    pos = torch.arange(length, device=out.device).unsqueeze(0) - deltas.unsqueeze(1)
    pos = pos.clamp(0, length - 1).unsqueeze(1).expand(-1, 2, -1)
    out[:, :2, :] = out[:, :2, :].gather(dim=-1, index=pos)

    # 2. Mild channel amplitude jitter (p=0.5 per sample, independent for ch0 and ch1)
    amp_mask = (torch.rand((bsz, 2, 1), device=out.device) < 0.5).float()
    amp_scale = torch.empty((bsz, 2, 1), device=out.device).uniform_(0.92, 1.08)
    out[:, :2, :] = out[:, :2, :] * (1.0 + amp_mask * (amp_scale - 1.0))

    # 3. Mild Gaussian noise (p=0.5 per sample, sigma ~ U(0.01, 0.06))
    noise_mask = (torch.rand((bsz, 1, 1), device=out.device) < 0.5).float()
    sigma = torch.empty((bsz, 1, 1), device=out.device).uniform_(0.01, 0.06)
    out[:, :2, :] = out[:, :2, :] + noise_mask * sigma * torch.randn_like(out[:, :2, :])

    # 4. Strictly zero diamond/CO2 band in channels 0 and 1; keep CoordConv channel 2 intact
    out[:, :2, mask_t] = 0.0
    return out


def _export_ensemble_onnx(model: nn.Module, onnx_path: Path, n_points: int) -> int:
    model_cpu = copy.deepcopy(model).cpu().eval()
    dummy = torch.randn(1, 3, n_points, dtype=torch.float32)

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
                input_names=["features"],
                output_names=["logit"],
                dynamic_axes={"features": {0: "batch"}, "logit": {0: "batch"}},
                opset_version=opset,
                do_constant_folding=True,
                **kwargs,
            )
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
    t0 = time.perf_counter()
    seed = 42
    staging_dir = Path("data/cache/option_a_staging")
    staging_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load("data/cache/bc_preprocessed.npz", allow_pickle=False)
    X_raw = npz["X"]
    y_strip = npz["y_strip"].astype(np.int64)
    y_human = npz["y_ftir_human"].astype(np.int64)

    X_2ch = build_cnn_features(X_raw, savgol_window=11, savgol_polyorder=2)
    X_3ch = build_posaware_features(X_raw, savgol_window=11, savgol_polyorder=2)
    assert X_3ch.shape == (len(X_raw), 3, len(COMMON_GRID))
    assert np.all(X_3ch[:, :2, DIAMOND_CO2_MASK] == 0.0)

    strat_key = y_strip * 2 + np.where(y_human == 1, 1, 0)
    idx = np.arange(len(y_strip))
    idx_train, idx_temp = train_test_split(idx, test_size=0.30, random_state=seed, stratify=strat_key)
    idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=seed, stratify=strat_key[idx_temp])
    print(f"Split counts: train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)}", flush=True)

    model_kwargs = {
        "n_members": 5,
        "in_channels": 3,
        "channels": [32, 64, 96, 128, 160],
        "spatial_bins": 56,
        "bottleneck_ch": 16,
        "dropout": 0.35,
    }
    member_kwargs = {k: v for k, v in model_kwargs.items() if k != "n_members"}

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    mask_t = torch.from_numpy(DIAMOND_CO2_MASK)
    max_epochs = 25
    patience = 6
    fold_models: list[TraceFentanylPosAwareCNN] = []
    fold_stats: list[dict] = []
    oof_train_logits = np.zeros(len(idx_train), dtype=np.float64)

    for fold_idx, (tr_rel, va_rel) in enumerate(skf.split(idx_train, strat_key[idx_train])):
        f_t0 = time.perf_counter()
        _set_seed(seed + fold_idx)
        tr_idx = idx_train[tr_rel]
        va_idx = idx_train[va_rel]

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(X_3ch[tr_idx]), torch.from_numpy(y_strip[tr_idx].astype(np.float32))),
            batch_size=128,
            shuffle=True,
        )
        fold_val_loader = DataLoader(TensorDataset(torch.from_numpy(X_3ch[va_idx])), batch_size=256)

        m = TraceFentanylPosAwareCNN(**member_kwargs)
        n_pos = max(int((y_strip[tr_idx] == 1).sum()), 1)
        n_neg = max(int((y_strip[tr_idx] == 0).sum()), 1)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos]))
        optimizer = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=2e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

        best_auroc = -1.0
        best_epoch = 0
        best_state = copy.deepcopy(m.state_dict())
        no_improve = 0

        for epoch in range(1, max_epochs + 1):
            m.train()
            for xb, yb in train_loader:
                xb_aug = _augment_posaware_batch(xb, mask_t)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(m(xb_aug).squeeze(-1), yb)
                loss.backward()
                optimizer.step()
            scheduler.step()

            va_logits = _predict_logits(m, fold_val_loader)
            va_auroc = float(roc_auc_score(y_strip[va_idx], _sigmoid(va_logits)))
            if va_auroc > best_auroc + 1e-5:
                best_auroc = va_auroc
                best_epoch = epoch
                best_state = copy.deepcopy(m.state_dict())
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= patience:
                break

        m.load_state_dict(best_state)
        m.eval()
        fold_models.append(m)
        oof_train_logits[va_rel] = _predict_logits(m, fold_val_loader)
        elapsed_f = time.perf_counter() - f_t0
        fold_stats.append(
            {
                "fold": fold_idx,
                "best_epoch": best_epoch,
                "fold_val_auroc": round(best_auroc, 4),
                "elapsed_s": round(elapsed_f, 1),
            }
        )
        print(
            f"Fold {fold_idx}/4 | best_epoch={best_epoch:02d} | fold_val_auroc={best_auroc:.4f} | {elapsed_f:.1f}s",
            flush=True,
        )

    oof_train_auroc = float(roc_auc_score(y_strip[idx_train], _sigmoid(oof_train_logits)))
    print(f"5-fold internal train OOF AUROC = {oof_train_auroc:.4f}", flush=True)

    ensemble = TraceFentanylPosAwareEnsemble(**model_kwargs)
    for k, m in enumerate(fold_models):
        ensemble.members[k].load_state_dict(copy.deepcopy(m.state_dict()))
    ensemble.eval()
    n_params = sum(p.numel() for p in ensemble.parameters())

    # Parity check unified ensemble vs mean of fold logits
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_3ch[idx_val])), batch_size=256)
    test_loader = DataLoader(TensorDataset(torch.from_numpy(X_3ch[idx_test])), batch_size=256)
    val_logits = _predict_logits(ensemble, val_loader)
    manual_val_logits = np.stack([_predict_logits(m, val_loader) for m in fold_models], axis=0).mean(axis=0)
    ens_diff = float(np.max(np.abs(val_logits - manual_val_logits)))
    print(f"Ensemble vs mean fold logits max_abs_diff = {ens_diff:.2e}", flush=True)
    assert ens_diff < 1e-5

    # Calibrate single threshold & Mondrian Split Conformal strictly on untouched idx_val
    p_val = _sigmoid(val_logits)
    p_test = _sigmoid(_predict_logits(ensemble, test_loader))
    y_val, yh_val = y_strip[idx_val], y_human[idx_val]
    y_test, yh_test = y_strip[idx_test], y_human[idx_test]

    threshold = _calibrate_threshold_for_recall(y_val, p_val, target_recall=0.97)
    val_preds = (p_val >= threshold).astype(np.int64)
    val_metrics = _compute_binary_metrics(y_val, val_preds, p_val)

    test_preds = (p_test >= threshold).astype(np.int64)
    test_metrics = _compute_binary_metrics(y_test, test_preds, p_test)
    human_known = yh_test >= 0
    human_metrics = _compute_binary_metrics(y_test[human_known], yh_test[human_known], y_prob=None)

    trace_mask_test = (y_test == 1) & (yh_test == 0)
    trace_total = int(trace_mask_test.sum())
    trace_recovered = int((test_preds[trace_mask_test] == 1).sum())

    conf_res = evaluate_mondrian(p_val, y_val, yh_val, p_test, y_test, yh_test, alpha_trace=0.05, alpha_non_pos=0.05)

    # Fit & save Unsupervised Spectral OOD / Quality Gate strictly on idx_train -> idx_val
    ood_gate_path = staging_dir / "ood_gate.npz"
    ood_gate, ood_cal_stats = SpectralOODGate.fit_and_save(
        X_raw_train=X_raw[idx_train],
        X_2ch_train=X_2ch[idx_train],
        X_raw_val=X_raw[idx_val],
        X_2ch_val=X_2ch[idx_val],
        out_path=ood_gate_path,
        n_components=40,
        target_val_rej=0.01,
    )
    print(f"OOD Gate calibration: {ood_cal_stats}", flush=True)

    # Export unified .pt and .onnx artifacts to staging
    pt_path = staging_dir / "trace_fentanyl.pt"
    onnx_path = staging_dir / "trace_fentanyl.onnx"
    cfg_path = staging_dir / "model_config.json"

    feature_config = {
        "in_channels": 3,
        "n_points": int(X_raw.shape[1]),
        "wavenumber_min": 450.0,
        "wavenumber_max": 4000.0,
        "step_cm1": 2.0,
        "diamond_co2_mask_cm1": [1900.0, 2400.0],
        "channels": ["rms_norm_absorbance", "rms_norm_savgol_1st_deriv", "coord_pos"],
        "savgol_window": 11,
        "savgol_polyorder": 2,
    }

    torch.save(
        {
            "model_type": "TraceFentanylPosAwareEnsemble",
            "state_dict": {k: v.cpu() for k, v in ensemble.state_dict().items()},
            "model_kwargs": model_kwargs,
            "feature_config": feature_config,
            "threshold": threshold,
        },
        pt_path,
    )
    opset_used = _export_ensemble_onnx(ensemble, onnx_path, n_points=int(X_raw.shape[1]))
    pt_size_mb = round(pt_path.stat().st_size / (1024 * 1024), 3)
    onnx_size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 3)

    # Run full Option A stress tests & compare head-to-head with v1 baseline
    ref_names, _, ref_mat = load_reference_library("data/open_library")
    top_cuts_test = _get_top_cuts(X_raw[idx_test], ref_names, ref_mat)
    bin_breakdown = _eval_breakdown(y_test, yh_test, top_cuts_test, p_test, threshold)

    tau_pos = float(conf_res["tau_pos"])
    tau_neg = float(conf_res["tau_neg"])
    caff_neg_mask = (y_test == 0) & (top_cuts_test == "Caffeine")
    pc = p_test[caff_neg_mask]
    in_1_c = pc >= tau_pos
    in_0_c = pc <= tau_neg
    caffeine_conf = {
        "n_caffeine_neg": int(caff_neg_mask.sum()),
        "binary_fp": int((pc >= threshold).sum()),
        "binary_fpr": round(float((pc >= threshold).mean()), 4),
        "conformal_flagged": int((in_1_c & (~in_0_c)).sum()),
        "conformal_flagged_rate": round(float((in_1_c & (~in_0_c)).mean()), 4),
        "conformal_uncertain": int((in_1_c & in_0_c).sum()),
        "conformal_uncertain_rate": round(float((in_1_c & in_0_c).mean()), 4),
        "conformal_below": int(((~in_1_c) & in_0_c).sum()),
        "conformal_below_rate": round(float(((~in_1_c) & in_0_c).mean()), 4),
    }

    scenarios = _generate_perturbations(X_raw[idx_test])
    jitter_results: dict[str, dict] = {}
    for sc_name, x_pert in scenarios.items():
        x_3_pert = build_posaware_features(x_pert, savgol_window=11, savgol_polyorder=2)
        p_sc = _sigmoid(
            _predict_logits(ensemble, DataLoader(TensorDataset(torch.from_numpy(x_3_pert)), batch_size=256))
        )
        jitter_results[sc_name] = _apply_conformal_eval(tau_pos, tau_neg, p_sc, y_test, yh_test)

    # OOD testing
    ood_groups, all_ood = _synthesize_ood_spectra(X_raw[idx_train], n_per_group=25)
    ood_3ch = build_posaware_features(all_ood, savgol_window=11, savgol_polyorder=2)
    p_ood = _sigmoid(_predict_logits(ensemble, DataLoader(TensorDataset(torch.from_numpy(ood_3ch)), batch_size=256)))
    in_1_o = p_ood >= tau_pos
    in_0_o = p_ood <= tau_neg
    ood_without_gate = {
        "total": len(all_ood),
        "flagged": int((in_1_o & (~in_0_o)).sum()),
        "below": int(((~in_1_o) & in_0_o).sum()),
        "uncertain": int((in_1_o & in_0_o).sum()),
        "silent_non_uncertain": int((in_1_o ^ in_0_o).sum()),
        "silent_rate": round(float((in_1_o ^ in_0_o).mean()), 4),
    }

    ood_by_group: dict[str, dict] = {}
    total_det = 0
    for g_name, g_arr in ood_groups.items():
        g_2ch = build_cnn_features(g_arr, savgol_window=11, savgol_polyorder=2)
        flags = ood_gate.predict_flags(g_arr, g_2ch)
        det = int(flags.sum())
        total_det += det
        ood_by_group[g_name] = {
            "detected": det,
            "total": len(g_arr),
            "detection_rate": round(float(flags.mean()), 4),
        }
    test_ood_flags = ood_gate.predict_flags(X_raw[idx_test], X_2ch[idx_test])
    clean_false_rej = round(float(test_ood_flags.mean()), 4)
    trace_false_rej = round(float(test_ood_flags[trace_mask_test].mean()), 4)

    config_payload = {
        "model_type": "TraceFentanylPosAwareEnsemble",
        "model_kwargs": model_kwargs,
        "feature_config": feature_config,
        "artifacts": {
            "onnx_path": "trace_fentanyl.onnx",
            "pt_path": "trace_fentanyl.pt",
            "onnx_opset": opset_used,
            "onnx_size_mb": onnx_size_mb,
            "pt_size_mb": pt_size_mb,
            "n_params": n_params,
        },
        "training": {
            "seed": seed,
            "cv_folds_inside_train": 5,
            "oof_train_auroc": round(oof_train_auroc, 4),
            "fold_stats": fold_stats,
            "augmentation": "shift_{+-4,+-2,0}cm-1 + amp_{0.92..1.08} + noise_{0.01..0.06}",
            "target_val_recall": 0.97,
            "split_counts": {
                "train": int(len(idx_train)),
                "val": int(len(idx_val)),
                "test": int(len(idx_test)),
            },
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        },
        "threshold": threshold,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "human_ftir_baseline": human_metrics,
        "trace_fentanyl_recovery": {
            "recovered": trace_recovered,
            "total": trace_total,
            "rate": round(float(trace_recovered / max(trace_total, 1)), 4),
        },
        "guidance": {
            "above_threshold": (
                "Trace fentanyl signature flagged by Position-Aware 1D-CNN ensemble — treat as presumptive positive "
                "and confirm with fentanyl immunoassay test strip."
            ),
            "below_threshold": (
                "Not detected above FTIR threshold (~1-3% w/w) — confirm with immunoassay test strip."
            ),
        },
        "conformal": {
            "method": "mondrian_split_conformal",
            "calibration_split": "val",
            "alpha_trace": 0.05,
            "alpha_non_pos": 0.05,
            "target_trace_coverage": 0.95,
            "target_non_pos_coverage": 0.95,
            "tau_pos": conf_res["tau_pos"],
            "tau_neg": conf_res["tau_neg"],
            "n_cal_total": int(len(idx_val)),
            "n_cal_non_pos": int((y_val == 0).sum()),
            "n_cal_pos": int((y_val == 1).sum()),
            "n_cal_trace": int(((y_val == 1) & (yh_val == 0)).sum()),
            "cal_scores_non_pos": conf_res["s_non_pos"].tolist(),
            "cal_scores_pos": conf_res["s_pos"].tolist(),
            "cal_scores_trace": conf_res["s_trace"].tolist(),
            "test_verification": conf_res["metrics"],
        },
        "ood_gate": {
            "path": "ood_gate.npz",
            "method": "split_pca_ch0_ch1_plus_signal_quality",
            "calibration": ood_cal_stats,
            "test_verification": {
                "overall_detected": total_det,
                "overall_total": len(all_ood),
                "overall_detection_rate": round(total_det / len(all_ood), 4),
                "held_out_false_rejection_rate": clean_false_rej,
                "trace_false_rejection_rate": trace_false_rej,
                "by_group": ood_by_group,
            },
        },
    }
    cfg_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    # End-to-end demo & latency verification using TraceFentanylClassifier on staging config
    clf_staged = TraceFentanylClassifier(config_path=cfg_path, backend="torch")
    demo_checks = {}
    for fn, expected_label in (
        ("demo_samples/trace_caffeine_miss.dx", "FLAGGED"),
        ("demo_samples/unknown_residual.dx", "BELOW_THRESHOLD"),
        ("demo_samples/bulk_cocaine_verify.dx", "BELOW_THRESHOLD"),
    ):
        pred = clf_staged.predict_file(fn)
        demo_checks[fn] = {
            "probability": round(pred.probability, 4),
            "conformal_set": pred.conformal_set,
            "conformal_label": pred.conformal_label,
            "ood_flagged": pred.ood_flagged,
            "ood_reasons": pred.ood_reasons,
        }
        print(f"Demo {fn}: {demo_checks[fn]}", flush=True)

    # Measure full end-to-end single-spectrum latency (features + 5-fold inference + OOD + conformal)
    _ = clf_staged.predict_from_absorbance(X_raw[idx_test[0]])
    lats = [clf_staged.predict_from_absorbance(X_raw[idx_test[k]]).inference_ms for k in range(50)]
    median_ms = round(float(statistics.median(lats)), 2)

    # Head-to-head promotion gate vs v1 baseline
    v1_bench = json.loads(Path("data/cache/benchmark_robustness_ood.json").read_text(encoding="utf-8"))
    v1_jitter = v1_bench["jitter_stress_tests"]

    opt_clean = jitter_results["Clean (baseline)"]
    opt_comb = jitter_results["Combined field drift"]
    opt_m4 = jitter_results["Shift -4 cm^-1"]
    opt_p4 = jitter_results["Shift +4 cm^-1"]
    v1_clean = v1_jitter["Clean (baseline)"]["v1 single (prod)"]
    v1_comb = v1_jitter["Combined field drift"]["v1 single (prod)"]
    v1_m4 = v1_jitter["Shift -4 cm^-1"]["v1 single (prod)"]
    v1_p4 = v1_jitter["Shift +4 cm^-1"]["v1 single (prod)"]

    print("\n=== OPTION A vs v1 HEAD-TO-HEAD SUMMARY ===", flush=True)
    for label, v1_m, op_m in (
        ("Clean (baseline)", v1_clean, opt_clean),
        ("Shift +4 cm^-1", v1_p4, opt_p4),
        ("Shift -4 cm^-1", v1_m4, opt_m4),
        ("Combined field drift", v1_comb, opt_comb),
    ):
        print(
            f"{label:<22} | v1: AUROC={v1_m['auroc']:.4f} TraceCov={v1_m['trace_coverage']:.1%} Uncert={v1_m['uncertain_rate']:.1%} "
            f"| OptA: AUROC={op_m['auroc']:.4f} TraceCov={op_m['trace_coverage']:.1%} Uncert={op_m['uncertain_rate']:.1%}",
            flush=True,
        )
    print(f"OOD Gate overall={total_det}/{len(all_ood)} ({total_det/len(all_ood):.1%}), "
          f"heldout_false_rej={clean_false_rej:.2%}, trace_false_rej={trace_false_rej:.2%}, "
          f"median_ms={median_ms}, onnx_mb={onnx_size_mb}, pt_mb={pt_size_mb}", flush=True)

    criteria = {
        "clean_trace_cov_ge_95": opt_clean["trace_coverage"] >= 0.95,
        "clean_uncert_lt_v1": opt_clean["uncertain_rate"] < v1_clean["uncertain_rate"],
        "clean_auroc_ge_0987": opt_clean["auroc"] >= 0.987,
        "comb_beats_v1_auroc_uncert": (
            opt_comb["auroc"] > v1_comb["auroc"]
            and opt_comb["uncertain_rate"] < v1_comb["uncertain_rate"]
            and opt_comb["trace_coverage"] >= 0.95
        ),
        "shift_p4_beats_v1": (
            opt_p4["auroc"] > v1_p4["auroc"]
            and opt_p4["uncertain_rate"] < v1_p4["uncertain_rate"]
            and opt_p4["trace_coverage"] >= 0.95
        ),
        "shift_m4_beats_v1": (
            opt_m4["auroc"] > v1_m4["auroc"]
            and opt_m4["uncertain_rate"] < v1_m4["uncertain_rate"]
            and opt_m4["trace_coverage"] >= 0.95
        ),
        "demos_valid_and_pass_ood": (
            demo_checks["demo_samples/trace_caffeine_miss.dx"]["conformal_label"] == "FLAGGED"
            and demo_checks["demo_samples/unknown_residual.dx"]["conformal_label"] == "BELOW_THRESHOLD"
            and demo_checks["demo_samples/bulk_cocaine_verify.dx"]["conformal_label"] == "BELOW_THRESHOLD"
            and all(not v["ood_flagged"] for v in demo_checks.values())
        ),
    }
    print(f"Promotion criteria: {criteria}", flush=True)

    full_results = {
        "model_kwargs": model_kwargs,
        "artifacts": config_payload["artifacts"],
        "median_cpu_ms": median_ms,
        "oof_train_auroc": round(oof_train_auroc, 4),
        "fold_stats": fold_stats,
        "binary_test_metrics": bin_breakdown,
        "conformal": {
            "tau_pos": tau_pos,
            "tau_neg": tau_neg,
            "test_metrics": conf_res["metrics"],
        },
        "caffeine_audit": caffeine_conf,
        "jitter_stress_tests": jitter_results,
        "ood_without_gate": ood_without_gate,
        "ood_gate": config_payload["ood_gate"],
        "demo_checks": demo_checks,
        "promotion_criteria": criteria,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    Path("data/cache/option_a_results.json").write_text(json.dumps(full_results, indent=2), encoding="utf-8")

    if not all(criteria.values()):
        raise RuntimeError(f"Option A did not satisfy all promotion criteria; staging preserved, models/ untouched: {criteria}")

    models_dir = Path("models")
    for fname in ("trace_fentanyl.pt", "trace_fentanyl.onnx", "ood_gate.npz", "model_config.json"):
        shutil.copy2(staging_dir / fname, models_dir / fname)
    print("\nPromoted Option A + OOD Gate artifacts into models/!", flush=True)


def eval_staged_and_promote(staging_dir: Path) -> None:
    """Evaluate existing staged Option A + OOD artifacts head-to-head vs v1 and promote if all criteria pass."""
    t0 = time.perf_counter()
    seed = 42
    cfg_path = staging_dir / "model_config.json"
    pt_path = staging_dir / "trace_fentanyl.pt"
    ood_gate_path = staging_dir / "ood_gate.npz"
    config_payload = json.loads(cfg_path.read_text(encoding="utf-8"))

    npz = np.load("data/cache/bc_preprocessed.npz", allow_pickle=False)
    X_raw = npz["X"]
    y_strip = npz["y_strip"].astype(np.int64)
    y_human = npz["y_ftir_human"].astype(np.int64)

    X_2ch = build_cnn_features(X_raw, savgol_window=11, savgol_polyorder=2)
    strat_key = y_strip * 2 + np.where(y_human == 1, 1, 0)
    idx = np.arange(len(y_strip))
    idx_train, idx_temp = train_test_split(idx, test_size=0.30, random_state=seed, stratify=strat_key)
    _, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=seed, stratify=strat_key[idx_temp])

    y_test, yh_test = y_strip[idx_test], y_human[idx_test]
    trace_mask_test = (y_test == 1) & (yh_test == 0)

    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    ensemble = TraceFentanylPosAwareEnsemble(**ckpt["model_kwargs"])
    ensemble.load_state_dict(ckpt["state_dict"])
    ensemble.eval()

    ood_gate = SpectralOODGate.from_npz(ood_gate_path)
    clf_staged = TraceFentanylClassifier(config_path=cfg_path, backend="torch")

    tau_pos = float(config_payload["conformal"]["tau_pos"])
    tau_neg = float(config_payload["conformal"]["tau_neg"])
    threshold = float(config_payload["threshold"])

    x_3_test = build_posaware_features(X_raw[idx_test], savgol_window=11, savgol_polyorder=2)
    p_test = _sigmoid(_predict_logits(ensemble, DataLoader(TensorDataset(torch.from_numpy(x_3_test)), batch_size=256)))

    ref_names, _, ref_mat = load_reference_library("data/open_library")
    top_cuts_test = _get_top_cuts(X_raw[idx_test], ref_names, ref_mat)
    bin_breakdown = _eval_breakdown(y_test, yh_test, top_cuts_test, p_test, threshold)

    caff_neg_mask = (y_test == 0) & (top_cuts_test == "Caffeine")
    pc = p_test[caff_neg_mask]
    in_1_c = pc >= tau_pos
    in_0_c = pc <= tau_neg
    caffeine_conf = {
        "n_caffeine_neg": int(caff_neg_mask.sum()),
        "binary_fp": int((pc >= threshold).sum()),
        "binary_fpr": round(float((pc >= threshold).mean()), 4),
        "conformal_flagged": int((in_1_c & (~in_0_c)).sum()),
        "conformal_flagged_rate": round(float((in_1_c & (~in_0_c)).mean()), 4),
        "conformal_uncertain": int((in_1_c & in_0_c).sum()),
        "conformal_uncertain_rate": round(float((in_1_c & in_0_c).mean()), 4),
        "conformal_below": int(((~in_1_c) & in_0_c).sum()),
        "conformal_below_rate": round(float(((~in_1_c) & in_0_c).mean()), 4),
    }

    scenarios = _generate_perturbations(X_raw[idx_test])
    jitter_results: dict[str, dict] = {}
    for sc_name, x_pert in scenarios.items():
        x_3_pert = build_posaware_features(x_pert, savgol_window=11, savgol_polyorder=2)
        p_sc = _sigmoid(
            _predict_logits(ensemble, DataLoader(TensorDataset(torch.from_numpy(x_3_pert)), batch_size=256))
        )
        jitter_results[sc_name] = _apply_conformal_eval(tau_pos, tau_neg, p_sc, y_test, yh_test)

    ood_groups, all_ood = _synthesize_ood_spectra(X_raw[idx_train], n_per_group=25)
    ood_3ch = build_posaware_features(all_ood, savgol_window=11, savgol_polyorder=2)
    p_ood = _sigmoid(_predict_logits(ensemble, DataLoader(TensorDataset(torch.from_numpy(ood_3ch)), batch_size=256)))
    in_1_o = p_ood >= tau_pos
    in_0_o = p_ood <= tau_neg
    ood_without_gate = {
        "total": len(all_ood),
        "flagged": int((in_1_o & (~in_0_o)).sum()),
        "below": int(((~in_1_o) & in_0_o).sum()),
        "uncertain": int((in_1_o & in_0_o).sum()),
        "silent_non_uncertain": int((in_1_o ^ in_0_o).sum()),
        "silent_rate": round(float((in_1_o ^ in_0_o).mean()), 4),
    }

    ood_by_group = config_payload["ood_gate"]["test_verification"]["by_group"]
    total_det = int(config_payload["ood_gate"]["test_verification"]["overall_detected"])
    clean_false_rej = float(config_payload["ood_gate"]["test_verification"]["held_out_false_rejection_rate"])
    trace_false_rej = float(config_payload["ood_gate"]["test_verification"]["trace_false_rejection_rate"])

    demo_checks = {}
    for fn in (
        "demo_samples/trace_caffeine_miss.dx",
        "demo_samples/unknown_residual.dx",
        "demo_samples/bulk_cocaine_verify.dx",
    ):
        pred = clf_staged.predict_file(fn)
        demo_checks[fn] = {
            "probability": round(pred.probability, 4),
            "conformal_set": pred.conformal_set,
            "conformal_label": pred.conformal_label,
            "ood_flagged": pred.ood_flagged,
            "ood_reasons": pred.ood_reasons,
        }

    _ = clf_staged.predict_from_absorbance(X_raw[idx_test[0]])
    lats = [clf_staged.predict_from_absorbance(X_raw[idx_test[k]]).inference_ms for k in range(50)]
    median_ms = round(float(statistics.median(lats)), 2)

    v1_bench = json.loads(Path("data/cache/benchmark_robustness_ood.json").read_text(encoding="utf-8"))
    v1_jitter = v1_bench["jitter_stress_tests"]
    opt_clean = jitter_results["Clean (baseline)"]
    opt_comb = jitter_results["Combined field drift"]
    opt_m4 = jitter_results["Shift -4 cm^-1"]
    opt_p4 = jitter_results["Shift +4 cm^-1"]
    v1_clean = v1_jitter["Clean (baseline)"]["v1 single (prod)"]
    v1_comb = v1_jitter["Combined field drift"]["v1 single (prod)"]
    v1_m4 = v1_jitter["Shift -4 cm^-1"]["v1 single (prod)"]
    v1_p4 = v1_jitter["Shift +4 cm^-1"]["v1 single (prod)"]

    print("\n=== OPTION A vs v1 HEAD-TO-HEAD SUMMARY ===", flush=True)
    for label, v1_m, op_m in (
        ("Clean (baseline)", v1_clean, opt_clean),
        ("Shift +4 cm^-1", v1_p4, opt_p4),
        ("Shift -4 cm^-1", v1_m4, opt_m4),
        ("Combined field drift", v1_comb, opt_comb),
    ):
        print(
            f"{label:<22} | v1: AUROC={v1_m['auroc']:.4f} TraceCov={v1_m['trace_coverage']:.1%} Uncert={v1_m['uncertain_rate']:.1%} "
            f"| OptA: AUROC={op_m['auroc']:.4f} TraceCov={op_m['trace_coverage']:.1%} Uncert={op_m['uncertain_rate']:.1%}",
            flush=True,
        )
    onnx_size_mb = config_payload["artifacts"]["onnx_size_mb"]
    pt_size_mb = config_payload["artifacts"]["pt_size_mb"]
    print(
        f"OOD Gate overall={total_det}/{len(all_ood)} ({total_det/len(all_ood):.1%}), "
        f"heldout_false_rej={clean_false_rej:.2%}, trace_false_rej={trace_false_rej:.2%}, "
        f"median_ms={median_ms}, onnx_mb={onnx_size_mb}, pt_mb={pt_size_mb}",
        flush=True,
    )

    criteria = {
        "clean_trace_cov_ge_95": opt_clean["trace_coverage"] >= 0.95,
        "clean_uncert_lt_v1": opt_clean["uncertain_rate"] < v1_clean["uncertain_rate"],
        "clean_auroc_ge_0987": opt_clean["auroc"] >= 0.987,
        "comb_beats_v1_auroc_uncert": (
            opt_comb["auroc"] > v1_comb["auroc"]
            and opt_comb["uncertain_rate"] < v1_comb["uncertain_rate"]
            and opt_comb["trace_coverage"] >= 0.95
        ),
        "shift_p4_beats_v1": (
            opt_p4["auroc"] > v1_p4["auroc"]
            and opt_p4["uncertain_rate"] < v1_p4["uncertain_rate"]
            and opt_p4["trace_coverage"] >= 0.95
        ),
        "shift_m4_beats_v1": (
            opt_m4["auroc"] > v1_m4["auroc"]
            and opt_m4["uncertain_rate"] < v1_m4["uncertain_rate"]
            and opt_m4["trace_coverage"] >= 0.95
        ),
        "demos_valid_and_pass_ood": (
            demo_checks["demo_samples/trace_caffeine_miss.dx"]["conformal_label"] == "FLAGGED"
            and demo_checks["demo_samples/unknown_residual.dx"]["conformal_label"] == "BELOW_THRESHOLD"
            and demo_checks["demo_samples/bulk_cocaine_verify.dx"]["conformal_label"] == "BELOW_THRESHOLD"
            and all(not v["ood_flagged"] for v in demo_checks.values())
        ),
    }
    print(f"Promotion criteria: {criteria}", flush=True)

    full_results = {
        "model_kwargs": config_payload["model_kwargs"],
        "artifacts": config_payload["artifacts"],
        "median_cpu_ms": median_ms,
        "oof_train_auroc": config_payload["training"]["oof_train_auroc"],
        "fold_stats": config_payload["training"]["fold_stats"],
        "binary_test_metrics": bin_breakdown,
        "conformal": {
            "tau_pos": tau_pos,
            "tau_neg": tau_neg,
            "test_metrics": config_payload["conformal"]["test_verification"],
        },
        "caffeine_audit": caffeine_conf,
        "jitter_stress_tests": jitter_results,
        "ood_without_gate": ood_without_gate,
        "ood_gate": config_payload["ood_gate"],
        "demo_checks": demo_checks,
        "promotion_criteria": criteria,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    Path("data/cache/option_a_results.json").write_text(json.dumps(full_results, indent=2), encoding="utf-8")

    if not all(criteria.values()):
        raise RuntimeError(f"Option A did not satisfy all promotion criteria; staging preserved, models/ untouched: {criteria}")

    models_dir = Path("models")
    for fname in ("trace_fentanyl.pt", "trace_fentanyl.onnx", "ood_gate.npz", "model_config.json"):
        shutil.copy2(staging_dir / fname, models_dir / fname)
    print("\nPromoted Option A + OOD Gate artifacts into models/!", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-staging", action="store_true", help="Evaluate staged Option A artifacts and promote if valid.")
    args = parser.parse_args()
    if args.eval_staging:
        eval_staged_and_promote(Path("data/cache/option_a_staging"))
    else:
        main()
