from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb
from scipy.special import logit as sp_logit
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.features import build_cnn_features
from app.infer import TraceFentanylClassifier
from preprocess import COMMON_GRID, DIAMOND_CO2_MASK
from training.benchmark_ensemble import (
    _calibrate_threshold_for_recall,
    _get_top_cuts,
    _predict_logits,
    _sigmoid,
)
from training.benchmark_posaware import TraceFentanylPosAwareCNN, _add_coord_channel
from training.benchmark_tabular import _build_strided_tree_features
from training.calibrate_conformal import evaluate_mondrian
from unmix import load_reference_library


def _probs_to_logits(probs: np.ndarray) -> np.ndarray:
    return sp_logit(np.clip(probs, 1e-6, 1.0 - 1e-6))


def _apply_conformal_eval(
    tau_pos: float,
    tau_neg: float,
    probs: np.ndarray,
    y_true: np.ndarray,
    y_human: np.ndarray,
) -> dict[str, float | int]:
    in_1 = probs >= tau_pos
    in_0 = probs <= tau_neg
    only_1 = in_1 & (~in_0)
    both = in_1 & in_0
    only_0 = (~in_1) & in_0
    empty = (~in_1) & (~in_0)

    trace_mask = (y_true == 1) & (y_human == 0)
    cov_pos = float(in_1[y_true == 1].mean())
    cov_trace = float(in_1[trace_mask].mean())
    cov_non_pos = float(in_0[y_true == 0].mean())

    prec_only1 = float((y_true[only_1] == 1).mean()) if only_1.any() else 0.0
    npv_only0 = float((y_true[only_0] == 0).mean()) if only_0.any() else 0.0
    auroc = float(roc_auc_score(y_true, probs))

    return {
        "auroc": round(auroc, 4),
        "pos_coverage": round(cov_pos, 4),
        "trace_coverage": round(cov_trace, 4),
        "trace_covered": int(in_1[trace_mask].sum()),
        "trace_total": int(trace_mask.sum()),
        "non_pos_coverage": round(cov_non_pos, 4),
        "flagged_count": int(only_1.sum()),
        "flagged_rate": round(float(only_1.mean()), 4),
        "flagged_precision": round(prec_only1, 4),
        "uncertain_count": int(both.sum()),
        "uncertain_rate": round(float(both.mean()), 4),
        "below_count": int(only_0.sum()),
        "below_rate": round(float(only_0.mean()), 4),
        "below_npv": round(npv_only0, 4),
        "empty_count": int(empty.sum()),
    }


def _apply_wavenumber_shift(X: np.ndarray, deltas: np.ndarray) -> np.ndarray:
    wn = COMMON_GRID.astype(np.float64)
    out = np.empty_like(X, dtype=np.float32)
    for i in range(len(X)):
        row = X[i]
        out[i] = np.interp(wn - float(deltas[i]), wn, row, left=float(row[0]), right=float(row[-1])).astype(
            np.float32
        )
    return out


def _apply_baseline_tilt(
    X: np.ndarray, rng: np.random.Generator, c1_range: tuple[float, float], c2_range: tuple[float, float]
) -> np.ndarray:
    u = np.linspace(-1.0, 1.0, X.shape[1], dtype=np.float64)[None, :]
    p95 = np.maximum(np.percentile(X, 95, axis=1, keepdims=True), 1e-4)
    c1 = rng.uniform(c1_range[0], c1_range[1], size=(len(X), 1))
    c2 = rng.uniform(c2_range[0], c2_range[1], size=(len(X), 1))
    drift = p95 * (c1 * u + c2 * (u**2 - 1.0 / 3.0))
    return (X.astype(np.float64) + drift).astype(np.float32)


def _apply_snr_noise(X: np.ndarray, rng: np.random.Generator, snr: float) -> np.ndarray:
    p95 = np.maximum(np.percentile(X, 95, axis=1, keepdims=True), 1e-4)
    sigma = p95 / snr
    noise = rng.normal(0.0, 1.0, size=X.shape) * sigma
    return (X.astype(np.float64) + noise).astype(np.float32)


def _generate_perturbations(X_test: np.ndarray) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(2026)
    n = len(X_test)
    scenarios: dict[str, np.ndarray] = {
        "Clean (baseline)": X_test.copy(),
        "Shift +2 cm^-1": _apply_wavenumber_shift(X_test, np.full(n, 2.0)),
        "Shift -2 cm^-1": _apply_wavenumber_shift(X_test, np.full(n, -2.0)),
        "Shift +4 cm^-1": _apply_wavenumber_shift(X_test, np.full(n, 4.0)),
        "Shift -4 cm^-1": _apply_wavenumber_shift(X_test, np.full(n, -4.0)),
        "Baseline tilt": _apply_baseline_tilt(X_test, rng, (-0.35, 0.35), (-0.20, 0.20)),
        "Low contact (SNR~15)": _apply_snr_noise(X_test, rng, 15.0),
        "Very low contact (SNR~8)": _apply_snr_noise(X_test, rng, 8.0),
    }
    deltas = rng.uniform(-3.0, 3.0, size=n)
    x_comb = _apply_wavenumber_shift(X_test, deltas)
    x_comb = _apply_baseline_tilt(x_comb, rng, (-0.25, 0.25), (-0.15, 0.15))
    x_comb = _apply_snr_noise(x_comb, rng, 20.0)
    scenarios["Combined field drift"] = x_comb
    return scenarios


def _gauss_band(wn: np.ndarray, center: float, width: float, amp: float) -> np.ndarray:
    return amp * np.exp(-0.5 * ((wn - center) / width) ** 2)


def _synthesize_ood_spectra(X_train: np.ndarray, n_per_group: int = 25) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rng = np.random.default_rng(999)
    wn = COMMON_GRID.astype(np.float64)
    train_p95_med = float(np.median(np.percentile(X_train, 95, axis=1)))
    train_max_med = float(np.median(np.max(X_train, axis=1)))
    scale = max(train_p95_med, 0.05)

    groups: dict[str, np.ndarray] = {}
    u = np.linspace(-1.0, 1.0, len(wn))

    # 1. Empty crystal: low-SNR baseline noise + weak linear drift
    empty_rows = []
    for _ in range(n_per_group):
        slope = rng.uniform(-0.015, 0.015) * scale * u
        noise = rng.normal(0.0, 0.008 * scale, size=len(wn))
        empty_rows.append((slope + noise).astype(np.float32))
    groups["Empty crystal"] = np.stack(empty_rows)

    # 2. Water / moisture: broad O-H (~3380) + H-O-H bend (~1642)
    water_rows = []
    for _ in range(n_per_group):
        s = (
            _gauss_band(wn, 3380 + rng.uniform(-25, 25), rng.uniform(140, 210), rng.uniform(0.7, 1.3) * train_max_med)
            + _gauss_band(wn, 1642 + rng.uniform(-10, 10), rng.uniform(22, 38), rng.uniform(0.28, 0.55) * train_max_med)
            + _gauss_band(wn, 650 + rng.uniform(-30, 30), rng.uniform(90, 140), rng.uniform(0.15, 0.35) * train_max_med)
            + rng.normal(0.0, 0.004 * scale, size=len(wn))
        )
        water_rows.append(s.astype(np.float32))
    groups["Water / moisture"] = np.stack(water_rows)

    # 3. Isopropanol wipe
    ipa_rows = []
    for _ in range(n_per_group):
        s = (
            _gauss_band(wn, 3340 + rng.uniform(-15, 15), rng.uniform(95, 140), rng.uniform(0.5, 0.9) * train_max_med)
            + _gauss_band(wn, 2970 + rng.uniform(-6, 6), rng.uniform(14, 22), rng.uniform(0.45, 0.85) * train_max_med)
            + _gauss_band(wn, 2880 + rng.uniform(-6, 6), rng.uniform(14, 22), rng.uniform(0.25, 0.5) * train_max_med)
            + _gauss_band(wn, 1465 + rng.uniform(-5, 5), rng.uniform(12, 20), rng.uniform(0.2, 0.4) * train_max_med)
            + _gauss_band(wn, 1380 + rng.uniform(-5, 5), rng.uniform(10, 16), rng.uniform(0.25, 0.45) * train_max_med)
            + _gauss_band(wn, 1162 + rng.uniform(-5, 5), rng.uniform(10, 16), rng.uniform(0.35, 0.65) * train_max_med)
            + _gauss_band(wn, 1130 + rng.uniform(-5, 5), rng.uniform(10, 16), rng.uniform(0.45, 0.8) * train_max_med)
            + _gauss_band(wn, 952 + rng.uniform(-5, 5), rng.uniform(10, 16), rng.uniform(0.4, 0.75) * train_max_med)
            + _gauss_band(wn, 818 + rng.uniform(-5, 5), rng.uniform(8, 14), rng.uniform(0.25, 0.5) * train_max_med)
            + rng.normal(0.0, 0.004 * scale, size=len(wn))
        )
        ipa_rows.append(s.astype(np.float32))
    groups["Isopropanol wipe"] = np.stack(ipa_rows)

    # 4. Saturated / clipped detector ceiling
    sat_rows = []
    for _ in range(n_per_group):
        cap = rng.uniform(0.85, 1.35) * train_max_med
        raw = (
            _gauss_band(wn, rng.uniform(980, 1250), rng.uniform(90, 150), cap * rng.uniform(2.0, 3.5))
            + _gauss_band(wn, rng.uniform(2850, 3050), rng.uniform(80, 140), cap * rng.uniform(1.8, 3.0))
            + _gauss_band(wn, rng.uniform(1550, 1750), rng.uniform(50, 90), cap * rng.uniform(1.5, 2.5))
            + rng.normal(0.0, 0.002 * cap, size=len(wn))
        )
        sat_rows.append(np.clip(raw, 0.0, cap).astype(np.float32))
    groups["Saturated / clipped"] = np.stack(sat_rows)

    # 5. Polyethylene bag
    pe_rows = []
    for _ in range(n_per_group):
        amp = rng.uniform(0.7, 1.3) * train_max_med
        s = (
            _gauss_band(wn, 2915 + rng.uniform(-4, 4), rng.uniform(8, 13), amp)
            + _gauss_band(wn, 2848 + rng.uniform(-4, 4), rng.uniform(8, 13), 0.78 * amp)
            + _gauss_band(wn, 1468 + rng.uniform(-4, 4), rng.uniform(7, 12), 0.42 * amp)
            + _gauss_band(wn, 720 + rng.uniform(-4, 4), rng.uniform(6, 11), 0.35 * amp)
            + rng.normal(0.0, 0.003 * scale, size=len(wn))
        )
        pe_rows.append(s.astype(np.float32))
    groups["Polyethylene bag"] = np.stack(pe_rows)

    # 6. Alien narrow Gaussian peaks outside fentanyl/caffeine fingerprint motifs
    alien_rows = []
    valid_wn = wn[~DIAMOND_CO2_MASK]
    for _ in range(n_per_group):
        s = np.zeros_like(wn)
        n_peaks = int(rng.integers(4, 9))
        centers = rng.choice(valid_wn[20:-20], size=n_peaks, replace=False)
        for c in centers:
            s += _gauss_band(wn, float(c), rng.uniform(4.0, 12.0), rng.uniform(0.35, 1.1) * train_max_med)
        s += rng.normal(0.0, 0.003 * scale, size=len(wn))
        alien_rows.append(s.astype(np.float32))
    groups["Alien Gaussian peaks"] = np.stack(alien_rows)

    all_ood = np.concatenate(list(groups.values()), axis=0)
    return groups, all_ood


class SpectralOODGate:
    """Unsupervised PCA reconstruction + high-frequency roughness + flat-top saturation gate."""

    def __init__(self, n_components: int = 40) -> None:
        self.valid_mask = ~DIAMOND_CO2_MASK
        self.pca = PCA(n_components=n_components, svd_solver="randomized", random_state=42)
        self.thr_pca: float = 0.0
        self.thr_rough: float = 0.0
        self.thr_sat: float = 0.0

    def _pca_input(self, X_2ch: np.ndarray) -> np.ndarray:
        ch0 = X_2ch[:, 0, self.valid_mask]
        ch1 = X_2ch[:, 1, self.valid_mask]
        return np.concatenate([ch0, ch1], axis=1)

    def _metrics(self, X_2ch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        feat = self._pca_input(X_2ch)
        recon = self.pca.inverse_transform(self.pca.transform(feat))
        pca_mse = np.mean((feat - recon) ** 2, axis=1)

        ch0_valid = X_2ch[:, 0, self.valid_mask]
        d2 = np.diff(ch0_valid, n=2, axis=1)
        roughness = np.median(np.abs(d2), axis=1)

        mx = np.max(ch0_valid, axis=1, keepdims=True)
        mn = np.min(ch0_valid, axis=1, keepdims=True)
        span = np.maximum(mx - mn, 1e-6)
        flat_top = np.mean(ch0_valid >= (mx - 0.01 * span), axis=1)
        return pca_mse, roughness, flat_top

    def fit(self, X_2ch_train: np.ndarray, X_2ch_val: np.ndarray, target_val_rej: float = 0.01) -> dict:
        self.pca.fit(self._pca_input(X_2ch_train))
        mse_v, rough_v, sat_v = self._metrics(X_2ch_val)

        # Equal quantile tuning across the three detectors so joint validation rejection ~= target_val_rej
        best_q = 99.67
        best_diff = 1e9
        for q in np.linspace(98.5, 99.95, 60):
            t_p = float(np.percentile(mse_v, q))
            t_r = float(np.percentile(rough_v, q))
            t_s = float(np.percentile(sat_v, q))
            rej = float(np.mean((mse_v > t_p) | (rough_v > t_r) | (sat_v > t_s)))
            if abs(rej - target_val_rej) < best_diff:
                best_diff = abs(rej - target_val_rej)
                best_q = float(q)
                self.thr_pca, self.thr_rough, self.thr_sat = t_p, t_r, t_s

        val_flags = self.predict_flags(X_2ch_val)
        return {
            "quantile": round(best_q, 3),
            "thr_pca_mse": round(self.thr_pca, 6),
            "thr_roughness": round(self.thr_rough, 6),
            "thr_flat_top": round(self.thr_sat, 6),
            "val_rejection_rate": round(float(val_flags.mean()), 4),
            "pca_explained_variance": round(float(self.pca.explained_variance_ratio_.sum()), 4),
        }

    def predict_flags(self, X_2ch: np.ndarray) -> np.ndarray:
        mse, rough, sat = self._metrics(X_2ch)
        return (mse > self.thr_pca) | (rough > self.thr_rough) | (sat > self.thr_sat)


def main() -> None:
    t0 = time.perf_counter()
    seed = 42

    npz = np.load("data/cache/bc_preprocessed.npz", allow_pickle=False)
    X_raw = npz["X"]
    y_strip = npz["y_strip"].astype(np.int64)
    y_human = npz["y_ftir_human"].astype(np.int64)

    strat_key = y_strip * 2 + np.where(y_human == 1, 1, 0)
    idx = np.arange(len(y_strip))
    idx_train, idx_temp = train_test_split(idx, test_size=0.30, random_state=seed, stratify=strat_key)
    idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=seed, stratify=strat_key[idx_temp])

    x_tr = X_raw[idx_train]
    amp_stats = {
        "min": round(float(x_tr.min()), 5),
        "p50": round(float(np.median(x_tr)), 5),
        "p95_median": round(float(np.median(np.percentile(x_tr, 95, axis=1))), 5),
        "p99": round(float(np.percentile(x_tr, 99)), 5),
        "max": round(float(x_tr.max()), 5),
    }
    print(f"X_raw[idx_train] amplitude scale: {amp_stats}", flush=True)

    # Load all 4 single-split models strictly trained on idx_train
    clf_v1 = TraceFentanylClassifier(config_path="models/model_config.json", backend="torch")
    assert clf_v1._torch_model is not None

    pa_ckpt = torch.load("data/cache/posaware_v1.pt", map_location="cpu", weights_only=True)
    pa_model = TraceFentanylPosAwareCNN()
    pa_model.load_state_dict(pa_ckpt["state_dict"])
    pa_model.eval()

    lgbm_booster = lgb.Booster(model_file="data/cache/tabular_bench/lgbm.txt")
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model("data/cache/tabular_bench/xgb.ubj")

    def run_all_models(X_subset: np.ndarray) -> dict[str, np.ndarray]:
        x_2ch = build_cnn_features(X_subset, savgol_window=11, savgol_polyorder=2)
        x_3ch = _add_coord_channel(x_2ch)
        x_tree = _build_strided_tree_features(x_2ch)

        v1_logits = _predict_logits(clf_v1._torch_model, DataLoader(TensorDataset(torch.from_numpy(x_2ch)), batch_size=256))
        pa_logits = _predict_logits(pa_model, DataLoader(TensorDataset(torch.from_numpy(x_3ch)), batch_size=256))
        p_lgb = np.asarray(lgbm_booster.predict(x_tree), dtype=np.float64)
        p_xgb = np.asarray(xgb_model.predict_proba(x_tree)[:, 1], dtype=np.float64)

        lgb_logits = _probs_to_logits(p_lgb)
        blend_logits = 0.15 * pa_logits + 0.85 * lgb_logits

        return {
            "v1 single (prod)": _sigmoid(v1_logits),
            "PosAware single": _sigmoid(pa_logits),
            "LightGBM": p_lgb,
            "XGBoost": p_xgb,
            "PosAware+LGB (a=0.15)": _sigmoid(blend_logits),
        }

    # Parity & validation AUROC sanity checks
    sample_x = X_raw[idx_test[:5]]
    sample_batch = run_all_models(sample_x)["v1 single (prod)"]
    sample_scalar = np.array([clf_v1.predict_from_absorbance(sample_x[i]).probability for i in range(5)])
    max_diff = float(np.max(np.abs(sample_batch - sample_scalar)))
    print(f"Parity check v1 batch vs scalar (5 spectra): max_abs_diff = {max_diff:.2e}", flush=True)
    assert max_diff < 1e-5, f"v1 parity failed: {max_diff}"

    val_probs = run_all_models(X_raw[idx_val])
    val_aurocs = {k: round(float(roc_auc_score(y_strip[idx_val], p)), 4) for k, p in val_probs.items()}
    print(f"Val AUROCs: {val_aurocs}", flush=True)
    assert abs(val_aurocs["LightGBM"] - 0.9851) <= 0.002, f"LightGBM val AUROC mismatch: {val_aurocs['LightGBM']}"
    assert abs(val_aurocs["XGBoost"] - 0.9840) <= 0.002, f"XGBoost val AUROC mismatch: {val_aurocs['XGBoost']}"

    # Calibrate Mondrian Split Conformal + Single-Threshold strictly on clean idx_val
    y_val, yh_val = y_strip[idx_val], y_human[idx_val]
    y_test, yh_test = y_strip[idx_test], y_human[idx_test]

    conformal_taus: dict[str, tuple[float, float]] = {}
    binary_thrs: dict[str, float] = {}
    for name, p_val in val_probs.items():
        res_cal = evaluate_mondrian(p_val, y_val, yh_val, p_val, y_val, yh_val, alpha_trace=0.05, alpha_non_pos=0.05)
        conformal_taus[name] = (float(res_cal["tau_pos"]), float(res_cal["tau_neg"]))
        if name == "v1 single (prod)":
            binary_thrs[name] = float(clf_v1.threshold)
        else:
            binary_thrs[name] = _calibrate_threshold_for_recall(y_val, p_val, target_recall=0.97)
    print(f"Clean val conformal taus: {conformal_taus}", flush=True)

    # ---------------- PART A: Caffeine-Confounder Audit (Clean Test Set) ----------------
    ref_names, _, ref_mat = load_reference_library("data/open_library")
    top_cuts_test = _get_top_cuts(X_raw[idx_test], ref_names, ref_mat)
    caff_neg_mask = (y_test == 0) & (top_cuts_test == "Caffeine")
    n_caff_neg = int(caff_neg_mask.sum())

    clean_test_probs = run_all_models(X_raw[idx_test])
    caffeine_audit: dict[str, dict] = {}
    print(f"\n=== PART A: CAFFEINE-CONFOUNDER AUDIT (n={n_caff_neg} caffeine-only non-positives) ===")
    print(f"{'Model':<24} {'Bin FP':>12} {'{1} Flagged':>14} {'{0,1} Uncert':>14} {'{0} Below':>12}")
    print("-" * 80)
    for name, p_te in clean_test_probs.items():
        tp, tn = conformal_taus[name]
        pc = p_te[caff_neg_mask]
        bin_fp = int((pc >= binary_thrs[name]).sum())
        in_1 = pc >= tp
        in_0 = pc <= tn
        c_flag = int((in_1 & (~in_0)).sum())
        c_unc = int((in_1 & in_0).sum())
        c_bel = int(((~in_1) & in_0).sum())
        caffeine_audit[name] = {
            "n_caffeine_neg": n_caff_neg,
            "binary_fp": bin_fp,
            "binary_fpr": round(bin_fp / max(n_caff_neg, 1), 4),
            "conformal_flagged": c_flag,
            "conformal_flagged_rate": round(c_flag / max(n_caff_neg, 1), 4),
            "conformal_uncertain": c_unc,
            "conformal_uncertain_rate": round(c_unc / max(n_caff_neg, 1), 4),
            "conformal_below": c_bel,
            "conformal_below_rate": round(c_bel / max(n_caff_neg, 1), 4),
        }
        print(
            f"{name:<24} {bin_fp:>3}/{n_caff_neg} ({bin_fp/n_caff_neg:5.1%}) "
            f"{c_flag:>3}/{n_caff_neg} ({c_flag/n_caff_neg:5.1%}) "
            f"{c_unc:>3}/{n_caff_neg} ({c_unc/n_caff_neg:5.1%}) "
            f"{c_bel:>3}/{n_caff_neg} ({c_bel/n_caff_neg:5.1%})"
        )

    # ---------------- PART B: ATR-FTIR Instrument-Jitter Stress Tests ----------------
    scenarios = _generate_perturbations(X_raw[idx_test])
    jitter_results: dict[str, dict[str, dict]] = {}
    print("\n=== PART B: INSTRUMENT-JITTER & ARTIFACT STRESS TESTS (fixed clean val taus) ===")
    for sc_name, x_pert in scenarios.items():
        sc_probs = run_all_models(x_pert)
        jitter_results[sc_name] = {}
        print(f"\n-- {sc_name} --")
        print(f"{'Model':<24} {'AUROC':>7} {'TraceCov':>15} {'NonPosCov':>10} {'{1}Prec':>9} {'{0,1}%':>8} {'{0}NPV':>8}")
        for m_name, p_te in sc_probs.items():
            tp, tn = conformal_taus[m_name]
            metrics = _apply_conformal_eval(tp, tn, p_te, y_test, yh_test)
            jitter_results[sc_name][m_name] = metrics
            tr_str = f"{metrics['trace_covered']}/{metrics['trace_total']} ({metrics['trace_coverage']:.1%})"
            print(
                f"{m_name:<24} {metrics['auroc']:>7.4f} {tr_str:>15} {metrics['non_pos_coverage']:>10.1%} "
                f"{metrics['flagged_precision']:>9.1%} {metrics['uncertain_rate']:>8.1%} {metrics['below_npv']:>8.1%}"
            )

    # ---------------- PART C: Spectral OOD Stress Test + Unsupervised OOD Gate ----------------
    ood_groups, all_ood = _synthesize_ood_spectra(x_tr, n_per_group=25)
    ood_probs = run_all_models(all_ood)

    ood_conformal_summary: dict[str, dict] = {}
    print(f"\n=== PART C1: OOD / BAD-SCAN CONFORMAL BEHAVIOR WITHOUT OOD GATE (n={len(all_ood)}) ===")
    print(f"{'Model':<24} {'{1} Flagged':>14} {'{0} Below':>14} {'{0,1} Uncert':>14} {'Silent Non-Uncert':>18}")
    print("-" * 88)
    for m_name, p_ood in ood_probs.items():
        tp, tn = conformal_taus[m_name]
        in_1 = p_ood >= tp
        in_0 = p_ood <= tn
        c_flag = int((in_1 & (~in_0)).sum())
        c_bel = int(((~in_1) & in_0).sum())
        c_unc = int((in_1 & in_0).sum())
        silent = c_flag + c_bel
        ood_conformal_summary[m_name] = {
            "total": len(all_ood),
            "flagged": c_flag,
            "below": c_bel,
            "uncertain": c_unc,
            "silent_non_uncertain": silent,
            "silent_rate": round(silent / len(all_ood), 4),
        }
        print(
            f"{m_name:<24} {c_flag:>4}/{len(all_ood)} ({c_flag/len(all_ood):5.1%}) "
            f"{c_bel:>4}/{len(all_ood)} ({c_bel/len(all_ood):5.1%}) "
            f"{c_unc:>4}/{len(all_ood)} ({c_unc/len(all_ood):5.1%}) "
            f"{silent:>4}/{len(all_ood)} ({silent/len(all_ood):5.1%})"
        )

    # Fit unsupervised PCA + Quality Gate strictly on idx_train & calibrate on idx_val
    x_2ch_train = build_cnn_features(X_raw[idx_train], savgol_window=11, savgol_polyorder=2)
    x_2ch_val = build_cnn_features(X_raw[idx_val], savgol_window=11, savgol_polyorder=2)
    x_2ch_test = build_cnn_features(X_raw[idx_test], savgol_window=11, savgol_polyorder=2)

    gate = SpectralOODGate(n_components=40)
    gate_cal = gate.fit(x_2ch_train, x_2ch_val, target_val_rej=0.01)

    ood_gate_by_group: dict[str, dict] = {}
    total_detected = 0
    for g_name, g_arr in ood_groups.items():
        g_2ch = build_cnn_features(g_arr, savgol_window=11, savgol_polyorder=2)
        flags = gate.predict_flags(g_2ch)
        det = int(flags.sum())
        total_detected += det
        ood_gate_by_group[g_name] = {
            "detected": det,
            "total": len(g_arr),
            "detection_rate": round(float(flags.mean()), 4),
        }

    test_flags = gate.predict_flags(x_2ch_test)
    trace_mask_test = (y_test == 1) & (yh_test == 0)
    clean_false_rej = round(float(test_flags.mean()), 4)
    trace_false_rej = round(float(test_flags[trace_mask_test].mean()), 4)

    # Measure single-spectrum gate latency (median over 100 calls after warm-up)
    _ = gate.predict_flags(x_2ch_test[:1])
    gate_lats: list[float] = []
    for k in range(100):
        one = x_2ch_test[k : k + 1]
        ts = time.perf_counter()
        _ = gate.predict_flags(one)
        gate_lats.append((time.perf_counter() - ts) * 1000.0)
    gate_lats.sort()
    gate_latency_ms = round(float(gate_lats[len(gate_lats) // 2]), 3)

    print("\n=== PART C2: UNSUPERVISED SPECTRAL OOD + QUALITY GATE ===")
    print(f"Calibration stats: {gate_cal}")
    for g_name, st in ood_gate_by_group.items():
        print(f"  {g_name:<24}: {st['detected']:>2}/{st['total']} ({st['detection_rate']:.1%})")
    print(f"  Overall OOD detection   : {total_detected}/{len(all_ood)} ({total_detected/len(all_ood):.1%})")
    print(f"  Clean test false reject : {int(test_flags.sum())}/{len(y_test)} ({clean_false_rej:.2%})")
    print(f"  Trace test false reject : {int(test_flags[trace_mask_test].sum())}/{int(trace_mask_test.sum())} ({trace_false_rej:.2%})")
    print(f"  Median gate latency     : {gate_latency_ms:.3f} ms")

    out_payload = {
        "amplitude_scale_train": amp_stats,
        "val_aurocs": val_aurocs,
        "conformal_taus": {k: {"tau_pos": v[0], "tau_neg": v[1]} for k, v in conformal_taus.items()},
        "caffeine_audit": caffeine_audit,
        "jitter_stress_tests": jitter_results,
        "ood_without_gate": ood_conformal_summary,
        "ood_gate": {
            "calibration": gate_cal,
            "by_group": ood_gate_by_group,
            "overall_detected": total_detected,
            "overall_total": len(all_ood),
            "overall_detection_rate": round(total_detected / len(all_ood), 4),
            "clean_test_false_rejection_rate": clean_false_rej,
            "trace_test_false_rejection_rate": trace_false_rej,
            "median_latency_ms": gate_latency_ms,
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    Path("data/cache/benchmark_robustness_ood.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nSaved results to data/cache/benchmark_robustness_ood.json in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
