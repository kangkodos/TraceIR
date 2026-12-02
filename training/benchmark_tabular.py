from __future__ import annotations

import json
import pickle
import statistics
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb
from scipy.signal import savgol_filter
from scipy.special import logit as sp_logit
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.features import _rms_normalize, build_cnn_features
from app.infer import TraceFentanylClassifier
from preprocess import COMMON_GRID, DIAMOND_CO2_MASK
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


def _probs_to_logits(probs: np.ndarray) -> np.ndarray:
    return sp_logit(np.clip(probs, 1e-6, 1.0 - 1e-6))


def _build_strided_tree_features(x_2ch: np.ndarray) -> np.ndarray:
    """4 cm^-1 strided [absorbance, 1st deriv, 2nd deriv] over unmasked regions."""
    left_mask = COMMON_GRID < 1900.0
    right_mask = COMMON_GRID > 2400.0
    valid_mask = ~DIAMOND_CO2_MASK
    ch0 = x_2ch[:, 0, :]
    ch1 = x_2ch[:, 1, :]
    ch2 = np.zeros_like(ch0, dtype=np.float32)
    ch2[:, left_mask] = savgol_filter(ch0[:, left_mask], 15, 3, deriv=2, axis=-1).astype(np.float32)
    ch2[:, right_mask] = savgol_filter(ch0[:, right_mask], 15, 3, deriv=2, axis=-1).astype(np.float32)
    ch2 = _rms_normalize(ch2, valid_mask)
    return np.concatenate(
        [ch0[:, valid_mask][:, ::2], ch1[:, valid_mask][:, ::2], ch2[:, valid_mask][:, ::2]],
        axis=1,
    )


def main() -> None:
    seed = 42
    t0 = time.perf_counter()
    out_dir = Path("data/cache/tabular_bench")
    out_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load("data/cache/bc_preprocessed.npz", allow_pickle=False)
    X_raw = npz["X"]
    y_strip = npz["y_strip"].astype(np.int64)
    y_human = npz["y_ftir_human"].astype(np.int64)

    X_2ch = build_cnn_features(X_raw, savgol_window=11, savgol_polyorder=2)
    X_3ch = _add_coord_channel(X_2ch)
    X_tab_full = _build_tabular_features(X_2ch)
    X_tree = _build_strided_tree_features(X_2ch)

    strat_key = y_strip * 2 + np.where(y_human == 1, 1, 0)
    idx = np.arange(len(y_strip))
    idx_train, idx_temp = train_test_split(idx, test_size=0.30, random_state=seed, stratify=strat_key)
    idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, random_state=seed, stratify=strat_key[idx_temp])

    y_tr, y_val, y_test = y_strip[idx_train], y_strip[idx_val], y_strip[idx_test]
    y_hum_test = y_human[idx_test]
    print(f"Features: full_tab={X_tab_full.shape[1]}, tree_4cm1={X_tree.shape[1]}", flush=True)

    # 1. PLS-DA (standardized full features + PLSRegression + 1D Logistic calibration)
    scaler = StandardScaler()
    X_pls_tr = scaler.fit_transform(X_tab_full[idx_train])
    X_pls_va = scaler.transform(X_tab_full[idx_val])
    X_pls_te = scaler.transform(X_tab_full[idx_test])

    best_pls = None
    best_ncomp = 25
    best_pls_auroc = -1.0
    for n_comp in (15, 25, 35, 50):
        pls = PLSRegression(n_components=n_comp)
        pls.fit(X_pls_tr, y_tr.astype(np.float64))
        va_scores = pls.predict(X_pls_va).ravel()
        auroc = float(roc_auc_score(y_val, va_scores))
        print(f"PLS-DA n_comp={n_comp:<2} | val_auroc={auroc:.4f}", flush=True)
        if auroc > best_pls_auroc:
            best_pls_auroc = auroc
            best_ncomp = n_comp
            best_pls = pls
    assert best_pls is not None
    pls_tr_scores = best_pls.predict(X_pls_tr).ravel()[:, None]
    pls_cal = LogisticRegression(class_weight="balanced", random_state=seed).fit(pls_tr_scores, y_tr)
    pls_val_logits = pls_cal.decision_function(best_pls.predict(X_pls_va).ravel()[:, None])
    pls_test_logits = pls_cal.decision_function(best_pls.predict(X_pls_te).ravel()[:, None])

    # 2. LightGBM
    t_lgb = time.perf_counter()
    lgbm = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=6,
        min_child_samples=25,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.15,
        reg_lambda=2.0,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(
        X_tree[idx_train],
        y_tr,
        eval_set=[(X_tree[idx_val], y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    lgb_val_logits = _probs_to_logits(lgbm.predict_proba(X_tree[idx_val])[:, 1])
    lgb_test_logits = _probs_to_logits(lgbm.predict_proba(X_tree[idx_test])[:, 1])
    lgb_val_auroc = float(roc_auc_score(y_val, _sigmoid(lgb_val_logits)))
    print(f"LightGBM best_iter={lgbm.best_iteration_} | val_auroc={lgb_val_auroc:.4f} | {time.perf_counter()-t_lgb:.1f}s", flush=True)

    # 3. XGBoost
    t_xgb = time.perf_counter()
    n_pos = max(int((y_tr == 1).sum()), 1)
    n_neg = max(int((y_tr == 0).sum()), 1)
    xgbm = xgb.XGBClassifier(
        tree_method="hist",
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=5,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.15,
        reg_lambda=2.0,
        scale_pos_weight=n_neg / n_pos,
        eval_metric="auc",
        early_stopping_rounds=50,
        random_state=seed,
        n_jobs=-1,
    )
    xgbm.fit(X_tree[idx_train], y_tr, eval_set=[(X_tree[idx_val], y_val)], verbose=False)
    xgb_val_logits = _probs_to_logits(xgbm.predict_proba(X_tree[idx_val])[:, 1])
    xgb_test_logits = _probs_to_logits(xgbm.predict_proba(X_tree[idx_test])[:, 1])
    xgb_val_auroc = float(roc_auc_score(y_val, _sigmoid(xgb_val_logits)))
    print(f"XGBoost  best_iter={xgbm.best_iteration} | val_auroc={xgb_val_auroc:.4f} | {time.perf_counter()-t_xgb:.1f}s", flush=True)

    # Serialize sizes & measure CPU single-spectrum latencies
    pls_path = out_dir / "plsda.pkl"
    lgb_path = out_dir / "lgbm.txt"
    xgb_path = out_dir / "xgb.ubj"
    with pls_path.open("wb") as f:
        pickle.dump((scaler, best_pls, pls_cal), f)
    lgbm.booster_.save_model(str(lgb_path))
    xgbm.save_model(str(xgb_path))

    lat_pls, lat_lgb, lat_xgb = [], [], []
    for k in range(20):
        x_one = X_raw[idx_test[k]]
        ts = time.perf_counter()
        f2 = build_cnn_features(x_one)
        xt = _build_tabular_features(f2[None, :, :])
        _ = pls_cal.decision_function(best_pls.predict(scaler.transform(xt)).ravel()[:, None])
        lat_pls.append((time.perf_counter() - ts) * 1000.0)

        ts = time.perf_counter()
        f2 = build_cnn_features(x_one)
        xtr = _build_strided_tree_features(f2[None, :, :])
        _ = lgbm.predict_proba(xtr)
        lat_lgb.append((time.perf_counter() - ts) * 1000.0)

        ts = time.perf_counter()
        f2 = build_cnn_features(x_one)
        xtr = _build_strided_tree_features(f2[None, :, :])
        _ = xgbm.predict_proba(xtr)
        lat_xgb.append((time.perf_counter() - ts) * 1000.0)

    meta = {
        "PLS-DA": {"mb": round(pls_path.stat().st_size / (1024 * 1024), 2), "ms": round(statistics.median(lat_pls), 2)},
        "LightGBM": {"mb": round(lgb_path.stat().st_size / (1024 * 1024), 2), "ms": round(statistics.median(lat_lgb), 2)},
        "XGBoost": {"mb": round(xgb_path.stat().st_size / (1024 * 1024), 2), "ms": round(statistics.median(lat_xgb), 2)},
    }

    # 4. Load cached CNN predictions (v1 single, PosAware single, 5-fold PosAware OOF+test)
    clf_v1 = TraceFentanylClassifier("models/model_config.json", backend="auto")
    v1_test_logits = np.array([clf_v1.predict_from_absorbance(X_raw[i]).logit for i in idx_test])

    pa_ckpt = torch.load("data/cache/posaware_v1.pt", map_location="cpu", weights_only=True)
    pa_model = TraceFentanylPosAwareCNN()
    pa_model.load_state_dict(pa_ckpt["state_dict"])
    pa_val_logits = _predict_logits(pa_model, DataLoader(TensorDataset(torch.from_numpy(X_3ch[idx_val])), batch_size=256))
    pa_test_logits = _predict_logits(pa_model, DataLoader(TensorDataset(torch.from_numpy(X_3ch[idx_test])), batch_size=256))

    idx_dev = np.sort(np.concatenate([idx_train, idx_val]))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_pa_logits = np.zeros(len(idx_dev), dtype=np.float64)
    ens_pa_test_folds = []
    pa_test_loader = DataLoader(TensorDataset(torch.from_numpy(X_3ch[idx_test])), batch_size=256)
    for k, (_, va_rel) in enumerate(skf.split(idx_dev, strat_key[idx_dev])):
        ck = torch.load(f"data/cache/ensemble_posaware/fold_{k}.pt", map_location="cpu", weights_only=True)
        m = TraceFentanylPosAwareCNN()
        m.load_state_dict(ck["state_dict"])
        vl = DataLoader(TensorDataset(torch.from_numpy(X_3ch[idx_dev[va_rel]])), batch_size=256)
        oof_pa_logits[va_rel] = _predict_logits(m, vl)
        ens_pa_test_folds.append(_predict_logits(m, pa_test_loader))
    dev_pos_map = {orig_i: pos for pos, orig_i in enumerate(idx_dev)}
    ens_pa_val_oof = np.array([oof_pa_logits[dev_pos_map[i]] for i in idx_val])
    ens_pa_test_logits = np.stack(ens_pa_test_folds, axis=0).mean(axis=0)

    # 5. Evaluate standalone + blends on held-out test split (tuned/calibrated strictly on idx_val)
    ref_names, _, ref_mat = load_reference_library("data/open_library")
    top_cuts_test = _get_top_cuts(X_raw[idx_test], ref_names, ref_mat)

    results = {
        "v1_single": _eval_breakdown(y_test, y_hum_test, top_cuts_test, _sigmoid(v1_test_logits), clf_v1.threshold),
        f"PLS-DA (k={best_ncomp})": _eval_breakdown(
            y_test, y_hum_test, top_cuts_test, _sigmoid(pls_test_logits),
            _calibrate_threshold_for_recall(y_val, _sigmoid(pls_val_logits), 0.97),
        ),
        "LightGBM": _eval_breakdown(
            y_test, y_hum_test, top_cuts_test, _sigmoid(lgb_test_logits),
            _calibrate_threshold_for_recall(y_val, _sigmoid(lgb_val_logits), 0.97),
        ),
        "XGBoost": _eval_breakdown(
            y_test, y_hum_test, top_cuts_test, _sigmoid(xgb_test_logits),
            _calibrate_threshold_for_recall(y_val, _sigmoid(xgb_val_logits), 0.97),
        ),
        "PosAware_single": _eval_breakdown(
            y_test, y_hum_test, top_cuts_test, _sigmoid(pa_test_logits),
            _calibrate_threshold_for_recall(y_val, _sigmoid(pa_val_logits), 0.97),
        ),
        "5fold_PosAware (r>=0.98)": _eval_breakdown(
            y_test, y_hum_test, top_cuts_test, _sigmoid(ens_pa_test_logits), 0.0835
        ),
    }

    # Blends
    for label, va_a, te_a, va_b, te_b in (
        ("PosAware+PLS-DA", pa_val_logits, pa_test_logits, pls_val_logits, pls_test_logits),
        ("PosAware+LightGBM", pa_val_logits, pa_test_logits, lgb_val_logits, lgb_test_logits),
        ("PosAware+XGBoost", pa_val_logits, pa_test_logits, xgb_val_logits, xgb_test_logits),
        ("5fold_PA+LightGBM", ens_pa_val_oof, ens_pa_test_logits, lgb_val_logits, lgb_test_logits),
        ("5fold_PA+XGBoost", ens_pa_val_oof, ens_pa_test_logits, xgb_val_logits, xgb_test_logits),
    ):
        a, va_au = _tune_blend(y_val, va_a, va_b)
        thr = _calibrate_threshold_for_recall(y_val, _sigmoid(a * va_a + (1 - a) * va_b), 0.97)
        res = _eval_breakdown(y_test, y_hum_test, top_cuts_test, _sigmoid(a * te_a + (1 - a) * te_b), thr)
        res["alpha"] = a
        res["val_auroc"] = round(va_au, 4)
        results[f"{label} (a={a})"] = res

    # Also test 5-fold PosAware + GBDT at higher recall target (0.98)
    tree_va = 0.5 * lgb_val_logits + 0.5 * xgb_val_logits
    tree_te = 0.5 * lgb_test_logits + 0.5 * xgb_test_logits
    a_3, va_au_3 = _tune_blend(y_val, ens_pa_val_oof, tree_va)
    for rec in (0.970, 0.980):
        thr3 = _calibrate_threshold_for_recall(y_val, _sigmoid(a_3 * ens_pa_val_oof + (1 - a_3) * tree_va), rec)
        res3 = _eval_breakdown(y_test, y_hum_test, top_cuts_test, _sigmoid(a_3 * ens_pa_test_logits + (1 - a_3) * tree_te), thr3)
        res3["alpha"] = a_3
        res3["val_auroc"] = round(va_au_3, 4)
        results[f"5fold_PA+LGB+XGB(a={a_3},r={rec:.2f})"] = res3

    print(f"\nTabular footprints & latencies: {meta}", flush=True)
    hdr = f"\n{'Model':<32} {'AUROC':>7} {'Sens':>7} {'Spec':>7} {'F1':>7} {'TraceRec':>15} {'NonCaffTrace':>15} {'CaffFPR':>11}"
    print(hdr)
    print("-" * len(hdr))
    for name, m in results.items():
        tr = f"{m['trace_recovered']}/{m['trace_total']} ({m['trace_recovery_rate']:.1%})"
        nc = f"{m['non_caff_trace_recovered']}/{m['non_caff_trace_total']} ({m['non_caff_trace_rate']:.1%})"
        cf = f"{m['caffeine_fp']}/{m['caffeine_neg_total']} ({m['caffeine_fpr']:.1%})"
        print(f"{name:<32} {m['auroc']:>7.4f} {m['sensitivity']:>7.3f} {m['specificity']:>7.3f} {m['f1']:>7.3f} {tr:>15} {nc:>15} {cf:>11}")

    Path("data/cache/benchmark_tabular_results.json").write_text(
        json.dumps({"meta": meta, "elapsed_s": round(time.perf_counter() - t0, 1), "test": results}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
