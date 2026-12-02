from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.infer import TraceFentanylClassifier


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample split conformal quantile ceil((n + 1) * (1 - alpha)) / n."""
    n = len(scores)
    if n == 0:
        raise ValueError("Calibration stratum must be non-empty")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    return float(np.sort(scores)[k - 1])


def evaluate_mondrian(
    p_cal: np.ndarray,
    y_cal: np.ndarray,
    yh_cal: np.ndarray,
    p_test: np.ndarray,
    y_test: np.ndarray,
    yh_test: np.ndarray,
    alpha_trace: float = 0.05,
    alpha_non_pos: float = 0.05,
) -> dict:
    s_non_pos = np.sort(np.round(p_cal[y_cal == 0], 5))
    s_pos = np.sort(np.round(1.0 - p_cal[y_cal == 1], 5))
    s_trace = np.sort(np.round(1.0 - p_cal[(y_cal == 1) & (yh_cal == 0)], 5))

    q_non_pos = conformal_quantile(s_non_pos, alpha_non_pos)
    q_pos = conformal_quantile(s_pos, alpha_trace)
    q_trace = conformal_quantile(s_trace, alpha_trace)

    # Guarantee >= (1 - alpha_trace) coverage on BOTH overall strip+ and trace subset
    tau_pos = float(min(1.0 - q_trace, 1.0 - q_pos))
    tau_neg = float(q_non_pos)

    in_1 = p_test >= tau_pos
    in_0 = p_test <= tau_neg
    only_1 = in_1 & (~in_0)
    both = in_1 & in_0
    only_0 = (~in_1) & in_0
    empty = (~in_1) & (~in_0)

    trace_mask = (y_test == 1) & (yh_test == 0)
    cov_pos = float(in_1[y_test == 1].mean())
    cov_trace = float(in_1[trace_mask].mean())
    cov_non_pos = float(in_0[y_test == 0].mean())

    prec_only1 = float((y_test[only_1] == 1).mean()) if only_1.any() else 0.0
    npv_only0 = float((y_test[only_0] == 0).mean()) if only_0.any() else 0.0

    return {
        "tau_pos": round(tau_pos, 6),
        "tau_neg": round(tau_neg, 6),
        "s_non_pos": s_non_pos,
        "s_pos": s_pos,
        "s_trace": s_trace,
        "metrics": {
            "n_test": int(len(y_test)),
            "pos_coverage": round(cov_pos, 4),
            "trace_coverage": round(cov_trace, 4),
            "trace_covered": int(in_1[trace_mask].sum()),
            "trace_total": int(trace_mask.sum()),
            "non_pos_coverage": round(cov_non_pos, 4),
            "set_flagged_count": int(only_1.sum()),
            "set_flagged_rate": round(float(only_1.mean()), 4),
            "set_flagged_precision": round(prec_only1, 4),
            "set_uncertain_count": int(both.sum()),
            "set_uncertain_rate": round(float(both.mean()), 4),
            "set_below_count": int(only_0.sum()),
            "set_below_rate": round(float(only_0.mean()), 4),
            "set_below_npv": round(npv_only0, 4),
            "set_empty_count": int(empty.sum()),
        },
    }


def main() -> None:
    seed = 42
    alpha_trace = 0.05
    alpha_non_pos = 0.05

    npz = np.load("data/cache/bc_preprocessed.npz", allow_pickle=False)
    X_raw = npz["X"]
    y_strip = npz["y_strip"].astype(np.int64)
    y_human = npz["y_ftir_human"].astype(np.int64)

    strat_key = y_strip * 2 + np.where(y_human == 1, 1, 0)
    idx = np.arange(len(y_strip))
    _, idx_temp = train_test_split(idx, test_size=0.30, random_state=seed, stratify=strat_key)
    idx_cal, idx_test = train_test_split(
        idx_temp, test_size=0.50, random_state=seed, stratify=strat_key[idx_temp]
    )

    cfg_path = Path("models/model_config.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    clf_v1 = TraceFentanylClassifier(config_path=cfg_path, backend="torch")
    p_cal = np.array([clf_v1.predict_from_absorbance(X_raw[i]).probability for i in idx_cal])
    p_test = np.array([clf_v1.predict_from_absorbance(X_raw[i]).probability for i in idx_test])

    res = evaluate_mondrian(
        p_cal,
        y_strip[idx_cal],
        y_human[idx_cal],
        p_test,
        y_strip[idx_test],
        y_human[idx_test],
        alpha_trace=alpha_trace,
        alpha_non_pos=alpha_non_pos,
    )

    cfg["conformal"] = {
        "method": "mondrian_split_conformal",
        "calibration_split": "val",
        "alpha_trace": alpha_trace,
        "alpha_non_pos": alpha_non_pos,
        "target_trace_coverage": round(1.0 - alpha_trace, 2),
        "target_non_pos_coverage": round(1.0 - alpha_non_pos, 2),
        "tau_pos": res["tau_pos"],
        "tau_neg": res["tau_neg"],
        "n_cal_total": int(len(idx_cal)),
        "n_cal_non_pos": int(len(res["s_non_pos"])),
        "n_cal_pos": int(len(res["s_pos"])),
        "n_cal_trace": int(len(res["s_trace"])),
        "cal_scores_non_pos": [round(float(v), 4) for v in res["s_non_pos"]],
        "cal_scores_pos": [round(float(v), 4) for v in res["s_pos"]],
        "cal_scores_trace": [round(float(v), 4) for v in res["s_trace"]],
        "test_verification": res["metrics"],
    }
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    m = res["metrics"]
    print(f"Updated {cfg_path} with Mondrian conformal calibration (n_cal={len(idx_cal)}):")
    print(f"  tau_pos={res['tau_pos']:.4f} | tau_neg={res['tau_neg']:.4f}")
    print(
        f"  Held-out test coverage -> Pos={m['pos_coverage']:.1%} | "
        f"Trace={m['trace_coverage']:.1%} ({m['trace_covered']}/{m['trace_total']}) | "
        f"Non-Pos={m['non_pos_coverage']:.1%}"
    )
    print(
        f"  Sets -> {{1}}={m['set_flagged_count']} ({m['set_flagged_rate']:.1%}, prec={m['set_flagged_precision']:.1%}) | "
        f"{{0,1}} Uncertain={m['set_uncertain_count']} ({m['set_uncertain_rate']:.1%}) | "
        f"{{0}}={m['set_below_count']} ({m['set_below_rate']:.1%}, NPV={m['set_below_npv']:.1%}) | "
        f"empty={m['set_empty_count']}"
    )


if __name__ == "__main__":
    main()
