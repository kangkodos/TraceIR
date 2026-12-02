from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.infer import TraceFentanylClassifier, TraceFentanylPrediction
from app.triage import analyze_spectrum, compute_conformal_risk_gauge
from preprocess import COMMON_GRID, DIAMOND_CO2_MASK, ProcessedSpectrum


@dataclass
class _ConformalStub:
    probability: float
    conformal_set: list[int]
    conformal_label: str
    tau_pos: float = 0.0323
    tau_neg: float = 0.3373

    def predict_spectrum(self, _spec: ProcessedSpectrum) -> TraceFentanylPrediction:
        return TraceFentanylPrediction(
            probability=self.probability,
            logit=0.0,
            threshold=0.0585,
            above_threshold=(self.conformal_label != "BELOW_THRESHOLD"),
            backend="torch",
            inference_ms=1.2,
            guidance="Confirm with immunoassay test strip.",
            conformal_set=list(self.conformal_set),
            conformal_label=self.conformal_label,
            conformal_p0=0.25,
            conformal_p1=0.25,
            conformal_p1_trace=0.25,
            conformal_tau_pos=self.tau_pos,
            conformal_tau_neg=self.tau_neg,
            conformal_guarantee="Mondrian Split Conformal (>= 95% trace-fentanyl coverage, n_cal=1902)",
        )


def test_conformal_config_present_and_valid() -> None:
    cfg = json.loads(Path("models/model_config.json").read_text(encoding="utf-8"))
    conf = cfg["conformal"]
    assert conf["method"] == "mondrian_split_conformal"
    assert 0.0 < conf["tau_pos"] < conf["tau_neg"] < 1.0
    assert conf["n_cal_total"] == 1902
    assert conf["test_verification"]["trace_coverage"] >= 0.95
    assert conf["test_verification"]["non_pos_coverage"] >= 0.94


def test_conformal_prediction_sets_and_ood_empty_set() -> None:
    fp_mask = (COMMON_GRID >= 600.0) & (COMMON_GRID <= 1800.0)
    fp_wn = COMMON_GRID[fp_mask]
    ref_fp = np.exp(-0.5 * ((fp_wn - 1655.0) / 20.0) ** 2)
    ref_fp /= np.linalg.norm(ref_fp)
    ref_matrix = ref_fp[:, None]
    ref_names = ["#0030v - Caffeine"]

    y_obs = np.exp(-0.5 * ((COMMON_GRID - 1655.0) / 20.0) ** 2)
    y_obs[DIAMOND_CO2_MASK] = 0.0
    spec = ProcessedSpectrum("caff", COMMON_GRID, y_obs, "ABSORBANCE", 450.0, 4000.0, False)

    # Borderline {0, 1} -> CONFORMAL_UNCERTAIN
    r_unc = analyze_spectrum(
        spec, ref_names, fp_wn, ref_matrix,
        classifier=_ConformalStub(0.15, [0, 1], "UNCERTAIN"),
    )
    assert r_unc.status == "CONFORMAL_UNCERTAIN"
    assert r_unc.ml_signal_tier == "Uncertain — Verify with Test Strip"
    assert r_unc.conformal_set == [0, 1]
    assert 35.0 < r_unc.ml_risk_gauge_pct < 65.0

    # Empty set {} (OOD) -> CONFORMAL_UNCERTAIN
    r_ood = analyze_spectrum(
        spec, ref_names, fp_wn, ref_matrix,
        classifier=_ConformalStub(0.15, [], "UNCERTAIN"),
    )
    assert r_ood.status == "CONFORMAL_UNCERTAIN"
    assert r_ood.conformal_set == []

    # Singleton {1} -> TRACE_ACTIVE_FLAGGED
    r_flag = analyze_spectrum(
        spec, ref_names, fp_wn, ref_matrix,
        classifier=_ConformalStub(0.85, [1], "FLAGGED"),
    )
    assert r_flag.status == "TRACE_ACTIVE_FLAGGED"
    assert r_flag.ml_risk_gauge_pct > 65.0

    # Singleton {0} -> BULK_MATCHED_VERIFY
    r_low = analyze_spectrum(
        spec, ref_names, fp_wn, ref_matrix,
        classifier=_ConformalStub(0.005, [0], "BELOW_THRESHOLD"),
    )
    assert r_low.status == "BULK_MATCHED_VERIFY"
    assert r_low.ml_risk_gauge_pct < 35.0

    # Boundary calibration check
    assert compute_conformal_risk_gauge(0.0323, 0.0323, 0.3373) == 35.0
    assert compute_conformal_risk_gauge(0.3373, 0.0323, 0.3373) == 65.0


def test_conformal_classifier_outputs_valid_pvalues() -> None:
    clf = TraceFentanylClassifier("models/model_config.json", backend="auto")

    p_trace = clf.predict_file("demo_samples/trace_caffeine_miss.dx")
    assert p_trace.conformal_set == [1]
    assert p_trace.conformal_label == "FLAGGED"
    assert 0.0 < p_trace.conformal_p0 <= 1.0
    assert 0.0 < p_trace.conformal_p1 <= 1.0
    assert 0.0 < p_trace.conformal_p1_trace <= 1.0

    p_unk = clf.predict_file("demo_samples/unknown_residual.dx")
    assert p_unk.conformal_set == [0]
    assert p_unk.conformal_label == "BELOW_THRESHOLD"

    p_bulk = clf.predict_file("demo_samples/bulk_cocaine_verify.dx")
    assert p_bulk.conformal_set == [0]
    assert p_bulk.conformal_label == "BELOW_THRESHOLD"


def test_spectral_ood_gate_triggers_on_bad_scans_and_passes_demos() -> None:
    cfg = json.loads(Path("models/model_config.json").read_text(encoding="utf-8"))
    ood_cfg = cfg["ood_gate"]
    gate_path = Path("models") / ood_cfg["path"]
    assert gate_path.exists()
    assert ood_cfg["test_verification"]["overall_detection_rate"] >= 0.85
    assert ood_cfg["test_verification"]["trace_false_rejection_rate"] <= 0.02

    clf = TraceFentanylClassifier("models/model_config.json", backend="auto")
    for demo_path, expected_label in (
        ("demo_samples/trace_caffeine_miss.dx", "FLAGGED"),
        ("demo_samples/unknown_residual.dx", "BELOW_THRESHOLD"),
        ("demo_samples/bulk_cocaine_verify.dx", "BELOW_THRESHOLD"),
    ):
        pred = clf.predict_file(demo_path)
        assert pred.ood_flagged is False
        assert pred.ood_reasons == []
        assert pred.conformal_label == expected_label

    wn = COMMON_GRID.astype(np.float64)
    rng = np.random.default_rng(7)
    empty_crystal = rng.normal(0.0, 0.0005, size=len(wn)).astype(np.float32)
    water = (0.35 * np.exp(-0.5 * ((wn - 3380.0) / 160.0) ** 2) + 0.14 * np.exp(-0.5 * ((wn - 1642.0) / 28.0) ** 2)).astype(np.float32)
    ipa = (
        0.25 * np.exp(-0.5 * ((wn - 3340.0) / 110.0) ** 2)
        + 0.22 * np.exp(-0.5 * ((wn - 2970.0) / 18.0) ** 2)
        + 0.22 * np.exp(-0.5 * ((wn - 1130.0) / 12.0) ** 2)
        + 0.20 * np.exp(-0.5 * ((wn - 952.0) / 12.0) ** 2)
    ).astype(np.float32)
    saturated = np.clip(0.95 * np.exp(-0.5 * ((wn - 1100.0) / 120.0) ** 2), 0.0, 0.30).astype(np.float32)

    fp_mask = (COMMON_GRID >= 600.0) & (COMMON_GRID <= 1800.0)
    fp_wn = COMMON_GRID[fp_mask]
    ref_fp = np.exp(-0.5 * ((fp_wn - 1655.0) / 20.0) ** 2)
    ref_fp /= np.linalg.norm(ref_fp)
    ref_matrix = ref_fp[:, None]
    ref_names = ["#0030v - Caffeine"]
    forbidden = ("safe", "negative", "clean", "no fentanyl", "drug-free")

    for name, arr in (("empty", empty_crystal), ("water", water), ("ipa", ipa), ("saturated", saturated)):
        arr[DIAMOND_CO2_MASK] = 0.0
        pred = clf.predict_from_absorbance(arr)
        assert pred.ood_flagged is True, f"Expected OOD gate to trigger on {name}"
        assert pred.conformal_set == []
        assert pred.conformal_label == "UNCERTAIN"
        assert len(pred.ood_reasons) >= 1

        spec = ProcessedSpectrum(name, COMMON_GRID, arr, "ABSORBANCE", 450.0, 4000.0, False)
        rep = analyze_spectrum(spec, ref_names, fp_wn, ref_matrix, classifier=clf)
        assert rep.status == "CONFORMAL_UNCERTAIN"
        assert rep.ood_flagged is True
        rep_txt = json.dumps(rep.to_dict()).lower()
        for word in forbidden:
            assert word not in rep_txt, f"Forbidden word {word!r} in OOD triage report for {name}"
