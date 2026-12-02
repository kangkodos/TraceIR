from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.infer import TraceFentanylPrediction
from app.triage import analyze_spectrum
from preprocess import COMMON_GRID, DIAMOND_CO2_MASK, ProcessedSpectrum

FORBIDDEN_TERMS = ("safe", "negative", "clean", "no fentanyl", "drug-free")


@dataclass
class _StubClassifier:
    probability: float
    threshold: float = 0.0585
    logit: float = 0.0
    conformal_set: list[int] | None = None
    conformal_label: str = "BELOW_THRESHOLD"

    def predict_spectrum(self, _spec: ProcessedSpectrum) -> TraceFentanylPrediction:
        above = self.probability >= self.threshold or self.conformal_label == "UNCERTAIN"
        c_set = list(self.conformal_set) if self.conformal_set is not None else ([1] if above else [0])
        c_label = self.conformal_label
        if self.conformal_set is None and self.probability >= self.threshold:
            c_label = "FLAGGED"
        return TraceFentanylPrediction(
            probability=self.probability,
            logit=self.logit,
            threshold=self.threshold,
            above_threshold=above,
            backend="torch",
            inference_ms=1.0,
            guidance="Confirm with immunoassay test strip.",
            conformal_set=c_set,
            conformal_label=c_label,
            conformal_p0=0.2,
            conformal_p1=0.2,
            conformal_p1_trace=0.2,
            conformal_tau_pos=0.0323,
            conformal_tau_neg=0.3373,
            conformal_guarantee="Mondrian Split Conformal (>= 95% trace-fentanyl coverage)",
        )


def _assert_no_forbidden_terms(text: str, context: str) -> None:
    lower = text.lower()
    for term in FORBIDDEN_TERMS:
        assert term not in lower, f"Forbidden term {term!r} found in {context}"


def _build_ref_and_sample() -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fp_mask = (COMMON_GRID >= 600.0) & (COMMON_GRID <= 1800.0)
    fp_wn = COMMON_GRID[fp_mask]

    ref_a_fp = np.exp(-0.5 * ((fp_wn - 1655.0) / 20.0) ** 2)
    ref_a_fp /= np.linalg.norm(ref_a_fp)
    ref_b_fp = np.exp(-0.5 * ((fp_wn - 1080.0) / 20.0) ** 2)
    ref_b_fp /= np.linalg.norm(ref_b_fp)
    ref_matrix = np.column_stack([ref_a_fp, ref_b_fp])
    ref_names = ["#0030v - Caffeine", "#366 - Mannitol (Lot #5438)"]

    matched = np.exp(-0.5 * ((COMMON_GRID - 1655.0) / 20.0) ** 2)
    matched[DIAMOND_CO2_MASK] = 0.0

    # Broad mismatch without sharp residual peaks (low R^2, zero unexplained peaks)
    broad_unknown = 0.4 * np.exp(-0.5 * ((COMMON_GRID - 1250.0) / 140.0) ** 2)
    broad_unknown[DIAMOND_CO2_MASK] = 0.0

    # Sharp unexplained residual peak at 1420 cm^-1
    sharp_unknown = matched + 0.9 * np.exp(-0.5 * ((COMMON_GRID - 1420.0) / 12.0) ** 2)
    sharp_unknown[DIAMOND_CO2_MASK] = 0.0

    return ref_names, fp_wn, ref_matrix, matched, (broad_unknown, sharp_unknown)


def test_all_triage_branches_enforce_harm_reduction_language() -> None:
    ref_names, fp_wn, ref_matrix, matched, (broad_unknown, sharp_unknown) = _build_ref_and_sample()

    spec_matched = ProcessedSpectrum("matched", COMMON_GRID, matched, "ABSORBANCE", 450.0, 4000.0, False)
    spec_broad = ProcessedSpectrum("broad", COMMON_GRID, broad_unknown, "ABSORBANCE", 450.0, 4000.0, False)
    spec_sharp = ProcessedSpectrum("sharp", COMMON_GRID, sharp_unknown, "ABSORBANCE", 450.0, 4000.0, False)

    scenarios = [
        # 1. High ML probability + clean library fit -> TRACE_ACTIVE_FLAGGED
        (spec_matched, _StubClassifier(probability=0.82, logit=1.5), "TRACE_ACTIVE_FLAGGED"),
        # 2. High ML probability + unexplained residual peaks -> TRACE_ACTIVE_FLAGGED
        (spec_sharp, _StubClassifier(probability=0.45, logit=-0.2), "TRACE_ACTIVE_FLAGGED"),
        # 3. Low ML probability + low R^2 without sharp peaks -> UNIDENTIFIED_COMPONENT
        (spec_broad, _StubClassifier(probability=0.005, logit=-5.3), "UNIDENTIFIED_COMPONENT"),
        # 4. Low ML probability + unexplained residual peaks -> UNIDENTIFIED_COMPONENT
        (spec_sharp, _StubClassifier(probability=0.005, logit=-5.3), "UNIDENTIFIED_COMPONENT"),
        # 5. Low ML probability + good library fit -> BULK_MATCHED_VERIFY
        (spec_matched, _StubClassifier(probability=0.002, logit=-6.2), "BULK_MATCHED_VERIFY"),
        # 6. Conformal uncertain {0, 1} -> CONFORMAL_UNCERTAIN
        (
            spec_matched,
            _StubClassifier(probability=0.14, logit=-1.8, conformal_set=[0, 1], conformal_label="UNCERTAIN"),
            "CONFORMAL_UNCERTAIN",
        ),
        # 7. Conformal empty OOD set {} -> CONFORMAL_UNCERTAIN
        (
            spec_sharp,
            _StubClassifier(probability=0.14, logit=-1.8, conformal_set=[], conformal_label="UNCERTAIN"),
            "CONFORMAL_UNCERTAIN",
        ),
    ]

    for spec, clf, expected_status in scenarios:
        report = analyze_spectrum(spec, ref_names, fp_wn, ref_matrix, classifier=clf).to_dict()
        assert report["status"] == expected_status
        assert 3 <= len(report["client_talking_points"]) <= 4
        if expected_status == "BULK_MATCHED_VERIFY":
            assert report["headline"] == "BULK CUTS MATCHED — STRIP VERIFICATION ADVISED"
        _assert_no_forbidden_terms(json.dumps(report), f"triage scenario {spec.name}/{expected_status}")


def test_static_ui_and_model_config_contain_no_forbidden_terms() -> None:
    for path in (Path("app/static/index.html"), Path("models/model_config.json")):
        content = path.read_text(encoding="utf-8")
        _assert_no_forbidden_terms(content, str(path))
