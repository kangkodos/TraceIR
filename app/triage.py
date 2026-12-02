from __future__ import annotations

import datetime as dt
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.optimize import nnls

from app.infer import TraceFentanylClassifier, predict_trace_fentanyl
from preprocess import ProcessedSpectrum
from unmix import FP_MAX, FP_MIN, unmix_spectrum

TriageStatus = Literal[
    "TRACE_ACTIVE_FLAGGED",
    "CONFORMAL_UNCERTAIN",
    "UNIDENTIFIED_COMPONENT",
    "BULK_MATCHED_VERIFY",
]

_LEAD_TAG_RE = re.compile(r"^#\S+\s*-\s*")
_LOT_TAG_RE = re.compile(r"\s*\(Lot\s+[^)]+\)\s*$", flags=re.IGNORECASE)


def clean_component_name(raw_name: str) -> str:
    """Format open-library filenames into concise frontline substance names."""
    name = _LEAD_TAG_RE.sub("", raw_name.strip())
    name = _LOT_TAG_RE.sub("", name).strip()
    return name or raw_name


def compute_normalized_risk_gauge(probability: float, threshold: float) -> float:
    """
    Piecewise-map raw probability onto a 0-100 risk gauge centered on the calibrated
    alert threshold at 50.0% so frontline staff see a consistent boundary.
    """
    p = min(1.0, max(0.0, float(probability)))
    t = min(0.9999, max(1e-6, float(threshold)))
    if p <= t:
        gauge = 50.0 * (p / t)
    else:
        gauge = 50.0 + 50.0 * ((p - t) / (1.0 - t))
    return round(gauge, 1)


def compute_conformal_risk_gauge(probability: float, tau_pos: float, tau_neg: float) -> float:
    """
    Piecewise-map raw probability onto a 3-zone 0-100 conformal gauge:
      [0, tau_pos]      -> [0, 35]    (Below Floor {0})
      (tau_pos, tau_neg]-> (35, 65]   (Uncertain Band {0, 1})
      (tau_neg, 1]      -> (65, 100]  (Flagged {1})
    """
    p = min(1.0, max(0.0, float(probability)))
    lo = min(0.9998, max(1e-6, float(tau_pos)))
    hi = min(0.9999, max(lo + 1e-6, float(tau_neg)))
    if p <= lo:
        gauge = 35.0 * (p / lo)
    elif p <= hi:
        gauge = 35.0 + 30.0 * ((p - lo) / (hi - lo))
    else:
        gauge = 65.0 + 35.0 * ((p - hi) / (1.0 - hi))
    return round(gauge, 1)


@dataclass
class SpectrumPlotData:
    wavenumbers: list[float]
    observed: list[float]
    fp_wavenumbers: list[float]
    reconstruction: list[float]
    residual: list[float]
    unexplained_peaks_cm1: list[float]
    mask_range_cm1: tuple[float, float]


@dataclass
class TriageReport:
    status: TriageStatus
    headline: str
    summary: str
    recommended_actions: list[str]
    client_talking_points: list[str]
    r2_fingerprint: float
    components: list[dict[str, str | float]]
    unexplained_peaks_cm1: list[float]
    ml_signal_tier: str
    ml_risk_gauge_pct: float
    ml_logit: float
    ml_probability: float
    ml_threshold: float
    ml_above_threshold: bool
    ml_backend: str
    ml_inference_ms: float
    conformal_set: list[int]
    conformal_label: str
    conformal_p0: float
    conformal_p1: float
    conformal_p1_trace: float
    conformal_tau_pos: float
    conformal_tau_neg: float
    conformal_guarantee: str
    plot: SpectrumPlotData
    anonymized_summary: dict
    ood_flagged: bool = False
    ood_reasons: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.ood_reasons is None:
            self.ood_reasons = []

    def to_dict(self) -> dict:
        return asdict(self)


def _compute_fp_traces(
    spec: ProcessedSpectrum,
    fp_wn: np.ndarray,
    ref_matrix: np.ndarray,
) -> tuple[list[float], list[float]]:
    """Compute observed-scale NNLS reconstruction and residual on the fingerprint grid."""
    fp_mask = (spec.wavenumbers >= FP_MIN) & (spec.wavenumbers <= FP_MAX)
    y = spec.absorbance[fp_mask]
    y_norm = float(np.linalg.norm(y))
    if y_norm <= 1e-8:
        zeros = np.zeros_like(fp_wn, dtype=np.float64)
        return zeros.tolist(), zeros.tolist()

    y_unit = y / y_norm
    weights, _ = nnls(ref_matrix, y_unit)
    recon = (ref_matrix @ weights) * y_norm
    residual = y - recon
    return np.round(recon, 5).tolist(), np.round(residual, 5).tolist()


def analyze_spectrum(
    spec: ProcessedSpectrum,
    ref_names: list[str],
    fp_wn: np.ndarray,
    ref_matrix: np.ndarray,
    classifier: TraceFentanylClassifier | None = None,
) -> TriageReport:
    """
    Combine open-library NNLS bulk unmixing, residual peak detection, and 1D-CNN
    trace-fentanyl classification into a harm-reduction triage report.
    """
    unmix_res = unmix_spectrum(spec, ref_names, fp_wn, ref_matrix)
    ml_res = predict_trace_fentanyl(spec, classifier=classifier)
    recon_list, residual_list = _compute_fp_traces(spec, fp_wn, ref_matrix)

    components = [
        {
            "name": clean_component_name(raw_name),
            "raw_name": raw_name,
            "weight": round(float(weight), 4),
        }
        for raw_name, weight in unmix_res.components
    ]
    top_cuts_str = (
        ", ".join(f"{c['name']} ({c['weight']:.0%})" for c in components[:3])
        or "no dominant library match"
    )
    peaks_str = ", ".join(f"{p:.0f}" for p in unmix_res.unexplained_peaks_cm1)

    has_conformal_band = (
        ml_res.conformal_tau_pos > 0.0
        and ml_res.conformal_tau_neg < 1.0
        and ml_res.conformal_tau_pos < ml_res.conformal_tau_neg
    )
    if has_conformal_band:
        ml_risk_gauge_pct = compute_conformal_risk_gauge(
            ml_res.probability, ml_res.conformal_tau_pos, ml_res.conformal_tau_neg
        )
    else:
        ml_risk_gauge_pct = compute_normalized_risk_gauge(ml_res.probability, ml_res.threshold)

    is_flagged = (
        ml_res.conformal_label == "FLAGGED"
        if ml_res.conformal_set
        else (ml_res.above_threshold and ml_res.conformal_label != "UNCERTAIN")
    )
    is_uncertain = ml_res.conformal_label == "UNCERTAIN"

    if is_flagged:
        ml_signal_tier = "Trace Fentanyl Signal Flagged"
        status: TriageStatus = "TRACE_ACTIVE_FLAGGED"
        headline = "TRACE FENTANYL SIGNAL FLAGGED — TEST STRIP CONFIRMATION REQUIRED"
        summary = (
            f"1D-CNN and Mondrian conformal prediction (Set {{1}}) flagged a trace fentanyl spectral signature "
            f"even though bulk library matching shows {top_cuts_str} "
            f"(R² = {unmix_res.r2_fingerprint:.3f}). "
            f"Trace opioid levels below ~3–5% w/w are routinely hidden beneath bulk cuts on visual inspection."
        )
        recommended_actions = [
            "Confirm immediately with a fentanyl immunoassay test strip (dissolve full sample or thorough mix to avoid the chocolate-chip effect).",
            "Also test with xylazine and benzodiazepine test strips if sedative co-contamination is suspected.",
            "Treat sample as high overdose-risk until strip testing is completed.",
        ]
        client_talking_points = [
            f"The bulk mixture looks mostly like {top_cuts_str}, which can mask small amounts of strong opioids.",
            "Our trace-screening model flagged a fentanyl signal that the standard library match misses.",
            "Let's confirm this right now with a fentanyl test strip—and xylazine or benzo strips if available.",
            "If you use this supply, consider starting with a tiny test dose, using with someone who has naloxone, and avoiding mixing with alcohol or benzos.",
        ]
        if unmix_res.unexplained_peaks_cm1:
            recommended_actions.append(
                f"Note unexplained residual bands at {peaks_str} cm⁻¹ for secondary reference check."
            )
    elif is_uncertain:
        status = "CONFORMAL_UNCERTAIN"
        if ml_res.ood_flagged:
            reasons_str = "; ".join(ml_res.ood_reasons) or "Spectral quality / out-of-distribution anomaly"
            ml_signal_tier = "Scan Quality / OOD — Verify with Test Strip"
            headline = "SCAN QUALITY / OUT-OF-DISTRIBUTION — RESCAN OR VERIFY WITH TEST STRIP"
            summary = (
                f"The unsupervised Spectral OOD / Quality Gate flagged this scan ({reasons_str}), "
                f"forcing abstention rather than relying on an out-of-distribution classifier score "
                f"(bulk library shows {top_cuts_str}, R² = {unmix_res.r2_fingerprint:.3f})."
            )
            recommended_actions = [
                "Wipe the ATR crystal thoroughly with fresh isopropanol, verify zero-background stability, and re-scan the homogenized sample.",
                "Verify directly with a fentanyl immunoassay test strip (plus xylazine/benzodiazepine strips if available).",
            ]
            if unmix_res.unexplained_peaks_cm1:
                recommended_actions.append(
                    f"Note unexplained residual peaks at {peaks_str} cm⁻¹; save a swab for confirmatory GC-MS / LC-QToF testing."
                )
            client_talking_points = [
                "This infrared scan showed a crystal contact, noise, saturation, or unfamiliar spectral pattern that sits outside our trained distribution.",
                "Instead of guessing from an unreliable scan, the system is holding it back for a crystal wipe/re-scan and a direct test-strip check.",
                "Let's dissolve and mix the sample well to check directly with a fentanyl test strip—and xylazine or benzo strips if available.",
                "Treat the supply cautiously until strip results are ready: start with a tiny test amount and keep naloxone nearby.",
            ]
        else:
            ml_signal_tier = "Uncertain — Verify with Test Strip"
            headline = "CONFORMAL UNCERTAIN SIGNAL — VERIFY WITH TEST STRIP"
            is_ood = len(ml_res.conformal_set) == 0
            band_desc = (
                "falls outside the calibration distribution (empty conformal set)"
                if is_ood
                else "falls inside the Mondrian conformal uncertainty band (Set {0, 1})"
            )
            summary = (
                f"This spectrum {band_desc}, so the classifier abstains rather than guessing "
                f"(bulk library shows {top_cuts_str}, R² = {unmix_res.r2_fingerprint:.3f}). "
                f"Verifying with an immunoassay strip preserves the calibrated trace-fentanyl coverage guarantee."
            )
            recommended_actions = [
                "Verify directly with a fentanyl immunoassay test strip (and xylazine/benzodiazepine strips if available).",
                "If possible, homogenize and re-scan 2–3 spots on the ATR crystal to rule out contact or mixture hotspots.",
            ]
            if unmix_res.unexplained_peaks_cm1:
                recommended_actions.append(
                    f"Note unexplained residual peaks at {peaks_str} cm⁻¹; save a swab for confirmatory GC-MS / LC-QToF testing."
                )
            client_talking_points = [
                f"The bulk scan looks mainly like {top_cuts_str}, and the trace signal sits right in our uncertain zone.",
                "Rather than guessing on a borderline scan, the system is telling us to check directly with a test strip.",
                "Let's dissolve and mix the sample well to run a fentanyl test strip—and a xylazine or benzo strip if available.",
                "Until strip results are ready, treat the supply cautiously: start with a small test amount and keep naloxone close.",
            ]
    elif unmix_res.anomaly_flag:
        ml_signal_tier = "Not Detected Above FTIR Threshold"
        status = "UNIDENTIFIED_COMPONENT"
        headline = "UNIDENTIFIED SPECTRAL COMPONENT — STRIP & LAB CONFIRMATION ADVISED"
        peak_detail = (
            f"Unexplained residual peaks at {peaks_str} cm⁻¹. "
            if unmix_res.unexplained_peaks_cm1
            else "No sharp isolated residual peaks, but overall spectral fit is incomplete. "
        )
        summary = (
            f"Open-library NNLS fit is incomplete (R² = {unmix_res.r2_fingerprint:.3f}; closest bulk "
            f"matches: {top_cuts_str}). {peak_detail}"
            f"An active cut, novel analog, or synthesis byproduct may be absent from the 24-compound open library."
        )
        recommended_actions = [
            "Verify with fentanyl, xylazine, and benzodiazepine immunoassay test strips.",
            (
                f"Inspect unexplained bands near {peaks_str} cm⁻¹ against expanded reference spectra if available."
                if unmix_res.unexplained_peaks_cm1
                else "Re-scan after thorough homogenization on a freshly wiped ATR crystal."
            ),
            "Save a residual swab or small aliquot for confirmatory GC-MS or LC-QToF laboratory testing.",
        ]
        client_talking_points = [
            f"The scanner matched parts of this sample ({top_cuts_str}), but there are leftover signals we cannot identify with the open library alone.",
            "Unmatched peaks can come from unexpected cuts, newer drug analogues, or binders.",
            "Let's run fentanyl and xylazine/benzo test strips now, and if possible save a swab for lab confirmation.",
            "Because there is an unknown component, go slow with a small test amount and keep naloxone nearby.",
        ]
    else:
        ml_signal_tier = "Not Detected Above FTIR Threshold"
        status = "BULK_MATCHED_VERIFY"
        headline = "BULK CUTS MATCHED — STRIP VERIFICATION ADVISED"
        summary = (
            f"Bulk fingerprint matches {top_cuts_str} (R² = {unmix_res.r2_fingerprint:.3f}), "
            f"and the 1D-CNN conformal screening sits below the trace-alert boundary. "
            f"Not detected above FTIR threshold (~1–3% w/w) — confirm with immunoassay test strip."
        )
        recommended_actions = [
            "Confirm with a fentanyl immunoassay test strip—ATR-FTIR physics cannot rule out sub-1% ultra-potent actives (carfentanil, nitazenes, or trace fentanyl).",
            "Remind the client that powder mixtures are uneven; mix thoroughly before sampling.",
        ]
        client_talking_points = [
            f"The main bulk ingredients look consistent with {top_cuts_str}.",
            "Even when no opioid shows up on infrared, FTIR cannot see ultra-potent substances below about 1% of the sample.",
            "Running a fentanyl test strip (plus xylazine strip if relevant) gives a much better check for trace contamination.",
            "Standard overdose precautions still apply: test a small amount first, try not to use alone, and keep naloxone close.",
        ]

    plot = SpectrumPlotData(
        wavenumbers=np.round(spec.wavenumbers, 1).tolist(),
        observed=np.round(spec.absorbance, 5).tolist(),
        fp_wavenumbers=np.round(fp_wn, 1).tolist(),
        reconstruction=recon_list,
        residual=residual_list,
        unexplained_peaks_cm1=list(unmix_res.unexplained_peaks_cm1),
        mask_range_cm1=(1900.0, 2400.0),
    )

    anonymized_summary = {
        "date": dt.date.today().isoformat(),
        "status": status,
        "ml_signal_tier": ml_signal_tier,
        "conformal_set": list(ml_res.conformal_set),
        "conformal_label": ml_res.conformal_label,
        "ood_flagged": bool(ml_res.ood_flagged),
        "ood_reasons": list(ml_res.ood_reasons),
        "r2_fingerprint": round(float(unmix_res.r2_fingerprint), 4),
        "components": [
            {"name": c["name"], "weight": c["weight"]} for c in components
        ],
        "unexplained_peaks_cm1": list(unmix_res.unexplained_peaks_cm1),
        "trace_ml_flagged": bool(ml_res.above_threshold),
        "trace_ml_probability": round(float(ml_res.probability), 4),
        "ml_threshold": round(float(ml_res.threshold), 4),
    }

    return TriageReport(
        status=status,
        headline=headline,
        summary=summary,
        recommended_actions=recommended_actions,
        client_talking_points=client_talking_points,
        r2_fingerprint=round(float(unmix_res.r2_fingerprint), 4),
        components=components,
        unexplained_peaks_cm1=list(unmix_res.unexplained_peaks_cm1),
        ml_signal_tier=ml_signal_tier,
        ml_risk_gauge_pct=ml_risk_gauge_pct,
        ml_logit=round(float(ml_res.logit), 4),
        ml_probability=round(float(ml_res.probability), 4),
        ml_threshold=round(float(ml_res.threshold), 4),
        ml_above_threshold=bool(ml_res.above_threshold),
        ml_backend=ml_res.backend,
        ml_inference_ms=round(float(ml_res.inference_ms), 2),
        conformal_set=list(ml_res.conformal_set),
        conformal_label=ml_res.conformal_label,
        conformal_p0=round(float(ml_res.conformal_p0), 4),
        conformal_p1=round(float(ml_res.conformal_p1), 4),
        conformal_p1_trace=round(float(ml_res.conformal_p1_trace), 4),
        conformal_tau_pos=round(float(ml_res.conformal_tau_pos), 4),
        conformal_tau_neg=round(float(ml_res.conformal_tau_neg), 4),
        conformal_guarantee=ml_res.conformal_guarantee,
        plot=plot,
        anonymized_summary=anonymized_summary,
        ood_flagged=bool(ml_res.ood_flagged),
        ood_reasons=list(ml_res.ood_reasons),
    )
