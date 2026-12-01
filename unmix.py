from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from scipy.signal import find_peaks

from preprocess import ProcessedSpectrum, load_and_preprocess

FP_MIN = 600.0
FP_MAX = 1800.0


@dataclass
class UnmixResult:
    sample_name: str
    r2_fingerprint: float
    components: list[tuple[str, float]]       # (ref_name, relative spectral weight)
    unexplained_peaks_cm1: list[float]        # Wavenumbers with prominent residual bands
    anomaly_flag: bool


def load_reference_library(ref_dir: str | Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load all open reference .jdx/.dx spectra and return normalized fingerprint matrix."""
    ref_paths = sorted(
        p for p in Path(ref_dir).rglob("*") if p.suffix.lower() in {".jdx", ".dx"}
    )
    if not ref_paths:
        raise FileNotFoundError(f"No .jdx/.dx reference files found in {ref_dir}")

    names: list[str] = []
    cols: list[np.ndarray] = []
    fp_wn: np.ndarray | None = None

    for path in ref_paths:
        spec = load_and_preprocess(path)
        fp_mask = (spec.wavenumbers >= FP_MIN) & (spec.wavenumbers <= FP_MAX)
        fp_wn = spec.wavenumbers[fp_mask]
        vec = spec.absorbance[fp_mask]
        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            names.append(spec.name)
            cols.append(vec / norm)

    matrix = np.column_stack(cols)
    assert fp_wn is not None
    return names, fp_wn, matrix


def unmix_spectrum(
    sample: ProcessedSpectrum,
    ref_names: list[str],
    fp_wn: np.ndarray,
    ref_matrix: np.ndarray,
    min_weight: float = 0.05,
    residual_prominence: float = 0.08,
) -> UnmixResult:
    """
    Solve non-negative least squares in the 600–1800 cm^-1 fingerprint window.
    Note: Weights represent relative normalized spectral contribution, not mass % w/w.
    """
    fp_mask = (sample.wavenumbers >= FP_MIN) & (sample.wavenumbers <= FP_MAX)
    y = sample.absorbance[fp_mask]
    y_norm = np.linalg.norm(y)
    if y_norm <= 1e-8:
        return UnmixResult(sample.name, 0.0, [], [], True)

    y_unit = y / y_norm
    weights, _ = nnls(ref_matrix, y_unit)
    recon = ref_matrix @ weights
    residual = y_unit - recon

    ss_res = float(np.sum(residual ** 2))
    ss_tot = float(np.sum((y_unit - np.mean(y_unit)) ** 2)) + 1e-12
    r2 = max(0.0, 1.0 - ss_res / ss_tot)

    total_w = float(np.sum(weights)) + 1e-12
    ranked = sorted(
        [(name, float(w / total_w)) for name, w in zip(ref_names, weights) if (w / total_w) >= min_weight],
        key=lambda item: item[1],
        reverse=True,
    )

    # Detect positive unexplained bands left behind after library subtraction
    peak_idx, _ = find_peaks(np.clip(residual, 0.0, None), prominence=residual_prominence, distance=6)
    unexplained_wn = [round(float(fp_wn[i]), 1) for i in peak_idx]

    return UnmixResult(
        sample_name=sample.name,
        r2_fingerprint=round(r2, 4),
        components=ranked,
        unexplained_peaks_cm1=unexplained_wn,
        anomaly_flag=(r2 < 0.85) or (len(unexplained_wn) > 0),
    )
