from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
import importlib
import jcamp

COMMON_GRID = np.arange(450.0, 4002.0, 2.0)  # 450–4000 cm^-1 at 2 cm^-1 resolution
DIAMOND_CO2_MASK = (COMMON_GRID >= 1900.0) & (COMMON_GRID <= 2400.0)


@dataclass
class ProcessedSpectrum:
    name: str
    wavenumbers: np.ndarray
    absorbance: np.ndarray          # Baseline-corrected, interpolated absorbance
    raw_yunits: str
    raw_xmin: float
    raw_xmax: float
    converted_from_transmittance: bool


def asls_baseline(y: np.ndarray, lam: float = 1e5, p: float = 0.01, niter: int = 10) -> np.ndarray:
    """Asymmetric Least Squares (Eilers & Boelens) baseline estimation."""
    length = len(y)
    diff = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(length - 2, length), format="csc")
    penalty = lam * (diff.T @ diff)
    weights = np.ones(length, dtype=np.float64)
    z = np.zeros(length, dtype=np.float64)
    for _ in range(niter):
        w_mat = sparse.spdiags(weights, 0, length, length, format="csc")
        z = spsolve(w_mat + penalty, weights * y)
        weights = p * (y > z) + (1.0 - p) * (y <= z)
    return z


def convert_to_absorbance(y: np.ndarray, yunits: str) -> tuple[np.ndarray, bool]:
    """Convert %T or fractional transmittance to Absorbance for Beer-Lambert additivity."""
    unit_norm = (yunits or "").strip().lower()
    is_trans = any(tok in unit_norm for tok in ("trans", "%t", "t%"))

    # Fallback check if header is missing/ambiguous: transmittance baselines sit near 1 or 100
    if not is_trans and "abs" not in unit_norm:
        if np.nanmedian(y) > 0.6 and np.nanmax(y) <= 105.0 and np.nanmin(y) >= -5.0:
            is_trans = True

    if not is_trans:
        return y.astype(np.float64), False

    t = y.astype(np.float64)
    if np.nanmax(t) > 1.5:  # %T (0–100) -> fractional T (0–1)
        t = t / 100.0
    t = np.clip(t, 1e-5, 1.0)
    return -np.log10(t), True


def _read_jcamp_file(path: Path) -> dict:
    """Version-safe JCAMP-DX reader supporting jcamp_readfile, readfile, and JCAMP_reader."""
    modules = [jcamp]
    try:
        modules.append(importlib.import_module("jcamp.jcamp"))
    except ModuleNotFoundError:
        pass

    for mod in modules:
        for attr in ("jcamp_readfile", "readfile", "JCAMP_reader"):
            reader = getattr(mod, attr, None)
            if callable(reader):
                return reader(str(path))

    public_attrs = [a for a in dir(jcamp) if not a.startswith("_")]
    raise RuntimeError(
        f"No supported JCAMP reader found in jcamp module. Available attributes: {public_attrs}"
    )


def load_and_preprocess(path: str | Path, grid: np.ndarray = COMMON_GRID) -> ProcessedSpectrum:
    """Read a JCAMP-DX file and return baseline-corrected Absorbance on a common grid."""
    path = Path(path)
    data = _read_jcamp_file(path)

    x = np.asarray(data["x"], dtype=np.float64)
    y = np.asarray(data["y"], dtype=np.float64)
    yunits = str(data.get("yunits", "UNKNOWN"))

    # Sort wavenumbers ascending for np.interp
    order = np.argsort(x)
    x, y = x[order], y[order]

    y_abs, converted = convert_to_absorbance(y, yunits)
    y_interp = np.interp(grid, x, y_abs, left=y_abs[0], right=y_abs[-1])

    baseline = asls_baseline(y_interp)
    y_corr = np.clip(y_interp - baseline, 0.0, None)

    # Zero out diamond ATR + ambient CO2 region so downstream ML ignores crystal artifacts
    if len(grid) == len(COMMON_GRID):
        y_corr[DIAMOND_CO2_MASK] = 0.0

    return ProcessedSpectrum(
        name=path.stem,
        wavenumbers=grid,
        absorbance=y_corr,
        raw_yunits=yunits,
        raw_xmin=float(x.min()),
        raw_xmax=float(x.max()),
        converted_from_transmittance=converted,
    )
