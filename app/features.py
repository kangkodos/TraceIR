from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from preprocess import COMMON_GRID, DIAMOND_CO2_MASK


def _rms_normalize(arr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """RMS-normalize along the spectral axis over valid_mask, keeping masked regions zero."""
    out = np.array(arr, dtype=np.float32, copy=True)
    out[..., DIAMOND_CO2_MASK] = 0.0
    rms = np.sqrt(np.mean(out[..., valid_mask] ** 2, axis=-1, keepdims=True))
    valid_rows = rms > 1e-8
    out = np.where(valid_rows, out / np.where(valid_rows, rms, 1.0), 0.0).astype(np.float32)
    out[..., DIAMOND_CO2_MASK] = 0.0
    return out


def build_cnn_features(
    absorbance: np.ndarray,
    savgol_window: int = 11,
    savgol_polyorder: int = 2,
) -> np.ndarray:
    """
    Build 2-channel 1D-CNN features from baseline-corrected absorbance on COMMON_GRID:
      - Channel 0: RMS-normalized baseline-corrected absorbance
      - Channel 1: RMS-normalized Savitzky-Golay 1st derivative (computed separately on
        <1900 cm^-1 and >2400 cm^-1 segments to avoid step artifacts at the CO2/diamond mask)
    Accepts shape (1776,) or (N, 1776); returns float32 shape (2, 1776) or (N, 2, 1776).
    """
    arr = np.asarray(absorbance, dtype=np.float32)
    if arr.ndim not in (1, 2) or arr.shape[-1] != len(COMMON_GRID):
        raise ValueError(
            f"Expected absorbance shape (..., {len(COMMON_GRID)}), got {arr.shape}"
        )

    left_mask = COMMON_GRID < 1900.0
    right_mask = COMMON_GRID > 2400.0
    valid_mask = ~DIAMOND_CO2_MASK

    ch0 = _rms_normalize(arr, valid_mask)

    ch1 = np.zeros_like(ch0, dtype=np.float32)
    ch1[..., left_mask] = savgol_filter(
        ch0[..., left_mask],
        window_length=savgol_window,
        polyorder=savgol_polyorder,
        deriv=1,
        axis=-1,
    ).astype(np.float32)
    ch1[..., right_mask] = savgol_filter(
        ch0[..., right_mask],
        window_length=savgol_window,
        polyorder=savgol_polyorder,
        deriv=1,
        axis=-1,
    ).astype(np.float32)
    ch1 = _rms_normalize(ch1, valid_mask)

    return np.stack([ch0, ch1], axis=-2).astype(np.float32)


def build_posaware_features(
    absorbance: np.ndarray,
    savgol_window: int = 11,
    savgol_polyorder: int = 2,
) -> np.ndarray:
    """
    Build 3-channel Position-Aware 1D-CNN features from baseline-corrected absorbance:
      - Channel 0: RMS-normalized baseline-corrected absorbance
      - Channel 1: RMS-normalized Savitzky-Golay 1st derivative (segment-wise)
      - Channel 2: Normalized wavenumber position coordinate in [-1, 1] (CoordConv)
    Accepts shape (1776,) or (N, 1776); returns float32 shape (3, 1776) or (N, 3, 1776).
    """
    feats_2ch = build_cnn_features(
        absorbance,
        savgol_window=savgol_window,
        savgol_polyorder=savgol_polyorder,
    )
    coord = np.linspace(-1.0, 1.0, feats_2ch.shape[-1], dtype=np.float32)
    if feats_2ch.ndim == 2:
        return np.concatenate([feats_2ch, coord[None, :]], axis=0).astype(np.float32)
    coord_bc = np.broadcast_to(
        coord[None, None, :], (feats_2ch.shape[0], 1, feats_2ch.shape[2])
    ).copy()
    return np.concatenate([feats_2ch, coord_bc], axis=1).astype(np.float32)
