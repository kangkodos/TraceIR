from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from preprocess import DIAMOND_CO2_MASK


@dataclass
class OODCheckResult:
    is_ood: bool
    reasons: list[str]
    pca_ch0_mse: float
    pca_ch1_mse: float
    roughness: float
    flat_top: float
    peak_p99: float

    def to_metrics_dict(self) -> dict[str, float]:
        return {
            "pca_ch0_mse": round(self.pca_ch0_mse, 6),
            "pca_ch1_mse": round(self.pca_ch1_mse, 6),
            "roughness": round(self.roughness, 6),
            "flat_top": round(self.flat_top, 6),
            "peak_p99": round(self.peak_p99, 6),
        }


class SpectralOODGate:
    """
    Pure-NumPy runtime Spectral Out-of-Distribution & Scan Quality Gate.

    Evaluates 5 complementary diagnostics over unmasked spectral channels (~1900-2400 cm^-1 excluded):
      1. Low absorbance floor (`peak_p99 < min_peak_p99`) -> empty crystal / poor contact
      2. Absorbance subspace reconstruction error (`pca_ch0_mse > thr_ch0_mse`)
      3. Derivative subspace reconstruction error (`pca_ch1_mse > thr_ch1_mse`)
      4. High-frequency roughness (`roughness > thr_roughness`) -> excessive noise
      5. Flat-top plateau fraction (`flat_top > thr_flat_top`) -> detector clipping
    """

    def __init__(
        self,
        ch0_mean: np.ndarray,
        ch0_components: np.ndarray,
        ch1_mean: np.ndarray,
        ch1_components: np.ndarray,
        thr_ch0_mse: float,
        thr_ch1_mse: float,
        thr_roughness: float,
        thr_flat_top: float,
        min_peak_p99: float,
    ) -> None:
        self.valid_mask = ~DIAMOND_CO2_MASK
        self.ch0_mean = np.asarray(ch0_mean, dtype=np.float32)
        self.ch0_components = np.asarray(ch0_components, dtype=np.float32)
        self.ch1_mean = np.asarray(ch1_mean, dtype=np.float32)
        self.ch1_components = np.asarray(ch1_components, dtype=np.float32)
        self.thr_ch0_mse = float(thr_ch0_mse)
        self.thr_ch1_mse = float(thr_ch1_mse)
        self.thr_roughness = float(thr_roughness)
        self.thr_flat_top = float(thr_flat_top)
        self.min_peak_p99 = float(min_peak_p99)

    @classmethod
    def from_npz(cls, path: str | Path) -> SpectralOODGate:
        data = np.load(Path(path), allow_pickle=False)
        return cls(
            ch0_mean=data["ch0_mean"],
            ch0_components=data["ch0_components"],
            ch1_mean=data["ch1_mean"],
            ch1_components=data["ch1_components"],
            thr_ch0_mse=float(data["thr_ch0_mse"]),
            thr_ch1_mse=float(data["thr_ch1_mse"]),
            thr_roughness=float(data["thr_roughness"]),
            thr_flat_top=float(data["thr_flat_top"]),
            min_peak_p99=float(data["min_peak_p99"]),
        )

    def _compute_batch_metrics(
        self, raw_abs: np.ndarray, features_2ch: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        raw_2d = np.atleast_2d(np.asarray(raw_abs, dtype=np.float32))
        f2 = np.asarray(features_2ch, dtype=np.float32)
        if f2.ndim == 2:
            f2 = f2[None, :, :]

        raw_valid = raw_2d[:, self.valid_mask]
        ch0_valid = f2[:, 0, self.valid_mask]
        ch1_valid = f2[:, 1, self.valid_mask]

        peak_p99 = np.percentile(raw_valid, 99, axis=1)

        # Projection MSE onto orthogonal PCA subspace without sklearn at runtime
        c0 = ch0_valid - self.ch0_mean[None, :]
        proj0 = (c0 @ self.ch0_components.T) @ self.ch0_components
        ch0_mse = np.mean((c0 - proj0) ** 2, axis=1)

        c1 = ch1_valid - self.ch1_mean[None, :]
        proj1 = (c1 @ self.ch1_components.T) @ self.ch1_components
        ch1_mse = np.mean((c1 - proj1) ** 2, axis=1)

        d2 = np.diff(ch0_valid, n=2, axis=1)
        roughness = np.median(np.abs(d2), axis=1)

        mx = np.max(ch0_valid, axis=1, keepdims=True)
        mn = np.min(ch0_valid, axis=1, keepdims=True)
        span = np.maximum(mx - mn, 1e-6)
        flat_top = np.mean(ch0_valid >= (mx - 0.01 * span), axis=1)

        return peak_p99, ch0_mse, ch1_mse, roughness, flat_top

    def check(self, raw_absorbance: np.ndarray, features_2ch: np.ndarray) -> OODCheckResult:
        """Evaluate OOD & scan-quality diagnostics for a single spectrum."""
        peak_p99, ch0_mse, ch1_mse, roughness, flat_top = self._compute_batch_metrics(
            raw_absorbance, features_2ch
        )
        p99 = float(peak_p99[0])
        m0 = float(ch0_mse[0])
        m1 = float(ch1_mse[0])
        rg = float(roughness[0])
        ft = float(flat_top[0])

        reasons: list[str] = []
        if p99 < self.min_peak_p99:
            reasons.append("Low absorbance / poor crystal contact")
        if ft > self.thr_flat_top:
            reasons.append("Detector saturation / clipped peaks")
        if rg > self.thr_roughness:
            reasons.append("Excessive spectral noise")
        if m0 > self.thr_ch0_mse:
            reasons.append("Out-of-distribution absorbance profile")
        if m1 > self.thr_ch1_mse:
            reasons.append("Out-of-distribution derivative profile")

        return OODCheckResult(
            is_ood=len(reasons) > 0,
            reasons=reasons,
            pca_ch0_mse=m0,
            pca_ch1_mse=m1,
            roughness=rg,
            flat_top=ft,
            peak_p99=p99,
        )

    def predict_flags(self, raw_abs: np.ndarray, features_2ch: np.ndarray) -> np.ndarray:
        """Vectorized boolean OOD flags for batch evaluation."""
        peak_p99, ch0_mse, ch1_mse, roughness, flat_top = self._compute_batch_metrics(
            raw_abs, features_2ch
        )
        return (
            (peak_p99 < self.min_peak_p99)
            | (ch0_mse > self.thr_ch0_mse)
            | (ch1_mse > self.thr_ch1_mse)
            | (roughness > self.thr_roughness)
            | (flat_top > self.thr_flat_top)
        )

    @staticmethod
    def fit_and_save(
        X_raw_train: np.ndarray,
        X_2ch_train: np.ndarray,
        X_raw_val: np.ndarray,
        X_2ch_val: np.ndarray,
        out_path: str | Path,
        n_components: int = 40,
        target_val_rej: float = 0.01,
    ) -> tuple[SpectralOODGate, dict]:
        """Fit separate ch0 and ch1 PCA subspaces on training spectra and calibrate on val."""
        from sklearn.decomposition import PCA

        valid_mask = ~DIAMOND_CO2_MASK
        pca0 = PCA(n_components=n_components, svd_solver="randomized", random_state=42)
        pca0.fit(X_2ch_train[:, 0, valid_mask])

        pca1 = PCA(n_components=n_components, svd_solver="randomized", random_state=42)
        pca1.fit(X_2ch_train[:, 1, valid_mask])

        val_p99 = np.percentile(X_raw_val[:, valid_mask], 99, axis=1)
        min_peak_p99 = float(min(0.015, 0.5 * float(np.percentile(val_p99, 0.2))))

        gate = SpectralOODGate(
            ch0_mean=pca0.mean_.astype(np.float32),
            ch0_components=pca0.components_.astype(np.float32),
            ch1_mean=pca1.mean_.astype(np.float32),
            ch1_components=pca1.components_.astype(np.float32),
            thr_ch0_mse=1.0,
            thr_ch1_mse=1.0,
            thr_roughness=1.0,
            thr_flat_top=1.0,
            min_peak_p99=min_peak_p99,
        )

        p99_v, m0_v, m1_v, rg_v, ft_v = gate._compute_batch_metrics(X_raw_val, X_2ch_val)
        low_mask = p99_v < min_peak_p99

        best_q = 99.7
        best_diff = 1e9
        best_thrs = (1.0, 1.0, 1.0, 1.0)
        for q in np.linspace(98.5, 99.95, 80):
            t0 = float(np.percentile(m0_v, q))
            t1 = float(np.percentile(m1_v, q))
            tr = float(np.percentile(rg_v, q))
            tf = float(np.percentile(ft_v, q))
            rej = float(np.mean(low_mask | (m0_v > t0) | (m1_v > t1) | (rg_v > tr) | (ft_v > tf)))
            if abs(rej - target_val_rej) < best_diff:
                best_diff = abs(rej - target_val_rej)
                best_q = float(q)
                best_thrs = (t0, t1, tr, tf)

        gate.thr_ch0_mse, gate.thr_ch1_mse, gate.thr_roughness, gate.thr_flat_top = best_thrs
        val_rej = float(gate.predict_flags(X_raw_val, X_2ch_val).mean())

        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_p,
            ch0_mean=gate.ch0_mean,
            ch0_components=gate.ch0_components,
            ch1_mean=gate.ch1_mean,
            ch1_components=gate.ch1_components,
            thr_ch0_mse=np.float64(gate.thr_ch0_mse),
            thr_ch1_mse=np.float64(gate.thr_ch1_mse),
            thr_roughness=np.float64(gate.thr_roughness),
            thr_flat_top=np.float64(gate.thr_flat_top),
            min_peak_p99=np.float64(gate.min_peak_p99),
        )

        stats = {
            "n_components": int(n_components),
            "calibration_quantile": round(best_q, 3),
            "thr_ch0_mse": round(gate.thr_ch0_mse, 6),
            "thr_ch1_mse": round(gate.thr_ch1_mse, 6),
            "thr_roughness": round(gate.thr_roughness, 6),
            "thr_flat_top": round(gate.thr_flat_top, 6),
            "min_peak_p99": round(gate.min_peak_p99, 6),
            "val_rejection_rate": round(val_rej, 4),
            "ch0_explained_variance": round(float(pca0.explained_variance_ratio_.sum()), 4),
            "ch1_explained_variance": round(float(pca1.explained_variance_ratio_.sum()), 4),
        }
        return gate, stats
