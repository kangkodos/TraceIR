from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from app.features import build_cnn_features, build_posaware_features
from app.ood import SpectralOODGate
from preprocess import ProcessedSpectrum, load_and_preprocess


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _conformal_pvalue(sorted_scores: np.ndarray, score: float) -> float:
    """Finite-sample split conformal p-value: (1 + #{s_i >= score}) / (n + 1)."""
    n = len(sorted_scores)
    if n == 0:
        return 1.0
    idx = int(np.searchsorted(sorted_scores, score, side="left"))
    return float((1 + (n - idx)) / (n + 1))


@dataclass
class TraceFentanylPrediction:
    probability: float
    logit: float
    threshold: float
    above_threshold: bool
    backend: str
    inference_ms: float
    guidance: str
    conformal_set: list[int] = field(default_factory=list)
    conformal_label: str = "BELOW_THRESHOLD"
    conformal_p0: float = 0.0
    conformal_p1: float = 0.0
    conformal_p1_trace: float = 0.0
    conformal_tau_pos: float = 0.0
    conformal_tau_neg: float = 1.0
    conformal_guarantee: str = ""
    ood_flagged: bool = False
    ood_reasons: list[str] = field(default_factory=list)
    ood_metrics: dict[str, float] = field(default_factory=dict)


class TraceFentanylClassifier:
    """Offline CPU classifier using ONNX Runtime when available, else PyTorch CPU."""

    def __init__(
        self,
        config_path: str | Path = "models/model_config.json",
        backend: Literal["auto", "onnxruntime", "torch"] = "auto",
    ) -> None:
        self.config_path = Path(config_path)
        self.model_dir = self.config_path.parent
        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))

        self.threshold = float(self.config["threshold"])
        feat_cfg = self.config.get("feature_config", {})
        self.savgol_window = int(feat_cfg.get("savgol_window", 11))
        self.savgol_polyorder = int(feat_cfg.get("savgol_polyorder", 2))
        self.in_channels = int(
            self.config.get("model_kwargs", {}).get("in_channels")
            or len(feat_cfg.get("channels", []))
            or 2
        )
        self.guidance_cfg = self.config.get("guidance", {})
        self._init_conformal()
        self._init_ood_gate()

        self._ort_session = None
        self._ort_input_name: str | None = None
        self._torch = None
        self._torch_model = None
        self.backend: str

        if backend not in ("auto", "onnxruntime", "torch"):
            raise ValueError(f"Unsupported backend: {backend!r}")

        if backend in ("auto", "onnxruntime"):
            try:
                import onnxruntime as ort  # type: ignore[import-not-found]

                onnx_path = self.model_dir / self.config["artifacts"]["onnx_path"]
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                self._ort_session = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._ort_input_name = self._ort_session.get_inputs()[0].name
                self.backend = "onnxruntime"
                return
            except ImportError:
                if backend == "onnxruntime":
                    raise

        self._init_torch_backend()

    def _init_conformal(self) -> None:
        cfg = self.config.get("conformal")
        if cfg and "tau_pos" in cfg and "tau_neg" in cfg:
            self._conformal_enabled = True
            self._tau_pos = float(cfg["tau_pos"])
            self._tau_neg = float(cfg["tau_neg"])
            self._cal_s0 = np.asarray(cfg.get("cal_scores_non_pos", []), dtype=np.float64)
            self._cal_s1 = np.asarray(cfg.get("cal_scores_pos", []), dtype=np.float64)
            self._cal_s1_trace = np.asarray(cfg.get("cal_scores_trace", []), dtype=np.float64)
            cov_pct = int(round(float(cfg.get("target_trace_coverage", 0.95)) * 100))
            n_cal = int(cfg.get("n_cal_total", 0))
            self._conformal_guarantee = (
                f"Mondrian Split Conformal (>= {cov_pct}% trace-fentanyl coverage, n_cal={n_cal})"
            )
        else:
            self._conformal_enabled = False
            self._tau_pos = self.threshold
            self._tau_neg = self.threshold
            self._cal_s0 = np.empty(0, dtype=np.float64)
            self._cal_s1 = np.empty(0, dtype=np.float64)
            self._cal_s1_trace = np.empty(0, dtype=np.float64)
            self._conformal_guarantee = ""

    def _init_ood_gate(self) -> None:
        self._ood_gate: SpectralOODGate | None = None
        ood_cfg = self.config.get("ood_gate")
        if ood_cfg:
            gate_path = self.model_dir / str(ood_cfg.get("path", "ood_gate.npz"))
            if gate_path.exists():
                self._ood_gate = SpectralOODGate.from_npz(gate_path)

    def _init_torch_backend(self) -> None:
        import torch
        from app.model import (
            TraceFentanylCNN,
            TraceFentanylPosAwareCNN,
            TraceFentanylPosAwareEnsemble,
        )

        pt_path = self.model_dir / self.config["artifacts"]["pt_path"]
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
        model_type = str(ckpt.get("model_type") or self.config.get("model_type", "TraceFentanylCNN"))
        model_kwargs = ckpt.get("model_kwargs") or self.config["model_kwargs"]

        if model_type == "TraceFentanylPosAwareEnsemble":
            model = TraceFentanylPosAwareEnsemble(**model_kwargs)
        elif model_type == "TraceFentanylPosAwareCNN":
            model = TraceFentanylPosAwareCNN(**model_kwargs)
        else:
            model = TraceFentanylCNN(**model_kwargs)

        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        self._torch = torch
        self._torch_model = model
        self.backend = "torch"

    def _forward_logit(self, features: np.ndarray) -> float:
        x = np.ascontiguousarray(features[None, :, :], dtype=np.float32)  # (1, C, 1776)
        if self.backend == "onnxruntime":
            assert self._ort_session is not None and self._ort_input_name is not None
            outputs = self._ort_session.run(None, {self._ort_input_name: x})
            return float(np.asarray(outputs[0]).reshape(-1)[0])

        assert self._torch is not None and self._torch_model is not None
        with self._torch.no_grad():
            tensor = self._torch.from_numpy(x)
            logit = self._torch_model(tensor).reshape(-1)[0].item()
            return float(logit)

    def predict_from_absorbance(self, absorbance: np.ndarray) -> TraceFentanylPrediction:
        t0 = time.perf_counter()
        if self.in_channels == 3:
            features = build_posaware_features(
                absorbance,
                savgol_window=self.savgol_window,
                savgol_polyorder=self.savgol_polyorder,
            )
            features_2ch = features[:2]
        else:
            features = build_cnn_features(
                absorbance,
                savgol_window=self.savgol_window,
                savgol_polyorder=self.savgol_polyorder,
            )
            features_2ch = features

        logit = self._forward_logit(features)
        prob = _sigmoid(logit)

        ood_flagged = False
        ood_reasons: list[str] = []
        ood_metrics: dict[str, float] = {}
        if self._ood_gate is not None:
            ood_res = self._ood_gate.check(absorbance, features_2ch)
            ood_metrics = ood_res.to_metrics_dict()
            if ood_res.is_ood:
                ood_flagged = True
                ood_reasons = list(ood_res.reasons)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if self._conformal_enabled:
            in_1 = prob >= self._tau_pos
            in_0 = prob <= self._tau_neg
            c_set = ([0] if in_0 else []) + ([1] if in_1 else [])
            if ood_flagged:
                c_set = []
                c_label = "UNCERTAIN"
                above = True
            elif c_set == [1]:
                c_label = "FLAGGED"
                above = True
            elif c_set == [0]:
                c_label = "BELOW_THRESHOLD"
                above = False
            else:
                # Both {0, 1} (borderline) or empty {} (OOD) -> abstain and require test strip
                c_label = "UNCERTAIN"
                above = True
            p0 = _conformal_pvalue(self._cal_s0, prob)
            p1 = _conformal_pvalue(self._cal_s1, 1.0 - prob)
            p1_trace = _conformal_pvalue(self._cal_s1_trace, 1.0 - prob)
        else:
            above = True if ood_flagged else (prob >= self.threshold)
            c_set = [] if ood_flagged else ([1] if above else [0])
            c_label = "UNCERTAIN" if ood_flagged else ("FLAGGED" if above else "BELOW_THRESHOLD")
            p0 = 1.0 - prob
            p1 = prob
            p1_trace = prob

        if ood_flagged:
            guidance = (
                "Scan quality or out-of-distribution anomaly detected — wipe ATR crystal, "
                "re-scan, and confirm with immunoassay test strip."
            )
        else:
            guidance_key = "above_threshold" if above else "below_threshold"
            default_msg = (
                "Trace fentanyl signature flagged by 1D-CNN — confirm with immunoassay test strip."
                if above
                else "Not detected above FTIR threshold (~1-3% w/w) — confirm with immunoassay test strip."
            )
            guidance = str(self.guidance_cfg.get(guidance_key, default_msg))

        return TraceFentanylPrediction(
            probability=prob,
            logit=logit,
            threshold=self.threshold,
            above_threshold=above,
            backend=self.backend,
            inference_ms=elapsed_ms,
            guidance=guidance,
            conformal_set=c_set,
            conformal_label=c_label,
            conformal_p0=p0,
            conformal_p1=p1,
            conformal_p1_trace=p1_trace,
            conformal_tau_pos=self._tau_pos,
            conformal_tau_neg=self._tau_neg,
            conformal_guarantee=self._conformal_guarantee,
            ood_flagged=ood_flagged,
            ood_reasons=ood_reasons,
            ood_metrics=ood_metrics,
        )

    def predict_spectrum(self, spec: ProcessedSpectrum) -> TraceFentanylPrediction:
        return self.predict_from_absorbance(spec.absorbance)

    def predict_file(self, path: str | Path) -> TraceFentanylPrediction:
        spec = load_and_preprocess(path)
        return self.predict_spectrum(spec)


_DEFAULT_CLASSIFIER: TraceFentanylClassifier | None = None


def get_classifier(
    config_path: str | Path = "models/model_config.json",
) -> TraceFentanylClassifier:
    """Return a cached TraceFentanylClassifier instance for repeated CPU inference."""
    global _DEFAULT_CLASSIFIER
    if _DEFAULT_CLASSIFIER is None or _DEFAULT_CLASSIFIER.config_path != Path(config_path):
        _DEFAULT_CLASSIFIER = TraceFentanylClassifier(config_path=config_path, backend="auto")
    return _DEFAULT_CLASSIFIER


def predict_trace_fentanyl(
    spec_or_absorbance: ProcessedSpectrum | np.ndarray,
    classifier: TraceFentanylClassifier | None = None,
    config_path: str | Path = "models/model_config.json",
) -> TraceFentanylPrediction:
    """Run trace-fentanyl inference on a ProcessedSpectrum or 1D absorbance array."""
    clf = classifier if classifier is not None else get_classifier(config_path=config_path)
    if isinstance(spec_or_absorbance, ProcessedSpectrum):
        return clf.predict_spectrum(spec_or_absorbance)
    return clf.predict_from_absorbance(spec_or_absorbance)

