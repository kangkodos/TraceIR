from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from app.features import build_cnn_features
from preprocess import ProcessedSpectrum, load_and_preprocess


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass
class TraceFentanylPrediction:
    probability: float
    logit: float
    threshold: float
    above_threshold: bool
    backend: str
    inference_ms: float
    guidance: str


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
        self.guidance_cfg = self.config.get("guidance", {})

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

    def _init_torch_backend(self) -> None:
        import torch
        from app.model import TraceFentanylCNN

        pt_path = self.model_dir / self.config["artifacts"]["pt_path"]
        ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
        model_kwargs = ckpt.get("model_kwargs") or self.config["model_kwargs"]
        model = TraceFentanylCNN(**model_kwargs)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        self._torch = torch
        self._torch_model = model
        self.backend = "torch"

    def _forward_logit(self, features: np.ndarray) -> float:
        x = np.ascontiguousarray(features[None, :, :], dtype=np.float32)  # (1, 2, 1776)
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
        features = build_cnn_features(
            absorbance,
            savgol_window=self.savgol_window,
            savgol_polyorder=self.savgol_polyorder,
        )
        logit = self._forward_logit(features)
        prob = _sigmoid(logit)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        above = prob >= self.threshold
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

