from __future__ import annotations

import importlib.util
import json
import socket
import statistics
from pathlib import Path

import numpy as np
import onnx
import pytest

from app.features import build_cnn_features
from app.infer import TraceFentanylClassifier
from preprocess import COMMON_GRID, DIAMOND_CO2_MASK

FORBIDDEN_SAFETY_WORDS = ("SAFE", "NEGATIVE", "CLEAN", "NO FENTANYL")


def _synthetic_absorbance(peak_cm1: float = 1655.0) -> np.ndarray:
    y = 0.7 * np.exp(-0.5 * ((COMMON_GRID - peak_cm1) / 20.0) ** 2)
    y[DIAMOND_CO2_MASK] = 0.0
    return y.astype(np.float32)


def test_feature_builder_preserves_diamond_co2_mask() -> None:
    raw = _synthetic_absorbance(1500.0)
    # Inject artificial non-zero values inside mask to verify strict re-zeroing
    raw[DIAMOND_CO2_MASK] = 5.0

    feat = build_cnn_features(raw)
    assert feat.shape == (2, len(COMMON_GRID))
    assert feat.dtype == np.float32
    assert np.all(np.isfinite(feat))
    assert np.all(feat[:, DIAMOND_CO2_MASK] == 0.0)


def test_single_spectrum_inference_offline_and_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    def _block_socket(*args, **kwargs):
        raise RuntimeError("Outbound network access is strictly prohibited in offline mode")

    monkeypatch.setattr(socket, "socket", _block_socket)

    clf = TraceFentanylClassifier(config_path="models/model_config.json", backend="auto")
    sample = _synthetic_absorbance(1635.0)

    # Warmup call
    _ = clf.predict_from_absorbance(sample)

    latencies: list[float] = []
    pred = None
    for _ in range(10):
        pred = clf.predict_from_absorbance(sample)
        latencies.append(pred.inference_ms)

    assert pred is not None
    assert 0.0 <= pred.probability <= 1.0
    assert pred.backend in ("onnxruntime", "torch")
    assert statistics.median(latencies) < 50.0

    upper_guidance = pred.guidance.upper()
    for word in FORBIDDEN_SAFETY_WORDS:
        assert word not in upper_guidance


def test_onnx_artifact_valid_and_parity() -> None:
    cfg_path = Path("models/model_config.json")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    onnx_path = cfg_path.parent / cfg["artifacts"]["onnx_path"]

    assert onnx_path.exists()
    assert onnx_path.stat().st_size < 15 * 1024 * 1024
    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)
    assert len(proto.graph.input) == 1
    assert len(proto.graph.output) == 1

    if importlib.util.find_spec("onnxruntime") is not None:
        ort_clf = TraceFentanylClassifier(config_path=cfg_path, backend="onnxruntime")
        pt_clf = TraceFentanylClassifier(config_path=cfg_path, backend="torch")
        for peak in (980.0, 1150.0, 1495.0, 1635.0, 1740.0):
            spec = _synthetic_absorbance(peak)
            p_ort = ort_clf.predict_from_absorbance(spec)
            p_pt = pt_clf.predict_from_absorbance(spec)
            assert np.allclose(p_ort.logit, p_pt.logit, atol=1e-4)
            assert np.allclose(p_ort.probability, p_pt.probability, atol=1e-4)
