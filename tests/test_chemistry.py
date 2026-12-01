from __future__ import annotations

import statistics
from pathlib import Path

import numpy as np

from app.features import build_cnn_features
from app.infer import predict_trace_fentanyl
from preprocess import COMMON_GRID, DIAMOND_CO2_MASK, ProcessedSpectrum, convert_to_absorbance, load_and_preprocess
from unmix import unmix_spectrum


def test_transmittance_to_absorbance_accuracy() -> None:
    pct_t = np.array([100.0, 10.0, 1.0], dtype=np.float64)
    abs_from_pct, conv_pct = convert_to_absorbance(pct_t, "TRANSMITTANCE")
    assert conv_pct is True
    assert np.allclose(abs_from_pct, [0.0, 1.0, 2.0], atol=1e-6)

    frac_t = np.array([1.0, 0.1, 0.01], dtype=np.float64)
    abs_from_frac, conv_frac = convert_to_absorbance(frac_t, "%T")
    assert conv_frac is True
    assert np.allclose(abs_from_frac, [0.0, 1.0, 2.0], atol=1e-6)

    raw_abs = np.array([0.05, 0.42, 1.15], dtype=np.float64)
    passthrough, conv_abs = convert_to_absorbance(raw_abs, "ABSORBANCE")
    assert conv_abs is False
    assert np.allclose(passthrough, raw_abs, atol=1e-9)


def test_diamond_atr_co2_mask_zeroed(tmp_path: Path) -> None:
    wn = np.linspace(450.0, 4000.0, 600)
    # Inject a huge diamond/CO2 artifact at 2150 cm^-1 plus a real peak at 1655 cm^-1
    abs_y = (
        0.7 * np.exp(-0.5 * ((wn - 1655.0) / 20.0) ** 2)
        + 1.8 * np.exp(-0.5 * ((wn - 2150.0) / 35.0) ** 2)
    )
    lines = [
        "##TITLE=diamond_mask_test",
        "##JCAMP-DX=4.24",
        "##DATA TYPE=INFRARED SPECTRUM",
        "##XUNITS=1/CM",
        "##YUNITS=ABSORBANCE",
        "##XFACTOR=1.0",
        "##YFACTOR=1.0",
        f"##FIRSTX={wn[0]:.2f}",
        f"##LASTX={wn[-1]:.2f}",
        f"##NPOINTS={len(wn)}",
        "##XYDATA=(X++(Y..Y))",
        *[f"{x:.2f} {y:.5f}" for x, y in zip(wn, abs_y)],
        "##END=",
    ]
    jdx_path = tmp_path / "masked.jdx"
    jdx_path.write_text("\n".join(lines), encoding="utf-8")

    spec = load_and_preprocess(jdx_path)
    assert spec.absorbance.shape == (len(COMMON_GRID),)
    assert np.all(spec.absorbance[DIAMOND_CO2_MASK] == 0.0)
    assert float(spec.absorbance[~DIAMOND_CO2_MASK].max()) > 0.4

    feats = build_cnn_features(spec.absorbance)
    assert feats.shape == (2, len(COMMON_GRID))
    assert np.all(feats[:, DIAMOND_CO2_MASK] == 0.0)


def test_nnls_recovers_two_component_mixture() -> None:
    fp_mask = (COMMON_GRID >= 600.0) & (COMMON_GRID <= 1800.0)
    fp_wn = COMMON_GRID[fp_mask]

    comp_a_fp = np.exp(-0.5 * ((fp_wn - 1655.0) / 18.0) ** 2)
    comp_a_fp /= np.linalg.norm(comp_a_fp)
    comp_b_fp = np.exp(-0.5 * ((fp_wn - 1080.0) / 18.0) ** 2)
    comp_b_fp /= np.linalg.norm(comp_b_fp)

    ref_matrix = np.column_stack([comp_a_fp, comp_b_fp])
    ref_names = ["comp_a", "comp_b"]

    mix_abs = np.zeros_like(COMMON_GRID, dtype=np.float64)
    mix_abs[fp_mask] = 0.70 * comp_a_fp + 0.30 * comp_b_fp
    sample = ProcessedSpectrum("mix_ab", COMMON_GRID, mix_abs, "ABSORBANCE", 450.0, 4000.0, False)

    res = unmix_spectrum(sample, ref_names, fp_wn, ref_matrix)
    assert res.r2_fingerprint > 0.99
    assert len(res.components) == 2
    assert res.components[0][0] == "comp_a"
    assert res.components[1][0] == "comp_b"
    assert abs(res.components[0][1] - 0.70) < 0.02
    assert abs(res.components[1][1] - 0.30) < 0.02
    assert res.anomaly_flag is False


def test_infer_output_range_and_cpu_latency() -> None:
    sample = (0.7 * np.exp(-0.5 * ((COMMON_GRID - 1635.0) / 20.0) ** 2)).astype(np.float32)
    sample[DIAMOND_CO2_MASK] = 0.0

    _ = predict_trace_fentanyl(sample)  # warmup
    latencies: list[float] = []
    for _ in range(10):
        pred = predict_trace_fentanyl(sample)
        assert 0.0 <= pred.probability <= 1.0
        assert np.isfinite(pred.logit)
        assert pred.backend in {"onnxruntime", "torch"}
        latencies.append(pred.inference_ms)

    assert statistics.median(latencies) < 50.0
