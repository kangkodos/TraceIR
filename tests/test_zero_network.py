import socket
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from preprocess import COMMON_GRID, load_and_preprocess
from unmix import load_reference_library, unmix_spectrum


def _write_synthetic_jdx(path: Path, peak_cm1: float) -> None:
    wn = np.linspace(450.0, 4000.0, 400)
    abs_y = 0.8 * np.exp(-0.5 * ((wn - peak_cm1) / 25.0) ** 2)
    trans_pct = 100.0 * (10.0 ** (-abs_y))
    lines = [
        f"##TITLE={path.stem}",
        "##JCAMP-DX=4.24",
        "##DATA TYPE=INFRARED SPECTRUM",
        "##XUNITS=1/CM",
        "##YUNITS=TRANSMITTANCE",
        "##XFACTOR=1.0",
        "##YFACTOR=1.0",
        f"##FIRSTX={wn[0]:.2f}",
        f"##LASTX={wn[-1]:.2f}",
        f"##NPOINTS={len(wn)}",
        "##XYDATA=(X++(Y..Y))",
    ]
    for x_val, y_val in zip(wn, trans_pct):
        lines.append(f"{x_val:.2f} {y_val:.4f}")
    lines.append("##END=")
    path.write_text("\n".join(lines), encoding="utf-8")


def test_pipeline_makes_zero_network_calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def _block_socket(*args, **kwargs):
        raise RuntimeError("Outbound network access is strictly prohibited in offline mode")

    monkeypatch.setattr(socket, "socket", _block_socket)

    ref_dir = tmp_path / "refs"
    ref_dir.mkdir()
    _write_synthetic_jdx(ref_dir / "caffeine.jdx", 1655.0)
    _write_synthetic_jdx(ref_dir / "mannitol.jdx", 1080.0)

    sample_path = tmp_path / "mixture.jdx"
    _write_synthetic_jdx(sample_path, 1655.0)

    ref_names, fp_wn, ref_matrix = load_reference_library(ref_dir)
    sample = load_and_preprocess(sample_path)
    result = unmix_spectrum(sample, ref_names, fp_wn, ref_matrix)

    assert result.r2_fingerprint > 0.95
    assert result.components[0][0] == "caffeine"


def test_fastapi_e2e_zero_network_calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sample_path = tmp_path / "e2e_mixture.jdx"
    _write_synthetic_jdx(sample_path, 1655.0)
    payload = sample_path.read_bytes()

    orig_socket = socket.socket

    class _BlockedSocketMeta(type):
        def __instancecheck__(cls, instance: object) -> bool:
            return isinstance(instance, orig_socket)

    class _BlockedSocket(metaclass=_BlockedSocketMeta):
        def __new__(cls, *args, **kwargs):
            raise RuntimeError("Outbound network access is strictly prohibited in offline mode")

    def _block_net(*args, **kwargs):
        raise RuntimeError("Outbound network access is strictly prohibited in offline mode")

    with TestClient(app) as client:
        monkeypatch.setattr(socket, "socket", _BlockedSocket)
        monkeypatch.setattr(socket, "create_connection", _block_net)
        monkeypatch.setattr(socket, "getaddrinfo", _block_net)
        try:
            res = client.post(
                "/api/analyze",
                files={"file": (sample_path.name, payload, "application/octet-stream")},
            )
        finally:
            monkeypatch.undo()

    assert res.status_code == 200
    body = res.json()
    assert body["status"] in (
        "TRACE_ACTIVE_FLAGGED",
        "CONFORMAL_UNCERTAIN",
        "UNIDENTIFIED_COMPONENT",
        "BULK_MATCHED_VERIFY",
    )
    assert body["ml_signal_tier"] in (
        "Trace Fentanyl Signal Flagged",
        "Uncertain — Verify with Test Strip",
        "Scan Quality / OOD — Verify with Test Strip",
        "Not Detected Above FTIR Threshold",
    )
    assert len(body["plot"]["wavenumbers"]) == len(COMMON_GRID)
    assert len(body["client_talking_points"]) >= 3


def test_static_assets_zero_external_urls() -> None:
    static_dir = Path("app/static")
    asset_files = sorted(
        p for p in static_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".html", ".js", ".css"}
    )
    assert asset_files, "Expected static UI assets under app/static/"
    for asset in asset_files:
        lower = asset.read_text(encoding="utf-8").lower()
        assert "http://" not in lower, f"External http:// URL found in {asset}"
        assert "https://" not in lower, f"External https:// URL found in {asset}"
        assert "//cdn" not in lower, f"External CDN URL found in {asset}"

