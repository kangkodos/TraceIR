from __future__ import annotations

import json
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import brukeropus
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.ingest import WatchFolderPoller, load_spectrum_file
from app.main import app
from app.triage import analyze_spectrum, compute_normalized_risk_gauge
from preprocess import COMMON_GRID
from unmix import load_reference_library

FORBIDDEN_SAFETY_WORDS = ("SAFE", "NEGATIVE", "CLEAN", "NO FENTANYL")
REAL_TRACE_SAMPLE = Path("demo_samples/trace_caffeine_miss.dx")


def _assert_no_forbidden_words(text: str) -> None:
    upper = text.upper()
    for word in FORBIDDEN_SAFETY_WORDS:
        assert word not in upper, f"Forbidden safety word {word!r} found in output"


def test_health_and_root_html_zero_cdn_and_safe_copy() -> None:
    with TestClient(app) as client:
        root_res = client.get("/")
        assert root_res.status_code == 200
        html = root_res.text
        lower_html = html.lower()
        assert "http://" not in lower_html
        assert "https://" not in lower_html
        assert "//cdn" not in lower_html
        assert "Model Diagnostics" in html
        assert "<details" in html
        _assert_no_forbidden_words(html)

        health_res = client.get("/api/health")
        assert health_res.status_code == 200
        health = health_res.json()
        assert health["status"] == "ok"
        assert health["offline_mode"] is True
        assert health["ephemeral_ram_only"] is True
        assert health["reference_count"] >= 20


def test_analyze_real_bc_sample_via_upload() -> None:
    assert REAL_TRACE_SAMPLE.is_file(), f"Missing BC sample {REAL_TRACE_SAMPLE}"

    with TestClient(app) as client:
        payload = REAL_TRACE_SAMPLE.read_bytes()
        res = client.post(
            "/api/analyze",
            files={"file": (REAL_TRACE_SAMPLE.name, payload, "application/octet-stream")},
        )

    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "TRACE_ACTIVE_FLAGGED"
    assert body["ml_above_threshold"] is True
    assert body["ml_signal_tier"] == "Trace Fentanyl Signal Flagged"
    assert body["ml_risk_gauge_pct"] >= 50.0
    assert isinstance(body["ml_logit"], float)
    assert f"{body['ml_probability']:.1%}" not in body["summary"]
    assert f"{body['ml_threshold']:.1%}" not in body["summary"]
    assert len(body["plot"]["wavenumbers"]) == len(COMMON_GRID)
    assert len(body["plot"]["observed"]) == len(COMMON_GRID)
    assert len(body["client_talking_points"]) in (3, 4)

    anon = body["anonymized_summary"]
    assert "observed" not in anon
    assert "wavenumbers" not in anon
    assert REAL_TRACE_SAMPLE.name not in json.dumps(anon)
    _assert_no_forbidden_words(json.dumps(body))


def test_direct_ingest_and_triage_zero_network(monkeypatch: pytest.MonkeyPatch) -> None:
    assert REAL_TRACE_SAMPLE.is_file(), f"Missing BC sample {REAL_TRACE_SAMPLE}"

    def _block_socket(*args, **kwargs):
        raise RuntimeError("Outbound network access is strictly prohibited in offline mode")

    monkeypatch.setattr(socket, "socket", _block_socket)

    ref_names, fp_wn, ref_matrix = load_reference_library("data/open_library")
    spec = load_spectrum_file(REAL_TRACE_SAMPLE.read_bytes(), filename=REAL_TRACE_SAMPLE.name)
    report = analyze_spectrum(spec, ref_names, fp_wn, ref_matrix).to_dict()
    assert report["status"] == "TRACE_ACTIVE_FLAGGED"
    assert report["ml_signal_tier"] == "Trace Fentanyl Signal Flagged"


def test_normalized_risk_gauge_piecewise_mapping() -> None:
    thr = 0.0585
    assert compute_normalized_risk_gauge(0.0, thr) == 0.0
    assert compute_normalized_risk_gauge(thr, thr) == 50.0
    assert compute_normalized_risk_gauge(1.0, thr) == 100.0
    assert 0.0 < compute_normalized_risk_gauge(0.03, thr) < 50.0
    assert 50.0 < compute_normalized_risk_gauge(0.07, thr) < 100.0


def test_three_demo_triage_statuses_and_safety_language() -> None:
    expected = {
        "trace_caffeine_miss": ("TRACE_ACTIVE_FLAGGED", "Trace Fentanyl Signal Flagged"),
        "unknown_residual": ("UNIDENTIFIED_COMPONENT", "Not Detected Above FTIR Threshold"),
        "bulk_cocaine_verify": ("BULK_MATCHED_VERIFY", "Not Detected Above FTIR Threshold"),
    }
    with TestClient(app) as client:
        demos_res = client.get("/api/demos")
        assert demos_res.status_code == 200
        demo_ids = {d["id"] for d in demos_res.json()["demos"]}
        assert set(expected).issubset(demo_ids)

        for demo_id, (expected_status, expected_tier) in expected.items():
            res = client.post(f"/api/demo/{demo_id}")
            assert res.status_code == 200
            report = res.json()
            assert report["status"] == expected_status
            assert report["ml_signal_tier"] == expected_tier
            assert 3 <= len(report["client_talking_points"]) <= 4
            _assert_no_forbidden_words(json.dumps(report))


def test_bruker_opus_ingestion_path(monkeypatch: pytest.MonkeyPatch) -> None:
    wn = np.linspace(400.0, 4000.0, 900)
    abs_y = 0.65 * np.exp(-0.5 * ((wn - 1655.0) / 22.0) ** 2)
    stub_opus = SimpleNamespace(
        ab=SimpleNamespace(x=wn, y=abs_y),
        data_keys=["ab"],
    )
    monkeypatch.setattr(brukeropus, "read_opus", lambda _raw: stub_opus)

    spec = load_spectrum_file(b"stub_opus_bytes", filename="clinic_scan.0")
    assert spec.name == "clinic_scan"
    assert spec.absorbance.shape == (len(COMMON_GRID),)
    assert spec.converted_from_transmittance is False
    assert float(spec.absorbance.max()) > 0.3


def test_watch_folder_poller_detects_new_file_in_ram(tmp_path: Path) -> None:
    wn = np.linspace(450.0, 4000.0, 300)
    abs_y = 0.7 * np.exp(-0.5 * ((wn - 1655.0) / 25.0) ** 2)
    lines = [
        "##TITLE=watch_test",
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
        *[f"{x:.2f} {y:.4f}" for x, y in zip(wn, abs_y)],
        "##END=",
    ]

    poller = WatchFolderPoller(
        analyzer_fn=lambda spec, src: {"name": spec.name, "source": src},
        watch_dir=tmp_path,
        poll_interval=0.2,
    )
    poller.start()
    try:
        assert poller.latest() == (0, None)
        dropped = tmp_path / "new_scan.dx"
        dropped.write_text("\n".join(lines), encoding="utf-8")
        deadline = time.time() + 3.0
        event_id, latest = poller.latest()
        while event_id == 0 and time.time() < deadline:
            time.sleep(0.05)
            event_id, latest = poller.latest()
        assert event_id == 1
        assert latest == {"name": "new_scan", "source": "watch:new_scan.dx"}
        assert sorted(p.name for p in tmp_path.iterdir()) == ["new_scan.dx"]
    finally:
        poller.stop()


def test_watch_folder_ram_history_and_clear_endpoints(tmp_path: Path) -> None:
    wn = np.linspace(450.0, 4000.0, 300)

    def _make_jdx(peak: float) -> str:
        abs_y = 0.75 * np.exp(-0.5 * ((wn - peak) / 22.0) ** 2)
        lines = [
            "##TITLE=watch_hist",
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
            *[f"{x:.2f} {y:.4f}" for x, y in zip(wn, abs_y)],
            "##END=",
        ]
        return "\n".join(lines)

    with TestClient(app) as client:
        cfg_res = client.post("/api/watch/config", json={"watch_dir": str(tmp_path)})
        assert cfg_res.status_code == 200

        (tmp_path / "scan_one.dx").write_text(_make_jdx(1655.0), encoding="utf-8")
        deadline = time.time() + 4.0
        st1 = client.get("/api/watch/status").json()
        while st1["event_id"] < 1 and time.time() < deadline:
            time.sleep(0.1)
            st1 = client.get("/api/watch/status").json()
        assert st1["event_id"] >= 1
        ev1 = st1["recent"][0]["event_id"]

        (tmp_path / "scan_two.dx").write_text(_make_jdx(1080.0), encoding="utf-8")
        deadline = time.time() + 4.0
        st2 = client.get("/api/watch/status").json()
        while len(st2["recent"]) < 2 and time.time() < deadline:
            time.sleep(0.1)
            st2 = client.get("/api/watch/status").json()

        assert len(st2["recent"]) == 2
        assert st2["recent"][0]["filename"] == "scan_two.dx"
        assert st2["recent"][1]["filename"] == "scan_one.dx"
        ev2 = st2["recent"][0]["event_id"]

        # Clicking a demo sample must NOT lose watch-folder scans in server RAM
        demo_res = client.post("/api/demo/trace_caffeine_miss")
        assert demo_res.status_code == 200

        r1 = client.get(f"/api/watch/event/{ev1}")
        r2 = client.get(f"/api/watch/event/{ev2}")
        assert r1.status_code == 200 and r1.json()["source"] == "watch:scan_one.dx"
        assert r2.status_code == 200 and r2.json()["source"] == "watch:scan_two.dx"

        # Clear RAM empties memory without touching files on disk
        clr_res = client.post("/api/watch/clear")
        assert clr_res.status_code == 200
        assert clr_res.json()["recent"] == []
        assert client.get(f"/api/watch/event/{ev1}").status_code == 404
        assert sorted(p.name for p in tmp_path.iterdir()) == ["scan_one.dx", "scan_two.dx"]

        client.post("/api/watch/config", json={"watch_dir": None})

