from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app

REPO_ROOT = Path(__file__).resolve().parent.parent
IGNORED_DIRS = {".git", ".venv", ".pytest_cache", "__pycache__"}
REAL_BC_SAMPLE = REPO_ROOT / "demo_samples" / "trace_caffeine_miss.dx"


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {}
    if not root.exists():
        return snap
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
        for fname in sorted(filenames):
            if fname.endswith(".pyc"):
                continue
            fpath = Path(dirpath) / fname
            st = fpath.stat()
            snap[str(fpath.relative_to(root))] = (st.st_size, st.st_mtime_ns)
    return snap


def _synthetic_jdx_bytes() -> bytes:
    wn = np.linspace(450.0, 4000.0, 400)
    abs_y = 0.75 * np.exp(-0.5 * ((wn - 1655.0) / 22.0) ** 2)
    lines = [
        "##TITLE=ephemeral_test",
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
    return "\n".join(lines).encode("utf-8")


def test_fastapi_analyze_writes_zero_files_to_disk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    isolated_tmp = tmp_path / "ephemeral_tmp"
    isolated_tmp.mkdir()
    for var in ("TMP", "TEMP", "TMPDIR"):
        monkeypatch.setenv(var, str(isolated_tmp))
    monkeypatch.setattr(tempfile, "tempdir", str(isolated_tmp))

    with TestClient(app) as client:
        # Take snapshots after TestClient startup so module imports/__pycache__ are settled
        repo_before = _snapshot_tree(REPO_ROOT)
        tmp_before = _snapshot_tree(isolated_tmp)

        res1 = client.post(
            "/api/analyze",
            files={"file": ("synthetic_ephemeral.jdx", _synthetic_jdx_bytes(), "application/octet-stream")},
        )
        assert res1.status_code == 200

        if REAL_BC_SAMPLE.is_file():
            res2 = client.post(
                "/api/analyze",
                files={"file": (REAL_BC_SAMPLE.name, REAL_BC_SAMPLE.read_bytes(), "application/octet-stream")},
            )
            assert res2.status_code == 200

        repo_after = _snapshot_tree(REPO_ROOT)
        tmp_after = _snapshot_tree(isolated_tmp)

    assert repo_after == repo_before, "Endpoint wrote or modified files inside repository"
    assert tmp_after == tmp_before, "Endpoint wrote temporary files to disk"
