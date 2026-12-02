from __future__ import annotations

import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.infer import TraceFentanylClassifier
from app.ingest import WatchFolderPoller, load_spectrum_file
from app.triage import analyze_spectrum
from preprocess import ProcessedSpectrum
from unmix import load_reference_library

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
STATIC_INDEX = APP_DIR / "static" / "index.html"
OPEN_LIB_DIR = Path(os.environ.get("FTIR_OPEN_LIB_DIR", str(ROOT_DIR / "data" / "open_library")))
MODEL_CFG_PATH = Path(os.environ.get("FTIR_MODEL_CONFIG", str(ROOT_DIR / "models" / "model_config.json")))
DEMO_SAMPLES_DIR = ROOT_DIR / "demo_samples"
BC_SPECTRA_DIR = ROOT_DIR / "data" / "bc_dataset" / "spectra"

CURATED_DEMOS: list[dict[str, str]] = [
    {
        "id": "trace_caffeine_miss",
        "label": "Trace Fentanyl Under Caffeine (Human FTIR Miss)",
        "description": (
            "Held-out BC street sample: ~95% caffeine bulk match (R²=0.986), "
            "human technician missed fentanyl, immunoassay strip positive."
        ),
        "demo_file": "trace_caffeine_miss.dx",
        "filename": "51885cadb522ab24c65af31df862d2214628b3d2269d2d1660471a76cfb99434.dx",
    },
    {
        "id": "unknown_residual",
        "label": "Unidentified Component (Residual Peaks)",
        "description": (
            "Held-out BC street sample: partial library fit (R²=0.678) with prominent "
            "unexplained residual bands requiring strips and lab follow-up."
        ),
        "demo_file": "unknown_residual.dx",
        "filename": "6d7d5f1b95bb9602e7dd45547c5a5594cedeed226f180fb7a6bf6b4c418c605b.dx",
    },
    {
        "id": "bulk_cocaine_verify",
        "label": "Bulk Cut Matched (Verify With Strip)",
        "description": (
            "Held-out BC street sample: strong Cocaine HCl match (R²=0.993) and low ML score; "
            "demonstrates strip-verification reminder without false reassurance."
        ),
        "demo_file": "bulk_cocaine_verify.dx",
        "filename": "6df8636c0a9d9560649e8d6263516f20301d747479303983bb351b1f247949b3.dx",
    },
]


def _resolve_demo_path(item: dict[str, str]) -> Path:
    demo_path = DEMO_SAMPLES_DIR / item["demo_file"]
    if demo_path.is_file():
        return demo_path
    return BC_SPECTRA_DIR / item["filename"]


@dataclass
class _RuntimeState:
    ref_names: list[str]
    fp_wn: np.ndarray
    ref_matrix: np.ndarray
    classifier: TraceFentanylClassifier
    poller: WatchFolderPoller


_state: _RuntimeState | None = None


def _run_analysis(spec: ProcessedSpectrum, source_tag: str) -> dict:
    assert _state is not None
    report = analyze_spectrum(
        spec,
        _state.ref_names,
        _state.fp_wn,
        _state.ref_matrix,
        classifier=_state.classifier,
    ).to_dict()
    report["source"] = source_tag
    return report


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _state
    ref_names, fp_wn, ref_matrix = load_reference_library(OPEN_LIB_DIR)
    classifier = TraceFentanylClassifier(config_path=MODEL_CFG_PATH, backend="auto")
    watch_dir = os.environ.get("FTIR_WATCH_DIR")
    poller = WatchFolderPoller(
        analyzer_fn=_run_analysis,
        watch_dir=watch_dir,
        poll_interval=1.0,
    )
    _state = _RuntimeState(
        ref_names=ref_names,
        fp_wn=fp_wn,
        ref_matrix=ref_matrix,
        classifier=classifier,
        poller=poller,
    )
    poller.start()
    try:
        yield
    finally:
        poller.stop()
        _state = None


app = FastAPI(
    title="Open Offline ATR-FTIR Drug-Checking Triage Sidecar",
    version="0.2.0",
    lifespan=lifespan,
)


def _require_state() -> _RuntimeState:
    if _state is None:
        raise HTTPException(status_code=503, detail="Sidecar runtime not initialized")
    return _state


class WatchConfigRequest(BaseModel):
    watch_dir: str | None = None


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_INDEX, media_type="text/html; charset=utf-8")


@app.get("/api/health")
async def health() -> dict:
    st = _require_state()
    return {
        "status": "ok",
        "offline_mode": True,
        "ephemeral_ram_only": True,
        "reference_count": len(st.ref_names),
        "ml_backend": st.classifier.backend,
        "ml_threshold": st.classifier.threshold,
        "watch_folder": st.poller.status(),
    }


@app.post("/api/analyze")
async def analyze_upload(file: UploadFile = File(...)) -> dict:
    _require_state()
    filename = file.filename or "upload.dx"
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    try:
        spec = load_spectrum_file(raw_bytes, filename=filename)
        return _run_analysis(spec, f"upload:{Path(filename).name}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse spectrum '{filename}': {exc}") from exc


@app.get("/api/demos")
async def list_demos() -> dict:
    available = []
    for item in CURATED_DEMOS:
        path = _resolve_demo_path(item)
        if path.is_file():
            available.append(
                {
                    "id": item["id"],
                    "label": item["label"],
                    "description": item["description"],
                }
            )
    return {"demos": available}


@app.post("/api/demo/{demo_id}")
async def run_demo(demo_id: str) -> dict:
    _require_state()
    entry = next((d for d in CURATED_DEMOS if d["id"] == demo_id), None)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Unknown demo id: {demo_id}")
    path = _resolve_demo_path(entry)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Demo spectrum missing on disk: {path.name}")

    raw_bytes = path.read_bytes()
    spec = load_spectrum_file(raw_bytes, filename=path.name)
    report = _run_analysis(spec, f"demo:{demo_id}")
    report["demo_context"] = {
        "id": entry["id"],
        "label": entry["label"],
        "description": entry["description"],
    }
    return report


@app.get("/api/watch/status")
async def watch_status(since_event_id: int | None = Query(default=None)) -> dict:
    st = _require_state()
    status = st.poller.status()
    event_id, latest_report = st.poller.latest()
    include_report = latest_report is not None and (
        since_event_id is None or event_id > since_event_id
    )
    return {
        **status,
        "latest_report": latest_report if include_report else None,
        "recent": st.poller.recent_summaries(),
    }


@app.get("/api/watch/event/{event_id}")
async def watch_event(event_id: int) -> dict:
    st = _require_state()
    report = st.poller.get_event(event_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Watch event {event_id} not in RAM")
    return report


@app.post("/api/watch/clear")
async def watch_clear() -> dict:
    st = _require_state()
    st.poller.clear_history()
    return {
        "cleared": True,
        **st.poller.status(),
        "recent": [],
    }


@app.post("/api/watch/config")
async def watch_config(body: WatchConfigRequest) -> dict:
    st = _require_state()
    try:
        return st.poller.set_watch_dir(body.watch_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8765, log_level="info")
