from __future__ import annotations

import importlib
import io
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

import brukeropus
import jcamp
import numpy as np

from preprocess import (
    COMMON_GRID,
    DIAMOND_CO2_MASK,
    ProcessedSpectrum,
    asls_baseline,
    convert_to_absorbance,
    load_and_preprocess,
)

JCAMP_EXTENSIONS = {".jdx", ".dx"}
OPUS_EXT_RE = re.compile(r"^\.\d+$")


def is_supported_spectrum_filename(filename: str) -> bool:
    suffix = Path(filename).suffix.lower()
    return suffix in JCAMP_EXTENSIONS or bool(OPUS_EXT_RE.match(suffix))


def _read_jcamp_bytes(raw_bytes: bytes) -> dict:
    """Version-safe in-memory JCAMP-DX parser (zero disk writes)."""
    modules = [jcamp]
    try:
        modules.append(importlib.import_module("jcamp.jcamp"))
    except ModuleNotFoundError:
        pass

    for mod in modules:
        for attr in ("jcamp_read", "read"):
            reader = getattr(mod, attr, None)
            if callable(reader):
                try:
                    return reader(io.BytesIO(raw_bytes))
                except TypeError:
                    return reader(io.StringIO(raw_bytes.decode("utf-8", errors="replace")))

    public_attrs = [a for a in dir(jcamp) if not a.startswith("_")]
    raise RuntimeError(
        f"No in-memory JCAMP reader found in jcamp module. Available attributes: {public_attrs}"
    )


def _read_opus_from_bytes(raw_bytes: bytes, name: str):
    """Parse Bruker OPUS bytes strictly in RAM using brukeropus internals or patched read_opus."""
    if raw_bytes.startswith(b"\n\n\xfe\xfe"):
        from brukeropus.file.file import FileDirectory, OPUSFile

        opus = OPUSFile.__new__(OPUSFile)
        opus.filepath = name
        opus.name = Path(name).name
        opus.is_opus = True
        opus.data_keys = []
        opus.series_keys = []
        opus.all_data_keys = []
        opus.reports = []
        opus.unknown_blocks = []
        opus.unmatched_data_blocks = []
        opus.unmatched_data_status_blocks = []
        opus.directory = FileDirectory(raw_bytes, debug=False)
        opus._init_directory()
        opus._init_params("rf_params", "is_rf_param")
        opus._init_params("params", "is_sm_param")
        opus._init_data()
        opus._init_reports()
        opus._init_history()
        opus.unknown_blocks = list(opus.directory.blocks)
        opus._remove_blocks(opus.unknown_blocks, "unknown_blocks")
        opus.parse_error_blocks = list(opus.directory.parse_error_blocks)
        opus._remove_blocks(opus.parse_error_blocks, "parse_error_blocks")
        return opus

    # Allow monkeypatched brukeropus.read_opus in tests, otherwise reject invalid header
    try:
        return brukeropus.read_opus(raw_bytes)  # type: ignore[arg-type]
    except (FileNotFoundError, TypeError, OSError) as exc:
        raise ValueError(f"Invalid Bruker OPUS file '{name}': missing OPUS magic header") from exc


def _extract_opus_xy(opus) -> tuple[np.ndarray, np.ndarray, str]:
    """Extract absorbance ('ab') or transmittance ('tr') spectrum from an OPUSFile object."""
    candidates: list[tuple[str, str]] = [("ab", "ABSORBANCE"), ("tr", "TRANSMITTANCE")]
    for key in getattr(opus, "data_keys", []) or []:
        k_low = str(key).lower()
        if k_low.startswith("ab"):
            candidates.append((str(key), "ABSORBANCE"))
        elif k_low.startswith("tr"):
            candidates.append((str(key), "TRANSMITTANCE"))

    seen: set[str] = set()
    for attr, yunits in candidates:
        if attr in seen:
            continue
        seen.add(attr)
        block = getattr(opus, attr, None)
        if block is not None and hasattr(block, "x") and hasattr(block, "y"):
            x = np.asarray(block.x, dtype=np.float64)
            y = np.asarray(block.y, dtype=np.float64)
            if x.size >= 10 and y.size == x.size:
                return x, y, yunits

    raise ValueError(
        f"No absorbance ('ab') or transmittance ('tr') block found in OPUS file "
        f"(available keys: {getattr(opus, 'data_keys', [])})"
    )


def _preprocess_xy(
    name: str,
    x: np.ndarray,
    y: np.ndarray,
    yunits: str,
    grid: np.ndarray = COMMON_GRID,
) -> ProcessedSpectrum:
    """Shared Beer-Lambert preprocessing pipeline matching preprocess.py."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.size < 10 or x.size != y.size:
        raise ValueError(f"Invalid spectral arrays for '{name}': x={x.shape}, y={y.shape}")

    order = np.argsort(x)
    x, y = x[order], y[order]

    y_abs, converted = convert_to_absorbance(y, yunits)
    y_interp = np.interp(grid, x, y_abs, left=y_abs[0], right=y_abs[-1])

    baseline = asls_baseline(y_interp)
    y_corr = np.clip(y_interp - baseline, 0.0, None)

    if len(grid) == len(COMMON_GRID):
        y_corr[DIAMOND_CO2_MASK] = 0.0

    return ProcessedSpectrum(
        name=name,
        wavenumbers=grid,
        absorbance=y_corr,
        raw_yunits=yunits,
        raw_xmin=float(x.min()),
        raw_xmax=float(x.max()),
        converted_from_transmittance=converted,
    )


def load_spectrum_file(
    path_or_bytes: str | Path | bytes | bytearray,
    filename: str | None = None,
    grid: np.ndarray = COMMON_GRID,
) -> ProcessedSpectrum:
    """
    Unified passive spectrum loader supporting JCAMP-DX (.jdx/.dx) and Bruker OPUS (.0/.1)
    from either a local file path or in-memory bytes (zero disk writes).
    """
    is_bytes = isinstance(path_or_bytes, (bytes, bytearray))
    if is_bytes:
        if not filename:
            raise ValueError("filename must be provided when loading spectrum from bytes")
        name_path = Path(filename)
        raw_bytes = bytes(path_or_bytes)
        if not raw_bytes:
            raise ValueError(f"Empty spectrum payload for '{filename}'")
    else:
        name_path = Path(path_or_bytes)
        if filename is not None:
            suffix = Path(filename).suffix.lower()
        else:
            suffix = name_path.suffix.lower()
        if not name_path.is_file():
            raise FileNotFoundError(f"Spectrum file not found: {name_path}")

    suffix = Path(filename).suffix.lower() if filename else name_path.suffix.lower()
    stem = Path(filename).stem if filename else name_path.stem

    if suffix in JCAMP_EXTENSIONS:
        if is_bytes:
            data = _read_jcamp_bytes(bytes(path_or_bytes))
            x = np.asarray(data["x"], dtype=np.float64)
            y = np.asarray(data["y"], dtype=np.float64)
            yunits = str(data.get("yunits", "UNKNOWN"))
            return _preprocess_xy(stem, x, y, yunits, grid=grid)
        return load_and_preprocess(Path(path_or_bytes), grid=grid)

    if OPUS_EXT_RE.match(suffix):
        if is_bytes:
            opus = _read_opus_from_bytes(bytes(path_or_bytes), filename or stem)
        else:
            opus = brukeropus.read_opus(str(path_or_bytes))
        x, y, yunits = _extract_opus_xy(opus)
        return _preprocess_xy(stem, x, y, yunits, grid=grid)

    raise ValueError(
        f"Unsupported file extension '{suffix}'. Expected .jdx, .dx, or Bruker OPUS (.0, .1, ...)."
    )


class WatchFolderPoller:
    """
    Lightweight RAM-only background poller watching a local folder for newly exported
    .jdx/.dx/.0 spectra (e.g., from Bruker OPUS) without copying or persisting anything to disk.
    """

    def __init__(
        self,
        analyzer_fn: Callable[[ProcessedSpectrum, str], dict],
        watch_dir: str | Path | None = None,
        poll_interval: float = 1.0,
        max_history: int = 8,
    ) -> None:
        self._analyzer_fn = analyzer_fn
        self._poll_interval = float(poll_interval)
        self._lock = threading.Lock()
        self._poll_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._watch_dir: Path | None = Path(watch_dir) if watch_dir else None
        self._seen: dict[str, tuple[int, int]] = {}
        self._event_id: int = 0
        self._latest_report: dict | None = None
        self._history: deque[dict] = deque(maxlen=max_history)
        self._last_error: str | None = None

        if self._watch_dir is not None and self._watch_dir.is_dir():
            self._seen = self._snapshot_dir(self._watch_dir)

    @staticmethod
    def _snapshot_dir(directory: Path) -> dict[str, tuple[int, int]]:
        snap: dict[str, tuple[int, int]] = {}
        for entry in directory.iterdir():
            if entry.is_file() and is_supported_spectrum_filename(entry.name):
                try:
                    st = entry.stat()
                    snap[str(entry)] = (st.st_mtime_ns, st.st_size)
                except OSError:
                    continue
        return snap

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop, name="ftir-watch-poller", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def set_watch_dir(self, watch_dir: str | Path | None) -> dict:
        with self._lock:
            if watch_dir is None or str(watch_dir).strip() == "":
                self._watch_dir = None
                self._seen = {}
                self._last_error = None
            else:
                target = Path(watch_dir).expanduser().resolve()
                if not target.is_dir():
                    raise FileNotFoundError(f"Watch folder does not exist: {target}")
                self._watch_dir = target
                self._seen = self._snapshot_dir(target)
                self._last_error = None
        return self.status()

    def poll_once(self) -> bool:
        """Scan watch folder once; return True if a new/updated spectrum was processed."""
        with self._poll_lock:
            return self._poll_once_locked()

    def _poll_once_locked(self) -> bool:
        with self._lock:
            watch_dir = self._watch_dir
            seen_snapshot = dict(self._seen)

        if watch_dir is None or not watch_dir.is_dir():
            return False

        candidates: list[tuple[Path, tuple[int, int]]] = []
        for entry in sorted(watch_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_file() or not is_supported_spectrum_filename(entry.name):
                continue
            try:
                st = entry.stat()
            except OSError:
                continue
            sig = (st.st_mtime_ns, st.st_size)
            if sig[1] > 0 and seen_snapshot.get(str(entry)) != sig:
                candidates.append((entry, sig))

        if not candidates:
            return False

        # Process the newest dropped/updated file
        target_path, sig = max(candidates, key=lambda item: item[1][0])
        try:
            # Brief size stability check so partially written OPUS exports aren't read mid-flush
            time.sleep(0.05)
            st2 = target_path.stat()
            if st2.st_size != sig[1]:
                return False

            raw_bytes = target_path.read_bytes()
            spec = load_spectrum_file(raw_bytes, filename=target_path.name)
            report = self._analyzer_fn(spec, f"watch:{target_path.name}")

            with self._lock:
                self._seen[str(target_path)] = sig
                self._event_id += 1
                self._latest_report = report
                self._history.appendleft(
                    {
                        "event_id": self._event_id,
                        "filename": target_path.name,
                        "status": report.get("status", "UNKNOWN"),
                        "received_at": time.strftime("%H:%M:%S"),
                        "report": report,
                    }
                )
                self._last_error = None
            return True
        except Exception as exc:
            with self._lock:
                self._seen[str(target_path)] = sig
                self._last_error = f"{target_path.name}: {exc}"
            return False

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            self.poll_once()
            self._stop_event.wait(self._poll_interval)

    def status(self) -> dict:
        with self._lock:
            return {
                "enabled": self._watch_dir is not None,
                "watch_dir": str(self._watch_dir) if self._watch_dir is not None else None,
                "poll_interval_s": self._poll_interval,
                "event_id": self._event_id,
                "history_count": len(self._history),
                "last_error": self._last_error,
            }

    def latest(self) -> tuple[int, dict | None]:
        with self._lock:
            return self._event_id, self._latest_report

    def recent_summaries(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "event_id": item["event_id"],
                    "filename": item["filename"],
                    "status": item["status"],
                    "received_at": item["received_at"],
                }
                for item in self._history
            ]

    def get_event(self, event_id: int) -> dict | None:
        with self._lock:
            for item in self._history:
                if item["event_id"] == event_id:
                    return item["report"]
            return None

    def clear_history(self) -> None:
        with self._lock:
            self._history.clear()
            self._latest_report = None
