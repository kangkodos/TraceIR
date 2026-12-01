from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preprocess import COMMON_GRID, load_and_preprocess


def _parse_binary_label(raw: str) -> int:
    text = (raw or "").strip()
    if text == "":
        return -1
    val = float(text)
    if val not in (0.0, 1.0):
        raise ValueError(f"Expected binary label 0/1, got {raw!r}")
    return int(val)


def _preprocess_worker(
    task: tuple[str, str, int, int],
) -> tuple[str, int, int, np.ndarray | None, str | None]:
    sample_id, path_str, y_strip, y_ftir_human = task
    try:
        spec = load_and_preprocess(path_str)
        arr = np.asarray(spec.absorbance, dtype=np.float32)
        if arr.shape != (len(COMMON_GRID),):
            return sample_id, y_strip, y_ftir_human, None, f"unexpected shape {arr.shape}"
        if not np.all(np.isfinite(arr)):
            return sample_id, y_strip, y_ftir_human, None, "non-finite values in absorbance"
        return sample_id, y_strip, y_ftir_human, arr, None
    except Exception as exc:
        return sample_id, y_strip, y_ftir_human, None, str(exc)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess DrugCheckingBC JCAMP spectra into a compressed NPZ cache."
    )
    parser.add_argument("--bc-dir", default="data/bc_dataset", help="Directory containing BC .dx/.jdx spectra")
    parser.add_argument(
        "--csv-path",
        default="data/bc_dataset/test_site_data.csv",
        help="Path to test_site_data.csv",
    )
    parser.add_argument(
        "--out-path",
        default="data/cache/bc_preprocessed.npz",
        help="Output compressed NPZ cache path",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(12, os.cpu_count() or 4),
        help="Number of worker processes",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    bc_dir = Path(args.bc_dir)
    csv_path = Path(args.csv_path)
    out_path = Path(args.out_path)

    file_index = {
        p.name: p
        for p in bc_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".dx", ".jdx"}
    }
    print(f"Indexed {len(file_index)} spectral files under {bc_dir}")

    grouped: dict[str, list[tuple[int, int]]] = defaultdict(list)
    total_rows = 0
    invalid_label_rows = 0
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_rows += 1
            file_id = row["FILE_ID"].strip()
            try:
                y_strip = _parse_binary_label(row["FENTANYL_STRIP_POS"])
                if y_strip not in (0, 1):
                    invalid_label_rows += 1
                    continue
                y_ftir = _parse_binary_label(row.get("FENTANYL_FTIR_POS", ""))
            except ValueError:
                invalid_label_rows += 1
                continue
            grouped[file_id].append((y_strip, y_ftir))

    tasks: list[tuple[str, str, int, int]] = []
    missing_files = 0
    dedup_identical = 0
    dedup_conflict = 0

    for file_id in sorted(grouped):
        labels = grouped[file_id]
        strip_vals = {s for s, _ in labels}
        if len(strip_vals) > 1:
            dedup_conflict += 1
            continue
        if len(labels) > 1:
            dedup_identical += len(labels) - 1
        y_strip, y_ftir = labels[0]
        spec_path = file_index.get(file_id)
        if spec_path is None:
            missing_files += 1
            continue
        tasks.append((file_id, str(spec_path), y_strip, y_ftir))

    print(
        f"CSV rows: {total_rows} | Tasks queued: {len(tasks)} | "
        f"Dedup identical: {dedup_identical} | Dropped conflicting: {dedup_conflict} | "
        f"Missing files: {missing_files} | Invalid labels: {invalid_label_rows}"
    )

    sample_ids: list[str] = []
    y_strip_list: list[int] = []
    y_ftir_list: list[int] = []
    spectra: list[np.ndarray] = []
    failures: list[tuple[str, str]] = []

    n_total = len(tasks)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for idx, (sample_id, y_strip, y_ftir, arr, err) in enumerate(
            executor.map(_preprocess_worker, tasks, chunksize=64), start=1
        ):
            if err is not None or arr is None:
                failures.append((sample_id, err or "unknown error"))
            else:
                sample_ids.append(sample_id)
                y_strip_list.append(y_strip)
                y_ftir_list.append(y_ftir)
                spectra.append(arr)

            if idx % 2000 == 0 or idx == n_total:
                elapsed = time.perf_counter() - t0
                print(
                    f"  Progress: {idx}/{n_total} ({idx / n_total:.1%}) "
                    f"| OK={len(spectra)} | Failed={len(failures)} | Elapsed={elapsed:.1f}s"
                )

    X = np.stack(spectra, axis=0).astype(np.float32)
    y_strip_arr = np.asarray(y_strip_list, dtype=np.int8)
    y_ftir_arr = np.asarray(y_ftir_list, dtype=np.int8)
    ids_arr = np.asarray(sample_ids)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X=X,
        y_strip=y_strip_arr,
        y_ftir_human=y_ftir_arr,
        sample_ids=ids_arr,
        wavenumbers=COMMON_GRID.astype(np.float32),
    )

    elapsed = time.perf_counter() - t0
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"\nSaved cache to {out_path} ({size_mb:.2f} MB) in {elapsed:.1f}s\n"
        f"  X shape: {X.shape} ({X.dtype}) | Strip pos: {int((y_strip_arr == 1).sum())}/{len(y_strip_arr)} "
        f"| Skipped/Failed: {len(failures)}"
    )
    if failures:
        print(f"  Sample failures: {failures[:5]}")


if __name__ == "__main__":
    main()
