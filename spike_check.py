from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from preprocess import load_and_preprocess
from unmix import load_reference_library, unmix_spectrum


def main() -> None:
    parser = argparse.ArgumentParser(description="Go/No-Go spike check on FTIR JCAMP datasets.")
    parser.add_argument("--bc-dir", default="data/bc_dataset", help="Path to DrugCheckingBC .jdx files")
    parser.add_argument("--ref-dir", default="data/open_library", help="Path to open reference .jdx files")
    parser.add_argument("--audit-limit", type=int, default=200, help="Max BC spectra to audit")
    parser.add_argument("--unmix-count", type=int, default=5, help="Number of BC mixtures to unmix")
    args = parser.parse_args()

    bc_files = sorted(
        p for p in Path(args.bc_dir).rglob("*") if p.suffix.lower() in {".jdx", ".dx"}
    )
    print(f"Found {len(bc_files)} JCAMP files under {args.bc_dir}")
    if not bc_files:
        print("-> Drop the DrugCheckingBC .jdx files into data/bc_dataset/ and re-run.")
        return

    # --- STEP 1: Parse & Schema Audit ---
    unit_counts: Counter[str] = Counter()
    converted_count = 0
    failures: list[tuple[str, str]] = []
    xmins, xmaxs = [], []
    parsed_samples = []

    for path in bc_files[: args.audit_limit]:
        try:
            spec = load_and_preprocess(path)
            unit_counts[spec.raw_yunits] += 1
            converted_count += int(spec.converted_from_transmittance)
            xmins.append(spec.raw_xmin)
            xmaxs.append(spec.raw_xmax)
            if len(parsed_samples) < args.unmix_count:
                parsed_samples.append(spec)
        except Exception as exc:
            failures.append((path.name, str(exc)))

    audited = min(len(bc_files), args.audit_limit)
    print("\n=== STEP 1: BC DATASET AUDIT ===")
    print(f"Audited: {audited} | Parsed OK: {audited - len(failures)} | Failed: {len(failures)}")
    print(f"Y-units seen: {dict(unit_counts)} | Converted %T->A: {converted_count}")
    if xmins:
        print(f"Wavenumber span across files: min={min(xmins):.1f} to max={max(xmaxs):.1f} cm^-1")
    if failures:
        print("Sample parse errors:", failures[:3])

    # --- STEP 2: NNLS Unmixing Check ---
    print("\n=== STEP 2: NNLS UNMIXING ON 5 MIXTURES ===")
    try:
        ref_names, fp_wn, ref_matrix = load_reference_library(args.ref_dir)
        print(f"Loaded {len(ref_names)} open reference spectra: {ref_names}")
    except FileNotFoundError as exc:
        print(f"Skipping Step 2: {exc}")
        return

    for spec in parsed_samples:
        res = unmix_spectrum(spec, ref_names, fp_wn, ref_matrix)
        comps = ", ".join(f"{name} ({w:.0%})" for name, w in res.components[:4]) or "None"
        flag = "ANOMALY/STRIP CHECK" if res.anomaly_flag else "CLEAN FIT"
        print(f"\n[{res.sample_name}] R^2={res.r2_fingerprint:.3f} | Status: {flag}")
        print(f"  Top spectral weights: {comps}")
        if res.unexplained_peaks_cm1:
            print(f"  Unexplained residual peaks (cm^-1): {res.unexplained_peaks_cm1}")


if __name__ == "__main__":
    main()
