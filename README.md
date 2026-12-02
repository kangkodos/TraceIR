# TraceIR — Open Offline ATR-FTIR Drug-Checking Triage Sidecar

An **offline, ephemeral, zero-cloud drug-checking triage sidecar** for frontline harm-reduction clinics operating compact ATR-FTIR spectrometers (such as Bruker ALPHA II).

---

## The Problem

Frontline community drug-checking programs already rely on portable ATR-FTIR spectrometers during 3–5 minute point-of-care encounters, yet face three structural barriers:

1. **The ~3–5% w/w FTIR Visual Floor:** Standard library matching breaks down when trace lethal adulterants (e.g., 1–5% fentanyl) are buried beneath 80–95% bulk cuts such as caffeine, sugars, or local anesthetics.
2. **Proprietary Software & Library Paywalls:** Commercial spectrometer suites (Bruker OPUS) and proprietary spectral libraries (TICTAC, Wiley) are expensive, closed, and slow to adapt to emerging street-supply adulterants.
3. **Clinic Privacy & Subpoena Exposure:** Harm-reduction teams cannot upload client sample spectra or encounter metadata to cloud APIs or external telemetry servers.

TraceIR pairs **open Beer-Lambert preprocessing**, **non-negative least squares (NNLS) bulk unmixing** against open ENFSI/SWGDRUG reference spectra, an **unsupervised Split-PCA spectral OOD / quality gate**, and a **unified 5-fold shift-augmented Position-Aware 1D-CNN ensemble** wrapped in **Mondrian Split Conformal Prediction**—running entirely on `127.0.0.1` in RAM with zero outbound network calls and zero disk logging.

---

## Held-Out Test Benchmarks (`DrugCheckingBC`, `n = 1,902`)

Trained and evaluated on `12,680` deduplicated real-world ATR-FTIR street-mixture spectra from `DrugCheckingBC/nn-fentanyl-prediction` using a composite stratified 70% / 15% / 15% split (`train = 8,876`, `val = 1,902`, `test = 1,902`, `seed = 42`). All 5 folds are trained strictly inside `idx_train` with on-the-fly ATR-FTIR field augmentation (`±4 / ±2 / 0 cm^-1` wavenumber shift, channel amplitude jitter, and mild Gaussian noise) over 3 channels (RMS-normalized absorbance, Savitzky-Golay 1st derivative, and normalized wavenumber position CoordConv, with the `1900–2400 cm^-1` diamond ATR / CO₂ region masked to zero). Both the binary cutoff (`0.1118` for `>= 97%` val recall) and Mondrian Split Conformal boundaries are calibrated strictly on untouched `idx_val`.

### Binary & Human FTIR Comparison (`n = 1,902`)

| Evaluator | AUROC | Sensitivity | Specificity | Precision | F1 | Trace Fentanyl Recovery (`strip+ & human FTIR-`) |
|---|---:|---:|---:|---:|---:|---:|
| Human FTIR Technician | — | 0.627 | 0.997 | 0.995 | 0.769 | 0 / 341 (0.0%) |
| **Shift-Aug 5-Fold PosAware 1D-CNN (`0.1118`)** | **0.9882** | **0.980** | **0.918** | **0.917** | **0.948** | **326 / 341 (95.6%)** |

### Mondrian Split Conformal Prediction & Field Robustness (`α_trace = α_non-pos = 0.05`)

Calibrated on untouched `idx_val` (`n_cal = 1,902` → `tau_pos = 0.0414`, `tau_neg = 0.4542`) to output three finite-sample calibrated prediction regions (`{1}` Flagged, `{0, 1}` Uncertain — Verify with Test Strip, and `{0}` Below FTIR Threshold):

- **Clean held-out test (`n = 1,902`):** `331 / 341 (97.1%)` trace-fentanyl coverage, `98.6%` overall positive coverage, `95.5%` non-positive coverage, **`95.3%` precision** on `{1}` Flagged (`929` scans), **`6.9%`** `{0, 1}` Uncertain abstention (`132` scans), and **`98.5%` NPV** on `{0}` Below Floor (`841` scans).
- **Combined ATR-FTIR field drift (`±3 cm^-1` shift + baseline tilt + SNR ~20):** Retains `AUROC 0.9863`, `330 / 341 (96.8%)` trace coverage, `95.6%` non-positive coverage, `95.4%` `{1}` precision, and `8.2%` uncertain abstention.
- **Unsupervised Split-PCA Spectral OOD / Quality Gate ([models/ood_gate.npz](models/ood_gate.npz), `0.13 ms`):** Catches `136 / 150 (90.7%)` out-of-distribution / bad scans (`100%` of empty crystal, water/moisture, isopropanol wipe, saturated/clipped, and alien narrow-peak scans; `44%` of polyethylene bags) at **`1.16%`** held-out clean false rejection and **`0.29%`** trace-fentanyl false rejection.
- **Model footprint & CPU latency:** `2,519,045` parameters in one unified ONNX graph — `9.622 MB` ONNX (opset 18, [models/trace_fentanyl.onnx](models/trace_fentanyl.onnx)) / `9.795 MB` PyTorch ([models/trace_fentanyl.pt](models/trace_fentanyl.pt)), metrics & calibration in [models/model_config.json](models/model_config.json). End-to-end CPU inference median latency: **`6.38 ms`** (`torch.no_grad()` fallback; automatic `onnxruntime` CPU primary backend where wheels are available).

---

## "Airplane Mode" Local Quickstart

Turn Wi-Fi off before running—zero external requests or CDNs are used anywhere in the backend or browser UI.

### 1. Create Environment & Install Runtime Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Optional training/export dependencies: `pip install -r requirements-train.txt`)*

### 2. Launch the Local Sidecar (`127.0.0.1` Only)

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8765
```

Open **`http://127.0.0.1:8765/`** in your browser. The server binds strictly to loopback (`127.0.0.1`, never `0.0.0.0`) and holds no uploaded spectra on disk.

### 3. Scan via Drag-and-Drop, Watch Folder, or Demo Buttons

- **Drag & Drop:** Drop any `.jdx`, `.dx`, or Bruker OPUS `.0`/`.1` file into the browser drop zone.
- **OPUS Watch Folder (Sidecar Workflow):**
  - Either set `FTIR_WATCH_DIR=/path/to/opus/exports` before starting `uvicorn`, or paste a local folder path into the **Attach Folder** bar in the UI.
  - Whenever Bruker OPUS exports a new `.jdx`, `.dx`, or `.0` spectrum into that folder, the sidecar polls every `1.0s`, reads the bytes into RAM, runs NNLS + 1D-CNN triage, and updates the browser automatically without copying or saving scan data.
- **Curated Demos:** Three anonymized held-out street-sample spectra from DrugCheckingBC are bundled in `demo_samples/` so the UI quick-load buttons work immediately after cloning without downloading the full 12,681-spectrum dataset (including a high-caffeine trace-fentanyl miss recovered by the 1D-CNN and an unknown-residual anomaly sample).

### 4. Run Automated Guardrail Tests

```bash
pytest -v
```

---

## Physical Limitations & Harm-Reduction Safety Design

ATR-FTIR physics imposes a hard detection limit (~1–3% w/w depending on matrix and contact pressure). **No infrared instrument or ML classifier can rule out sub-1% ultra-potent compounds** (such as carfentanil, nitazenes, or trace fentanyl hotspots in unmixed powder).

Accordingly, safety guardrails are enforced at both the UX layer and in `25` automated CI tests ([tests/test_safety_language.py](tests/test_safety_language.py), [tests/test_conformal.py](tests/test_conformal.py)):

- **Zero False-Reassurance Copy:** The words *"safe"*, *"negative"*, *"clean"*, *"no fentanyl"*, and *"drug-free"* are strictly prohibited across all triage outputs, API payloads, model configs, and UI assets.
- **3-Zone Mondrian Conformal + OOD Triage Gauge:** To prevent overconfident binary guesses near the ~1–3% w/w FTIR floor, the **TraceIR** oscilloscope UI pairs NNLS spectral residual visualization with a 3-zone calibrated conformal gauge (**Set `{0}` Below Threshold**, **Set `{0, 1}` / `∅` Uncertain — Verify with Test Strip**, and **Set `{1}` Trace Fentanyl Flagged**) backed by non-interrupting Watch Folder arrival alerts and a RAM-only Recent Watch Scans tray (`Clear RAM`). Raw probability, conformal p-values, OOD gate diagnostics, and logits live inside a collapsible **Model Diagnostics** drawer.
- **Mandatory Strip & Lab Pairing:** Every triage tier (`TRACE_ACTIVE_FLAGGED`, `CONFORMAL_UNCERTAIN`, `UNIDENTIFIED_COMPONENT`, and `BULK_MATCHED_VERIFY`) pairs infrared results with explicit instructions for **fentanyl and xylazine/benzodiazepine immunoassay test strips** and confirmatory **GC-MS / LC-QToF** swab submission when unexplained residual peaks or OOD scan-quality anomalies appear.
- **Zero-Network & Ephemeral RAM Guarantees:** Verified automatically by [tests/test_zero_network.py](tests/test_zero_network.py) (blocks `socket.socket` during full FastAPI `TestClient` analysis and scans static HTML/JS/CSS for external URLs) and [tests/test_ephemeral.py](tests/test_ephemeral.py) (asserts zero repo or temp files are created or modified during `/api/analyze`).

---

## License & Attribution

Copyright (C) 2026 Bal Kang

- **Project Source Code:** Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — see [LICENSE](LICENSE). Commercial or dual-licensing inquiries are welcome.
- **Third-Party Open Datasets & Spectral References:**
  - **DrugCheckingBC** (`DrugCheckingBC/nn-fentanyl-prediction`, BC Centre on Substance Use / BCCSU): Licensed under the **MIT License**. Used as the training and evaluation dataset; 3 anonymized held-out demo spectra are included under `demo_samples/`, while raw `.dx` spectra and `test_site_data.csv` under `data/bc_dataset/` and `data/cache/` are **gitignored** and not redistributed in this repository.
  - **ENFSI-DWG** and **SWGDRUG** (`data/open_library/`): 24 open-access `.JDX` reference spectra provided under their respective open terms. Zero proprietary commercial libraries (TICTAC, Wiley, or Bruker commercial databases) are bundled.
- **Vendor Compatibility:** Passive read-only parsing of exported `.0`/`.1` files via `brukeropus` (`read_opus`); never hooks into Bruker OPUS via DDE/COM or modifies vendor software.
