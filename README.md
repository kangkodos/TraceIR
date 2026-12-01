# Open Offline ATR-FTIR Drug-Checking Triage Sidecar

An **offline, ephemeral, zero-cloud drug-checking triage sidecar** for frontline harm-reduction clinics operating compact ATR-FTIR spectrometers (such as Bruker ALPHA II).

---

## The Problem

Frontline community drug-checking programs already rely on portable ATR-FTIR spectrometers during 3–5 minute point-of-care encounters, yet face three structural barriers:

1. **The ~3–5% w/w FTIR Visual Floor:** Standard library matching breaks down when trace lethal adulterants (e.g., 1–5% fentanyl) are buried beneath 80–95% bulk cuts such as caffeine, sugars, or local anesthetics.
2. **Proprietary Software & Library Paywalls:** Commercial spectrometer suites (Bruker OPUS) and proprietary spectral libraries (TICTAC, Wiley) are expensive, closed, and slow to adapt to emerging street-supply adulterants.
3. **Clinic Privacy & Subpoena Exposure:** Harm-reduction teams cannot upload client sample spectra or encounter metadata to cloud APIs or external telemetry servers.

This project pairs **open Beer-Lambert preprocessing**, **non-negative least squares (NNLS) bulk unmixing** against open ENFSI/SWGDRUG reference spectra, and a **compact 1.73 MB 1D-CNN trace-fentanyl classifier** calibrated for high recall—running entirely on `127.0.0.1` in RAM with zero outbound network calls and zero disk logging.

---

## Held-Out Test Benchmarks (`DrugCheckingBC`, `n = 1,902`)

Trained and evaluated on `12,680` matched ATR-FTIR street-mixture spectra from `DrugCheckingBC/nn-fentanyl-prediction` using a composite stratified 70% / 15% / 15% split (`train = 8,876`, `val = 1,902`, `test = 1,902`, `seed = 42`). The 1D-CNN uses 2 channels (RMS-normalized baseline-corrected absorbance + Savitzky-Golay 1st derivative, with the `1900–2400 cm^-1` diamond ATR / CO₂ region masked to zero) and is calibrated on the validation split for `>= 97%` sensitivity (`threshold = 0.0585`).

| Evaluator | AUROC | Sensitivity | Specificity | Precision | F1 | Trace Fentanyl Recovery (`strip+ & human FTIR-`) |
|---|---:|---:|---:|---:|---:|---:|
| Human FTIR Technician | — | 0.627 | 0.997 | 0.995 | 0.769 | 0 / 341 (0.0%) |
| **1D-CNN (calibrated `0.0585`)** | **0.9871** | **0.981** | **0.880** | **0.884** | **0.930** | **328 / 341 (96.2%)** |

- **Model footprint:** `453,889` parameters — `1.732 MB` ONNX (opset 18, [models/trace_fentanyl.onnx](models/trace_fentanyl.onnx)) / `1.767 MB` PyTorch ([models/trace_fentanyl.pt](models/trace_fentanyl.pt)), metrics & config in [models/model_config.json](models/model_config.json).
- **Single-spectrum CPU latency:** `2.55 ms` median (`4.93 ms` max) on CPU (`eval()` / `torch.no_grad()` fallback; automatic `onnxruntime` CPU primary backend where wheels are available).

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

Accordingly, safety guardrails are enforced at both the UX layer and in automated CI tests ([tests/test_safety_language.py](tests/test_safety_language.py)):

- **Zero False-Reassurance Copy:** The words *"safe"*, *"negative"*, *"clean"*, *"no fentanyl"*, and *"drug-free"* are strictly prohibited across all triage outputs, API payloads, model configs, and UI assets.
- **High-Recall Calibration & Frontline Gauge:** The 1D-CNN threshold (`0.0585`) is calibrated for `>= 97%` validation sensitivity (`98.1%` test sensitivity). To prevent staff confusion over raw uncalibrated percentages, the UI displays a qualitative signal tier (**"Trace Fentanyl Signal Flagged"** vs. **"Not Detected Above FTIR Threshold"**) and a piecewise-normalized risk gauge centered on the **50% Alert Boundary**, while keeping raw probability, logit, and cutoff inside a collapsible **Model Diagnostics** drawer.
- **Mandatory Strip & Lab Pairing:** Every triage tier (`TRACE_ACTIVE_FLAGGED`, `UNIDENTIFIED_COMPONENT`, and `BULK_MATCHED_VERIFY`) pairs infrared results with explicit instructions for **fentanyl and xylazine/benzodiazepine immunoassay test strips** and confirmatory **GC-MS / LC-QToF** swab submission when unexplained residual peaks appear.
- **Zero-Network & Ephemeral RAM Guarantees:** Verified automatically by [tests/test_zero_network.py](tests/test_zero_network.py) (blocks `socket.socket` during full FastAPI `TestClient` analysis and scans static HTML/JS/CSS for external URLs) and [tests/test_ephemeral.py](tests/test_ephemeral.py) (asserts zero repo or temp files are created or modified during `/api/analyze`).

---

## License & Attribution

Copyright (C) 2026 Bal Kang

- **Project Source Code:** Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — see [LICENSE](LICENSE). Commercial or dual-licensing inquiries are welcome.
- **Third-Party Open Datasets & Spectral References:**
  - **DrugCheckingBC** (`DrugCheckingBC/nn-fentanyl-prediction`, BC Centre on Substance Use / BCCSU): Licensed under the **MIT License**. Used as the training and evaluation dataset; 3 anonymized held-out demo spectra are included under `demo_samples/`, while raw `.dx` spectra and `test_site_data.csv` under `data/bc_dataset/` and `data/cache/` are **gitignored** and not redistributed in this repository.
  - **ENFSI-DWG** and **SWGDRUG** (`data/open_library/`): 24 open-access `.JDX` reference spectra provided under their respective open terms. Zero proprietary commercial libraries (TICTAC, Wiley, or Bruker commercial databases) are bundled.
- **Vendor Compatibility:** Passive read-only parsing of exported `.0`/`.1` files via `brukeropus` (`read_opus`); never hooks into Bruker OPUS via DDE/COM or modifies vendor software.
