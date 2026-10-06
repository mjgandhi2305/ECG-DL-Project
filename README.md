# ECG Photo → Digital 12-Lead ECG

Turn a **phone photo or scan of a paper ECG** into a **12-lead digital signal**, with a **quality flag for every
lead**, **automated diagnostic alerts** (atrial fibrillation, MI, ST/T changes, …) and **CSV / WFDB export**.

![Input photo of a paper ECG and the digitised 12-lead signal with an atrial-fibrillation alert](docs/img/demo.png)

*Example input: a synthetic page rendered with ecg-image-kit from PTB-XL record 8215 (held-out test fold,
CC-BY 4.0). Every model in the pipeline was trained without this record.*

> **Research prototype for an academic deep-learning project. Not a medical device. Do not use it for clinical
> decisions.**

---

## Contents

- [Why this project](#why-this-project)
- [What the app does](#what-the-app-does)
- [How it works](#how-it-works)
- [Results](#results)
- [Run it on localhost](#run-it-on-localhost)
- [Train and reproduce](#train-and-reproduce)
- [Project structure](#project-structure)
- [Documentation](#documentation)
- [Limitations](#limitations)
- [Data, credits and licences](#data-credits-and-licences)

---

## Why this project

Billions of ECGs exist only as paper printouts, scans or photos, especially in hospitals in low- and middle-income
countries, and doctors often share them as phone photos. Modern ECG software and AI models need the **digital
signal**, not a picture.

Turning a photo back into a signal is hard: perspective, folds, shadows, stains and handwriting; traces that
cross the grid and each other; many different page layouts; and recovering the exact voltage and time scale.
Existing digitisers also give **no warning** when a lead was read wrongly, so they output a confident wrong
signal. This project addresses each of these problems, using the
[PhysioNet "Digitization of ECG Images"](https://www.kaggle.com/competitions/physionet-ecg-image-digitization)
Kaggle competition (2025), [PTB-XL](https://physionet.org/content/ptb-xl/) and
[ecg-image-kit](https://github.com/alphanumericslab/ecg-image-kit).

## What the app does

Upload a photo or scan. The Gradio app returns:

| Output | Details |
| --- | --- |
| **12-lead signal** | in mV, resampled to 250 / 500 / 1000 Hz |
| **Rectified page overlay** | each extracted trace drawn on the flattened page: green = ok, orange = check, red = unreadable |
| **Per-lead quality** | calibrated probability that each lead is unreliable, plus a verdict such as *"Re-take the photo: lead(s) V3 unreadable."* |
| **Alerts** | PTB-XL classifier: normal, MI, ST/T changes, conduction disturbance, hypertrophy, atrial fibrillation |
| **Export** | CSV (common 10 s time base) and WFDB (`.hea` / `.dat`, zipped) |

Two rectification modes:

- **Template**: standard 3x4 + rhythm-strip printouts. Aligned to a page template (SIFT + homography +
  thin-plate spline + grid refinement). Most accurate.
- **Generic**: any layout (6x2, 12x1, 3x4 + 3 rhythm strips, …). A YOLO detector finds every lead, its name
  label and the calibration pulse, and rotation and scale are measured from the ECG itself.

## How it works

```mermaid
flowchart LR
    A[Photo / scan] --> B[Rectify<br/>template or generic]
    B --> C[Canonical page<br/>200 DPI]
    C --> D[Trace segmentation<br/>U-Net + SegFormer]
    C --> E[Layout<br/>fixed 3x4 or YOLO]
    D --> F[Viterbi extraction<br/>px → mV and s]
    E --> F
    F --> G[Per-lead quality<br/>P unreliable]
    F --> H[PTB-XL classifier<br/>alerts]
    G --> I[Signals · overlay · quality ·<br/>alerts · CSV / WFDB]
    H --> I
```

| Stage | Method |
| --- | --- |
| Rectification | SIFT + MAGSAC homography + thin-plate spline + grid refinement against a page template, or content-based deskew and scale (trace slopes, calibration pulses) for any layout |
| Segmentation | U-Net (ResNet34 + scSE) predicting a column-wise *curve* map and a *stroke* map; SegFormer (MiT-B2) as a second opinion |
| Layout | fixed 3x4 + rhythm geometry, or YOLO11s (lead / pulse / name boxes) + a lead-name reader CNN |
| Overlapping leads | LeadNet: a U-Net conditioned on one lead's box that outputs only that lead's curve |
| Signal extraction | Viterbi dynamic programming per lead, sub-pixel refinement, calibration at 25 mm/s and 10 mm/mV |
| Uncertainty | U-Net / SegFormer disagreement + path statistics → calibrated logistic P(lead unreliable) |
| Diagnosis | xresnet1d50 on PTB-XL (5 superclasses + AFib), trained on exactly what a printout shows |
| Deployment | ONNX Runtime + TorchScript, Gradio app |

The full step-by-step explanation is in [`docs/PROJECT_EXPLAINED.md`](docs/PROJECT_EXPLAINED.md).

## Results

All numbers are on **held-out** data (PTB-XL folds 9–10, never used for training).

| What | Result |
| --- | --- |
| End-to-end signal quality, competition test records (110 records × 9 image types) | **17.5 dB** SNR (val 17.1 dB) |
| Kaggle competition (late submission, hidden test set) | **15.51** private / 15.44 public |
| Same diagnosis from the digitised signal as from the original | Cohen's κ **0.92–1.00** for 5 of 6 classes (hypertrophy 0.74) |
| PTB-XL classifier on printout-style input (fold 10) | macro AUROC **0.930** |
| Detecting unreliable leads | AUROC **0.867** |
| YOLO layout detector / lead-name reader | mAP50 **0.995** / **99.9 %** correct |
| Generic mode, median lead SNR (12x1 / 3x4+3R / 3x4+II / 6x2) | 11.4 / 16.5 / 16.2 / 15.7 dB |
| Speed | ~8–12 s per page on an Apple M4 Pro; 31–39 s on 2 CPU threads |

Every experiment, ablation and negative result is in [`docs/DEVELOPMENT_LOG.md`](docs/DEVELOPMENT_LOG.md).

---

## Run it on localhost

### 1. Requirements

- Python **3.10+** (tested with Python 3.11 on macOS; Linux works the same way)
- about 2 GB of disk for the Python packages, plus about 400 MB of trained models
- a GPU is optional: CUDA or Apple MPS is used automatically when available, otherwise the CPU

### 2. Install

```bash
git clone https://github.com/mjgandhi2305/ECG-DL-Project.git
cd ECG-DL-Project

python3.11 -m venv .venv && source .venv/bin/activate   # or: conda create -n ecg python=3.11 -y && conda activate ecg
pip install -e ".[app]"                                 # the package + everything the app needs (~2 min)
```

### 3. Add the trained models

This repository holds **code only**: datasets and model weights are not committed. The app loads its models
from `artifacts/app/`:

```text
artifacts/app/
├── model.onnx              U-Net page segmentation                 required
├── canonical/
│   ├── template.png        page template (Template mode)            required
│   └── canonical_layout.json
├── classifier.onnx         PTB-XL classifier                         alerts
├── classifier.json         class names + tuned thresholds            alerts
├── quality_model.json      calibrated per-lead quality model         quality flags
├── segformer_ts.pt         SegFormer, second opinion                 optional (better quality flags)
├── yolo.pt                 YOLO lead / pulse / name detector         Generic mode
├── name_reader.pt          lead-name reader                          Generic mode
└── leadnet.pt              LeadNet lead-conditioned extraction       Generic mode
```

Get this folder from the authors, or build it yourself with the training pipeline
([Train and reproduce](#train-and-reproduce)). Without the optional files the app still runs: no alerts
without the classifier, and a simpler layout estimate in Generic mode without YOLO / LeadNet.

### 4. Start the app

```bash
python app/app.py --artifacts artifacts/app --port 7860
```

Open **<http://127.0.0.1:7860>** in your browser. The first start takes up to a minute while the libraries and
models load. Use `--port` to pick another port.

### 5. Use it

1. Upload a photo or scan of a 12-lead ECG (any image format).
2. Choose **Template** for a standard 3x4 + rhythm-strip printout, or **Generic** for any other layout.
3. Pick the output sampling rate (250 / 500 / 1000 Hz) and click **Digitise**.
4. Check the overlay and the per-lead quality table, read the alerts, and download the CSV / WFDB files.

No ECG photo at hand? `deploy/make_examples.sh` renders four example pages (AFib, MI, normal, MI + LVH) from
held-out PTB-XL records into `artifacts/space_examples/`. It needs PTB-XL and the patched ecg-image-kit
(`scripts/setup_ecg_image_kit.sh`).

### Use it from Python

```python
import cv2
from ecgdigit.app_backend import ECGApp

app = ECGApp("artifacts/app")
a = app.analyse(cv2.imread("my_ecg.jpg"), fs=500, mode="template")  # or mode="generic"

print(a.message)                 # e.g. "All 12 leads read with good confidence."
print(a.alerts)                  # e.g. ["Atrial fibrillation (p = 0.89)"]
lead_ii = a.result.signals["II"]  # numpy array in mV
app.to_csv(a.result, "ecg.csv")
app.to_wfdb_zip(a.result, "ecg_wfdb.zip")
```

### Troubleshooting

| Problem | Fix |
| --- | --- |
| `ImportError: libGL.so.1` (Linux) | `sudo apt-get install libgl1 libglib2.0-0` |
| `Address already in use` | another app holds the port: use `--port 7861` |
| Error loading a model at start-up | check the `artifacts/app/` layout above, or pass `--artifacts <dir>` |
| A lead flagged *check* / *unreadable* | re-take the photo flat, evenly lit and filling the frame |

Run the tests with `pip install -e ".[train,app,dev]"` and then `pytest -q`.

---

## Train and reproduce

Training ran on Kaggle GPUs (T4); label generation and synthetic pages on Kaggle CPUs. The exact commands are in
[`docs/DEVELOPMENT_LOG.md` → Setup](docs/DEVELOPMENT_LOG.md#setup). In outline:

1. **Data.** Accept the competition rules and download the Kaggle data; download PTB-XL; set up the patched
   ecg-image-kit with `scripts/setup_ecg_image_kit.sh`.
2. **Splits.** `scripts/match_ptbxl.py` maps each competition record to its PTB-XL id and splits by PTB-XL folds
   (1–8 train / 9 val / 10 test), so no model ever sees a test ECG.
3. **Labels.** `scripts/make_labels.py` fits the clean render's geometry, renders curve + stroke targets and
   registers them onto every scan and photo (SIFT + homography + TPS + label-driven refinement + QC).
4. **Models.** U-Net / SegFormer (`ecgdigit.segment.train`), synthetic pages (`scripts/make_synthetic.py`), YOLO +
   name reader (`scripts/train_layout.py`), LeadNet (`ecgdigit.segment.train_leadnet`), classifier
   (`ecgdigit.classify.train`), quality model (`scripts/calibrate_quality.py`).
5. **Export.** ONNX / TorchScript (`ecgdigit.segment.export`) and the page template
   (`scripts/make_template.py --kit-renders`), into `artifacts/app/`.
6. **Evaluate.** `scripts/eval_end_to_end.py` scores SNR per image type and the diagnosis agreement.

The Kaggle jobs are defined, pushed and monitored with `kaggle/kernels.py`.

## Project structure

```text
src/ecgdigit/       the package
  pipeline.py         end-to-end Digitiser (template / generic mode)
  registration.py     SIFT registration, TPS, grid refinement, warping
  rectify.py          page detection and generic rectification
  segment/            U-Net, SegFormer, LeadNet: data, losses, training, tiled inference, export
  layout/             fixed layout, YOLO detector, lead-name reader, geometry from boxes
  extract.py          Viterbi extraction and calibration
  quality.py          per-lead quality model
  classify/           PTB-XL labels, layout masking, xresnet1d, training
  app_backend.py      app logic: analyse, overlay, plots, CSV / WFDB export
  metrics.py          official competition metric
app/app.py          Gradio UI
scripts/            labels, PTB-XL matching, synthetic data, template, evaluation, submission
kaggle/             Kaggle dataset upload and job tooling
deploy/             Hugging Face Space bundle (on hold: Gradio Spaces now need a PRO account)
configs/            training configs
tests/              pytest suite (metric, extraction, layout pairing, quality, rectification)
docs/               project explanation, development log, images
```

## Documentation

- [`docs/PROJECT_EXPLAINED.md`](docs/PROJECT_EXPLAINED.md): problem statement, data, technologies, architecture
  and every pipeline step in detail.
- [`docs/DEVELOPMENT_LOG.md`](docs/DEVELOPMENT_LOG.md): component status, experiments and findings, decisions,
  setup commands and all result tables.

## Limitations

- **Phone photos** remain the hardest input (13–15 dB vs 23 dB on clean renders). The hidden Kaggle test set also
  scores about 2 dB below our held-out records.
- **Per-lead quality flags** are good on average but still noisy for individual leads.
- **Generic mode** is weaker on 12x1 pages, and a rhythm strip with very large baseline wander can be misread.
- The classifier has only been validated on PTB-XL-derived data.

## Data, credits and licences

- **PhysioNet / Kaggle "Digitization of ECG Images" (2025)**: training and evaluation images. Used under the
  competition rules; no competition images are included in this repository or in the app.
- **PTB-XL** (Wagner et al., PhysioNet, CC-BY 4.0): diagnostic labels, the classifier, synthetic pages and the
  example images.
- **ecg-image-kit** (Alphanumerics Lab): synthetic page generator, used at a pinned commit with our patch
  (`third_party_patches/ecg-image-kit.patch`).
- **Ultralytics YOLO** (AGPL-3.0), **segmentation-models-pytorch**, **Hugging Face Transformers** (SegFormer),
  **ONNX Runtime** and **Gradio**.
