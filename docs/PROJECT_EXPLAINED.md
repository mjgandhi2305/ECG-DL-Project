# ECG Photo → Digital 12-Lead ECG — Project Explained

This document explains the project end to end: **what problem it solves, which technologies it uses, how the
system is built, and exactly what happens at every step of the pipeline**, with the reasoning behind each design
choice and the measured results that justified it.

Code: [`github.com/mjgandhi2305/ECG-DL-Project`](https://github.com/mjgandhi2305/ECG-DL-Project) · Overview and
how to run: [`README.md`](../README.md) · Every experiment and result: [`DEVELOPMENT_LOG.md`](DEVELOPMENT_LOG.md)

---

## Contents

1. [Problem statement](#1-problem-statement)
2. [Data](#2-data)
3. [Technologies used](#3-technologies-used)
4. [System architecture](#4-system-architecture)
5. [The pipeline, step by step](#5-the-pipeline-step-by-step)
   - [Part A: building the training data](#part-a--building-the-training-data)
   - [Part B: the models](#part-b--the-models)
   - [Part C: what happens to one photo (inference)](#part-c--what-happens-to-one-photo-inference)
6. [How it is evaluated](#6-how-it-is-evaluated)
7. [Results](#7-results)
8. [Deployment](#8-deployment)
9. [Key findings and engineering lessons](#9-key-findings-and-engineering-lessons)
10. [Limitations and future work](#10-limitations-and-future-work)
11. [Glossary](#11-glossary)

---

## 1. Problem statement

### 1.1 The real-world problem

The electrocardiogram (ECG) is the most common cardiac test in the world. A standard **12-lead ECG** records the
heart's electrical activity from 12 viewpoints ("leads": I, II, III, aVR, aVL, aVF, V1–V6) for 10 seconds.

Billions of ECGs exist **only on paper**: printouts, scans, or, increasingly, **phone photos** that doctors send
each other, especially in hospitals in low- and middle-income countries. But modern ECG software and AI
diagnostic models need the **digital signal** (voltage over time, in millivolts, at a known sampling rate), not
a picture of it. Paper ECGs therefore cannot be re-analysed, archived in a searchable form, or used for AI.

### 1.2 What the system does

> Take a **phone photo or scan of a paper ECG** and return:
> 1. the **12-lead digital signal** (mV, at the requested sampling rate),
> 2. a **quality flag for every lead** ("re-take the photo, lead V3 unreadable", instead of silently returning a
>    confident but wrong signal),
> 3. **automated alerts** (atrial fibrillation, myocardial infarction, ST/T changes, conduction disturbance,
>    hypertrophy) from a classifier, and
> 4. an **export** of the signal (CSV, WFDB).

### 1.3 Why it is hard

| Difficulty | What goes wrong |
| --- | --- |
| **Geometry** | Photos have perspective, rotation, curled and folded paper; scans can be stretched near the edges. The time axis (25 mm/s) and voltage axis (10 mm/mV) must be recovered **exactly**. A 0.5 % time stretch already drifts heartbeats by ~25 ms. |
| **Appearance** | Shadows, glare, stains, mould, low contrast, coloured or black-and-white grids, photos of screens with moiré, handwriting on the paper. |
| **Separating trace from grid** | The thin (1–2 px) trace must be separated from the dense grid lines and printed text. |
| **Overlapping leads** | Tall QRS complexes cross into the neighbouring row; in 12x1 layouts the rows overlap heavily. |
| **Many layouts** | 3x4 + rhythm strip, 3x4 + 3 rhythm strips, 6x2, 12x1, …: which lead is where, and which time window each shows. |
| **No warning** | Classic digitisers output a confident wrong signal when they fail. |

### 1.4 Context: the PhysioNet challenges

The 2024 George B. Moody PhysioNet Challenge showed a **large performance drop from synthetic images to real
ones**. PhysioNet therefore ran a **Kaggle rerun in 2025** ("PhysioNet – Digitization of ECG Images") with real,
freshly printed, scanned, photographed and damaged ECGs. This project uses that competition's data and metric,
and also makes (late) submissions to it.

---

## 2. Data

### 2.1 PhysioNet / Kaggle 2025 competition data

| Item | Details (checked on the data itself) |
| --- | --- |
| Records | 977 training ECGs, 10 s each, sampling rate fs ∈ {250, 256, 500, 512, 1000, 1025} Hz |
| Signals | `train/{id}/{id}.csv`, 12 columns. Short leads hold values only inside their 2.5 s print window (NaN elsewhere); lead II is the full 10 s rhythm strip. This is the standard **3x4 + II rhythm** layout. |
| Images per record | 9 versions of the same ECG: `0001` clean render (2200×1700 px = US letter at 200 DPI), `0003`/`0011` colour scans, `0004`/`0012` black-and-white scans, `0005` phone photo of a print, `0006` photo of a laptop screen, `0009` stained/wrinkled print photographed, `0010` photo of a colour print |
| Size | ~85 GB in total (so all heavy work runs in Kaggle notebooks) |
| Test / submission | Hidden test images; one row per sample, `id = {image}_{row}_{lead}`, `value` in mV; short leads have fs·2.5 rows, lead II fs·10 rows |
| Discovery | The image header reads `ID: 14823_hr`. **The competition ECGs are PTB-XL records** (resampled). |

### 2.2 PTB-XL

21,799 clinical 12-lead ECGs (10 s, 100/500 Hz) with diagnostic statements, from PhysioNet. Used for the
**diagnosis classifier**, to **source signals for synthetic images**, and to **map competition records to PTB-XL
folds** (for leakage-free splits). Files were verified against PhysioNet's official SHA-256 checksums.

### 2.3 ecg-image-kit (synthetic images)

A generator that renders realistic ECG printouts from real signals (fonts, grid colours, handwriting, creases,
wrinkles, noise, rotation). We **patched** it (see §5 A5) to support more layouts and the boxes we need, and
generated thousands of synthetic pages with exact pixel-level ground truth.

### 2.4 Splits and leakage control

Every competition record was matched to its PTB-XL record by signal correlation (all 977 matched, correlation
≥ 0.978, median 0.9946). PTB-XL's official stratified folds then define the split, **shared by every model**:

| Split | PTB-XL folds | Competition records |
| --- | --- | --- |
| train | 1–8 | 779 |
| validation | 9 | 88 |
| test | 10 | 110 |

The diagnosis classifier is trained on PTB-XL folds 1–8 **with every competition record removed**, so the final
"digitised vs original" diagnosis check is run on records that **neither the digitiser nor the classifier has
ever seen**.

---

## 3. Technologies used

| Area | Technology | Used for |
| --- | --- | --- |
| Language | **Python 3.11** (3.10 for ecg-image-kit) | everything |
| Deep learning | **PyTorch 2** (CUDA on Kaggle T4, MPS on Apple M4 Pro) | all models |
| Segmentation | **segmentation_models_pytorch** (U-Net, ResNet34 encoder, scSE attention) | page model, LeadNet |
| Transformers | **HuggingFace transformers** (SegFormer MiT-B2) | comparison model, quality ensemble |
| Detection | **Ultralytics YOLO11s** | lead / calibration-pulse / lead-name boxes |
| Classical vision | **OpenCV** (SIFT, FLANN, MAGSAC homography, remap, matchTemplate, contours) | rectification, registration |
| Scientific | **NumPy, SciPy** (RBF thin-plate splines, Theil–Sen, Brent, signal resampling), **pandas** | geometry, metric, data |
| ML utilities | **scikit-learn** (logistic regression, AUROC, F1, κ) | quality calibration, evaluation |
| Augmentation | **albumentations** | photometric + geometric augmentation |
| ECG I/O | **wfdb** | PTB-XL loading, WFDB export |
| Synthetic data | **ecg-image-kit** (+ TensorFlow 2.14 / spaCy for handwriting), patched | synthetic pages |
| Export / serving | **TorchScript, ONNX, ONNX Runtime** | offline Kaggle submission, app |
| App | **Gradio** | web user interface |
| Compute | **Kaggle notebooks** (T4 GPUs, 4-CPU workers) via the Kaggle API; local Apple M4 Pro | training, label generation, evaluation |
| Environments | conda, **uv** (Python 3.10 inside Kaggle for ecg-image-kit) | reproducibility |
| Quality | **pytest** (20 tests), Git/GitHub | correctness, versioning |

---

## 4. System architecture

The system has an **offline part** (build training data, train and calibrate models) and an **online part** (the
inference pipeline that turns one photo into signals, flags and alerts), plus two deployment targets.

### 4.1 Offline: data and training

```mermaid
flowchart LR
    subgraph Data
        C[Competition images<br/>977 records x 9 types] --> M[Match to PTB-XL<br/>folds 1-8 / 9 / 10]
        P[PTB-XL signals] --> M
        P --> K[Patched ecg-image-kit<br/>synthetic pages]
    end
    subgraph Labels
        C --> G[Fit clean-render geometry]
        G --> T[Targets: column-wise curve + stroke]
        T --> R[Register clean to degraded<br/>SIFT + homography + TPS<br/>+ label-driven refinement + QC]
    end
    subgraph Training
        R --> U[Page U-Net / SegFormer]
        K --> Y[YOLO detector + name reader]
        K --> L[LeadNet]
        P --> CL[PTB-XL classifier]
        U --> E[Held-out evaluation]
        E --> Q[Quality model calibration]
    end
```

### 4.2 Online: one photo → result

```mermaid
flowchart TD
    A[Photo / scan] --> B{Mode}
    B -- template<br/>standard 3x4 page --> T1[SIFT vs page template<br/>homography + TPS<br/>+ grid refinement]
    B -- generic<br/>any layout --> G1[Flatten sheet, standard width<br/>YOLO + page U-Net<br/>rotation from traces, scale from pulses<br/>correct and re-detect]
    T1 --> S[Canonical page<br/>200 DPI, 7.874 px/mm]
    G1 --> S
    S --> N[Page U-Net: curve + stroke maps<br/>SegFormer: second opinion]
    N --> LY{Layout}
    LY -- template --> F[Fixed 3x4 + rhythm geometry]
    LY -- generic --> D[YOLO boxes + lead names<br/>standard durations 2.5/5/10 s]
    F --> X[Viterbi extraction per lead<br/>px to mV and s, resample to fs]
    D --> X2[LeadNet per lead + Viterbi]
    X --> QF[Quality: P unreliable per lead]
    X2 --> QF
    QF --> CLS[Classifier on 100 Hz layout-masked signal]
    CLS --> O[Signals, overlay, quality table,<br/>alerts, CSV / WFDB export]
```

### 4.3 Code layout

| Module | Responsibility |
| --- | --- |
| `metrics.py` | official competition metric |
| `render.py` | synthetic renderer, curve/stroke target rendering |
| `labels.py`, `registration.py`, `scripts/make_labels.py` | training labels for real images |
| `rectify.py`, `registration.py`, `layout/detected.py` | page rectification (template and generic) |
| `segment/` | U-Net, SegFormer, LeadNet, datasets, losses, tiled inference, training, export |
| `layout/fixed.py`, `layout/yolo.py`, `layout/lead_names.py`, `layout/detected.py` | layout (fixed and detected) |
| `extract.py`, `digitise.py` | Viterbi extraction and calibration |
| `quality.py`, `scripts/calibrate_quality.py` | per-lead quality |
| `classify/` | PTB-XL labels, layout masking, xresnet1d, training |
| `pipeline.py` | the `Digitiser` that runs the whole online pipeline |
| `app_backend.py`, `app/app.py` | Gradio app |
| `scripts/predict_submission.py`, `kaggle/` | offline Kaggle submission and the Kaggle job tooling |

---

## 5. The pipeline, step by step

### Part A — Building the training data

The competition gives **signals** and **images**, but no pixel-level labels. Segmentation needs to know, for every
pixel, whether it is on the trace. The labels are therefore **derived**.

#### A1. Mapping competition records to PTB-XL (`scripts/match_ptbxl.py`)

- Lead II of each competition record is resampled to 100 Hz and z-normalised, then correlated with lead II of all
  21,799 PTB-XL records (one matrix product).
- The top 5 candidates are re-ranked by the **median of the per-lead correlations** over the visible windows. The
  median, not the mean, is used because one record has a corrupted lead (a 32 mV artefact in V6) that would
  otherwise dominate.
- Result: all 977 records matched (correlation ≥ 0.978, margin ≥ 0.18 over the runner-up). This gives the
  PTB-XL fold of every record, and hence the leakage-free split (§2.4).

#### A2. Fitting the exact geometry of the clean render (`labels.fit_clean_geometry`)

The clean image `0001` is a computer render, so its layout is exact. We find it by sliding the **known
ground-truth signal** over the image's dark (non-red) pixels:

1. A "trace darkness" map: pixels that are dark and not red/pink (the grid is coloured, the trace is black).
2. For the 10 s rhythm row, a coarse grid search over the **t = 0 column** and the **baseline row**, then a fine
   search that also fits **px/mm**.
3. Each of the other three rows: search its baseline.

Result: on 937 of 977 records the layout is **identical**: x0 = 117.75 px, **7.874 px/mm (exactly 200 DPI)**,
row baselines at 707.75 / 991.25 / 1274.5 / 1534.0 px. On 40 records the initial guess picked the header text
line instead of a low-amplitude trace row. This was fixed by starting the search from the known baselines, and
training additionally drops any record whose fit scores below a threshold.

#### A3. The training targets: column-wise curve + stroke

For every record we render two targets in the canonical 2200×1700 frame:

- **curve**: in every pixel column of every lead, a 1-D Gaussian (σ = 1 px) centred on the **true signal value at
  that column's centre time**. Exactly one "point" per column.
- **stroke**: the trace drawn as a 3 px polyline (the full ink).

**Why a column-wise curve?** With only a stroke mask, a steep QRS edge occupies a long vertical run of pixels in
one column, and the extracted path takes a short cut through it, clipping the peaks. Measured on synthetic ECGs
with a *perfect* prediction:

| Target | SNR at 8 px/mm | SNR at 4 px/mm |
| --- | --- | --- |
| stroke mask + Viterbi | 10–11.5 dB | 3–4 dB |
| **column-wise curve + Viterbi** | **23.6–24.5 dB** | **20.5–21.4 dB** |

The network therefore predicts **both**: the curve (used for extraction) and the stroke (auxiliary task;
used for layout and for the overlay).

#### A4. Transferring labels to the degraded images (`registration.py`, `scripts/make_labels.py`)

The 8 degraded images of a record show the **same** ECG as its clean render, so we register clean → degraded and
warp the degraded image into the clean frame, where the labels are known exactly:

1. **SIFT** keypoints (20,000 per image), **FLANN** matching with Lowe's ratio test (0.75), one-to-one matches.
2. **MAGSAC** robust homography, with a plausibility check (the page must map to a convex, non-mirrored quad
   of reasonable size; this rejects collapsed solutions).
3. **Thin-plate spline (TPS)** on the homography residuals, for curled and wrinkled paper.
4. **Label-driven refinement.** For overlapping 160 px tiles, find the sub-pixel shift that moves the label
   curve onto the most ink, then fit a smooth TPS correction field. Two iterations.
5. **Quality control.** Per 256 px tile, measure the residual offset; a pair passes if ≥ 90 % of tiles are within
   1.5 px. Failing pairs are dropped.
6. Warp the degraded image into the canonical frame and save it as a training pair.

| Registration stage | tiles within 1.5 px |
| --- | --- |
| homography + TPS | 0.85 |
| + label-driven refinement | **0.99** |

At scale (4 parallel Kaggle CPU jobs, ~45 s per record), 83–96 % of images pass QC depending on type (phone
photos fail most). This gives **6,498 training images** in the canonical frame.

#### A5. Synthetic pages (patched ecg-image-kit, `scripts/make_synthetic.py`)

Synthetic pages provide **layouts the competition does not have** (needed for the detector and for overlapping
leads) with exact labels. Our patch to ecg-image-kit (`third_party_patches/ecg-image-kit.patch`):

- supports **several rhythm strips** (e.g. II, V1, V5);
- stores **separate calibration-pulse boxes** and trace-only lead boxes. Upstream merges the pulse into the first
  lead's box, and its augmentation step drops it entirely;
- uses the **standard clinical lead order** for 6x2 and 12x1;
- fixes a crash when there is no rhythm strip, and a temp-file race when handwriting is rendered in parallel.

Each page is drawn from PTB-XL folds 1–8 at 200 DPI. Layouts: 3x4+II (40 %), 3x4 + 3 rhythm (20 %), 6x2+II
(20 %), 12x1 (20 %); the LeadNet batch uses 40 % 12x1. Random degradations: creases/wrinkles 50 %, noise +
colour temperature + rotation ±2° 60 %, handwriting 25 %, black-and-white 20 %, printed header 50 %, calibration
pulse 90 %, random grid colours. The raw output (~12 MB/page) is converted into compact training files: JPEG,
YOLO boxes, curve/stroke targets, **each lead's own curve**, and metadata.

---

### Part B — The models

#### B1. Page segmentation model: U-Net (and SegFormer, compared)

| | U-Net (**used**) | SegFormer (compared) |
| --- | --- | --- |
| Architecture | `smp.Unet`, ResNet34 encoder (ImageNet), scSE decoder attention, 24.6M params | `nvidia/mit-b2` + a light full-resolution refinement head (SegFormer predicts at ¼ resolution), 27.4M params |
| Input | RGB, 512×1024 crops of the canonical page (training); tiled full page (inference) | same |
| Output | 2 channels at full resolution: **curve**, **stroke** | same |
| Loss | curve: weighted BCE (positives ×20) + 0.5 Dice; stroke: BCE + Dice, weight 0.5 | same |
| Optimiser | AdamW, lr 3e-4, cosine schedule, 300 warm-up steps, AMP, batch 6, 4,800 crops/epoch, 30 epochs | lr 1e-4, weight decay 1e-2 |
| Training time | 6.0 min/epoch on a T4 | 12.6 min/epoch |
| **Validation SNR** | **18.2 dB** | 16.5 dB |

**Augmentation** (albumentations): small affine jitter (scale ±7 %, rotation ±1.5°, shear ±1°, shift ±2 %; this
teaches tolerance to imperfect test-time rectification), hue/saturation, grayscale, channel shuffle,
brightness/contrast, gamma, random shadows, blur / motion blur / downscaling, Gaussian noise, JPEG compression
(quality 35–95).

**Why U-Net won:** better on every image type (by 0.6–3 dB) and twice as fast. The traces are 1–2 px thin;
U-Net's full-resolution skip connections keep them sharp, while SegFormer works at ¼ resolution. Averaging both
models gave no gain (18.1 vs 18.3 dB), so **the signal comes from U-Net alone**. SegFormer is kept only as a
**second opinion** whose disagreement feeds the quality flags.

#### B2. Layout detector: YOLO11s + lead-name reader (`layout/yolo.py`, `layout/lead_names.py`)

For pages that are not the standard 3x4 layout, the system must find **where each lead is** and **which lead it
is**.

- **YOLO11s** (9.4M params) detects 3 classes on the page: **lead trace**, **calibration pulse**, **lead-name
  label**. Trained 60 epochs at 1280 px on 2,653 synthetic pages (no flips; small rotation; mosaic 0.5).
- A small **CNN name reader** (3 conv blocks on 32×64 grey crops) classifies each name label as one of the 12
  leads. Trained on 34,401 crops from the synthetic metadata.
- **Pairing**: each name is assigned to the trace it labels by **Hungarian assignment** (cost = horizontal distance
  between the name and the trace start + 2 × vertical gap, with gating). Each pulse is paired with the first trace
  of its row.

Results on 140 held-out pages: **mAP50 0.995**, mAP50-95 0.941 (trace 0.845, pulse 0.995, name 0.983); name
reader **99.9 %** correct.

**Inference at 1024 px, not 1280.** YOLO's box regression reaches at most ~15 strides either side of an anchor
(~960 px at the network input). At 1280 px, every 10 s strip (1,968 px on the page) was cut to ~8.4 s. At 1024 px
it fits: lead counts exact, names 99–100 % correct on every layout, box edges within 0.8 px (median).

#### B3. LeadNet: lead-conditioned extraction for overlapping leads (`segment/leadnet.py`)

The page model predicts **one curve map shared by all leads**. Where traces of neighbouring rows overlap (12x1
pages, tall QRS complexes), the extraction can follow the wrong trace.

- **Input**: a 448×512 crop around **one** lead + a **4th channel marking that lead's box**.
- **Output**: only that lead's curve.
- U-Net (ResNet34). The box mask comes in two styles during training: *tight* (as YOLO detects it, jittered
  ±6 px) and *band* (time extent × a horizontal band, as the fixed layout provides).
- Trained on 3,538 synthetic pages (12x1-heavy), 25 epochs.

| Held-out synthetic pages, true boxes, median per-lead SNR | 12x1 | other layouts |
| --- | --- | --- |
| page U-Net (shared curve map) | 14.8 dB | 18.1 dB |
| **LeadNet** | **26.8 dB** | **26.1 dB** |

On competition pages the page U-Net stays slightly better (18.4 vs 16.8 dB). LeadNet never saw a competition
image, and fine-tuning it on competition pages made it worse (16.2 dB). So **LeadNet is used in generic mode**,
and the page U-Net in template mode.

#### B4. Diagnosis classifier (`classify/`)

- **Labels** (PTB-XL standard): 5 diagnostic superclasses **NORM, MI (infarction), STTC (ST/T change),
  CD (conduction disturbance), HYP (hypertrophy)** + **AFib** (rhythm statement), multi-label.
- **Input: 100 Hz, layout-masked.** Each lead is kept only in the 2.5 s window a 3x4 printout shows (lead II in
  full), and each lead's mean is removed. This is exactly what a digitised printout can provide, so the classifier
  sees the same kind of input at training and at use.
- **Model**: xresnet1d50 (1-D ResNet, kernel 5, avg+max pooling head, 18.5M params), BCE loss, AdamW + one-cycle,
  40 epochs, batch 128.
- **Augmentation mimicking digitisation errors**: per-lead time jitter ±30 ms, gain ±15 %, noise, baseline wander.
- Alert thresholds: chosen per class on fold 9 to maximise F1.
- **Test (fold 10) macro AUROC 0.930** (NORM 0.944, MI 0.922, STTC 0.929, CD 0.908, HYP 0.898, AFib 0.979). This is
  on par with the published PTB-XL benchmark on full 10 s signals.

#### B5. Per-lead quality model (`quality.py`, `scripts/calibrate_quality.py`)

Per-lead features, all available at inference:

| Feature | Meaning |
| --- | --- |
| coverage | fraction of the lead's columns where the extracted path sits on confident trace (p > 0.5) |
| mean confidence | mean trace probability along the path |
| amplitude | log peak-to-peak (catches jumps to another trace) |
| **ensemble SNR** | U-Net vs SegFormer disagreement: power of the mean signal ÷ mean squared deviation between the two (a "predicted SNR") |

A **logistic regression** predicts **P(true lead SNR < 3 dB)**, fitted on 9,504 validation leads (with and
without the ensemble feature). Thresholds are chosen on validation: **unreadable** at 50 % precision, **check** at
60 % recall. On the 11,880 **test** leads: AUROC **0.867**; "unreadable" is right 78 % of the time when it fires.

---

### Part C — What happens to one photo (inference)

This is the exact sequence the `Digitiser` (`pipeline.py`) runs, in the app and in the Kaggle notebook.

#### C1. Rectification — template mode (standard 3x4 + rhythm pages)

Goal: put the photo into the **canonical frame** (2200×1700 px, 7.874 px/mm) where the layout is known exactly.

1. **SIFT against a page template.** The template is the median of clean renders with the traces and the variable
   header text in-painted away; what remains is identical on every page: grid, lead labels, calibration pulses,
   separators, footer.
2. FLANN matching, one-to-one, **MAGSAC homography** with the plausibility check, then a **smooth TPS**.
3. **Grid refinement.** For each 192 px tile, normalised cross-correlation (`matchTemplate`) between the
   template's grid lines and the warped photo's grid lines, over ±12 px. The 5 mm major lines make the match
   unique. Tiles are kept only if they agree with their **spatial neighbours**. This matters: an earlier version
   compared each tile with the page-wide median and threw away exactly the real stretch near the right edge of
   scans, which cost ~10 dB on scans. The accepted offsets are fitted with a TPS and composed with the warp; 2
   iterations.
4. OpenCV's random generator is seeded, so results are **reproducible**.

Accuracy vs the label-refined warp: median **0.95 px**, 95th percentile **3.9 px** (homography + TPS alone: 1.4 px /
10 px).

#### C2. Rectification — generic mode (any layout)

1. If the sheet's outline is visible (a photo on a desk), find the 4 corners and **warp it flat** (homography);
   resize to 2200 px wide.
2. **Pass 1**: run YOLO and the page U-Net.
   - **Rotation from the ECG itself**: inside each detected lead, fit a **Theil–Sen** robust line to the curve's
     per-column position. The isoelectric baseline is horizontal on paper, and QRS spikes are outliers the median
     slope ignores. Take the median over leads.
   - **Scale from content with known size**: calibration pulses (1 mV = **10 mm** tall) and lead widths vs the
     standard durations (2.5/5/10 s at 25 mm/s).
3. If tilted by > 0.15° or off-scale by > 2 %, **correct and detect again**.

This replaced grid-period heuristics that, on dense 12x1 pages, misread the scale by up to 40 % and "deskewed" by
±6°.

#### C3. Segmentation — tiled inference (`segment/infer.py`)

The canonical page is split into overlapping 512×1024 tiles (128 px overlap), each run through the U-Net (and
SegFormer, for quality); predictions are blended with linear ramps at tile borders. Output: two probability maps
the size of the page, **curve** and **stroke**.

#### C4. Layout — where each lead is and which time window it shows

- **Template mode**: the fixed canonical geometry. 3 rows × 4 columns of 2.5 s leads (row 1: I, aVR, V1, V4;
  row 2: II, aVL, V2, V5; row 3: III, aVF, V3, V6) + the 10 s lead II rhythm strip; column *c* covers
  [2.5c, 2.5c + 2.5) s. Each lead's search band is its baseline **±0.75 row spacing**. The bands overlap on
  purpose, because tall complexes cross into the next row; this raised the perfect-label ceiling from 25.9 to
  29.1 dB.
- **Generic mode**: YOLO boxes + names (B2). Each lead's printed duration is **snapped to 2.5, 5 or 10 s**, and its
  time scale is **its own box width ÷ that duration**. A lead printed twice (short copy + rhythm strip) keeps the
  longer copy. Pulse heights correct the voltage gain.

#### C5. Signal extraction — Viterbi path + calibration (`extract.py`)

For each lead, inside its band of the curve map **P** (H rows × W columns), find one row y(x) per column:

**Dynamic programming (Viterbi)**

$$\min_{y} \sum_x \Big[-\log\big(P(y_x, x) + \varepsilon\big) + w\Big(\tfrac{y_x - c}{H}\Big)^2\Big] + \lambda \sum_x |y_x - y_{x-1}|$$

- emission: −log probability (stay on the trace);
- a weak quadratic prior toward the lead's own baseline *c* (w = 2), to stay in the right row where traces overlap;
- transition: λ = 0.05 per pixel of vertical jump, to keep the path continuous across small gaps.

The L1 transition is solved **exactly in O(H·W)** with a running-minimum (distance-transform) trick, fully
vectorised over rows.

**Sub-pixel refinement**: a probability-weighted mean of the rows within ±2 px of the path.

**Calibration** (standard paper: 25 mm/s, 10 mm/mV):

- voltage: mV = (baseline − y) / (10 · px/mm). In generic mode the baseline is the median level; the metric and
  the classifier ignore per-lead offsets anyway.
- time: t(x) = t₀ + (x + 0.5 − x₀) / (px per s), where px/s is the lead's own width/duration;
- resample to the requested sampling rate by linear interpolation over [t₀, t₁).

In **generic mode**, the same extraction runs on **LeadNet's** single-lead probability strip instead of the
shared curve map.

#### C6. Per-lead quality flags (`quality.py`)

Compute the features (B5) for every lead, including the U-Net vs SegFormer disagreement. The calibrated model gives
P(unreliable) → **ok / check / unreadable**, plus an amplitude sanity check. The summary line reads, for example,
*"Usable, but check lead(s) V4"* or *"Re-take the photo: lead(s) V3 unreadable"*.

#### C7. Diagnosis and alerts

The digitised leads are resampled to 100 Hz, placed in the 3x4 + rhythm layout mask (C4), mean-removed and fed to
the classifier. Classes above their tuned thresholds become **alerts** (e.g. *"Possible myocardial infarction
(p = 0.86)"*). If an alert coincides with unreadable leads, the user is told to interpret it with care.

#### C8. Outputs

- the rectified page with each lead's **extracted path drawn on the ink**, coloured green / orange / red by quality;
- a 12-lead plot (+ 10 s rhythm strip);
- the quality table (status, P(unreliable), coverage, confidence, notes);
- classifier probabilities and alerts;
- **CSV** (common 10 s time base, NaN outside each lead's printed window) and **WFDB** (.hea/.dat, zipped) exports.

---

## 6. How it is evaluated

**The competition metric** (`metrics.py`, an exact copy of the official Kaggle metric, unit-tested against its
doctests):

1. per lead, the prediction may be shifted in time by up to ±0.2 s (cross-correlation) and by any vertical offset
   (Brent minimisation): both are optimised away;
2. signal power Σ(true²) and noise power Σ(true − pred)² are **summed over the 12 leads** of an image → one linear
   SNR per image;
3. final score = **10 · log₁₀(mean of the per-image linear SNRs)**, in dB (higher is better).

**Evaluation levels**:

| Level | What it isolates |
| --- | --- |
| validation during training | segmentation + extraction, with the label-quality alignment |
| end-to-end held-out (`ecg-eval`) | the full pipeline on raw images, real test-time rectification, 198 held-out records × 9 types |
| diagnosis agreement | does the digitised signal give the same diagnosis as the original? |
| Kaggle late submissions | the hidden competition test set |

---

## 7. Results

### 7.1 Segmentation (validation, training-quality alignment)

| Model | 0001 | 0003 | 0004 | 0005 | 0006 | 0009 | 0010 | 0011 | 0012 | **all** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U-Net | 24.1 | 18.0 | 16.9 | 16.9 | 15.9 | 15.9 | 15.7 | 14.4 | 14.9 | **18.2** |
| SegFormer | 22.9 | 16.4 | 14.0 | 15.6 | 12.9 | 14.2 | 13.4 | 13.8 | 11.4 | 16.5 |

### 7.2 Full pipeline on held-out records (real rectification, no labels)

| Split | all | 0001 | 0003 | 0004 | 0005 | 0006 | 0009 | 0010 | 0011 | 0012 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| val (88 records) | **17.1** | 23.3 | 15.0 | 15.2 | 13.0 | 17.4 | 13.6 | 14.2 | 14.9 | 14.8 |
| test (110 records) | **17.5** | 23.4 | 15.6 | 15.7 | 13.6 | 17.9 | 13.0 | 15.1 | 15.5 | 15.5 |

### 7.3 Application-level proof: same diagnosis from the digitised signal (test records)

| | NORM | MI | STTC | CD | HYP | AFib |
| --- | --- | --- | --- | --- | --- | --- |
| AUROC, original signal | 0.950 | 0.909 | 0.949 | 0.867 | 0.923 | 0.904 |
| AUROC, digitised signal | 0.938 | 0.901 | 0.940 | 0.873 | 0.875 | 0.912 |
| κ (alerts agree) | 0.95 | 0.92 | 0.95 | 0.97 | 0.74 | 1.00 |

Diagnostic accuracy barely changes and the alerts agree almost perfectly. Hypertrophy is the most sensitive,
because it depends on exact QRS amplitudes.

### 7.4 Quality flags (test leads)

| | AUROC | unreadable: precision / recall / flagged | median true SNR ok / check / unreadable |
| --- | --- | --- | --- |
| ensemble (U-Net + SegFormer) | 0.867 | 78 % / 10 % / 0.5 % | 16.8 / 11.5 / 0.7 dB |

On average the flags separate quality well, and "unreadable" is a high-precision alarm. **Per individual lead they
are still noisy** (see §10).

### 7.5 Generic mode (held-out synthetic pages, incl. rotated; median per-lead SNR)

| | 12x1 | 3x4 + 3 rhythm | 3x4 + II | 6x2 + II |
| --- | --- | --- | --- | --- |
| first version | −4.4 | 19.4 | 10.8 | 20.4 |
| **final** (content rectification, YOLO at 1024, LeadNet) | **11.4** | **16.5** | **16.2** | **15.7** |

### 7.6 Kaggle competition (late submissions, offline notebook)

| Version | Change | Public | Private |
| --- | --- | --- | --- |
| v1 | U-Net + template rectification + Viterbi | 14.28 | 13.95 |
| v2 | + neighbour-consistent grid refinement (scan fix) | **15.44** | **15.51** |

A public score of 15.44 would rank about 853 of 1,425 teams (median 16.47, top 23.5).

---

## 8. Deployment

- **Gradio app** (`app/app.py`). Upload a photo, choose template or generic mode and a sampling rate, click
  *Digitise*. ~7.6 s per page (template) / ~9 s (generic) on an Apple M4 Pro. Models used: U-Net (ONNX Runtime),
  SegFormer (TorchScript, quality only), YOLO + name reader + LeadNet (generic mode), classifier (ONNX),
  calibrated quality model.

  ```bash
  conda run -n ecg python app/app.py --artifacts artifacts/app --port 7860   # → http://127.0.0.1:7860
  ```

- **Public hosting (Hugging Face Space, on hold).** `deploy/push_space.py` packs the `ecgdigit` package, the
  Gradio UI, the models and 4 example pages into a Space (pinned CPU requirements) and uploads it. To publish
  nothing derived from competition images, the page template was rebuilt from ecg-image-kit renders (aligned with
  the competition template to < 0.01 px; template-mode SNR 18.7 vs 18.4 dB on the local records). The examples are
  rendered from held-out PTB-XL records (`deploy/make_examples.sh`). On 2 CPU threads a page takes 31–39 s. The
  upload is on hold because Hugging Face now requires a PRO subscription for Gradio Spaces on CPU.

- **Kaggle submission** (`kaggle/kernels/ecg-submit`). Offline (no internet), using a TorchScript model, so only
  torch / OpenCV / NumPy / SciPy / pandas are needed. Each lead is resampled to exactly the requested number of rows.
  ~6–8 s per image on a T4.
- **Training infrastructure** (`kaggle/`). Code and models are uploaded as private Kaggle datasets; jobs (label
  generation shards, training, evaluation, synthetic generation) are defined in `kaggle/kernels.py` and pushed and
  monitored through the Kaggle API.

---

## 9. Key findings and engineering lessons

1. **Predict a column-wise curve, not just a mask.** Same network, same data: the perfect-prediction ceiling rises
   from ~11 to ~24 dB.
2. **Time-scale precision dominates the metric.** A 0.15 % scale error costs ~8 dB on the 10 s strip, because the
   metric removes only one constant shift per lead. Hence exact geometry fits, per-lead time scales, and
   standard-duration snapping.
3. **Search bands must overlap.** Tall QRS complexes cross rows (25.9 → 29.1 dB ceiling).
4. **Outlier rejection must be local.** A page-wide median removed the real stretch near scan edges (scans 8 →
   15.7 dB once fixed).
5. **Know your detector's limits.** YOLO's box regression cannot exceed ~30 strides, so a 10 s strip needs the
   1024 px input.
6. **Measure rectification from the content.** Trace slopes and calibration pulses beat grid heuristics on dense
   or colourful pages.
7. **Leakage control end to end.** Splits come from PTB-XL folds, so the diagnosis check uses ECGs no model has
   seen.
8. **Infrastructure robustness matters.** A multiprocessing pool hang lost a 12 h job. Stall detection + time
   budgets fixed it, and the re-run confirmed a worker had died.
9. **Negative results are documented too**: SegFormer < U-Net; averaging both models gives no gain; fine-tuning
   LeadNet on competition pages did not help.

---

## 10. Limitations and future work

- **Phone photos** remain the hardest images (~13 dB); the hidden test set scores ~2 dB below our held-out records.
  A stronger alignment, e.g. dense deep matching (LoFTR/RoMa) against the template as top Kaggle teams used, is the
  biggest remaining lever.
- **Per-lead quality flags are noisy.** A learned per-lead quality network (lead crop + probability strip →
  predicted SNR) would make "re-take this lead" decisions more reliable.
- **Generic mode** still loses ~8–10 dB to perfect-input ceilings on rotated, wrinkled pages. When a rhythm strip
  has very large baseline wander, YOLO can add a duplicate box over it. A lead label is then paired with the
  duplicate, so two leads are read from the same row, and the quality flags do not catch it. A check for two leads
  tracing the same path would fix this. A stricter box-overlap filter would not, because real boxes overlap
  heavily on 12x1 pages.
- The classifier has only been validated on PTB-XL-derived data; it is a research prototype, **not a medical
  device**.

---

## 11. Glossary

| Term | Meaning |
| --- | --- |
| **Lead** | one of the 12 ECG views (I, II, III, aVR, aVL, aVF, V1–V6) |
| **3x4 + rhythm** | 3 rows × 4 columns of 2.5 s leads + a 10 s lead II strip |
| **Calibration pulse** | the 1 mV (10 mm tall) rectangle at the start of a row |
| **SNR** | signal-to-noise ratio in dB: 10·log₁₀(signal power / error power) |
| **Homography** | a projective transform that flattens a photographed plane |
| **TPS (thin-plate spline)** | a smooth non-rigid warp for curled or wrinkled paper |
| **SIFT / FLANN / MAGSAC** | keypoint detector / fast approximate matcher / robust model fitting |
| **Viterbi / dynamic programming** | finds the globally best path through a probability map |
| **U-Net / SegFormer** | CNN / transformer segmentation architectures |
| **YOLO, mAP** | one-stage object detector; mean average precision of detections |
| **AUROC, κ** | ranking quality of a classifier; agreement between two raters beyond chance |
| **Canonical frame** | the 2200×1700 px, 200 DPI page coordinate system where the layout is known |
