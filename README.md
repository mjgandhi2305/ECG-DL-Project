# ECG photo → digital 12-lead ECG

Take a phone photo or scan of a paper ECG and get back:

* the **12-lead digital signal** (mV, at the record's sampling rate),
* a **quality flag per lead** ("re-take, lead V3 unreadable" instead of a confident wrong trace),
* **automated alerts** (AFib, ST changes, ... from a PTB-XL classifier),
* an **export** of the signal (CSV / WFDB).

Built on the PhysioNet "Digitization of ECG Images" Kaggle rerun (2025), PTB-XL and ecg-image-kit.
Project spec: [`Claude.md`](Claude.md).

**Full explanation (problem, technologies, architecture, every pipeline step in detail):
[`docs/PROJECT_EXPLAINED.md`](docs/PROJECT_EXPLAINED.md)**

> This repo holds **code only**. Datasets, generated images, labels, embeddings and model
> weights are not committed (see `.gitignore`); everything is reproducible from the scripts below.

---

## Status

| Phase | Component | Status |
| --- | --- | --- |
| 1 | Competition metric (official copy + tests) | ✅ done |
| 1 | Label generation: geometry fit on clean render → curve + stroke targets | ✅ done |
| 1 | Registration clean → degraded (SIFT + homography + TPS + label-driven refinement, QC) | ✅ done (LoFTR fallback written, untested) |
| 1 | Viterbi signal extraction + calibration | ✅ done |
| 1 | Fixed 3x4 + rhythm layout estimation | ✅ done |
| 1 | Training data: 977 records × 9 image types in the canonical frame | ✅ generated on Kaggle (4 CPU shards); QC pass 83–96 % per type |
| 1 | Segmentation models: U-Net and SegFormer (2-channel) | ✅ both trained; U-Net wins (18.2 vs 16.5 dB) |
| 1 | Training loop with metric-based validation | ✅ verified locally (15.2 dB on an unseen record after 3 min) |
| 1 | Competition record → PTB-XL id matching, train/val/test split | ✅ all 977 matched (corr ≥ 0.978): 779 / 88 / 110 |
| 1 | Test-time rectification: template mode (SIFT + grid refinement) | ✅ done; generic mode written, untested on photos |
| 1 | End-to-end digitiser (`pipeline.py`) + per-lead quality v1 | ✅ runs; quality flags not calibrated yet |
| 1 | Kaggle kernels: matching, labels (4 shards), training, offline submission | ✅ written; matching + labels running |
| 1 | TorchScript / ONNX export | ✅ verified (ONNX vs PyTorch max diff 2e-4) |
| 2 | YOLO layout detector (lead / pulse / name) + lead-name reader | ✅ mAP50 0.995 / mAP50-95 0.941; names 99.9 % |
| 2 | Generic mode (any layout): content-based rectification + YOLO + LeadNet | ✅ 11–17 dB median lead SNR on held-out synthetic pages |
| 2 | LeadNet: lead-conditioned extraction for overlapping leads | ✅ trained; 12x1 median lead SNR 14.8 → 26.8 dB |
| 2 | Synthetic pages: patched ecg-image-kit, 4 layouts | ✅ 4k per-lead pages (2nd account) + 2.5k re-run of shard 0 (main) |
| 3 | Per-lead uncertainty: U-Net/SegFormer disagreement + calibrated logistic P(unreliable) | ✅ test AUROC 0.867 for bad leads; per-lead decisions still noisy |
| 3 | PTB-XL classifier (5 superclasses + AFib, layout-masked, xresnet1d50) | ✅ trained: test macro AUROC 0.930 |
| 3 | Digitised-vs-original diagnosis agreement (folds 9–10) | ✅ κ 0.73–0.98, AUROC almost unchanged |
| 4 | Gradio app: overlay, 12-lead plot, quality table (P(unreliable)), alerts, CSV/WFDB export | ✅ trained models; template + generic mode |
| 4 | Public hosting: Hugging Face Space bundle (`deploy/`), template rebuilt from ecg-image-kit, synthetic examples | ✅ staged and tested locally; ⏸ on hold (HF now requires PRO for Gradio Spaces) |

---

## Pipeline

```text
 photo / scan
     │
     ▼
 ┌──────────────────────────┐   template mode (competition layout): SIFT + homography + TPS
 │ 1. Rectification          │   against the ecg-image-kit page template
 │    → canonical page frame │   generic mode (any printout): page corners + grid deskew + grid scale
 └──────────────────────────┘   output: 2200x1700 px page at 200 DPI (7.874 px/mm)
     │
     ▼
 ┌──────────────────────────┐   U-Net (ResNet34) or SegFormer (MiT-B2 + full-res head)
 │ 2. Trace segmentation     │   tiled 512x1024 inference, 2 output channels:
 │    (2-channel)            │     ch0 curve  – column-wise heatmap of the signal value
 └──────────────────────────┘     ch1 stroke – full ink stroke of the trace (auxiliary)
     │
     ▼
 ┌──────────────────────────┐   Phase 1: fixed 3x4 + rhythm-strip layout from row profile
 │ 3. Layout                 │   Phase 2: YOLO detector for lead boxes + calibration pulse
 └──────────────────────────┘
     │
     ▼
 ┌──────────────────────────┐   per lead: Viterbi path (−log p emission + λ|Δy| transition,
 │ 4. Signal extraction      │   exact O(H·W) L1 distance-transform DP), sub-pixel refine,
 └──────────────────────────┘   px → mV (10 mm/mV) and px → s (25 mm/s), resample to fs
     │
     ▼
 ┌──────────────────────────┐
 │ 5. Per-lead quality       │   coverage / confidence along the path, ensemble disagreement
 └──────────────────────────┘   → ok / check / unreadable
     │
     ▼
 ┌──────────────────────────┐
 │ 6. Diagnosis + alerts     │   1D-CNN trained on PTB-XL (NORM/MI/STTC/CD/HYP + AFib)
 └──────────────────────────┘
```

---

## Data

| Dataset | Use | Where |
| --- | --- | --- |
| PhysioNet – Digitization of ECG Images (Kaggle 2025) | Images + ground-truth signals for training/eval | `kaggle competitions download -c physionet-ecg-image-digitization` (~85 GB; used inside Kaggle notebooks, a small subset locally) |
| PTB-XL 1.0.3 | Record matching, classifier, synthetic data | physionet.org/content/ptb-xl |
| ecg-image-kit | Synthetic images with lead boxes (YOLO, pretraining) | github.com/alphanumericslab/ecg-image-kit |

**What the competition data looks like (checked on the data itself):**

* `train.csv`: 977 records, `fs` ∈ {250, 256, 500, 512, 1000, 1025} Hz (≈163 each), always 10 s.
* `train/{id}/{id}.csv`: 12 columns; short leads hold values only inside their 2.5 s window
  (NaN elsewhere), lead II is the full 10 s rhythm strip → standard **3x4 + II rhythm** layout.
* 9 images per record: `0001` clean ecg-image-kit render (2200×1700, 200 DPI); `0003`/`0011` colour scans,
  `0004`/`0012` B/W scans, `0005` phone photo, `0006` photo of a screen, `0009` stained/wrinkled photo,
  `0010` photo of colour print.
* The header of every image shows `ID: NNNNN_hr`: **the competition ECGs are PTB-XL records**
  (resampled). This matters for leakage in the downstream classifier (see Decisions).
* Submission: one row per sample, `id = {image_id}_{row}_{lead}`, `value` in mV;
  short leads have `fs·2.5` rows, II has `fs·10`.

**Metric** (`src/ecgdigit/metrics.py`, copied from the official Kaggle metric notebook and
unit-tested against its doctests): per lead, the prediction may shift up to ±0.2 s in time and any
amount vertically (both optimised away); signal and noise power are summed over the 12 leads into one
linear SNR per image; final score = `10·log10(mean of linear SNRs)`.

---

## How the training labels are made

The degraded photos/scans have no pixel labels, so they are derived:

1. **Fit the geometry of the clean `0001` render.** The ground-truth signal is slid over the image's dark
   (non-red) pixels to find the t = 0 column, px/mm and the 4 row baselines.
   Result on all dev records: **identical layout** (x0 = 117.75 px, 7.874 px/mm = 200 DPI,
   baselines 707.75 / 991.25 / 1274.5 / 1534.0 px).
2. **Render two targets** in that frame: `curve` (in every pixel column, a σ = 1 px Gaussian at the
   true signal value at the column's centre time) and `stroke` (the polyline drawn 3 px thick).
3. **Register `0001` → each degraded image**: SIFT (20k features) → ratio test → MAGSAC homography →
   thin-plate spline on the residuals.
4. **Label-driven refinement**: for overlapping 160 px tiles, find the sub-pixel shift that moves
   the label curve onto the most ink; fit a smooth TPS correction field; 2 iterations.
5. **QC**: per 256 px tile residual offset; pass if ≥ 90 % of tiles are within 1.5 px. Failing pairs
   retry with LoFTR (kornia) and are otherwise dropped.
6. Warp the degraded image into the canonical frame → training pair (image, curve, stroke).

| Dev records (4 × 8 degraded) | tiles within 1.5 px |
| --- | --- |
| homography + TPS | 0.85 |
| + label-driven refinement | **0.99** |
| pairs passing QC | 35 / 36 (one `0010` photo fails) |

Script: `scripts/make_labels.py` (multi-process, `--shard i/n` to stay under Kaggle's 20 GB output).

---

## Key findings so far

**Why a column-wise target (and not only a trace mask).** On synthetic ECGs with a *perfect*
prediction, extracting the signal from a full-stroke mask cuts off the tips of sharp QRS peaks:
on steep strokes one pixel column contains a long vertical run, and the smoothed path takes the short way
through it. A target that marks one point per column (the true value at the column centre) removes
the ambiguity:

| Perfect-prediction ceiling (synthetic) | 8 px/mm | 4 px/mm |
| --- | --- | --- |
| stroke mask + Viterbi | 10–11.5 dB | 3–4 dB |
| column-wise curve + Viterbi | **23.6–24.5 dB** | **20.5–21.4 dB** |

**Overlapping lead bands.** Large QRS complexes cross into the neighbouring row. Cropping each lead
at the midpoint between baselines clips them. Searching ±0.75 row spacing (Viterbi continuity keeps
the path on its own trace) raises the perfect-label ceiling on the real dev records from
25.9 dB to **29.1 dB**.

**Time-scale precision matters.** A 0.15 % horizontal scale error drifts 7 samples over the 10 s
rhythm strip and costs ~8 dB, because the metric only removes one constant time shift per lead.
The time extent is therefore taken from the curve map, which has no stroke thickness.

**Competition ↔ PTB-XL matching.** Lead II resampled to 100 Hz is correlated against all 21,799
PTB-XL records; the top 5 are re-ranked by the median per-lead correlation over the visible windows (a
median, because one record has a corrupted 32 mV V6). On the 544 records checked locally, every one
matched with correlation ≥ 0.978 and a margin ≥ 0.18 over the runner-up. The 4 dev records match exactly
the ids printed on their images (14823, 2570, 11899, 4033).

**Test-time rectification is the main gap.** Same small model, same held-out record:

| Rectification | Mean error vs label-refined warp | End-to-end SNR |
| --- | --- | --- |
| oracle (label-refined, training labels) | – | 15.2 dB |
| template SIFT + homography/TPS | median 1.4 px, p95 10 px | 10.9 dB |
| + grid refinement (per-tile NCC of grid lines vs template, TPS) | median 0.95 px, p95 3.9 px | **12.8 dB** |

The template has few features at the right edge of the page, so the homography alone drifts
(about 6 px at x ≈ 1900), stretching time inside V4–V6 and the end of the rhythm strip.
Two things fixed collapsed homographies: one-to-one matching and a plausibility check on the
mapped page quad. A first grid-refinement attempt (morphological line filter + phase correlation)
failed: the filter erased the dashed minor lines and phase correlation aliased to the wrong grid
period. Snapping each lead's time extent to the predicted curve did not help (−1.2 dB).

## Synthetic data and the layout detector (Phase 2)

**Generator.** ecg-image-kit at a pinned commit plus our patch (`third_party_patches/ecg-image-kit.patch`, applied
by `scripts/setup_ecg_image_kit.sh`). The patch:

* adds several rhythm strips (`--full_mode II,V1,V5`),
* stores **separate calibration-pulse boxes** (upstream merges them into the first lead's box and drops them
  after augmentation) and trace-only lead boxes,
* uses the standard clinical lead order for 6x2 and 12x1 (upstream reuses the 3x4 order),
* fixes a crash with no rhythm strip and a temp-file race in parallel handwriting.

ecg-image-kit needs Python 3.10 + TensorFlow 2.14. Locally it runs in a separate conda env `ecgkit`; on Kaggle
(Python 3.13) each kernel builds a 3.10 interpreter with `uv`.

**Data** (`scripts/make_synthetic.py`): 10,000 pages from PTB-XL folds 1–8 at 200 DPI. Layouts 3x4+II (40 %),
3x4 + rhythm II/V1/V5 (20 %), 6x2+II (20 %), 12x1 (20 %). Degradations: wrinkles/creases 50 %; noise, colour
temperature and ±2° rotation 60 % (pages are deskewed before detection, so rotation stays small); handwriting
25 %; B/W 20 %; printed header 50 %; calibration pulse 90 %; random grid colours. Each page is stored compactly
(JPEG, YOLO txt, curve/stroke PNGs, JSON metadata) and the raw kit output (~12 MB/page) is deleted.
Speed: ~0.8 s/page with 6 local workers.

**Detector** (`layout/yolo.py`): YOLO11s, imgsz 1280, 3 classes on the rectified page: lead trace, calibration
pulse, lead-name label. No flips; little rotation and moderate scale augmentation. A small CNN
(`layout/lead_names.py`) reads each name crop as one of the 12 leads. Names are paired to traces by Hungarian
assignment (name's left edge vs. trace start, plus vertical gap). Pulses are paired to the first trace of their
row and give a grid-independent voltage scale (1 mV = pulse height).

**Generic-mode geometry from detected boxes** (`layout/detected.py`). Each trace box becomes one lead.
Time comes from its offset from the first trace in its row (25 mm/s), the name from the name reader
(duplicated names: the widest copy keeps it), and the voltage scale is corrected by the calibration-pulse
height. Checked with the *true* boxes and a *perfect* curve map on unrotated synthetic pages:

| Layout | 3x4+II | 3x4 + 3 rhythm | 6x2+II | 12x1 |
| --- | --- | --- | --- | --- |
| median SNR | 25.2 dB | 23.5 dB | 24.0 dB | **0.9 dB** |

Two lessons. (1) Even 2° of residual rotation drops a lead's correlation from 1.0 to 0.5–0.9 (the slope reads as
baseline drift), so deskewing before extraction is essential. (2) **12x1 fails because the rows overlap**: large
complexes cross into the neighbouring rows, and a single shared curve channel cannot tell which trace is which.
Tighter bands and stronger priors do not fix it (best 3.2 dB). A real fix needs lead-conditioned extraction:
crop each detected lead and predict only that lead's curve (open item).

**LeadNet: lead-conditioned extraction for overlapping leads** (`segment/leadnet.py`). A U-Net (ResNet34)
with a 4th input channel marking one lead's box, trained to output only that lead's curve on
448×512 crops. Trained on 3,538 synthetic pages (12x1-heavy) from the second Kaggle account; 25 epochs
(~1.5 h on a T4). Like-for-like comparison on 24 **held-out** synthetic pages with the true boxes
(per-lead SNR in pixels against each lead's true curve):

| | median 12x1 | 10th pct 12x1 | median other layouts | 10th pct other |
| --- | --- | --- | --- | --- |
| page U-Net (shared curve map) | 14.8 dB | −3.9 dB | 18.1 dB | 6.8 dB |
| **LeadNet** | **26.8 dB** | **11.3 dB** | **26.1 dB** | **13.8 dB** |

On competition pages (template mode, official metric, 4 local records × 9 types) the page U-Net stays ahead:
**18.4 vs 16.8 dB**. LeadNet never saw a competition image. So generic mode (any layout, detected boxes) uses
LeadNet, and template mode / the Kaggle submission keep the page U-Net. A minority of leads still have large
jumps (>40 px) with both models (LeadNet halves them: 57 vs 111 of 316). These are what the quality flags
must catch.

**Why the first 10k run hung, and the fix.** `multiprocessing.Pool` waits forever when a worker process dies, so
all four main-account shards hung until Kaggle killed them at 12 h, and the output was lost. The generator now uses
`ProcessPoolExecutor` with stall detection (no finished image for 10 min → restart the pool and skip the in-flight
images) and a 10.5 h time budget. The re-run of shard 0 hit exactly this case: after ~3.5 h the log shows
*"BrokenProcessPool: a process in the process pool was terminated abruptly"*. The pool restarted and the run
finished: **2,499 / 2,500 pages, 100 % OK** (3x4+II 964, 3x4+3R 526, 6x2 514, 12x1 495), ~5.2 s per page on Kaggle's
4 CPUs.

**YOLO results** (YOLO11s, 60 epochs at 1280 px on 2,653 synthetic pages, 140 held-out pages): mAP50 **0.995**,
mAP50-95 **0.941** (lead trace 0.845, calibration pulse 0.995, lead name 0.983). The name reader is **99.9 %**
correct on 1,820 held-out name crops. **Inference runs at 1024 px, not 1280.** YOLO's box regression reaches at most
~15 strides either side of an anchor (~960 px at the network input), so at 1280 every 10 s strip (1,968 px on the
page) came out ~8.4 s long. At 1024: lead counts exact, names correct 99–100 % on every layout, box edges within
0.8 px (median) / 3.7 px (p90).

**Fine-tuning LeadNet on competition pages did not help** (with 8× synthetic replay; checkpoint chosen by pixel SNR):
competition pages 16.8 → 16.2 dB (better on scans and photos, worse on clean renders), held-out synthetic
12x1 median 26.8 → 25.1 dB. The original LeadNet is kept.

**Generic mode end to end** (`Digitiser(..., layout_detector=..., lead_model=...)`, `mode="generic"`):
1. warp the sheet flat if its outline is visible, resize to 2200 px wide;
2. pass 1: YOLO + page U-Net. **Rotation from the traces** (Theil–Sen slope of each detected lead's curve; the
   isoelectric baseline is horizontal on paper) and **scale from content with known size** (calibration pulses = 1 mV
   = 10 mm; lead widths vs 2.5/5/10 s). This replaced the grid heuristics, which on dense 12x1 pages misread the scale
   as 4.7–10.6 px/mm (true 7.87) and "deskewed" by ±6°;
3. if tilted (> 0.15°) or off-scale (> 2 %), correct and detect again;
4. each lead: printed duration snapped to 2.5/5/10 s, time scale = its own box width / duration (a 0.5 % stretch
   already drifts QRS by ~25 ms), LeadNet extraction with the detected box, pulse-based gain correction.

Median per-lead SNR (official alignment, true PTB-XL signal) on 24 held-out synthetic pages incl. rotated ones:

| | 12x1 | 3x4 + 3 rhythm | 3x4 + II | 6x2 + II |
| --- | --- | --- | --- | --- |
| first version (grid rectification, YOLO at 1280) | −4.4 | 19.4 | 10.8 | 20.4* |
| **final (content rectification, YOLO at 1024, LeadNet)** | **11.4** | **16.5** | **16.2** | **15.7** |
| final with the page U-Net instead of LeadNet | 7.1 | 15.2 | 15.1 | 14.5 |

(*few pages; the first version was unstable across runs.) The gap to the perfect-input ceiling (~24–26 dB with true
boxes) comes mainly from rectification of rotated, wrinkled pages.

## Downstream classifier

* **Labels**: the standard PTB-XL superclasses (NORM, MI, STTC, CD, HYP: any diagnostic SCP statement mapping
  to the class) + AFib (rhythm statement `AFIB`, 1,514 records).
* **Input**: 100 Hz, **layout-masked**. Each lead is kept only in its 2.5 s print window, lead II in full,
  and each lead's mean is removed (digitised leads have arbitrary vertical offsets). This is exactly
  what the digitiser can recover from a 3x4 + rhythm printout.
* **Augmentations** mimic digitisation errors: per-lead time jitter (±30 ms), gain error (±15 %),
  noise, baseline wander.
* **Model**: xresnet1d50 (fastai-style 1D ResNet, kernel 5, concat avg+max pooling), BCE, AdamW + one-cycle.
* **Splits**: PTB-XL folds 1–8 train (minus every competition record), fold 9 val (thresholds tuned for F1),
  fold 10 test.
* **Application-level proof** (next): on competition records in folds 9–10, compare the predictions from the
  digitised signal with those from the original signal.

## App

`python app/app.py --artifacts artifacts/app` (Gradio). Upload a photo and it returns:

* the rectified page with each extracted lead drawn in its quality colour (green ok / orange check / red unreadable),
* a 12-lead plot plus the 10 s rhythm strip,
* a per-lead quality table and a one-line verdict ("Re-take the photo: lead V3 unreadable"),
* classifier probabilities and alerts above the tuned thresholds,
* exports: CSV (common 10 s time base, NaN outside each lead's printed window) and WFDB (.hea/.dat, zipped).

`artifacts/app/` (produced by the training/export scripts, not committed) holds the best model of each kind:

| file | model | why this one |
| --- | --- | --- |
| `model.onnx` | U-Net page model (val 18.2 dB) | beats SegFormer on every image type |
| `segformer_ts.pt` | SegFormer | only as a second opinion: its disagreement with U-Net feeds the quality flags (AUROC 0.867 vs 0.839 single-model) |
| `canonical/` | page template + layout constants | template-mode rectification |
| `yolo.pt`, `name_reader.pt` | YOLO lead/pulse/name detector, lead-name reader | generic mode (any layout) |
| `leadnet.pt` | LeadNet (original, synthetic-trained) | generic-mode extraction; the competition fine-tune was worse |
| `classifier.onnx`, `classifier.json` | PTB-XL classifier + tuned thresholds | test AUROC 0.930 |
| `quality_model.json` | calibrated logistic P(lead unreliable) | ensemble + single-model variants |

Runtime on an M4 Pro: ~7.6 s per page in template mode (U-Net on ONNX/CPU, SegFormer on MPS), ~9 s in generic mode.

### Hosting (Hugging Face Space, on hold)

`deploy/` turns the app into a self-contained Hugging Face Space:

* `deploy/hf_space/`: Space entry point (`app.py`), Space card (`README.md`), pinned CPU requirements
  (torch 2.14.1+cpu, same versions as the dev env) and system packages.
* `deploy/push_space.py`: stages `src/ecgdigit` + the Gradio UI + an allow-list of `artifacts/app` models +
  example pages into `outputs/hf_space/`, then uploads with `huggingface_hub`. `--dry-run` only stages.
  It refuses to publish the competition-derived page template.
* `deploy/make_examples.sh`: renders the 4 example pages with ecg-image-kit from **held-out PTB-XL fold-10
  records** (CC-BY 4.0): AFib 3x4+II (wrinkled photo look), anterior MI 6x2+II, normal 12x1, MI + LVH + ischaemia
  3x4+3R. No competition image is published.
* **Template rebuilt from ecg-image-kit** (`scripts/make_template.py --kit-renders`): median of 8 clean kit
  renders with the traces in-painted (from the kit's `plotted_pixels`) and the header filled with blank grid
  copied 8 major squares lower (same phase). It lines up with the competition template to < 0.01 px, and
  template-mode SNR on the 4 local records × 9 types is **18.7 dB vs 18.4 dB** with the competition template.
  The app now uses this template; the Kaggle submission keeps the competition one.

Checks before upload: the staged Space ran end to end through Gradio (`gradio_client`). On CPU only with 2 threads
(like the free Space hardware) it takes 31–39 s per page, and all 4 examples get the right alerts (AFib p = 0.89;
MI + ST/T; no alert on the normal ECG; MI p = 1.00 on the MI/LVH page). The upload itself was refused:
Hugging Face now requires a PRO subscription for Gradio/Docker Spaces on CPU, so hosting is on hold. Once the
account has PRO, `python deploy/push_space.py` publishes `huggingface.co/spaces/mjgandhi2305/ecg-photo-digitiser`.

**Found while choosing the examples (generic mode, not fixed yet).** On a 3x4+3R page whose V1 rhythm strip has
very large baseline wander, YOLO adds a second, low-confidence box (0.61) over the V1 strip. The "II" label is
then paired with that box, so lead II and V1 are read from the same row (II −9.1 dB) and the real II strip is
left unnamed. The quality model does not flag it. Very high-voltage pages (LVH) can also mix up the rhythm
strips. A stricter duplicate-box NMS is not a safe fix: real lead boxes overlap with IoU up to 0.85 on 12x1
pages and 0.67 on 3x4+3R pages (synthetic ground truth). Checking for two leads that trace the same path would be
safer.

Bug fixed on the way: in generic mode a lead's estimated end time can overshoot 10 s by one sample, which crashed
the classifier input (`classifier_input` now clamps to the 10 s window).

**Label generation at scale (Kaggle, 4 CPU shards, ~45 s per record).** QC pass rate by image type,
from shards 0–1 (489 records):

| Type | 0003 | 0004 | 0005 | 0006 | 0009 | 0010 | 0011 | 0012 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pass | 95.7 % | 95.7 % | 84.3 % | 95.5 % | 83.4 % | 82.6 % | 94.9 % | 94.7 % |

Phone photos (0005, 0009, 0010) fail QC most often. On 937 records the clean-render geometry fit is
identical (row baselines std 0 px, x0 117.5–117.75 px, 7.874 px/mm). On the other **40 records (4 %)**
it initially failed: the 4 darkest rows were used to initialise the search, and that picked the header
text line instead of a low-amplitude trace row. Fixed by initialising from the known baselines. Training
also drops any record whose worst row score is < 0.4 (good fits score ≈ 0.65, failed ones ≈ 0.05),
and a fix kernel regenerates those 40 records.

**Classifier on layout-masked input (PTB-XL fold 10, test):**

| | NORM | MI | STTC | CD | HYP | AFib | macro |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AUROC | 0.944 | 0.922 | 0.929 | 0.908 | 0.898 | 0.979 | **0.930** |
| F1 (val-tuned threshold) | 0.853 | 0.727 | 0.748 | 0.744 | 0.578 | 0.875 | |

That is on par with the published PTB-XL superclass benchmark on full 10 s 12-lead signals
(~0.93 macro AUROC). Seeing only what a 3x4 + rhythm printout shows costs very little.

---

## Decisions log

| Topic | Decision |
| --- | --- |
| Compute | Hybrid: develop locally (Apple M4 Pro, MPS) on subsets, train on Kaggle GPUs |
| Scope | Phased MVP: end-to-end baseline first, then detector / uncertainty / classifier / app |
| Segmentation | Train **both** U-Net and SegFormer and compare |
| Seg output | 2 channels: column-wise curve (for extraction) + full stroke (auxiliary) |
| Resolution | Canonical 200 DPI page, 512×1024 training crops, tiled inference |
| Layout | Fixed 3x4 crop in Phase 1 → YOLO (ultralytics, AGPL-3.0) in Phase 2 |
| Labels | Registration of clean render to degraded images + ecg-image-kit synthetic pretraining |
| Registration | Classical first (SIFT/homography/TPS), LoFTR fallback |
| Rectification at test time | Template mode (competition layout, Kaggle) + generic mode (app) |
| Splits | Competition records mapped to PTB-XL ids; PTB-XL folds 9–10 held out for the digitiser **and** the classifier |
| Classifier | PTB-XL, 5 superclasses + AFib; trained on folds 1–8 with all competition records removed |
| App | Gradio |
| Kaggle | Also make late submissions to the competition |

Implementation defaults (changeable in `configs/`): U-Net ResNet34 encoder with scSE decoder attention;
SegFormer `nvidia/mit-b2`; loss = weighted BCE + Dice on the curve, BCE + Dice on the stroke (×0.5);
AdamW, cosine schedule, AMP.

---

## Repository layout

```text
src/ecgdigit/
  constants.py         leads, paper speed/gain, 3x4 + rhythm layout
  metrics.py           official competition metric (+ array helpers)
  render.py            synthetic ECG renderer, curve/stroke target rendering
  extract.py           Viterbi trace extraction + calibration
  digitise.py          probability maps + geometry → 12 lead signals
  labels.py            geometry fit on clean renders, target generation
  registration.py      SIFT/LoFTR registration, TPS, label-driven + grid refinement, QC, warping
  rectify.py           generic rectification: page quad, deskew, grid scale
  pipeline.py          end-to-end Digitiser (template / generic mode)
  quality.py           per-lead quality flags (coverage, amplitude, ensemble SNR)
  app_backend.py       app logic: analyse, overlay, plots, CSV/WFDB export
  classify/            PTB-XL labels + layout masking, xresnet1d, training
  kaggle_env.py        input discovery inside Kaggle kernels
  layout/fixed.py      fixed 3x4 + rhythm layout estimation
  layout/yolo.py       YOLO layout detector, name/pulse pairing, dataset builder
  layout/lead_names.py lead-name reader CNN
  layout/detected.py   geometry from detected boxes, standard durations, rotation/scale from content
  data/kaggle_ecg.py   competition data access
  segment/             models (U-Net, SegFormer), data/augmentations, losses, tiled inference,
                       training, TorchScript/ONNX export
scripts/
  make_labels.py       build canonical-frame training data (registration + QC)
  match_ptbxl.py       competition record → PTB-XL ecg_id, split by PTB-XL folds
  make_template.py     page template + layout constants (competition renders, or ecg-image-kit renders)
  predict_submission.py  offline submission writer
  make_synthetic.py    synthetic pages with the patched ecg-image-kit
  setup_ecg_image_kit.sh  clone ecg-image-kit at the pinned commit + apply our patch
  train_layout.py      train YOLO + lead-name reader
  eval_end_to_end.py   SNR per image type + digitised-vs-original diagnosis agreement
kaggle/
  push_code.py         upload code as private dataset mitengandhi/ecgdigit-code
  push_models.py       upload TorchScript weights + template as mitengandhi/ecgdigit-models
  kernels.py           define / push / poll / download the Kaggle kernels
app/app.py             Gradio UI
deploy/
  hf_space/            Hugging Face Space entry point, card, pinned CPU requirements
  push_space.py        assemble code + models + examples into a Space and upload it
  make_examples.sh     render the Space's example pages from held-out PTB-XL records
configs/               training configs (unet.yaml, segformer.yaml, debug_local.yaml)
third_party_patches/   ecg-image-kit.patch
tests/                 pytest: metric vs official doctests, extraction round-trips, layout masking, box pairing
```

---

## Setup

```bash
conda create -n ecg python=3.11 -y && conda activate ecg
pip install -e ".[train,app,dev]"
pytest -q                       # metric + extraction round-trip tests
```

Kaggle API: put your token in `~/.kaggle/access_token` (never commit it) and accept the competition rules.

```bash
# 1. upload the code, then run the Kaggle jobs (all private)
python kaggle/push_code.py -m "msg"
python kaggle/kernels.py push ecg-match-ptbxl ecg-make-labels-0 ecg-make-labels-1 ecg-make-labels-2 ecg-make-labels-3
python kaggle/kernels.py push ecg-train-unet ecg-train-segformer      # after the above finish
python kaggle/kernels.py status
python kaggle/kernels.py output ecg-train-unet                        # -> outputs/ecg-train-unet/

# 2. template + weights for inference, then the offline submission kernel
python scripts/make_template.py --labels <labels dir> --out artifacts/canonical
python kaggle/push_models.py --ckpt outputs/ecg-train-unet/run_unet/best.pt --canonical artifacts/canonical
python kaggle/kernels.py push ecg-submit
kaggle competitions submit -c physionet-ecg-image-digitization -f submission.csv \
    -k mitengandhi/ecg-submit -v <VERSION> -m "message"

# local development on a few records
python scripts/make_labels.py --data-root data/raw --out data/labels_dev --workers 4 --only-local
python -m ecgdigit.segment.train --config configs/debug_local.yaml --labels data/labels_dev \
    --data-root data/raw --splits <splits.csv> --out runs/debug
```

---

## Results

### Segmentation (U-Net ResNet34, 30 epochs, Kaggle T4, ~4 h)

6,498 training images (QC-passed, geometry-checked) from 779 records. Validation: 120 images from the PTB-XL
fold-9 records, with **training-quality alignment** (label-refined warp), so this measures segmentation +
extraction only.

| Type | 0001 | 0003 | 0004 | 0005 | 0006 | 0009 | 0010 | 0011 | 0012 | **all** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| val SNR (dB) | 24.1 | 18.0 | 16.9 | 16.9 | 15.9 | 15.9 | 15.7 | 14.4 | 14.9 | **18.2** |

It plateaued from about epoch 20 (17.8 → 18.2 dB).

### U-Net vs SegFormer (same data, loss, 30 epochs, validation with training-quality alignment)

| Model | params | min/epoch | best epoch | 0001 | 0003 | 0004 | 0005 | 0006 | 0009 | 0010 | 0011 | 0012 | **all** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U-Net (ResNet34, scSE) | 24.6M | 6.0 | 24 | 24.1 | 18.0 | 16.9 | 16.9 | 15.9 | 15.9 | 15.7 | 14.4 | 14.9 | **18.2** |
| SegFormer (MiT-B2 + full-res head) | 27.4M | 12.6 | 14 | 22.9 | 16.4 | 14.0 | 15.6 | 12.9 | 14.2 | 13.4 | 13.8 | 11.4 | **16.5** |

U-Net is better on every image type (by 0.6–3 dB) and trains twice as fast. Traces are 1–2 px thin: U-Net's
full-resolution skip connections keep them sharp, while SegFormer predicts at 1/4 resolution and our light
refinement head only partly recovers the detail. End to end on the 4 local records, averaging both models'
probabilities gave no gain (ensemble 18.1, U-Net 18.3, SegFormer 17.3 dB). So the **signal comes from U-Net
alone**, and SegFormer is kept only as an ensemble member whose disagreement with U-Net gives each lead a predicted SNR
(quality flags).

**Reproducibility.** Template registration used FLANN and MAGSAC with unseeded random sampling, so repeated runs
differed by up to ±2 dB per image type on 4 records. Seeding OpenCV's RNG makes the pipeline deterministic
(identical signals on re-runs).

### Final end-to-end on held-out records (Kaggle `ecg-eval` v2: scan fix, deterministic registration)

| Split | all | 0001 | 0003 | 0004 | 0005 | 0006 | 0009 | 0010 | 0011 | 0012 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| val (88 records) | **17.1** | 23.3 | 15.0 | 15.2 | 13.0 | 17.4 | 13.6 | 14.2 | 14.9 | 14.8 |
| test (110 records) | **17.5** | 23.4 | 15.6 | 15.7 | 13.6 | 17.9 | 13.0 | 15.1 | 15.5 | 15.5 |

The scan fix holds on all held-out records (test 0003/0004: 8.1/7.9 → 15.6/15.7 dB). Diagnosis agreement
(test): κ 0.92–1.00 for NORM/MI/STTC/CD/AFib, 0.74 for HYP.

### Per-lead quality flags (Phase 3)

Features per lead: path coverage, mean confidence, amplitude and (with both models) the U-Net/SegFormer
disagreement ("predicted SNR"). A logistic model P(true lead SNR < 3 dB) is fitted on the 9,504 validation
leads; thresholds are chosen on validation (unreadable at 50 % precision, check at 60 % recall). Results on the
11,880 **test** leads (3.8 % bad):

| | test AUROC | unreadable: precision / recall / flagged | check-or-worse: recall / flagged | median true SNR ok / check / unreadable |
| --- | --- | --- | --- | --- |
| ensemble (U-Net + SegFormer) | **0.867** | 78 % / 10 % / 0.5 % | 53 % / 9 % | 16.8 / 11.5 / 0.7 dB |
| single model (app default) | 0.839 | 58 % / 3 % / 0.2 % | 56 % / 13 % | 16.7 / 14.4 / 0.1 dB |

Single features alone reach 0.78–0.82. On average the flags separate quality well, and "unreadable" is a
high-precision alarm. **Per lead they are still noisy**: on one held-out stained photo the app flagged V2/V3
(true 20.6/21.7 dB) and missed V5 (1.9 dB). A learned per-lead quality network (lead crop + probability strip →
predicted SNR) is the natural next step.

### First end-to-end run (`ecg-eval` v1, before the scan fix)


Full pipeline on raw images: template rectification (SIFT + grid refinement, no labels) → U-Net →
Viterbi → competition metric. Competition records in PTB-XL fold 9 (val, 88) and fold 10 (test, 110),
all 9 image types:

| Split | all | 0001 | 0003 | 0004 | 0005 | 0006 | 0009 | 0010 | 0011 | 0012 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| val | **16.4** | 23.2 | 8.1 | 9.1 | 13.3 | 17.3 | 13.5 | 14.1 | 13.5 | 12.9 |
| test | **16.6** | 23.4 | 8.1 | 7.9 | 12.7 | 18.0 | 12.7 | 14.5 | 14.0 | 13.9 |

**Scans were losing ~10 dB to rectification.** By page column, scans scored ~16–17 dB in columns 1–3 but
**1.6 dB in column 4** (V4–V6), and the 10 s rhythm strip lost time near its end (beat error −20 / −44 ms
after 8.5 s). Cause: grid refinement threw away tiles whose shift differed from the *page-wide median*, which
is exactly the real local stretch near the right edge of a scan. Fix: compare each tile with its spatial
neighbours. Effect (4 local records × 9 types): scans 0003/0004 **~8 → 16.7 / 17.2 dB**, overall **18.3 dB**;
held-out record 19030958-0003: 7.1 → 16.2 dB. Confirmed on all held-out records by `ecg-eval` v2 (above).

### Application-level proof: diagnosis from the digitised signal (held-out test records)

The PTB-XL classifier (trained without any competition record) is run on the original signal and on the
signal digitised from each image:

| | NORM | MI | STTC | CD | HYP | AFib |
| --- | --- | --- | --- | --- | --- | --- |
| AUROC, original | 0.950 | 0.909 | 0.949 | 0.867 | 0.923 | 0.904 |
| AUROC, digitised | 0.938 | 0.899 | 0.940 | 0.873 | 0.883 | 0.908 |
| κ (alerts agree) | 0.95 | 0.94 | 0.92 | 0.98 | 0.73 | 0.98 |

Diagnostic accuracy is almost unchanged and the alerts agree with κ 0.92–0.98. Hypertrophy (κ 0.73)
is the most sensitive, since it depends on exact QRS amplitudes. (AFib AUROC here is lower than on all of
fold 10 because these 110 records contain few AFib cases.)

### Competition (late submissions, code competition, offline notebook `ecg-submit`)

| Version | Change | Public score | Private score |
| --- | --- | --- | --- |
| v1 | U-Net + template rectification + Viterbi | 14.28 | 13.95 |
| v2 | + neighbour-based grid refinement (scan fix) | **15.44** | **15.51** |

The scan fix gave +1.6 dB on the private leaderboard. For scale, a public score of 15.44 would rank about 853 of 1,425
teams (top 60 %); the public leaderboard median is 16.47 and the top teams reach 22.8–23.5 (the 5th-place solution
used dense keypoint matching, 2048-px keypoint models and large-backbone ensembles). The hidden test set comes out
~2 dB harder than our held-out records (17.1–17.5 dB). Likely causes: its mix of image types, and rectification
failures on unusual photos.

### Classifier (PTB-XL fold 10, layout-masked input)

Macro AUROC **0.930** (see the classifier section above).

*SegFormer comparison, the U-Net+SegFormer ensemble, quality-flag calibration, YOLO and LeadNet results are added
as runs finish.*
