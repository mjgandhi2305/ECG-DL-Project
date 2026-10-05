---
title: ECG Photo to Digital 12-Lead ECG
emoji: 🫀
colorFrom: red
colorTo: gray
sdk: gradio
sdk_version: 6.29.1
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
short_description: Phone photo of a paper ECG to 12-lead signal, quality, alerts
---

# ECG photo → digital 12-lead ECG

Upload a photo or scan of a paper 12-lead ECG. The app returns:

- the **12-lead digital signal** (mV) with CSV / WFDB export,
- a **quality flag per lead** (ok / check / unreadable),
- **automated alerts** (AFib, MI, ST/T changes, conduction disturbance, hypertrophy) from a classifier trained on PTB-XL.

**Template** mode is for standard 3x4 + rhythm-strip printouts. **Generic** mode handles other layouts
(6x2, 12x1, 3x4 + 3 rhythm strips): it uses a YOLO lead detector and a lead-conditioned extraction model.

Models: U-Net page segmentation, SegFormer (second opinion for the quality flags), YOLO11 layout detector, LeadNet,
xresnet1d50 classifier. Code, training pipeline and full documentation:
[github.com/mjgandhi2305/ECG-DL-Project](https://github.com/mjgandhi2305/ECG-DL-Project).

**Examples** are synthetic pages rendered with [ecg-image-kit](https://github.com/alphanumericslab/ecg-image-kit)
from held-out PTB-XL records (test fold 10, CC-BY 4.0): atrial fibrillation (3x4 + II, wrinkled photo look),
anterior MI (6x2 + II), normal (12x1) and MI with LVH and ischaemia (3x4 + 3 rhythm strips).
The page template used for rectification is also built from ecg-image-kit renders.

Held-out results (see the GitHub README): 17.45 dB end-to-end SNR on competition test records,
diagnosis agreement with the original signal κ 0.92–1.00 for 5 of 6 classes (hypertrophy 0.74). Generic mode is weaker on 12x1 pages (≈11 dB) and can
misread a rhythm strip when a trace has very large baseline wander or voltage (overlapping rows).

> **Research prototype for an academic project. Not a medical device. Do not use for clinical decisions.**
> Runs on a free 2-vCPU machine: expect roughly 30–90 s per page.
