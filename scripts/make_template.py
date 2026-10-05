"""Build the canonical page template + layout constants used for test-time rectification.

template.png: median over N clean pages with their traces (dilated) and the variable
header values inpainted away. What remains is the grid, lead labels, calibration pulses,
separators and footer, which are the same on every page.

Two sources:
  --labels      competition 0001 renders + stroke labels from make_labels.py (used for the
                Kaggle submission). Also writes canonical_layout.json (median fitted geometry).
  --kit-renders clean 3x4+II pages rendered by ecg-image-kit from PTB-XL (CC-BY 4.0), traces
                taken from the kit's plotted_pixels. Nothing derived from competition images,
                so this one can be published (Hugging Face Space). Same layout as the
                competition pages (phase correlation shift vs the competition template < 0.01 px);
                template-mode SNR on the 4 local records x 9 types: 18.7 vs 18.4 dB.

    python scripts/make_template.py --labels data/labels_dev --out artifacts/canonical --n 50
    python scripts/make_template.py --kit-renders <kit output dir> --out artifacts/app/canonical
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

GRID_PERIOD_ROWS = 315  # 8 major squares (40 mm at 200 DPI = 314.96 px): blank grid, same phase


def from_labels(root: Path, out: Path, n: int):
    geo = pd.read_csv(root / "geometry.csv")
    ids = geo.id.tolist()[:n]
    pages = []
    for rid in ids:
        img = cv2.imread(str(root / "images" / f"{rid}-0001.jpg"))
        stroke = cv2.imread(str(root / "labels" / f"{rid}_stroke.png"), cv2.IMREAD_GRAYSCALE)
        if img is None or stroke is None:
            continue
        m = cv2.dilate((stroke > 0).astype(np.uint8), np.ones((7, 7), np.uint8))
        m[:130, 150:1700] = 1  # variable header values (ID / age / sex / date)
        pages.append(cv2.inpaint(img, m, 3, cv2.INPAINT_TELEA))
    template = np.median(np.stack(pages), 0).astype(np.uint8)
    cv2.imwrite(str(out / "template.png"), template)

    baselines = np.median(np.stack([json.loads(b) for b in geo.baselines]), 0)
    layout = {"x0": float(geo.x0.median()), "px_per_mm": float(geo.px_per_mm.median()),
              "baselines": [float(b) for b in baselines], "n_records": int(len(geo)),
              "x0_std": float(geo.x0.std()), "px_per_mm_std": float(geo.px_per_mm.std())}
    (out / "canonical_layout.json").write_text(json.dumps(layout, indent=2))
    print(f"template from {len(pages)} pages -> {out}; layout {layout}")


def from_kit(root: Path, out: Path, n: int):
    """Kit pages rendered with: -r 200 --num_columns 4 --full_mode II --calibration_pulse 1
    --standard_grid_color 5 --store_config 2 (no augmentation)."""
    pages = []
    for png in sorted(root.glob("*-0.png"))[:n]:
        img = cv2.imread(str(png))
        meta = json.loads(png.with_suffix(".json").read_text())
        m = np.zeros(img.shape[:2], np.uint8)
        for lead in meta["leads"]:
            xy = np.round(np.asarray(lead["plotted_pixels"])[:, ::-1]).astype(np.int32)  # stored as (y, x)
            cv2.polylines(m, [xy.reshape(-1, 1, 2)], False, 1, 2)
        m = cv2.dilate(m, np.ones((7, 7), np.uint8))
        pages.append(cv2.inpaint(img, m, 3, cv2.INPAINT_TELEA))
    template = np.median(np.stack(pages), 0).astype(np.uint8)
    template[:130] = template[GRID_PERIOD_ROWS:GRID_PERIOD_ROWS + 130]  # header text varies per page
    cv2.imwrite(str(out / "template.png"), template)
    print(f"template from {len(pages)} kit pages -> {out} (keep canonical_layout.json from the --labels build)")


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--labels", help="output of make_labels.py")
    src.add_argument("--kit-renders", help="directory of clean ecg-image-kit 3x4+II renders (png + json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.labels:
        from_labels(Path(a.labels), out, a.n)
    else:
        from_kit(Path(a.kit_renders), out, a.n)


if __name__ == "__main__":
    main()
