"""Build the canonical page template + layout constants used for test-time rectification.

template.png: median over N clean 0001 renders with their traces (stroke labels,
dilated) and the variable header values inpainted away. What remains is the grid,
lead labels, calibration pulses, separators and footer, which are the same on every page.
canonical_layout.json: median of the per-record fitted geometry.

    python scripts/make_template.py --labels data/labels_dev --out artifacts/canonical --n 50
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="output of make_labels.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=50)
    a = ap.parse_args()
    root, out = Path(a.labels), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    geo = pd.read_csv(root / "geometry.csv")
    ids = geo.id.tolist()[: a.n]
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


if __name__ == "__main__":
    main()
