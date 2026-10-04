"""Build segmentation training data from the competition images.

For every record:
  1. fit the exact layout geometry on the clean 0001 render (labels.fit_clean_geometry)
  2. render the 2 targets in the canonical 0001 frame: curve (column-wise) and stroke
  3. for each degraded type: SIFT+homography+TPS registration -> label-driven
     refinement -> per-tile QC; LoFTR fallback if QC fails (when --loftr is set)
  4. warp the degraded image into the canonical frame and save it as JPEG

Output (all in the canonical 2200x1700 frame):
  out/images/{id}-{type}.jpg     input images
  out/labels/{id}_curve.png      uint8, curve heatmap * 255
  out/labels/{id}_stroke.png     uint8, 0/255
  out/geometry.csv               per-record fitted geometry
  out/qc.csv                     per-image registration quality

Usage (Kaggle):
  python scripts/make_labels.py --data-root /kaggle/input/physionet-ecg-image-digitization \
      --out /kaggle/working/labels --workers 4 [--loftr] [--limit N] [--shard i/n]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgdigit.data.kaggle_ecg import CLEAN_BASELINES, DEGRADED_TYPES, KaggleECG  # noqa: E402
from ecgdigit.labels import fit_clean_geometry, make_targets  # noqa: E402
from ecgdigit.registration import (  # noqa: E402
    alignment_offsets,
    refine_with_labels,
    register_loftr,
    register_sift,
    sift_features,
    warp_to_ref,
)

QC_MIN_OK_FRAC = 0.9  # fraction of tiles whose residual offset is <= 1.5 px
QC_TOL_PX = 1.5


def _qc(warped, curve):
    mag = np.linalg.norm(alignment_offsets(warped, curve), axis=1)
    if mag.size == 0:
        return 0.0, float("inf")
    return float(np.mean(mag <= QC_TOL_PX)), float(np.median(mag))


def process_record(args) -> tuple[dict, list[dict]]:
    data_root, out, rec_id, use_loftr = args
    ds = KaggleECG(data_root)
    rec = ds.record(rec_id)
    ref = rec.image("0001")
    fit = fit_clean_geometry(ref, rec.signals, rec.fs, init_baselines=CLEAN_BASELINES)
    g = fit.geom
    curve, stroke = make_targets(rec.signals, rec.fs, g)
    cv2.imwrite(str(out / "labels" / f"{rec_id}_curve.png"), np.round(curve * 255).astype(np.uint8))
    cv2.imwrite(str(out / "labels" / f"{rec_id}_stroke.png"), stroke * 255)
    cv2.imwrite(str(out / "images" / f"{rec_id}-0001.jpg"), ref, [cv2.IMWRITE_JPEG_QUALITY, 95])
    geom_row = {
        "id": rec_id, "fs": rec.fs, "x0": g.leads[0].x0, "px_per_mm": g.px_per_mm,
        "baselines": json.dumps([g.leads[i].baseline_y for i in (0, 4, 8, 12)]),
        "row_scores": json.dumps([round(s, 4) for s in fit.row_scores]),
    }
    ref_feats = sift_features(ref)
    qc_rows = [{"id": rec_id, "type": "0001", "method": "identity", "n_inliers": -1, "ok_frac": 1.0,
                "median_offset": 0.0, "passed": True, "seconds": 0.0}]
    for t in DEGRADED_TYPES:
        if not rec.image_path(t).exists():
            continue
        t0 = time.time()
        row = {"id": rec_id, "type": t, "method": "none", "n_inliers": 0, "ok_frac": 0.0,
               "median_offset": float("inf"), "passed": False}
        try:
            tgt = rec.image(t)
            attempts = [lambda r, t: register_sift(r, t, ref_feats=ref_feats)] + ([register_loftr] if use_loftr else [])
            for reg_fn in attempts:
                reg = reg_fn(ref, tgt)
                if reg is None:
                    continue
                reg = refine_with_labels(reg, tgt, curve)
                warped = warp_to_ref(tgt, reg, ref.shape[:2])
                ok, med = _qc(warped, curve)
                if ok > row["ok_frac"]:
                    row.update(method=reg.method, n_inliers=reg.n_inliers, ok_frac=ok, median_offset=med,
                               passed=ok >= QC_MIN_OK_FRAC)
                    best = warped
                if row["passed"]:
                    break
            if row["method"] != "none":
                cv2.imwrite(str(out / "images" / f"{rec_id}-{t}.jpg"), best, [cv2.IMWRITE_JPEG_QUALITY, 95])
        except Exception:  # keep going; the failure is recorded in qc.csv
            row["error"] = traceback.format_exc(limit=1).strip().splitlines()[-1]
        row["seconds"] = round(time.time() - t0, 1)
        qc_rows.append(row)
    return geom_row, qc_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--loftr", action="store_true", help="retry failed pairs with LoFTR (GPU recommended)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th record starting at i")
    ap.add_argument("--only-local", action="store_true", help="only records present on disk")
    ap.add_argument("--ids", default="", help="comma-separated record ids to (re)process")
    a = ap.parse_args()

    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    ids = KaggleECG(a.data_root).ids(only_local=a.only_local)
    if a.ids:
        ids = [int(x) for x in a.ids.split(",")]
    i, n = map(int, a.shard.split("/"))
    ids = ids[i::n]
    if a.limit:
        ids = ids[: a.limit]
    print(f"{len(ids)} records -> {out}", flush=True)

    geom_rows, qc_rows = [], []
    jobs = [(a.data_root, out, rid, a.loftr) for rid in ids]
    # LoFTR holds a GPU model, so run it in-process
    workers = 1 if a.loftr else a.workers
    with Pool(workers) as pool:
        for k, (gr, qr) in enumerate(pool.imap_unordered(process_record, jobs), 1):
            geom_rows.append(gr)
            qc_rows.extend(qr)
            if k % 10 == 0 or k == len(jobs):
                qc = pd.DataFrame(qc_rows)
                print(f"[{k}/{len(jobs)}] pass rate {qc.passed.mean():.3f}", flush=True)
                pd.DataFrame(geom_rows).to_csv(out / "geometry.csv", index=False)
                qc.to_csv(out / "qc.csv", index=False)
    qc = pd.DataFrame(qc_rows)
    print(qc.groupby("type")[["passed", "ok_frac"]].mean())


if __name__ == "__main__":
    main()
