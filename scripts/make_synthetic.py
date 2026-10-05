"""Bulk synthetic ECG pages with the patched ecg-image-kit -> compact training data.

Runs in the ecg-image-kit environment (Python 3.10, see scripts/setup_ecg_image_kit.sh).
Signals: PTB-XL folds 1-8 only (folds 9-10 stay held out end to end).

Per image (all at 200 DPI, page 2200x1700 before augmentation):
  layout      3x4+II (40 %), 3x4+II,V1,V5 (20 %), 6x2+II (20 %), 12x1 (20 %)
  options     wrinkles/creases 50 %, augment (noise, colour temperature, rotation within
              +/-2 deg) 60 %, handwriting 25 %, black & white 20 %, printed header 50 %,
              calibration pulse 90 %, random grid colour
Outputs (compact; the raw PNG/JSON/WFDB from the kit are deleted):
  images/{name}.jpg             page (JPEG q90)
  yolo/{name}.txt               YOLO boxes: 0 lead trace, 1 calibration pulse, 2 lead-name label
  labels/{name}_curve.png       column-wise curve target (uint8, 255 = peak)
  labels/{name}_stroke.png      full-stroke trace mask (0/255)
  meta/{name}.json              layout, options, per-lead name/boxes/sample range
  index.csv                     one row per image

    python scripts/make_synthetic.py --ptbxl <ptbxl root> --kit third_party/ecg-image-kit \
        --out data/synthetic --n 10000 --shard 0/4 --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import tempfile
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

LAYOUTS = [("3x4+II", 4, "II", 0.4), ("3x4+3R", 4, "II,V1,V5", 0.2), ("6x2+II", 2, "II", 0.2), ("12x1", 1, "None", 0.2)]
YOLO_CLASSES = {"lead": 0, "pulse": 1, "name": 2}
_KIT = None  # per-worker: (generator dir, run_single_file, get_parser)


def sample_options(rng: random.Random, weights=None) -> dict:
    name, cols, full, _ = rng.choices(LAYOUTS, weights=weights or [l[3] for l in LAYOUTS])[0]
    return dict(layout=name, columns=cols, full_mode=full, wrinkles=rng.random() < 0.5, augment=rng.random() < 0.6,
                hw_text=rng.random() < 0.25, bw=rng.random() < 0.2, print_header=rng.random() < 0.5,
                pulse=rng.random() < 0.9, seed=rng.randrange(1 << 30))


def _init_worker(kit_dir: str):
    global _KIT
    gen = Path(kit_dir) / "codes" / "ecg-image-generator"
    os.chdir(gen)  # the kit loads fonts/templates/config with relative paths
    sys.path.insert(0, str(gen))
    import warnings

    warnings.filterwarnings("ignore")
    from gen_ecg_image_from_data import run_single_file
    from gen_ecg_images_from_data_batch import get_parser

    _KIT = (gen, run_single_file, get_parser)


def _quad(b) -> np.ndarray:
    """Kit box dict {0..3: [y, x]} -> (4, 2) array of (x, y)."""
    return np.array([[b[str(k)][1], b[str(k)][0]] if str(k) in b else [b[k][1], b[k][0]] for k in range(4)], float)


def _yolo_line(cls: int, quad: np.ndarray, W: int, H: int) -> str | None:
    x0, y0 = np.clip(quad.min(0), 0, [W, H])
    x1, y1 = np.clip(quad.max(0), 0, [W, H])
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return f"{cls} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"


def render_targets(leads: list[dict], H: int, W: int, stroke_px: int = 3, sigma: float = 1.0):
    """Curve (column-wise Gaussian at the plotted value) and stroke targets from the kit's
    per-sample plotted pixel coordinates. Also returns, per lead (same order as ),
    (first column, plotted y at every column centre): the lead's own curve, used by the
    lead-conditioned model to separate overlapping traces."""
    per_lead = []
    curve = np.zeros((H, W), np.float32)
    stroke = np.zeros((H, W), np.uint8)
    rad = int(np.ceil(3 * sigma))
    for l in leads:
        per_lead.append((0, np.zeros(0, np.float32)))
        pp = np.asarray(l.get("plotted_pixels", []), float)
        if len(pp) < 2:
            continue
        ys, xs = pp[:, 0], pp[:, 1]
        ok = np.isfinite(xs) & np.isfinite(ys)
        xs, ys = xs[ok], ys[ok]
        if xs.size < 2:
            continue
        cv2.polylines(stroke, [np.round(np.stack([xs, ys], 1) * 16).astype(np.int32).reshape(-1, 1, 2)], False, 1,
                      stroke_px, cv2.LINE_8, shift=4)
        order = np.argsort(xs, kind="stable")
        xs, ys = xs[order], ys[order]
        cols = np.arange(max(0, int(np.ceil(xs[0] - 0.5))), min(W, int(np.floor(xs[-1] - 0.5)) + 1))
        if cols.size == 0:
            continue
        yc = np.interp(cols + 0.5, xs, ys)
        per_lead[-1] = (int(cols[0]), yc.astype(np.float32))
        rows = np.round(yc)[None, :].astype(int) + np.arange(-rad, rad + 1)[:, None]
        val = np.exp(-0.5 * ((rows - yc[None, :]) / sigma) ** 2).astype(np.float32)
        m = (rows >= 0) & (rows < H)
        np.maximum.at(curve, (rows[m], np.broadcast_to(cols[None, :], rows.shape)[m]), val[m])
    return curve, stroke, per_lead


def generate_one(job) -> dict:
    ecg_id, rec_path, out, opts, per_lead_out = job
    gen, run_single_file, get_parser = _KIT
    name = f"syn_{ecg_id:05d}_{opts['seed'] % 100000:05d}"
    row = {"name": name, "ecg_id": ecg_id, **{k: v for k, v in opts.items() if k != "seed"}, "ok": False}
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            random.seed(opts["seed"])
            np.random.seed(opts["seed"] % (2**32 - 1))
            argv = ["-i", tmp, "-o", tmp, "-se", str(opts["seed"]), "--lead_bbox", "--lead_name_bbox",
                    "--store_config", "2", "--num_columns", str(opts["columns"]), "--full_mode", opts["full_mode"],
                    "--calibration_pulse", "1" if opts["pulse"] else "0", "--random_bw", "1" if opts["bw"] else "0",
                    "--random_grid_color", "-rot", "2"]
            for flag in ("wrinkles", "augment", "hw_text"):
                if opts[flag]:
                    argv.append(f"--{flag}")
            if opts["print_header"]:
                argv.append("--print_header")
            args = get_parser().parse_args(argv)
            args.input_file = rec_path + ".dat"
            args.header_file = rec_path + ".hea"
            args.start_index = -1
            args.encoding = Path(rec_path).name
            run_single_file(args)
            pngs = sorted(Path(tmp).glob("*-0.png"))
            if not pngs:
                raise RuntimeError("kit produced no image")
            img = cv2.imread(str(pngs[0]), cv2.IMREAD_COLOR)
            meta = json.loads(pngs[0].with_suffix(".json").read_text())
            H, W = img.shape[:2]

            yolo, leads_meta = [], []
            for l in meta["leads"]:
                lm = {"name": l["lead_name"], "start_sample": l.get("start_sample"), "end_sample": l.get("end_sample")}
                for key, cls, short in (("lead_bounding_box", "lead", "box"), ("dc_pulse_bounding_box", "pulse", "pulse_box"),
                                        ("text_bounding_box", "name", "name_box")):
                    if key in l:
                        q = _quad(l[key])
                        line = _yolo_line(YOLO_CLASSES[cls], q, W, H)
                        if line:
                            yolo.append(line)
                        lm[short] = np.round(q, 1).tolist()
                leads_meta.append(lm)
            curve, stroke, per_lead = render_targets(meta["leads"], H, W)
            if per_lead_out:
                np.savez_compressed(out / "leads" / f"{name}.npz", x0=np.array([p[0] for p in per_lead]),
                                    lengths=np.array([p[1].size for p in per_lead]),
                                    y=np.concatenate([p[1] for p in per_lead]).astype(np.float32))

            cv2.imwrite(str(out / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            (out / "yolo" / f"{name}.txt").write_text("\n".join(yolo) + "\n")
            cv2.imwrite(str(out / "labels" / f"{name}_curve.png"), np.round(curve * 255).astype(np.uint8))
            cv2.imwrite(str(out / "labels" / f"{name}_stroke.png"), stroke * 255)
            keep = {k: meta.get(k) for k in ("sampling_frequency", "rotate", "wrinkles", "augment", "handwritten_text",
                                             "bw", "dc_pulse", "full_mode_lead", "number_of_columns_in_image")}
            (out / "meta" / f"{name}.json").write_text(json.dumps({**row, **keep, "width": W, "height": H,
                                                                    "leads": leads_meta}))
            row.update(ok=True, width=W, height=H, n_boxes=len(yolo))
        except Exception:
            row["error"] = traceback.format_exc(limit=2).strip().splitlines()[-1][:300]
    row["seconds"] = round(time.time() - t0, 1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl", required=True)
    ap.add_argument("--kit", required=True, help="patched ecg-image-kit checkout")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=10000, help="total images over all shards")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--layout-weights", default="", help="comma weights for 3x4+II,3x4+3R,6x2+II,12x1")
    ap.add_argument("--per-lead", action="store_true", help="also store each lead's own curve (leads/*.npz)")
    ap.add_argument("--time-budget-h", type=float, default=10.5, help="stop cleanly after this many hours")
    ap.add_argument("--stall-min", type=float, default=10.0, help="restart the pool if no image finishes for this long")
    a = ap.parse_args()

    out = Path(a.out).resolve()
    for d in ("images", "yolo", "labels", "meta") + (("leads",) if a.per_lead else ()):
        (out / d).mkdir(parents=True, exist_ok=True)
    db = pd.read_csv(Path(a.ptbxl) / "ptbxl_database.csv", index_col="ecg_id")
    pool_ids = db.index[db.strat_fold <= 8].tolist()
    rng = random.Random(a.seed)
    ids = [rng.choice(pool_ids) for _ in range(a.n)]  # with replacement if n > pool
    weights = [float(w) for w in a.layout_weights.split(",")] if a.layout_weights else None
    opts = [sample_options(rng, weights) for _ in range(a.n)]
    i, n = map(int, a.shard.split("/"))
    jobs = [(int(e), str((Path(a.ptbxl) / db.loc[e, "filename_hr"]).resolve()), out, o, a.per_lead)
            for k, (e, o) in enumerate(zip(ids, opts)) if k % n == i]
    print(f"{len(jobs)} images -> {out}", flush=True)

    rows, t0 = [], time.time()
    pending = list(jobs)
    deadline = t0 + a.time_budget_h * 3600

    def checkpoint():
        df = pd.DataFrame(rows)
        df.to_csv(out / f"index_{i}.csv", index=False)
        print(f"[{len(rows)}/{len(jobs)}] ok {df.ok.mean():.3f}  {(time.time() - t0) / max(1, len(rows)):.1f} s/img "
              f"(wall, all workers)", flush=True)

    # Hang-proof pool: a crashed worker (BrokenProcessPool) or no progress for
    # --stall-min minutes restarts the pool and skips the in-flight images; the time
    # budget stops cleanly before Kaggle's 12 h limit, so the output is always saved.
    while pending and time.time() < deadline:
        ex = ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(str(Path(a.kit).resolve()),))
        futs = {ex.submit(generate_one, j): j for j in pending}
        restarted = False
        try:
            while futs and time.time() < deadline:
                done, _ = wait(futs, timeout=a.stall_min * 60, return_when=FIRST_COMPLETED)
                if not done:
                    raise TimeoutError(f"no image finished in {a.stall_min} min")
                for f in done:
                    job = futs.pop(f)
                    pending.remove(job)
                    rows.append(f.result())
                    if len(rows) % 50 == 0:
                        checkpoint()
        except (BrokenProcessPool, TimeoutError) as e:
            restarted = True
            stuck = [j for f, j in futs.items() if f.running()]
            for j in stuck:  # skip the images that were in flight
                pending.remove(j)
                rows.append({"name": f"syn_{j[0]:05d}_{j[3]['seed'] % 100000:05d}", "ecg_id": j[0], "layout": j[3]["layout"],
                             "ok": False, "error": f"{type(e).__name__}: {e}"})
            print(f"pool restarted ({type(e).__name__}: {e}); skipped {len(stuck)} in-flight images", flush=True)
        finally:
            for p in getattr(ex, "_processes", {}).values():  # stuck workers must not block shutdown
                if restarted:
                    p.kill()
            ex.shutdown(wait=not restarted, cancel_futures=True)
    if pending:
        print(f"time budget reached: {len(pending)} images not generated", flush=True)
    checkpoint()
    df = pd.DataFrame(rows)
    print(df.groupby("layout").ok.agg(["mean", "size"]))
    if "error" in df:
        print(df.error.dropna().value_counts().head(10))


if __name__ == "__main__":
    main()
