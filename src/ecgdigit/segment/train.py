"""Train a 2-channel trace segmentation model (U-Net or SegFormer).

    python -m ecgdigit.segment.train --config configs/unet.yaml \
        --labels /kaggle/input/ecg-labels --data-root /kaggle/input/physionet-ecg-image-digitization \
        --splits splits/splits.csv --out /kaggle/working/run_unet

Validation every epoch runs the real metric: full-page tiled inference ->
Viterbi extraction with the record's fitted geometry -> competition SNR.
The best checkpoint by validation SNR is kept.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from ..data.kaggle_ecg import KaggleECG
from ..digitise import digitise_probs, gt_windows
from ..layout.fixed import build_geom
from ..metrics import dataset_score, record_snr
from .data import SegDataset, load_items
from .infer import predict_page
from .losses import seg_loss
from .models import build_model


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_geometries(labels_root: Path) -> dict:
    g = pd.read_csv(labels_root / "geometry.csv")
    return {int(r.id): (float(r.x0), float(r.px_per_mm), json.loads(r.baselines)) for r in g.itertuples()}


def evaluate(model, items, labels_root, ds: KaggleECG, geoms, device, amp, tile, max_items=None) -> dict:
    model.eval()
    vds = SegDataset(labels_root, items[:max_items] if max_items else items, train=False)
    per_type = defaultdict(list)
    for k in range(len(vds)):
        rec_id, t = vds.items[k]
        img, _, _ = vds.load(rec_id, t)
        probs = predict_page(model, img, tile=tile, device=device, amp=amp)
        x0, ppmm, baselines = geoms[rec_id]
        geom = build_geom(x0, ppmm, baselines, img.shape[1], img.shape[0])
        rec = ds.record(rec_id)
        traces = digitise_probs(probs[0], geom, rec.fs)
        r = record_snr(gt_windows(rec.signals), {l: tr.signal_mv for l, tr in traces.items()}, rec.fs)
        per_type[t].append(r["snr_linear"])
    res = {f"snr_{t}": dataset_score(v) for t, v in sorted(per_type.items())}
    res["snr"] = dataset_score([s for v in per_type.values() for s in v])
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--labels", required=True, help="output dir of scripts/make_labels.py")
    ap.add_argument("--data-root", required=True, help="competition data (for ground-truth signals)")
    ap.add_argument("--splits", required=True, help="csv with columns id, split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-train-items", type=int, default=0, help="debug: limit training images")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seed = cfg.get("seed", 42)
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)

    labels_root = Path(a.labels)
    splits = pd.read_csv(a.splits)
    train_items = load_items(labels_root, splits.loc[splits.split == "train", "id"].tolist())
    val_items = load_items(labels_root, splits.loc[splits.split == "val", "id"].tolist())
    if a.max_train_items:
        train_items = train_items[: a.max_train_items]
    random.Random(seed).shuffle(val_items)
    print(f"train images {len(train_items)}  val images {len(val_items)}", flush=True)

    device = pick_device()
    amp = device == "cuda" and cfg.get("amp", True)
    model = build_model(cfg["model"], pretrained=True, **cfg.get("model_kw", {})).to(device)
    tile = tuple(cfg.get("crop", [512, 1024]))
    train_ds = SegDataset(labels_root, train_items, crop=tile, train=True,
                          samples_per_epoch=cfg.get("samples_per_epoch", 4000))
    dl = DataLoader(train_ds, batch_size=cfg.get("batch_size", 4), shuffle=True,
                    num_workers=cfg.get("workers", 4), pin_memory=device == "cuda", drop_last=True,
                    persistent_workers=cfg.get("workers", 4) > 0)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-4))
    epochs = cfg.get("epochs", 30)
    total = epochs * len(dl)
    warm = cfg.get("warmup_steps", 300)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    ds = KaggleECG(a.data_root)
    geoms = load_geometries(labels_root)
    best, history = -1e9, []
    step = 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        run = defaultdict(float)
        for x, y, _ in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss, parts = seg_loss(logits, y, cfg.get("curve_pos_weight", 20.0), cfg.get("stroke_weight", 0.5))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run["loss"] += loss.item()
            for k, v in parts.items():
                run[k] += v
        n = len(dl)
        row = {"epoch": ep, "lr": sched.get_last_lr()[0], **{k: v / n for k, v in run.items()},
               "train_min": (time.time() - t0) / 60}
        if ep % cfg.get("val_every", 1) == 0 or ep == epochs:
            t1 = time.time()
            row.update(evaluate(model, val_items, labels_root, ds, geoms, device, amp, tile,
                                cfg.get("val_max_items")))
            row["val_min"] = (time.time() - t1) / 60
            if row["snr"] > best:
                best = row["snr"]
                torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": ep, "val": row}, out / "best.pt")
        torch.save({"model": model.state_dict(), "cfg": cfg, "epoch": ep}, out / "last.pt")
        history.append(row)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    print(f"best val SNR {best:.2f} dB")


if __name__ == "__main__":
    main()
