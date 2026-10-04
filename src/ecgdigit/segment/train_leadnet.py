"""Train LeadNet (lead-conditioned curve model).

    python -m ecgdigit.segment.train_leadnet --synth <dirs with leads/> \
        [--labels <competition labels> --data-root <competition> --splits splits.csv] --out runs/leadnet

Validation: per-lead SNR in the pixel domain. Predict the strip, take the Viterbi
path inside the box, and compare with the true curve y (both mean-removed). Reported
per layout, so overlapping 12x1 leads are visible on their own.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..extract import refine_subpixel, viterbi_path
from .leadnet import LeadCropDataset, build_leadnet, competition_pages, predict_lead, synthetic_pages
from .losses import soft_dice, weighted_bce


def lead_snr_px(model, pages, device, amp, max_leads=400, seed=0) -> dict:
    """SNR (dB, pooled power ratio) of extracted vs true curve y per layout group."""
    rng = random.Random(seed)
    jobs = [(p, t) for p in pages for t in p[1]]
    rng.shuffle(jobs)
    sig, noise = defaultdict(float), defaultdict(float)
    model.eval()
    cache = {}
    for (img_path, _, layout), tg in jobs[:max_leads]:
        if img_path not in cache:
            cache = {img_path: cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)}
        prob, top, left = predict_lead(model, cache[img_path], tg.box, device=device, amp=amp)
        xa, xb = int(tg.xs[0]) - left, int(tg.xs[-1]) + 1 - left
        strip = prob[:, max(0, xa):xb]
        path = viterbi_path(strip, prior_center=strip.shape[0] / 2, prior_weight=2.0)
        y = refine_subpixel(strip, path) + top
        n = min(y.size, tg.yc.size)
        t = tg.yc[:n] - tg.yc[:n].mean()
        e = (y[:n] - y[:n].mean()) - t
        key = "12x1" if layout == "12x1" else ("competition" if "competition" in layout else "other synthetic")
        for k in (key, "all"):
            sig[k] += float((t ** 2).sum())
            noise[k] += float((e ** 2).sum())
    model.train()
    return {f"snr_{k}": 10 * math.log10(sig[k] / max(noise[k], 1e-9)) for k in sig}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", nargs="+", required=True)
    ap.add_argument("--labels")
    ap.add_argument("--data-root")
    ap.add_argument("--splits")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--samples-per-epoch", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--val-leads", type=int, default=400)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--init", help="start from these LeadNet weights (fine-tuning)")
    ap.add_argument("--synth-repeat", type=int, default=1,
                    help="oversample synthetic pages k times (keeps the overlap skill when fine-tuning on competition)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    syn = [p for s in a.synth for p in synthetic_pages(s)]
    rng = random.Random(0)
    rng.shuffle(syn)
    n_val = max(1, int(len(syn) * a.val_frac))
    syn_val, syn_tr = syn[:n_val], syn[n_val:]
    comp_tr, comp_val = [], []
    if a.labels:
        from .data import load_items

        sp = pd.read_csv(a.splits)
        comp_tr = competition_pages(a.labels, a.data_root, load_items(a.labels, sp.loc[sp.split == "train", "id"].tolist()))
        comp_val = competition_pages(a.labels, a.data_root, load_items(a.labels, sp.loc[sp.split == "val", "id"].tolist()))
    print(f"pages: synthetic train {len(syn_tr)} val {len(syn_val)}; competition train {len(comp_tr)} val {len(comp_val)}",
          flush=True)

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    amp = device == "cuda"
    model = build_leadnet(pretrained=a.init is None)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"])
        print(f"initialised from {a.init}", flush=True)
    model = model.to(device)
    dl = DataLoader(LeadCropDataset(syn_tr * a.synth_repeat + comp_tr, samples_per_epoch=a.samples_per_epoch), batch_size=a.batch,
                    shuffle=True, num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / (50 if a.init else 300)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    val_pages = syn_val + comp_val[: max(1, len(comp_val) // 4)]
    best, hist = -1e9, []
    for ep in range(1, a.epochs + 1):
        t0, tot = time.time(), 0.0
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = model(x)
            logits = logits.float()
            loss = weighted_bce(logits[:, 0], y[:, 0], 20.0) + 0.5 * soft_dice(logits[:, 0], y[:, 0])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        row = {"epoch": ep, "loss": tot / len(dl), "train_min": (time.time() - t0) / 60}
        if ep % 2 == 0 or ep == a.epochs:
            row.update(lead_snr_px(model, val_pages, device, amp, a.val_leads))
            if row["snr_all"] > best:
                best = row["snr_all"]
                torch.save({"model": model.state_dict(), "epoch": ep, "val": row}, out / "best.pt")
        hist.append(row)
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    print(f"best val lead SNR {best:.2f} dB")


if __name__ == "__main__":
    main()
