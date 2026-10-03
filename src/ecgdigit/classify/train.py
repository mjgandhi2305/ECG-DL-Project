"""Train the PTB-XL classifier (5 superclasses + AFib) on layout-masked 100 Hz ECGs.

    python -m ecgdigit.classify.train --ptbxl data/ptbxl/ptbxl-1.0.3 --splits splits.csv \
        --out runs/clf [--epochs 40] [--max-train 0]

Split: PTB-XL folds 1-8 train (minus every record that appears in the
competition, so the digitised-vs-original test is clean), fold 9 val, fold 10 test.
Augmentations mimic digitisation errors: per-lead time jitter, gain error,
noise, baseline wander. The layout mask is applied after them.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from .model import xresnet1d50, xresnet1d101
from .ptbxl import CLASSES, apply_layout, layout_mask, load_labels, load_signals

MODELS = {"xresnet1d50": xresnet1d50, "xresnet1d101": xresnet1d101}


class ECGSet(Dataset):
    def __init__(self, X, Y, train: bool):
        self.X, self.Y, self.train = X, Y, train
        self.mask = layout_mask(X.shape[-1])

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = self.X[i].copy()
        if self.train:
            rng = np.random.default_rng()
            for l in range(12):  # per-lead time jitter (+/-30 ms) and gain error (+/-15 %)
                x[l] = np.roll(x[l], rng.integers(-3, 4)) * rng.uniform(0.85, 1.15)
            t = np.arange(x.shape[-1]) / 100.0
            x += rng.normal(0, rng.uniform(0.0, 0.03), x.shape).astype(np.float32)
            x += (rng.uniform(0, 0.1) * np.sin(2 * np.pi * rng.uniform(0.05, 0.5) * t + rng.uniform(0, 6.3))).astype(np.float32)
        return torch.from_numpy(apply_layout(x, self.mask)), torch.from_numpy(self.Y[i].astype(np.float32))


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def predict(model, X, device, bs=256) -> np.ndarray:
    model.eval()
    mask = layout_mask(X.shape[-1])
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.stack([apply_layout(x, mask) for x in X[i:i + bs]])).to(device)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out)


def evaluate(y, p) -> dict:
    res = {f"auc_{c}": float(roc_auc_score(y[:, k], p[:, k])) for k, c in enumerate(CLASSES)}
    res["macro_auc"] = float(np.mean([res[f"auc_{c}"] for c in CLASSES]))
    return res


def best_thresholds(y, p) -> dict:
    grid = np.linspace(0.05, 0.95, 91)
    return {c: float(grid[np.argmax([f1_score(y[:, k], p[:, k] >= t, zero_division=0) for t in grid])])
            for k, c in enumerate(CLASSES)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl", required=True)
    ap.add_argument("--splits", help="match_ptbxl.py output; its ecg_ids are removed from training")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="xresnet1d50", choices=list(MODELS))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--cache", default=None, help="npy cache for the 100 Hz signals")
    ap.add_argument("--max-train", type=int, default=0, help="debug: limit training records")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    db = load_labels(a.ptbxl)
    X = load_signals(a.ptbxl, db, a.cache)
    Y = db[CLASSES].to_numpy(np.float32)
    fold = db.strat_fold.to_numpy()
    excluded = set()
    if a.splits:
        m = pd.read_csv(a.splits)
        excluded = set(m.loc[m.ecg_id > 0, "ecg_id"].astype(int))
    in_comp = db.index.isin(excluded)
    tr = np.flatnonzero((fold <= 8) & ~in_comp)
    va, te = np.flatnonzero(fold == 9), np.flatnonzero(fold == 10)
    if a.max_train:
        tr = tr[: a.max_train]
    print(f"train {len(tr)} (excluded {int(((fold <= 8) & in_comp).sum())} competition records)  "
          f"val {len(va)}  test {len(te)}", flush=True)

    device = pick_device()
    model = MODELS[a.model](12, len(CLASSES)).to(device)
    dl = DataLoader(ECGSet(X[tr], Y[tr], True), batch_size=a.bs, shuffle=True, drop_last=True,
                    num_workers=a.workers, persistent_workers=a.workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl))
    best, hist = -1.0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.binary_cross_entropy_with_logits(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        r = {"epoch": ep, "loss": tot / len(dl), **evaluate(Y[va], predict(model, X[va], device)),
             "min": (time.time() - t0) / 60}
        hist.append(r)
        if r["macro_auc"] > best:
            best = r["macro_auc"]
            torch.save({"model": model.state_dict(), "arch": a.model, "classes": CLASSES}, out / "best.pt")
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)

    ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    pv, pt = predict(model, X[va], device), predict(model, X[te], device)
    thr = best_thresholds(Y[va], pv)
    res = {"val": evaluate(Y[va], pv), "test": evaluate(Y[te], pt), "thresholds": thr,
           "test_f1": {c: float(f1_score(Y[te][:, k], pt[:, k] >= thr[c], zero_division=0))
                       for k, c in enumerate(CLASSES)}}
    ck["thresholds"] = thr
    torch.save(ck, out / "best.pt")
    (out / "results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
