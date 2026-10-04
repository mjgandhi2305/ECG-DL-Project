"""Lead-name reader: classify a detected lead-name label crop as one of the 12 leads.

YOLO only finds *where* the printed names are (class "name"); this small CNN reads
*which* lead each one says. Trained on name crops from the synthetic pages, whose
metadata stores every name box together with its text.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from ..constants import LEADS

CROP_H, CROP_W = 32, 64


def crop_name(page_bgr: np.ndarray, box, pad: int = 3) -> np.ndarray:
    """(x0, y0, x1, y1) box -> normalised (1, 32, 64) float32 grey crop."""
    H, W = page_bgr.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    g = cv2.cvtColor(page_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) if y1 > y0 and x1 > x0 else np.zeros((4, 4), np.uint8)
    g = cv2.resize(g, (CROP_W, CROP_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return ((g - g.mean()) / (g.std() + 1e-3))[None]


class NameReader(nn.Module):
    def __init__(self, n_classes: int = len(LEADS)):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(2))

        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))  # 32x64 -> 4x8
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 4 * 8, 256), nn.ReLU(inplace=True),
                                  nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))

    @torch.no_grad()
    def read(self, page_bgr: np.ndarray, boxes: list) -> list[tuple[str, float]]:
        if not boxes:
            return []
        self.eval()
        dev = next(self.parameters()).device
        x = torch.from_numpy(np.stack([crop_name(page_bgr, b) for b in boxes])).to(dev)
        p = torch.softmax(self(x), 1).cpu().numpy()
        return [(LEADS[k], float(p[i, k])) for i, k in enumerate(p.argmax(1))]


def name_crops_from_synthetic(roots: list[Path], max_pages: int | None = None, rng=None):
    """(crops (N,1,32,64), labels (N,), page ids (N,)) from synthetic meta + images.

    Box jitter (a few px) mimics imperfect YOLO boxes.
    """
    rng = rng or np.random.default_rng(0)
    X, y, pid = [], [], []
    metas = sorted(m for r in roots for m in (Path(r) / "meta").glob("*.json"))[:max_pages]
    for k, m in enumerate(metas):
        meta = json.loads(m.read_text())
        img = cv2.imread(str(m.parent.parent / "images" / f"{meta['name']}.jpg"))
        if img is None:
            continue
        for l in meta["leads"]:
            if "name_box" not in l or l["name"] not in LEADS:
                continue
            q = np.asarray(l["name_box"])
            box = np.r_[q.min(0), q.max(0)] + rng.integers(-3, 4, 4)
            X.append(crop_name(img, box))
            y.append(LEADS.index(l["name"]))
            pid.append(meta["ecg_id"])
    return np.stack(X).astype(np.float32), np.array(y), np.array(pid)


def train_name_reader(X, y, pid, out: Path, epochs: int = 15, device: str = "cpu", val_frac: float = 0.05) -> dict:
    """Train/val split by PTB-XL record. Saves out/name_reader.pt and returns val accuracy."""
    ids = np.unique(pid)
    rng = np.random.default_rng(0)
    val_ids = set(rng.choice(ids, max(1, int(len(ids) * val_frac)), replace=False))
    va = np.isin(pid, list(val_ids))
    model = NameReader().to(device)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    Xt, yt = torch.from_numpy(X[~va]), torch.from_numpy(y[~va])
    Xv, yv = torch.from_numpy(X[va]).to(device), torch.from_numpy(y[va]).to(device)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            xb = Xt[b].to(device)
            xb = xb + 0.1 * torch.randn_like(xb)  # light noise augmentation
            loss = nn.functional.cross_entropy(model(xb), yt[b].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = float((model(Xv).argmax(1) == yv).float().mean()) if len(yv) else float("nan")
        print(f"name reader epoch {ep + 1}: val acc {acc:.4f}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "name_reader.pt")
    return {"name_reader_val_acc": acc, "n_train": int((~va).sum()), "n_val": int(va.sum())}
