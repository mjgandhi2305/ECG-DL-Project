"""Lead-conditioned curve model ("LeadNet"): separates overlapping traces.

The page model predicts one curve map shared by all leads, so where traces of
neighbouring rows overlap (12x1 pages, tall QRS complexes) extraction can follow
the wrong one. LeadNet gets a crop around ONE lead plus a 4th input channel
marking that lead's box, and is trained to output only that lead's curve.

Box styles seen in training (so it works with either source):
  tight  the trace's bounding box (what YOLO detects), jittered a few px
  band   the lead's time extent x a horizontal band around its median level
         (what the fixed 3x4 template geometry provides)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..render import paint_curve
from .data import train_augment
from .models import IMAGENET_MEAN, IMAGENET_STD

CROP_H, CROP_W = 448, 512


@dataclass
class LeadTarget:
    box: np.ndarray  # tight trace box xyxy (page px)
    xs: np.ndarray  # columns covered by the lead
    yc: np.ndarray  # the lead's curve y at each column centre


def build_leadnet(pretrained: bool = True):
    import segmentation_models_pytorch as smp

    return smp.Unet("resnet34", encoder_weights="imagenet" if pretrained else None, in_channels=4, classes=1,
                    decoder_attention_type="scse")


def _box_from_curve(xs, yc, pad=3.0) -> np.ndarray:
    return np.array([xs[0], float(yc.min()) - pad, xs[-1] + 1, float(yc.max()) + pad], float)


def synthetic_pages(root: str | Path) -> list[tuple[Path, list[LeadTarget], str]]:
    """Pages from make_synthetic.py --per-lead: (image, per-lead targets, layout)."""
    root = Path(root)
    out = []
    for npz in sorted((root / "leads").glob("*.npz")):
        meta = json.loads((root / "meta" / f"{npz.stem}.json").read_text())
        d = np.load(npz)
        offs = np.r_[0, np.cumsum(d["lengths"])]
        targets = []
        for k, l in enumerate(meta["leads"]):
            n = int(d["lengths"][k])
            if n < 10:
                continue
            xs = int(d["x0"][k]) + np.arange(n)
            yc = d["y"][offs[k]:offs[k + 1]]
            targets.append(LeadTarget(_box_from_curve(xs, yc), xs, yc))
        out.append((root / "images" / f"{npz.stem}.jpg", targets, meta["layout"]))
    return out


def competition_pages(labels_root: str | Path, data_root: str | Path, items: list[tuple[int, str]]):
    """Canonical-frame competition images with per-lead targets rendered from the true signal."""
    from ..data.kaggle_ecg import KaggleECG
    from ..layout.fixed import build_geom
    from ..render import lead_column_curve

    labels_root = Path(labels_root)
    import pandas as pd

    geo = pd.read_csv(labels_root / "geometry.csv").set_index("id")
    ds = KaggleECG(data_root)
    per_record: dict[int, list[LeadTarget]] = {}
    out = []
    for rid, t in items:
        if rid not in per_record:
            r = geo.loc[rid]
            geom = build_geom(float(r.x0), float(r.px_per_mm), json.loads(r.baselines), 2200, 1700)
            rec = ds.record(rid)
            tg = []
            for g in geom.leads:
                xs, yc = lead_column_curve(rec.signals, rec.fs, g, geom.px_per_mm, 2200)
                if xs.size > 10:
                    tg.append(LeadTarget(_box_from_curve(xs, yc), xs, yc))
            per_record[rid] = tg
        out.append((labels_root / "images" / f"{rid}-{t}.jpg", per_record[rid], "3x4+II (competition)"))
    return out


def make_input(page_rgb: np.ndarray, box: np.ndarray, top: int, left: int, h: int = CROP_H, w: int = CROP_W):
    """(4, h, w) float32: normalised RGB crop (white padding off-page) + box mask."""
    H, W = page_rgb.shape[:2]
    crop = np.full((h, w, 3), 255, np.uint8)
    ya, yb, xa, xb = max(0, top), min(H, top + h), max(0, left), min(W, left + w)
    if yb > ya and xb > xa:
        crop[ya - top:yb - top, xa - left:xb - left] = page_rgb[ya:yb, xa:xb]
    x = (crop.astype(np.float32) / 255.0 - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    mask = np.zeros((h, w), np.float32)
    bx0, by0, bx1, by1 = (np.asarray(box, float) - [left, top, left, top]).round().astype(int)
    mask[max(0, by0):max(0, by1), max(0, bx0):max(0, bx1)] = 1.0
    return np.concatenate([x.transpose(2, 0, 1), mask[None]], 0)


class LeadCropDataset(Dataset):
    def __init__(self, pages, train: bool = True, samples_per_epoch: int = 6000, p_band: float = 0.4, seed: int = 0):
        self.pages = [p for p in pages if p[1]]
        self.train = train
        self.n = samples_per_epoch
        self.p_band = p_band
        self.aug = train_augment() if train else None
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng() if self.train else np.random.default_rng(i)
        img_path, targets, _ = self.pages[rng.integers(len(self.pages))]
        tg = targets[rng.integers(len(targets))]
        img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        box = tg.box + rng.integers(-6, 7, 4)
        if rng.random() < self.p_band:
            mid = float(np.median(tg.yc))
            half = rng.uniform(80, 160)
            box = np.array([tg.box[0], mid - half, tg.box[2], mid + half])
        cy = 0.5 * (box[1] + box[3]) + rng.integers(-20, 21)
        top = int(cy - CROP_H / 2)
        lo, hi = int(tg.box[0]) - 64, int(tg.box[2]) + 64 - CROP_W
        left = int(rng.integers(lo, hi + 1)) if hi > lo else int(0.5 * (tg.box[0] + tg.box[2]) - CROP_W / 2)
        if self.aug is not None:  # photometric only: geometry must stay aligned with the curve target
            ya, yb, xa, xb = max(0, top), min(img.shape[0], top + CROP_H), max(0, left), min(img.shape[1], left + CROP_W)
            if yb > ya and xb > xa:
                patch = img[ya:yb, xa:xb]
                img = img.copy()
                img[ya:yb, xa:xb] = _photometric(self.aug, patch)
        x = make_input(img, box, top, left)
        y = np.zeros((CROP_H, CROP_W), np.float32)
        sel = (tg.xs >= left) & (tg.xs < left + CROP_W)
        paint_curve(y, tg.xs[sel] - left, tg.yc[sel] - top)
        return torch.from_numpy(x), torch.from_numpy(y[None])


def _photometric(aug, patch):
    import albumentations as A

    ops = [t for t in aug.transforms if not isinstance(t, A.Affine)]
    return A.Compose(ops)(image=patch)["image"]


@torch.no_grad()
def predict_lead(model, page_rgb: np.ndarray, box: np.ndarray, device: str = "cpu", overlap: int = 128,
                 amp: bool = False):
    """Curve probability strip for one lead. Returns (prob (CROP_H, Wstrip), top, left)."""
    cy = 0.5 * (box[1] + box[3])
    top = int(cy - CROP_H / 2)
    left = int(box[0]) - 32
    width = max(CROP_W, int(box[2] - box[0]) + 64)
    starts = list(range(0, max(1, width - CROP_W), CROP_W - overlap)) + [width - CROP_W]
    acc = np.zeros((CROP_H, width), np.float32)
    wsum = np.zeros((CROP_H, width), np.float32)
    ramp = np.ones(CROP_W, np.float32)
    k = overlap // 2
    ramp[:k] = np.linspace(1.0 / k, 1, k)
    ramp[-k:] = ramp[:k][::-1]
    xb = torch.from_numpy(np.stack([make_input(page_rgb, box, top, left + s) for s in sorted(set(starts))])).to(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device.startswith("cuda")):
        p = torch.sigmoid(model(xb).float())[:, 0].cpu().numpy()
    for s, pi in zip(sorted(set(starts)), p):
        acc[:, s:s + CROP_W] += pi * ramp
        wsum[:, s:s + CROP_W] += ramp
    return acc / np.maximum(wsum, 1e-6), top, left


def extract_with_leadnet(model, page_rgb: np.ndarray, g, px_per_mm: float, fs: int, device: str = "cpu",
                         band_half: float = 120.0, amp: bool = False, box: np.ndarray | None = None, **kw):
    """Digitise one lead with LeadNet. The mask box is either a detected trace box
    (`box`, the 'tight' training style) or the lead's time extent x a band of +/-
    band_half px around its baseline (the 'band' style, for fixed-layout geometry).
    The strip is extracted with the usual Viterbi/calibration (extract.extract_lead)."""
    from ..extract import extract_lead
    from ..render import LeadGeom

    if box is None:
        cy = g.baseline_y if g.baseline_y is not None else 0.5 * (g.y0 + g.y1)
        box = np.array([g.x0, cy - band_half, g.x1, cy + band_half])
    prob, top, left = predict_lead(model, page_rgb, box, device=device, amp=amp)
    g2 = LeadGeom(g.lead, g.t0, g.t1, g.x0 - left, g.x1 - left,
                  None if g.baseline_y is None else g.baseline_y - top, 0.0, float(prob.shape[0]))
    tr = extract_lead(prob, g2, px_per_mm, fs, **kw)
    tr.x_px, tr.y_px = tr.x_px + left, tr.y_px + top  # back to page coordinates
    return tr
