"""Dataset of canonical-frame images (from scripts/make_labels.py) with 2-channel targets."""

from __future__ import annotations

from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .models import IMAGENET_MEAN, IMAGENET_STD

# Rows of the canonical 2200x1700 page that contain the 4 trace rows (with margin)
TRACE_Y = (520, 1700)


def train_augment() -> A.Compose:
    """Geometric jitter makes the model tolerate imperfect test-time rectification;
    photometric ops cover scanner/phone/screen/stain variety."""
    return A.Compose(
        [
            A.Affine(scale=(0.93, 1.07), rotate=(-1.5, 1.5), shear=(-1.0, 1.0), translate_percent=(-0.02, 0.02),
                     interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_LINEAR,
                     border_mode=cv2.BORDER_CONSTANT, fill=255, fill_mask=0, p=0.7),
            A.OneOf([A.HueSaturationValue(hue_shift_limit=30, sat_shift_limit=40, val_shift_limit=20),
                     A.ToGray(), A.ChannelShuffle()], p=0.5),
            A.RandomBrightnessContrast(0.25, 0.3, p=0.6),
            A.RandomGamma((70, 150), p=0.3),
            A.RandomShadow(shadow_roi=(0, 0, 1, 1), num_shadows_limit=(1, 2), shadow_dimension=6, p=0.2),
            A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.MotionBlur(blur_limit=(3, 5)),
                     A.Downscale(scale_range=(0.5, 0.85))], p=0.35),
            A.GaussNoise(std_range=(0.02, 0.08), p=0.25),
            A.ImageCompression(quality_range=(35, 95), p=0.4),
        ],
        additional_targets={"stroke": "mask"},
    )


def to_tensor(img_rgb: np.ndarray) -> torch.Tensor:
    x = img_rgb.astype(np.float32) / 255.0
    x = (x - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class SegDataset(Dataset):
    """Items are (record_id, image_type). Train mode returns random crops."""

    def __init__(self, root: str | Path, items: list[tuple[int, str]], crop=(512, 1024), train: bool = True,
                 samples_per_epoch: int | None = None, p_anywhere: float = 0.1):
        self.root = Path(root)
        self.items = items
        self.crop = crop
        self.train = train
        self.samples = samples_per_epoch or len(items)
        self.p_anywhere = p_anywhere
        self.aug = train_augment() if train else None

    def __len__(self):
        return self.samples if self.train else len(self.items)

    def load(self, rec_id: int, img_type: str):
        img = cv2.cvtColor(cv2.imread(str(self.root / "images" / f"{rec_id}-{img_type}.jpg")), cv2.COLOR_BGR2RGB)
        curve = cv2.imread(str(self.root / "labels" / f"{rec_id}_curve.png"), cv2.IMREAD_GRAYSCALE)
        stroke = cv2.imread(str(self.root / "labels" / f"{rec_id}_stroke.png"), cv2.IMREAD_GRAYSCALE)
        return img, curve.astype(np.float32) / 255.0, (stroke > 127).astype(np.float32)

    def _random_crop(self, img, curve, stroke, rng):
        H, W = curve.shape
        ch, cw = self.crop
        if rng.random() < self.p_anywhere:
            y0 = rng.integers(0, H - ch + 1)
        else:
            y0 = rng.integers(max(0, TRACE_Y[0] - ch // 4), min(H - ch, TRACE_Y[1] - 3 * ch // 4) + 1)
        x0 = rng.integers(0, W - cw + 1)
        s = np.s_[y0:y0 + ch, x0:x0 + cw]
        return img[s], curve[s], stroke[s]

    def __getitem__(self, i):
        if self.train:
            rng = np.random.default_rng()
            rec_id, t = self.items[rng.integers(len(self.items))]
            img, curve, stroke = self._random_crop(*self.load(rec_id, t), rng)
            out = self.aug(image=img, mask=curve, stroke=stroke)
            img, curve, stroke = out["image"], out["mask"], out["stroke"]
        else:
            rec_id, t = self.items[i]
            img, curve, stroke = self.load(rec_id, t)
        target = torch.from_numpy(np.stack([curve, stroke]).astype(np.float32))
        return to_tensor(img), target, f"{rec_id}-{t}"


def load_items(root: str | Path, ids: list[int], qc_only: bool = True,
               min_row_score: float = 0.4) -> list[tuple[int, str]]:
    """(id, type) pairs that passed registration QC and whose clean-render geometry fit
    is trustworthy (every row's label curve lands on ink; a failed fit scores ~0.05,
    a good one ~0.65)."""
    import json

    root = Path(root)
    qc = pd.read_csv(root / "qc.csv", dtype={"type": str})
    if qc_only:
        qc = qc[qc.passed.astype(bool)]
    geo = pd.read_csv(root / "geometry.csv")
    good = set(geo.loc[geo.row_scores.apply(lambda r: min(json.loads(r)) >= min_row_score), "id"])
    qc = qc[qc.id.isin(set(ids) & good)]
    return [(int(r.id), r.type.zfill(4)) for r in qc.itertuples()]
