"""YOLO lead-layout detector (Phase 2).

Three classes on the rectified page: 0 lead trace, 1 calibration pulse, 2 lead-name
label. Lead identity comes from reading the name labels (lead_names.NameReader) and
pairing each name with the trace box it belongs to. Calibration pulses give a voltage
scale (1 mV = pulse height) that does not depend on the grid.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

CLASS_NAMES = ["lead", "pulse", "name"]


def build_yolo_dataset(synth_roots: list[str | Path], out: str | Path, val_frac: float = 0.05, seed: int = 0) -> Path:
    """Ultralytics layout via symlinks: out/{train,val}/{images,labels}. Split by PTB-XL record."""
    out = Path(out)
    pairs = []
    for r in map(Path, synth_roots):
        for t in (r / "yolo").glob("*.txt"):
            img = r / "images" / f"{t.stem}.jpg"
            if img.exists():
                pairs.append((img, t, int(t.stem.split("_")[1])))
    ids = sorted({p[2] for p in pairs})
    random.Random(seed).shuffle(ids)
    val_ids = set(ids[: max(1, int(len(ids) * val_frac))])
    for split in ("train", "val"):
        for sub in ("images", "labels"):
            (out / split / sub).mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "val": 0}
    for img, txt, eid in pairs:
        split = "val" if eid in val_ids else "train"
        for src, dst in ((img, out / split / "images" / img.name), (txt, out / split / "labels" / txt.name)):
            if not dst.exists():
                os.symlink(src.resolve(), dst)
        counts[split] += 1
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: train/images\nval: val/images\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASS_NAMES)))
    print(f"YOLO dataset: {counts} -> {out}")
    return out / "data.yaml"


@dataclass
class Box:
    cls: str
    xyxy: np.ndarray  # (4,) x0, y0, x1, y1
    conf: float


@dataclass
class DetectedLead:
    name: str | None  # None when no name label could be paired / read
    name_conf: float
    box: np.ndarray  # trace box xyxy
    det_conf: float
    name_box: np.ndarray | None = None
    pulse_box: np.ndarray | None = None
    extra: dict = field(default_factory=dict)


def pair_names_to_leads(leads: list[Box], names: list[Box], max_dx: float = 270.0, max_dy: float = 120.0) -> dict:
    """Assign each name label to the trace box whose start it labels.

    Printed names sit at the start of their trace, just below or above the baseline
    (on 12x1 pages up to ~1.3 s to its left, before the calibration pulse), so the
    cost is the distance from the name's left edge to the trace box's left edge plus
    the vertical gap from the name to the box. Hungarian assignment with gating.
    """
    if not leads or not names:
        return {}
    C = np.full((len(names), len(leads)), 1e6)
    for i, n in enumerate(names):
        ny = (n.xyxy[1] + n.xyxy[3]) / 2
        for j, l in enumerate(leads):
            dx = abs(n.xyxy[0] - l.xyxy[0])
            dy = 0.0 if l.xyxy[1] <= ny <= l.xyxy[3] else min(abs(ny - l.xyxy[1]), abs(ny - l.xyxy[3]))
            if dx <= max_dx and dy <= max_dy:
                C[i, j] = dx + 2 * dy
    r, c = linear_sum_assignment(C)
    return {int(j): int(i) for i, j in zip(r, c) if C[i, j] < 1e6}


def pair_pulses_to_leads(leads: list[Box], pulses: list[Box], max_gap: float = 40.0) -> dict:
    """A calibration pulse sits immediately left of the first trace in its row."""
    out = {}
    for k, p in enumerate(pulses):
        py = (p.xyxy[1] + p.xyxy[3]) / 2
        best, arg = 1e9, None
        for j, l in enumerate(leads):
            gap = l.xyxy[0] - p.xyxy[2]
            if -10 <= gap <= max_gap and l.xyxy[1] - 30 <= py <= l.xyxy[3] + 30 and gap < best:
                best, arg = gap, j
        if arg is not None:
            out[arg] = k
    return out


class LayoutDetector:
    def __init__(self, yolo_weights: str | Path, name_reader_weights: str | Path | None = None, conf: float = 0.25,
                 imgsz: int = 1024, device: str | None = None):
        """imgsz 1024 (not the 1280 used in training): YOLO's box regression reaches at most
        ~15 strides either side of an anchor (~960 px at the network input), so at 1280 a
        10 s strip (1968 px on the page) is cut to ~8.4 s. At 1024 it fits: names correct
        99-100 %, box edges within 0.8 px median / 3.7 px p90 on held-out synthetic pages."""
        from ultralytics import YOLO

        self.yolo = YOLO(str(yolo_weights))
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.reader = None
        if name_reader_weights is not None:
            import torch

            from .lead_names import NameReader

            self.reader = NameReader()
            self.reader.load_state_dict(torch.load(name_reader_weights, map_location="cpu"))
            self.reader.eval()

    def detect(self, page_bgr: np.ndarray) -> list[Box]:
        r = self.yolo.predict(page_bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        xyxy = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        cf = r.boxes.conf.cpu().numpy()
        return [Box(CLASS_NAMES[c], b, float(p)) for b, c, p in zip(xyxy, cls, cf)]

    def leads(self, page_bgr: np.ndarray) -> list[DetectedLead]:
        boxes = self.detect(page_bgr)
        leads = [b for b in boxes if b.cls == "lead"]
        names = [b for b in boxes if b.cls == "name"]
        pulses = [b for b in boxes if b.cls == "pulse"]
        read = self.reader.read(page_bgr, [n.xyxy for n in names]) if self.reader is not None else [(None, 0.0)] * len(names)
        n_of = pair_names_to_leads(leads, names)
        p_of = pair_pulses_to_leads(leads, pulses)
        out = []
        for j, l in enumerate(leads):
            ni = n_of.get(j)
            pi = p_of.get(j)
            out.append(DetectedLead(
                name=read[ni][0] if ni is not None else None, name_conf=read[ni][1] if ni is not None else 0.0,
                box=l.xyxy, det_conf=l.conf, name_box=names[ni].xyxy if ni is not None else None,
                pulse_box=pulses[pi].xyxy if pi is not None else None))
        out.sort(key=lambda d: (round(float(d.box[1]) / 50), float(d.box[0])))  # reading order
        return out
