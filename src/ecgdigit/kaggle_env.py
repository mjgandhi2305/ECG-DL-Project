"""Helpers for running inside Kaggle kernels (input discovery, label merging)."""

from __future__ import annotations

import glob
import os
from pathlib import Path

import pandas as pd

INPUT = Path("/kaggle/input")
CODE_MARKER = "ECGDIGIT_CODE"


def _find(pattern: str, max_depth: int = 4) -> list[Path]:
    hits = []
    for d in range(1, max_depth + 1):
        hits += [Path(p) for p in glob.glob(str(INPUT / ("*/" * d) / pattern).replace("//", "/"))]
    return hits


def code_root() -> Path:
    hits = _find(CODE_MARKER)
    if not hits:
        raise FileNotFoundError("attach the ecgdigit-code dataset")
    return hits[0].parent


def competition_root() -> Path:
    for p in _find("train.csv"):
        if (p.parent / "test.csv").exists() and (p.parent / "train").is_dir():
            return p.parent
    raise FileNotFoundError("attach the physionet-ecg-image-digitization competition data")


def competition_test_root() -> Path:
    for p in _find("test.csv"):
        if (p.parent / "test").is_dir():
            return p.parent
    raise FileNotFoundError("competition test data not found")


def ptbxl_root() -> Path:
    hits = _find("ptbxl_database.csv")
    if not hits:
        raise FileNotFoundError("attach a PTB-XL 1.0.3 dataset")
    return hits[0].parent


def find_file(name: str) -> Path:
    hits = _find(name)
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def synthetic_roots() -> list[Path]:
    """Output dirs of the ecg-synth-* kernels (each has images/, yolo/, labels/, meta/, index_*.csv)."""
    return sorted({p.parent for p in _find("index_*.csv", max_depth=5) if (p.parent / "yolo").is_dir()})


def merge_label_dirs(out: str | Path) -> Path:
    """Merge make_labels shard outputs (each with images/, labels/, qc.csv, geometry.csv)
    into one directory of symlinks + concatenated CSVs. Shards are applied in sorted
    path order and later ones win, so a re-run like ecg-make-labels-fix overrides
    ecg-make-labels-0..3 for the records it contains."""
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    shards = sorted({p.parent for p in _find("qc.csv") if (p.parent / "geometry.csv").exists()})
    if not shards:
        raise FileNotFoundError("attach the ecg-make-labels-* kernel outputs")
    qcs, geoms = [], []
    for s in shards:
        for sub in ("images", "labels"):
            for f in os.scandir(s / sub):
                dst = out / sub / f.name
                if dst.is_symlink() or dst.exists():
                    dst.unlink()
                os.symlink(f.path, dst)
        qcs.append(pd.read_csv(s / "qc.csv", dtype={"type": str}))
        geoms.append(pd.read_csv(s / "geometry.csv"))
    pd.concat(qcs).drop_duplicates(["id", "type"], keep="last").to_csv(out / "qc.csv", index=False)
    pd.concat(geoms).drop_duplicates("id", keep="last").to_csv(out / "geometry.csv", index=False)
    print(f"merged {len(shards)} label shards -> {out}")
    return out
