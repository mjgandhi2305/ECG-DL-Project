"""PTB-XL labels (5 diagnostic superclasses + AFib), 100 Hz signals, layout masking.

Labels follow the standard PTB-XL benchmark (Strodthoff et al. 2020): a record
gets a superclass if any of its diagnostic SCP statements (diagnostic == 1) maps
to it, regardless of likelihood. AFib is the rhythm statement 'AFIB'.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from ..constants import LAYOUT_3x4_R1, LEADS

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP", "AFIB"]
FS = 100
N_SAMPLES = 1000


def load_labels(root: str | Path) -> pd.DataFrame:
    """ptbxl_database rows + one 0/1 column per class."""
    root = Path(root)
    db = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    sc = pd.read_csv(root / "scp_statements.csv", index_col=0)
    diag = sc[sc.diagnostic == 1].diagnostic_class.to_dict()
    codes = db.scp_codes.apply(ast.literal_eval)
    for c in CLASSES[:5]:
        db[c] = codes.apply(lambda d, c=c: int(any(diag.get(k) == c for k in d)))
    db["AFIB"] = codes.apply(lambda d: int("AFIB" in d))
    return db


def load_signals(root: str | Path, db: pd.DataFrame, cache: str | Path | None = None) -> np.ndarray:
    """(N, 12, 1000) float32 at 100 Hz, in db order. Cached as .npy (not committed)."""
    if cache is not None and Path(cache).exists():
        return np.load(cache)
    import wfdb

    X = np.zeros((len(db), 12, N_SAMPLES), np.float32)
    for k, f in enumerate(db.filename_lr):
        sig, meta = wfdb.rdsamp(str(Path(root) / f))
        # PTB-XL stores leads in our order, with upper-case augmented-lead names
        assert [n.upper() for n in meta["sig_name"]] == [l.upper() for l in LEADS], meta["sig_name"]
        X[k] = np.nan_to_num(sig[:N_SAMPLES].T)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, X)
    return X


def layout_mask(n: int = N_SAMPLES) -> np.ndarray:
    """(12, n) 0/1: what a 3x4 + II-rhythm printout shows. Short leads in their 2.5 s window, II everywhere."""
    m = np.zeros((12, n), np.float32)
    q = n // 4
    for row in LAYOUT_3x4_R1:
        for c, lead in enumerate(row):
            m[LEADS.index(lead), c * q:(c + 1) * q] = 1
    m[LEADS.index("II")] = 1
    return m


def apply_layout(x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Zero out invisible samples and remove each lead's mean over its visible part
    (digitised signals have an arbitrary per-lead vertical offset)."""
    mask = layout_mask(x.shape[-1]) if mask is None else mask
    vis = mask > 0
    out = np.where(vis, x, 0.0).astype(np.float32)
    mean = (out * vis).sum(-1, keepdims=True) / np.maximum(vis.sum(-1, keepdims=True), 1)
    return np.where(vis, out - mean, 0.0).astype(np.float32)
