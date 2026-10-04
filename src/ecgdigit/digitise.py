"""Probability maps + layout geometry -> 12 lead signals (competition windows)."""

from __future__ import annotations

import numpy as np

from .constants import LEADS, RECORD_SECONDS
from .extract import LeadTrace, extract_lead
from .render import PageGeom


def digitise_probs(curve_prob: np.ndarray, geom: PageGeom, fs: int, **kw) -> dict[str, LeadTrace]:
    """One LeadTrace per lead. Lead II comes from the 10 s rhythm strip; the 2.5 s
    copy of II in row 2 is kept under key 'II_short' as a cross-check."""
    out: dict[str, LeadTrace] = {}
    for g in geom.leads:
        tr = extract_lead(curve_prob, g, geom.px_per_mm, fs, **kw)
        if g.lead == "II" and (g.t1 - g.t0) < RECORD_SECONDS - 1e-6 and any(
                o.lead == "II" and (o.t1 - o.t0) >= RECORD_SECONDS - 1e-6 for o in geom.leads):
            out["II_short"] = tr  # fixed 3x4 layout: the row-2 copy of II next to the rhythm strip
        else:
            out[g.lead] = tr
    return out


def gt_windows(signals: np.ndarray) -> dict[str, np.ndarray]:
    """Visible-window ground truth from a NaN-padded competition signal array."""
    return {l: signals[np.isfinite(signals[:, i]), i] for i, l in enumerate(LEADS)}


def match_lengths(pred: dict[str, np.ndarray], lengths: dict[str, int]) -> dict[str, np.ndarray]:
    """Resample each predicted lead to the exact row count the scorer expects."""
    out = {}
    for l, n in lengths.items():
        p = np.asarray(pred[l], np.float64)
        out[l] = p if p.size == n else np.interp(np.linspace(0, p.size - 1, n), np.arange(p.size), p)
    return out
