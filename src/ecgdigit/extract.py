"""Trace probability map -> 1D signal in mV.

For each lead crop we find one y-position per pixel column with a Viterbi
(dynamic-programming) path: the emission cost is -log p(trace), and the
transition cost is lam * |dy|. That keeps the path on the trace, carries it
across small gaps, and stops it jumping onto a neighbouring lead's trace. The L1
transition is solved exactly in O(H) per column with a running-min
(distance-transform) trick, so the whole thing is O(H*W) and vectorised over H.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import GAIN_MM_PER_MV, PAPER_SPEED_MM_PER_S
from .render import LeadGeom


def _running_argmin(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Prefix minimum of v and the index where it was attained."""
    run = np.minimum.accumulate(v)
    idx = np.where(v == run, np.arange(v.size), 0)
    return run, np.maximum.accumulate(idx)


def viterbi_path(
    prob: np.ndarray,
    lam: float = 0.05,
    prior_center: float | None = None,
    prior_weight: float = 0.0,
    eps: float = 1e-4,
) -> np.ndarray:
    """Most likely single-trace path through a (H, W) probability map.

    Args:
        prob: per-pixel trace probability in [0, 1].
        lam: cost per pixel of vertical jump between neighbouring columns.
        prior_center / prior_weight: optional quadratic pull toward a row, used to
            keep the path inside its own lead band when traces overlap.
    Returns:
        (W,) integer row index per column.
    """
    H, W = prob.shape
    ys = np.arange(H, dtype=np.float64)
    cost = -np.log(np.clip(prob, 0, 1).astype(np.float64) + eps)
    if prior_center is not None and prior_weight > 0:
        cost += (prior_weight * ((ys - prior_center) / H) ** 2)[:, None]

    acc = cost[:, 0].copy()
    back = np.zeros((H, W), np.int32)
    for x in range(1, W):
        # from above (y' <= y): acc[y'] - lam*y' + lam*y
        f_run, f_idx = _running_argmin(acc - lam * ys)
        fwd = f_run + lam * ys
        # from below (y' >= y): acc[y'] + lam*y' - lam*y
        r_run, r_idx = _running_argmin((acc + lam * ys)[::-1])
        bwd = r_run[::-1] - lam * ys
        b_idx = (H - 1 - r_idx)[::-1]
        take_f = fwd <= bwd
        back[:, x] = np.where(take_f, f_idx, b_idx)
        acc = np.where(take_f, fwd, bwd) + cost[:, x]

    path = np.empty(W, np.int32)
    path[-1] = int(np.argmin(acc))
    for x in range(W - 1, 0, -1):
        path[x - 1] = back[path[x], x]
    return path


def refine_subpixel(prob: np.ndarray, path: np.ndarray, half_window: int = 2) -> np.ndarray:
    """Probability-weighted mean row in a small window around the integer path."""
    H, W = prob.shape
    offs = np.arange(-half_window, half_window + 1)
    rows = np.clip(path[None, :] + offs[:, None], 0, H - 1)
    w = prob[rows, np.arange(W)[None, :]]
    wsum = w.sum(0)
    refined = (rows * w).sum(0) / np.maximum(wsum, 1e-8)
    return np.where(wsum > 1e-6, refined, path.astype(np.float64))


@dataclass
class LeadTrace:
    lead: str
    t0: float
    t1: float
    signal_mv: np.ndarray  # samples at fs covering [t0, t1)
    column_conf: np.ndarray  # trace probability along the path, per pixel column
    coverage: float  # fraction of columns where the path sits on confident trace
    mean_conf: float
    x_px: np.ndarray | None = None  # extracted path in the coordinates of the probability map
    y_px: np.ndarray | None = None


def extract_lead(
    prob: np.ndarray,
    geom: LeadGeom,
    px_per_mm: float,
    fs: int,
    lam: float = 0.05,
    prior_weight: float = 2.0,
    conf_thresh: float = 0.5,
) -> LeadTrace:
    """Digitise one lead from the full-page curve-probability map using its placement.

    Expects a column-wise curve map (one thin peak per column at the signal value),
    not a full-stroke mask. Strokes make steep QRS edges ambiguous and the path cuts
    peak tips; see docs/DEVELOPMENT_LOG.md, "Key findings".
    """
    H, W = prob.shape
    xa, xb = max(0, int(np.floor(geom.x0))), min(W, int(np.ceil(geom.x1)))
    ya, yb = max(0, int(np.floor(geom.y0))), min(H, int(np.ceil(geom.y1)))
    crop = prob[ya:yb, xa:xb]
    center = (geom.baseline_y - ya) if geom.baseline_y is not None else crop.shape[0] / 2
    path = viterbi_path(crop, lam=lam, prior_center=center, prior_weight=prior_weight)
    y = refine_subpixel(crop, path) + ya
    conf = crop[path, np.arange(crop.shape[1])]

    baseline = geom.baseline_y if geom.baseline_y is not None else float(np.median(y))
    mv = (baseline - y) / (GAIN_MM_PER_MV * px_per_mm)

    # pixel column centre -> time, then resample on the sample grid of [t0, t1). The time
    # scale is the lead's own width over its duration (equal to 25 mm/s x px_per_mm for the
    # fixed layouts; per-lead for detected boxes with snapped standard durations)
    px_per_s = (geom.x1 - geom.x0) / (geom.t1 - geom.t0) if geom.t1 > geom.t0 else PAPER_SPEED_MM_PER_S * px_per_mm
    t_cols = geom.t0 + (np.arange(xa, xb) + 0.5 - geom.x0) / px_per_s
    i0, i1 = int(round(geom.t0 * fs)), int(round(geom.t1 * fs))
    t_samples = np.arange(i0, i1) / fs
    sig = np.interp(t_samples, t_cols, mv)
    return LeadTrace(
        lead=geom.lead, t0=geom.t0, t1=geom.t1, signal_mv=sig.astype(np.float32), column_conf=conf,
        coverage=float(np.mean(conf > conf_thresh)), mean_conf=float(np.mean(conf)),
        x_px=np.arange(xa, xb).astype(np.float32), y_px=y.astype(np.float32),
    )
