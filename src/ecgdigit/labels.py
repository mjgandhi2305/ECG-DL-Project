"""Training labels for the competition images.

Step 1 (this file): on the clean 0001 render, fit the exact layout geometry
(t=0 column, px/mm, the 4 row baselines) by sliding the ground-truth signal
over the image's dark (trace) pixels. Then render the two targets:
  * curve  - column-wise Gaussian at the true value (used by extraction)
  * stroke - full-stroke trace mask (auxiliary channel)
Step 2 (registration.py): warp those targets onto the degraded photos/scans.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks

from .constants import GAIN_MM_PER_MV, LAYOUT_3x4_R1, PAPER_SPEED_MM_PER_S, RHYTHM_LEAD
from .data.kaggle_ecg import CLEAN_PX_PER_MM
from .layout.fixed import build_geom
from .render import PageGeom, _lead_samples, render_column_target, render_stroke_target


def trace_darkness(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """~1 on black/grey ink, ~0 on paper and on red/pink grid lines."""
    b, g, r = [c.astype(np.float32) for c in cv2.split(img)]
    gray = (b + g + r) / 3
    chroma = r - (g + b) / 2
    dark = np.clip((170 - gray) / 100, 0, 1) * (chroma < 40)
    return cv2.GaussianBlur(dark, (0, 0), sigma) if sigma > 0 else dark


def _row_points(signals, fs, leads_t, x0, ppmm, baseline):
    """Pixel (x, y) of each sample of the given (lead, t0, t1) segments."""
    px_per_s, px_per_mv = PAPER_SPEED_MM_PER_S * ppmm, GAIN_MM_PER_MV * ppmm
    xs, ys = [], []
    for lead, t0, t1 in leads_t:
        from .render import LeadGeom

        ti, v = _lead_samples(signals, fs, LeadGeom(lead, t0, t1, 0, 0, 0, 0, 0))
        xs.append(x0 + ti * px_per_s)
        ys.append(baseline - v * px_per_mv)
    return np.concatenate(xs), np.concatenate(ys)


def _score(D, xs, ys) -> float:
    return float(map_coordinates(D, [ys, xs], order=1, mode="constant", cval=0.0).mean())


@dataclass
class CleanFit:
    geom: PageGeom
    row_scores: list[float]  # mean trace darkness under the fitted curve, per row (1 = perfect)


def fit_clean_geometry(img: np.ndarray, signals: np.ndarray, fs: int, ppmm0: float = CLEAN_PX_PER_MM,
                       init_baselines=None) -> CleanFit:
    """init_baselines: starting row baselines (searched +/-25 px). Pass the known layout
    when it is fixed: guessing them from the 4 darkest rows can pick the header text line
    instead of a low-amplitude trace row (that happened on 40 of 977 competition records)."""
    H, W = img.shape[:2]
    D = trace_darkness(img)
    if init_baselines is not None:
        init = np.asarray(init_baselines, float)
    else:
        prof = gaussian_filter1d(D.sum(1), 4)
        peaks, props = find_peaks(prof, distance=int(15 * ppmm0), height=0)
        init = np.sort(peaks[np.argsort(props["peak_heights"])[-4:]]).astype(float)

    rows_t = [[(l, 2.5 * c, 2.5 * (c + 1)) for c, l in enumerate(row)] for row in LAYOUT_3x4_R1]
    rows_t.append([(RHYTHM_LEAD, 0.0, 10.0)])

    # Rhythm row fixes time origin and scale: coarse grid, then fine.
    rx, ry = _row_points(signals, fs, rows_t[3], 0.0, ppmm0, 0.0)
    best = (-1.0, 0.0, 0.0)
    for x0 in np.arange(40, 260, 1.0):
        for b in np.arange(init[3] - 25, init[3] + 26, 1.0):
            s = _score(D, rx + x0, ry + b)
            if s > best[0]:
                best = (s, x0, b)
    _, x0, b3 = best
    ppmm = ppmm0
    for _ in range(2):  # alternate fine searches
        cands = [(x, p, bb) for x in np.arange(x0 - 1.5, x0 + 1.51, 0.25)
                 for p in ppmm0 * np.arange(0.995, 1.0051, 0.0005)
                 for bb in np.arange(b3 - 1.5, b3 + 1.51, 0.5)]
        scores = [_score(D, *_row_points(signals, fs, rows_t[3], x, p, bb)) for x, p, bb in cands]
        x0, ppmm, b3 = cands[int(np.argmax(scores))]

    baselines = [0.0, 0.0, 0.0, b3]
    row_scores = [0.0, 0.0, 0.0, float(max(scores))]
    for r in range(3):
        sx, sy = _row_points(signals, fs, rows_t[r], x0, ppmm, 0.0)
        cands = np.r_[np.arange(init[r] - 25, init[r] + 26, 1.0)]
        sc = [_score(D, sx, sy + b) for b in cands]
        b = cands[int(np.argmax(sc))]
        fine = np.arange(b - 1, b + 1.01, 0.25)
        sc = [_score(D, sx, sy + bb) for bb in fine]
        baselines[r], row_scores[r] = float(fine[int(np.argmax(sc))]), float(max(sc))

    geom = build_geom(x0, ppmm, baselines, W, H)
    return CleanFit(geom, row_scores)


def make_targets(signals: np.ndarray, fs: int, geom: PageGeom, stroke_px: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """(curve float32 [0,1], stroke uint8 {0,1}) at the geometry's page size."""
    curve = render_column_target(signals, fs, geom, sigma_px=1.0)
    stroke = render_stroke_target(signals, fs, geom, thickness=stroke_px)
    return curve, stroke
