"""Fixed 3x4 + rhythm-strip layout from a rectified trace-probability map.

Phase-1 stand-in for the YOLO lead detector: finds the 4 trace rows from the
horizontal projection of trace probability, and the 10 s time extent from the
longest run of trace columns in the rhythm row, then divides into 2.5 s columns.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from ..constants import LAYOUT_3x4_R1, PAPER_SPEED_MM_PER_S, RECORD_SECONDS, RHYTHM_LEAD, SHORT_LEAD_SECONDS
from ..render import LeadGeom, PageGeom


def _longest_run(active: np.ndarray, max_gap: int) -> tuple[int, int]:
    """[start, end) of the longest run of True, bridging gaps up to max_gap."""
    idx = np.flatnonzero(active)
    if idx.size == 0:
        return 0, active.size
    splits = np.flatnonzero(np.diff(idx) > max_gap + 1)
    starts = np.r_[idx[0], idx[splits + 1]]
    ends = np.r_[idx[splits], idx[-1]] + 1
    k = int(np.argmax(ends - starts))
    return int(starts[k]), int(ends[k])


def estimate_layout(prob: np.ndarray, px_per_mm: float, n_rows: int = 4) -> PageGeom:
    H, W = prob.shape
    row_prof = gaussian_filter1d(prob.sum(1), sigma=2.0 * px_per_mm)
    peaks, props = find_peaks(row_prof, distance=max(1, int(12 * px_per_mm)), height=0)
    if peaks.size < n_rows:
        raise ValueError(f"found {peaks.size} trace rows, expected {n_rows}")
    baselines = np.sort(peaks[np.argsort(props["peak_heights"])[-n_rows:]]).astype(float)

    edges = np.clip(band_edges(baselines), 0, H)

    # time extent from the rhythm row (bottom row in the standard layout)
    ra, rb = int(edges[-2]), int(edges[-1])
    col_act = prob[ra:rb].max(0) > 0.5
    x_left, x_right = _longest_run(col_act, max_gap=int(2 * px_per_mm))
    nominal = RECORD_SECONDS * PAPER_SPEED_MM_PER_S * px_per_mm
    observed = x_right - x_left
    if abs(observed - nominal) <= 0.05 * nominal:
        x0, width = float(x_left), float(observed)
    elif observed > nominal:  # calibration pulse glued to the start: trust the right end
        x0, width = float(x_right - nominal), nominal
    else:  # trace partly lost: trust the left end
        x0, width = float(x_left), nominal

    return build_geom(x0, width / (RECORD_SECONDS * PAPER_SPEED_MM_PER_S), baselines, W, H)


def build_geom(x0: float, px_per_mm: float, baselines, W: int, H: int, band_frac: float = 0.75) -> PageGeom:
    """3x4 + rhythm geometry from the t=0 column, scale and the 4 row baselines.

    Each lead's search band is baseline +/- band_frac * row spacing. Bands overlap
    on purpose: large QRS complexes cross into the neighbouring row, and cutting
    at the midpoint clips them (perfect-label ceiling 25.9 dB -> 29.1 dB with 0.75).
    Viterbi continuity keeps the path on its own trace.
    """
    b = np.asarray(baselines, float)
    half = band_frac * float(np.median(np.diff(b)))
    px_per_s = PAPER_SPEED_MM_PER_S * px_per_mm
    geom = PageGeom(px_per_mm=px_per_mm, width=W, height=H)
    rows = [list(r) for r in LAYOUT_3x4_R1] + [[RHYTHM_LEAD]]
    for r, row in enumerate(rows):
        for c, lead in enumerate(row):
            if r < 3:
                t0, t1 = c * SHORT_LEAD_SECONDS, (c + 1) * SHORT_LEAD_SECONDS
            else:
                t0, t1 = 0.0, RECORD_SECONDS
            geom.leads.append(
                LeadGeom(lead, t0, t1, x0 + t0 * px_per_s, x0 + t1 * px_per_s, float(b[r]),
                         max(0.0, b[r] - half), min(float(H), b[r] + half))
            )
    return geom


def band_edges(baselines) -> np.ndarray:
    """Band boundaries halfway between row baselines (outer bands mirror the inner gap)."""
    b = np.asarray(baselines, float)
    gaps = np.diff(b)
    return np.r_[b[0] - gaps[0] / 2, (b[:-1] + b[1:]) / 2, b[-1] + gaps[-1] / 2]
