"""Page geometry from detected lead boxes (any layout), used by generic mode.

Each detected trace box becomes one LeadGeom:
  * x extent  = the box's left/right edges (the trace itself)
  * time      = offset from the first trace of its row at 25 mm/s (so 3x4 columns
                land at 0 / 2.5 / 5 / 7.5 s, and a 10 s strip spans the whole row)
  * band      = the box plus a margin; no fixed baseline (the metric and the
                classifier remove per-lead offsets anyway)
  * name      = the lead-name reader's answer; when a lead appears twice (short copy
                and rhythm strip), the longer copy keeps the name and the other gets
                a "_short" suffix
Calibration pulses (1 mV tall) give the voltage scale independently of the grid.
"""

from __future__ import annotations

import numpy as np

from ..constants import GAIN_MM_PER_MV, PAPER_SPEED_MM_PER_S
from ..render import LeadGeom, PageGeom


def _rows(centres: np.ndarray, tol: float) -> np.ndarray:
    """Cluster box centre-y values into rows (1D, greedy in sorted order)."""
    order = np.argsort(centres)
    rows = np.zeros(len(centres), int)
    r, last = 0, None
    for i in order:
        if last is not None and centres[i] - last > tol:
            r += 1
        rows[i] = r
        last = centres[i]
    return rows


def geom_from_boxes(boxes: list[tuple[str | None, np.ndarray]], px_per_mm: float, H: int, W: int,
                    margin_mm: float = 4.0) -> PageGeom:
    """boxes: (lead name or None, trace box xyxy) per detected trace."""
    geom = PageGeom(px_per_mm=px_per_mm, width=W, height=H)
    if not boxes:
        return geom
    px_per_s = PAPER_SPEED_MM_PER_S * px_per_mm
    xyxy = np.array([b for _, b in boxes], float)
    cy = (xyxy[:, 1] + xyxy[:, 3]) / 2
    row = _rows(cy, tol=8 * px_per_mm)
    row_x0 = {r: xyxy[row == r, 0].min() for r in np.unique(row)}
    widths = xyxy[:, 2] - xyxy[:, 0]
    names = [n if n else f"lead{k}" for k, (n, _) in enumerate(boxes)]
    # duplicated names: the widest copy keeps the name
    for n in set(names):
        idx = [k for k, m in enumerate(names) if m == n]
        if len(idx) > 1:
            keep = max(idx, key=lambda k: widths[k])
            for k in idx:
                if k != keep:
                    names[k] = f"{n}_short"
    margin = margin_mm * px_per_mm
    for k in np.argsort(cy * 10 + xyxy[:, 0] / W):  # reading order
        x0, y0, x1, y1 = xyxy[k]
        t0 = (x0 - row_x0[row[k]]) / px_per_s
        dur = snap_duration((x1 - x0) / px_per_s)
        geom.leads.append(LeadGeom(names[k], float(t0), float(t0 + dur), float(x0), float(x1),
                                   None, max(0.0, y0 - margin), min(float(H), y1 + margin)))
    return geom


STANDARD_DURATIONS = (2.5, 5.0, 10.0)


def snap_duration(seconds: float, tol: float = 0.08) -> float:
    """Printed leads last 2.5, 5 or 10 s. Within +/-8 % of one of those, use it: a lead's
    time axis is then its own box width over a known duration, so small box or page-scale
    errors no longer stretch the signal (a 0.5 % stretch already drifts QRS by ~25 ms)."""
    for d in STANDARD_DURATIONS:
        if abs(seconds - d) <= tol * d:
            return d
    return seconds


def pulse_gain_correction(pulse_boxes: list[np.ndarray], px_per_mm: float, line_px: float = 2.0) -> float:
    """Multiplier for extracted mV from calibration pulses (1 mV tall): 1.0 when none
    are found or they are implausible (> 25 % off the grid-based scale)."""
    if not pulse_boxes:
        return 1.0
    h = float(np.median([b[3] - b[1] - line_px for b in pulse_boxes]))
    expected = GAIN_MM_PER_MV * px_per_mm
    ratio = expected / h if h > 0 else 1.0
    return ratio if 0.75 <= ratio <= 1.25 else 1.0
