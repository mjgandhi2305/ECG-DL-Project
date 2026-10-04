"""Minimal paper-ECG renderer.

Used for (a) unit tests of the extraction stage with exactly known ground truth,
and (b) cheap synthetic pre-training data. Realistic synthetic data (creases,
handwriting, perspective) comes from ecg-image-kit instead; see scripts/.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .constants import (
    GAIN_MM_PER_MV,
    LAYOUT_3x4_R1,
    LEADS,
    PAPER_SPEED_MM_PER_S,
    RECORD_SECONDS,
    RHYTHM_LEAD,
    SHORT_LEAD_SECONDS,
)


@dataclass
class LeadGeom:
    """Where one lead segment sits on the rendered page (pixel coordinates)."""

    lead: str
    t0: float  # seconds into the record
    t1: float
    x0: float  # pixel column for t0
    x1: float  # pixel column for t1
    baseline_y: float  # pixel row of 0 mV
    y0: float  # top of the lead's search band
    y1: float  # bottom of the lead's search band


@dataclass
class PageGeom:
    px_per_mm: float
    width: int
    height: int
    leads: list[LeadGeom] = field(default_factory=list)  # 12 short + rhythm


def synthetic_ecg(fs: int = 500, seconds: float = RECORD_SECONDS, seed: int = 0) -> np.ndarray:
    """Plausible-looking 12-lead ECG (mV), shape (n_samples, 12), from Gaussian P-QRS-T waves."""
    rng = np.random.default_rng(seed)
    n = int(round(fs * seconds))
    t = np.arange(n) / fs
    hr = rng.uniform(55, 100)
    rr = 60.0 / hr
    beats = np.arange(rng.uniform(0, rr), seconds + rr, rr)
    beats = beats + rng.normal(0, 0.02, size=beats.shape)  # mild HRV

    # (offset s, width s, amplitude scale) for P, Q, R, S, T
    waves = [(-0.20, 0.025, 0.15), (-0.03, 0.010, -0.15), (0.0, 0.012, 1.0), (0.03, 0.012, -0.30), (0.25, 0.050, 0.30)]
    sig = np.zeros((n, 12), dtype=np.float32)
    lead_gain = rng.uniform(-1.2, 1.5, size=12)
    lead_gain[[0, 1, 2]] = np.abs(lead_gain[[0, 1, 2]])  # limb leads mostly positive
    lead_gain[3] = -abs(lead_gain[3])  # aVR negative
    for b in beats:
        for off, w, a in waves:
            g = np.exp(-0.5 * ((t - (b + off)) / w) ** 2)
            sig += (a * g)[:, None] * lead_gain[None, :]
    sig += 0.03 * np.sin(2 * np.pi * 0.3 * t + rng.uniform(0, 6.28))[:, None]  # baseline wander
    sig += rng.normal(0, 0.01, size=sig.shape)
    return sig.astype(np.float32)


def _draw_grid(img: np.ndarray, px_per_mm: float, minor=(205, 205, 255), major=(140, 140, 240)) -> None:
    h, w = img.shape[:2]
    n_x = int(w / px_per_mm) + 1
    n_y = int(h / px_per_mm) + 1
    for i in range(n_x):
        x = int(round(i * px_per_mm))
        cv2.line(img, (x, 0), (x, h - 1), major if i % 5 == 0 else minor, 2 if i % 5 == 0 else 1)
    for j in range(n_y):
        y = int(round(j * px_per_mm))
        cv2.line(img, (0, y), (w - 1, y), major if j % 5 == 0 else minor, 2 if j % 5 == 0 else 1)


def _lead_samples(signals: np.ndarray, fs: int, g: LeadGeom) -> tuple[np.ndarray, np.ndarray]:
    """(times, values) of the finite samples of lead g inside [t0, t1). Signals may be NaN-padded."""
    i0, i1 = int(round(g.t0 * fs)), min(int(round(g.t1 * fs)), signals.shape[0])
    v = signals[i0:i1, LEADS.index(g.lead)]
    ok = np.isfinite(v)
    return np.arange(i0, i1)[ok] / fs, v[ok]


def render_stroke_target(
    signals: np.ndarray, fs: int, geom: PageGeom, thickness: int = 2, shape: tuple[int, int] | None = None
) -> np.ndarray:
    """Binary full-stroke trace mask: each lead drawn as a polyline of given thickness."""
    H, W = shape if shape is not None else (geom.height, geom.width)
    out = np.zeros((H, W), np.uint8)
    px_per_s = PAPER_SPEED_MM_PER_S * geom.px_per_mm
    px_per_mv = GAIN_MM_PER_MV * geom.px_per_mm
    for g in geom.leads:
        ti, v = _lead_samples(signals, fs, g)
        if ti.size < 2:
            continue
        pts = np.stack([g.x0 + (ti - g.t0) * px_per_s, g.baseline_y - v * px_per_mv], 1)
        cv2.polylines(out, [np.round(pts * 16).astype(np.int32).reshape(-1, 1, 2)], False, 1, thickness, cv2.LINE_8, shift=4)
    return out


def lead_column_curve(signals: np.ndarray, fs: int, g: LeadGeom, px_per_mm: float, W: int):
    """(columns, y at each column centre) of one lead's true curve, or (empty, empty)."""
    xa, xb = max(0, int(np.ceil(g.x0 - 0.5))), min(W, int(np.floor(g.x1 - 0.5)) + 1)
    ti, v = _lead_samples(signals, fs, g)
    if xb <= xa or ti.size == 0:
        return np.zeros(0, int), np.zeros(0, np.float32)
    xs = np.arange(xa, xb)
    t = g.t0 + (xs + 0.5 - g.x0) / (PAPER_SPEED_MM_PER_S * px_per_mm)
    return xs, (g.baseline_y - np.interp(t, ti, v) * GAIN_MM_PER_MV * px_per_mm).astype(np.float32)


def paint_curve(out: np.ndarray, xs: np.ndarray, yc: np.ndarray, sigma_px: float = 1.0) -> None:
    """Max-paint a column-wise Gaussian (one per column, centred on yc) into out."""
    if xs.size == 0:
        return
    H = out.shape[0]
    rad = int(np.ceil(3 * sigma_px))
    rows = np.round(yc)[None, :].astype(int) + np.arange(-rad, rad + 1)[:, None]
    val = np.exp(-0.5 * ((rows - yc[None, :]) / sigma_px) ** 2)
    ok = (rows >= 0) & (rows < H)
    cols = np.broadcast_to(xs[None, :], rows.shape)
    np.maximum.at(out, (rows[ok], cols[ok]), val[ok].astype(np.float32))


def render_column_target(
    signals: np.ndarray, fs: int, geom: PageGeom, sigma_px: float = 1.0, shape: tuple[int, int] | None = None
) -> np.ndarray:
    """Column-wise curve heatmap: in every pixel column of every lead segment, a 1D
    Gaussian centred on the true signal value at that column's centre time.

    Unlike a drawn stroke mask, this pins down exactly one y per column (including
    the tips of sharp QRS peaks), so a per-column argmax/Viterbi recovers the signal.
    """
    H, W = shape if shape is not None else (geom.height, geom.width)
    out = np.zeros((H, W), np.float32)
    for g in geom.leads:
        xs, yc = lead_column_curve(signals, fs, g, geom.px_per_mm, W)
        paint_curve(out, xs, yc, sigma_px)
    return out


def render_ecg(
    signals: np.ndarray,
    fs: int,
    px_per_mm: float = 8.0,
    row_spacing_mm: float = 35.0,
    margin_mm: float = 15.0,
    line_px: int = 2,
    draw_grid: bool = True,
    draw_labels: bool = True,
    draw_calibration: bool = True,
) -> tuple[np.ndarray, np.ndarray, PageGeom]:
    """Render a 3x4 + rhythm-strip ECG page.

    Args:
        signals: (n_samples, 12) mV in LEADS order, covering RECORD_SECONDS.
    Returns:
        image: uint8 BGR (H, W, 3)
        mask: uint8 (H, W), 1 where trace pixels are
        geom: PageGeom with every lead segment's pixel placement
    """
    width_mm = margin_mm * 2 + RECORD_SECONDS * PAPER_SPEED_MM_PER_S
    height_mm = margin_mm * 2 + row_spacing_mm * 4
    W, H = int(round(width_mm * px_per_mm)), int(round(height_mm * px_per_mm))
    img = np.full((H, W, 3), 255, np.uint8)
    if draw_grid:
        _draw_grid(img, px_per_mm)
    mask = np.zeros((H, W), np.uint8)

    px_per_s = PAPER_SPEED_MM_PER_S * px_per_mm
    px_per_mv = GAIN_MM_PER_MV * px_per_mm
    x_start = margin_mm * px_per_mm
    geom = PageGeom(px_per_mm=px_per_mm, width=W, height=H)

    rows = [list(r) for r in LAYOUT_3x4_R1] + [[RHYTHM_LEAD]]
    for r, row in enumerate(rows):
        baseline = (margin_mm + row_spacing_mm * (r + 0.5)) * px_per_mm
        band = (baseline - row_spacing_mm * px_per_mm / 2, baseline + row_spacing_mm * px_per_mm / 2)
        for c, lead in enumerate(row):
            if r < 3:
                t0, t1 = c * SHORT_LEAD_SECONDS, (c + 1) * SHORT_LEAD_SECONDS
            else:
                t0, t1 = 0.0, RECORD_SECONDS
            i0, i1 = int(round(t0 * fs)), int(round(t1 * fs))
            seg = signals[i0:i1, LEADS.index(lead)]
            xs = x_start + (np.arange(i0, i1) / fs) * px_per_s
            ys = baseline - seg * px_per_mv
            pts = np.stack([xs, ys], 1)
            # shift=4 gives 1/16 px sub-pixel precision in cv2 drawing
            pts_i = np.round(pts * 16).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts_i], False, (0, 0, 0), line_px, cv2.LINE_AA, shift=4)
            cv2.polylines(mask, [pts_i], False, 1, line_px, cv2.LINE_8, shift=4)
            geom.leads.append(
                LeadGeom(lead, t0, t1, x_start + t0 * px_per_s, x_start + t1 * px_per_s, baseline, band[0], band[1])
            )
            if draw_labels:
                cv2.putText(
                    img, lead, (int(x_start + t0 * px_per_s + 4 * px_per_mm), int(baseline - 10 * px_per_mm)),
                    cv2.FONT_HERSHEY_SIMPLEX, px_per_mm / 8, (0, 0, 0), max(1, int(px_per_mm / 6)), cv2.LINE_AA,
                )
        if draw_calibration:
            # 1 mV x 0.2 s calibration pulse in the left margin
            x0 = int((margin_mm - 9) * px_per_mm)
            x1 = int((margin_mm - 4) * px_per_mm)
            yb, yt = int(baseline), int(baseline - px_per_mv)
            pulse = np.array([[x0 - 2 * px_per_mm, yb], [x0, yb], [x0, yt], [x1, yt], [x1, yb], [x1 + 2 * px_per_mm, yb]])
            cv2.polylines(img, [pulse.astype(np.int32)], False, (0, 0, 0), line_px, cv2.LINE_AA)
    return img, mask, geom
