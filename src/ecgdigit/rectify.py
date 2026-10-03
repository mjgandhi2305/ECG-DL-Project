"""Classical geometry: page detection + homography, deskew, grid-scale estimation.

Phase-1 baseline. Curved or folded paper (thin-plate spline / DocTr) is handled
in a later phase.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Typical printed page width in mm (A4 landscape 297, US letter 279). Used only as
# a loose prior to stop grid-period search from confusing 1 mm and 5 mm lines.
PAGE_WIDTH_MM_PRIOR = 280.0


@dataclass
class RectifyResult:
    image: np.ndarray  # rectified BGR image
    homography: np.ndarray  # 3x3, maps input -> rectified
    angle_deg: float  # residual rotation removed by deskew
    px_per_mm: float
    page_found: bool


def _order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    s = pts.sum(1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def find_page_quad(img: np.ndarray, min_area_frac: float = 0.25) -> np.ndarray | None:
    """Largest 4-corner contour (the paper sheet) in a photo, or None for flat scans."""
    h, w = img.shape[:2]
    scale = 1000.0 / max(h, w)
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 30, 100), np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.contourArea(approx) > min_area_frac * small.shape[0] * small.shape[1]:
            best = approx.reshape(4, 2).astype(np.float32) / scale
            break
    if best is None:
        return None
    quad = _order_corners(best)
    # a quad touching the whole frame is just the image border (flat scan)
    if np.all(np.abs(quad - _order_corners(np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32))) < 0.02 * max(h, w)):
        return None
    return quad


def warp_quad(img: np.ndarray, quad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tl, tr, br, bl = quad
    W = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    H = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    Hm = cv2.getPerspectiveTransform(quad, dst)
    return cv2.warpPerspective(img, Hm, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), Hm


def grid_response(img: np.ndarray) -> np.ndarray:
    """Float map that is high on grid lines (works for red/pink and grey grids)."""
    b, g, r = [c.astype(np.float32) for c in cv2.split(img)]
    redness = np.clip(r - (g + b) / 2, 0, None)  # coloured grid
    darkness = 255.0 - (b + g + r) / 3  # grey grid / B&W print
    resp = redness if redness.mean() > 2.0 else darkness
    return resp / (resp.max() + 1e-6)


def estimate_skew(img: np.ndarray, max_deg: float = 5.0) -> float:
    """Rotation (deg) that makes grid lines most axis-aligned (projection-profile sharpness)."""
    resp = grid_response(img)
    scale = 800.0 / max(resp.shape)
    small = cv2.resize(resp, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    center = (w / 2, h / 2)

    def sharpness(a: float) -> float:
        rot = cv2.warpAffine(small, cv2.getRotationMatrix2D(center, a, 1.0), (w, h))
        return float(np.var(rot.sum(1)) + np.var(rot.sum(0)))

    best = 0.0
    for step in (1.0, 0.25, 0.05):
        cands = np.arange(best - (4 if step < 1 else max_deg) * step, best + (4 if step < 1 else max_deg) * step + 1e-9, step)
        best = float(max(cands, key=sharpness))
    return best


def rotate(img: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out, np.vstack([M, [0, 0, 1]])


def estimate_px_per_mm(img: np.ndarray, page_width_mm: float = PAGE_WIDTH_MM_PRIOR) -> float:
    """Grid scale from the spectrum of grid projection profiles.

    Scores candidate scales with a harmonic comb over the 5 mm major-grid
    frequency (which includes the 1 mm minor lines at harmonic 5). Search range
    is limited to +/-40% around the page-width prior, so 1 mm and 5 mm periods
    cannot be confused.
    """
    resp = grid_response(img)
    prior = img.shape[1] / page_width_mm
    cands = np.linspace(0.6 * prior, 1.4 * prior, 800)
    total = np.zeros_like(cands)
    for prof in (resp.mean(0), resp.mean(1)):
        prof = prof - cv2.GaussianBlur(prof.reshape(1, -1), (0, 0), sigmaX=max(3.0, 3 * prior)).ravel()
        n = 1 << int(np.ceil(np.log2(prof.size * 4)))  # zero-pad for finer frequency bins
        spec = np.abs(np.fft.rfft(prof * np.hanning(prof.size), n))
        freqs = np.fft.rfftfreq(n)
        for k in range(1, 11):
            f = k / (5.0 * cands)
            total += np.interp(f, freqs, spec, right=0.0)
    return float(cands[np.argmax(total)])


def rectify(img: np.ndarray, do_page: bool = True, do_deskew: bool = True) -> RectifyResult:
    Hm = np.eye(3)
    page_found = False
    if do_page:
        quad = find_page_quad(img)
        if quad is not None:
            img, Hm = warp_quad(img, quad)
            page_found = True
    angle = 0.0
    if do_deskew:
        angle = estimate_skew(img)
        if abs(angle) > 0.05:
            img, R = rotate(img, angle)
            Hm = R @ Hm
    return RectifyResult(img, Hm, angle, estimate_px_per_mm(img), page_found)
