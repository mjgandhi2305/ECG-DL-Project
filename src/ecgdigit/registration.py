"""Register the clean 0001 render to a degraded scan/photo of the same ECG.

Classical path (CPU): SIFT -> ratio test -> MAGSAC homography -> thin-plate-spline
on the homography residuals (handles paper curl and wrinkles). Pairs that fail
the quality check are retried with LoFTR (deep matcher, GPU) in register_loftr.

The result maps reference (0001) pixel coords -> target pixel coords, so a
degraded image can be resampled into the canonical 0001 frame where the
labels are known exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import map_coordinates


@dataclass
class Registration:
    H: np.ndarray  # 3x3, ref -> target
    tps: RBFInterpolator | None  # ref (x, y) -> residual (dx, dy) in target px, after H
    n_inliers: int
    median_residual: float  # target px, on inliers after H (+TPS)
    method: str
    # label-driven corrections in the ref frame, applied first (see refine_with_labels)
    ref_corrections: list[RBFInterpolator] = field(default_factory=list)

    def map_points(self, pts: np.ndarray) -> np.ndarray:
        """ref (N, 2) -> target (N, 2)."""
        pts = pts.astype(np.float64)
        for corr in reversed(self.ref_corrections):
            pts = pts + corr(pts)
        out = cv2.perspectiveTransform(pts.reshape(1, -1, 2), self.H)[0]
        if self.tps is not None:
            out = out + self.tps(pts)
        return out


@dataclass
class Features:
    """SIFT keypoints (in full-resolution pixel coords) and descriptors of one image."""

    pts: np.ndarray  # (N, 2) float32
    desc: np.ndarray | None  # (N, 128) float32
    scale: float  # detection scale relative to full resolution


def sift_features(img: np.ndarray, max_side: int = 2400, n: int = 20000) -> Features:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = min(1.0, max_side / max(gray.shape))
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    kp, desc = cv2.SIFT_create(nfeatures=n).detectAndCompute(small, None)
    pts = np.float32([k.pt for k in kp]).reshape(-1, 2) / s
    return Features(pts, desc, s)


def plausible_homography(H: np.ndarray, ref_shape: tuple[int, int], tgt_shape: tuple[int, int]) -> bool:
    """Reject degenerate solutions: the reference page must map to a convex,
    non-mirrored quad of reasonable size that overlaps the target image."""
    h, w = ref_shape[:2]
    th, tw = tgt_shape[:2]
    q = cv2.perspectiveTransform(np.float64([[[0, 0], [w, 0], [w, h], [0, h]]]), H)[0]
    if not np.all(np.isfinite(q)) or not cv2.isContourConvex(q.astype(np.float32).reshape(-1, 1, 2)):
        return False
    area = cv2.contourArea(q.astype(np.float32))
    signed = np.cross(q[1] - q[0], q[3] - q[0])  # > 0 keeps the page's orientation
    centre = q.mean(0)
    return bool(signed > 0 and 0.05 * th * tw < area < 4.0 * th * tw
                and -0.25 * tw < centre[0] < 1.25 * tw and -0.25 * th < centre[1] < 1.25 * th)


def _fit(src: np.ndarray, dst: np.ndarray, method: str, ransac_px: float, tps_smoothing: float,
         ref_shape=None, tgt_shape=None) -> Registration | None:
    if len(src) < 12:
        return None
    H, inl = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, ransac_px, maxIters=10000, confidence=0.999)
    if H is None or (ref_shape is not None and not plausible_homography(H, ref_shape, tgt_shape)):
        return None
    inl = inl.ravel().astype(bool)
    s, d = src[inl], dst[inl]
    proj = cv2.perspectiveTransform(s.reshape(1, -1, 2).astype(np.float64), H)[0]
    resid = d - proj
    tps = None
    if inl.sum() >= 30:
        tps = RBFInterpolator(s, resid, kernel="thin_plate_spline", smoothing=tps_smoothing, degree=1)
        resid = resid - tps(s)
    return Registration(H, tps, int(inl.sum()), float(np.median(np.linalg.norm(resid, axis=1))), method)


def register_sift(ref: np.ndarray, tgt: np.ndarray, max_side: int = 2400, ratio: float = 0.75,
                  tps_smoothing: float = 50.0, ref_feats: Features | None = None) -> Registration | None:
    """Pass ref_feats (from sift_features) when registering one reference to many targets."""
    cv2.setRNGSeed(0)  # FLANN and MAGSAC sample randomly: seed so results are reproducible
    fr = ref_feats or sift_features(ref, max_side)
    ft = sift_features(tgt, max_side)
    if fr.desc is None or ft.desc is None or len(fr.desc) < 2 or len(ft.desc) < 2:
        return None
    # FLANN KD-tree: ~10x faster than brute force at 20k x 20k descriptors
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=64))
    matches = flann.knnMatch(fr.desc, ft.desc, k=2)
    good = [m[0] for m in matches if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    # one-to-one: keep only the best match per target keypoint (many-to-one
    # matches onto a single repeated structure produce collapsed homographies)
    best = {}
    for m in good:
        if m.trainIdx not in best or m.distance < best[m.trainIdx].distance:
            best[m.trainIdx] = m
    good = list(best.values())
    src = fr.pts[[m.queryIdx for m in good]]
    dst = ft.pts[[m.trainIdx for m in good]]
    return _fit(src, dst, "sift", ransac_px=3.0 / ft.scale, tps_smoothing=tps_smoothing,
                ref_shape=ref.shape, tgt_shape=tgt.shape)


def register_loftr(ref: np.ndarray, tgt: np.ndarray, device: str | None = None, side: int = 1024,
                   tps_smoothing: float = 50.0) -> Registration | None:
    """Deep-matcher fallback (kornia LoFTR, outdoor weights). Needs torch + kornia."""
    import kornia.feature as KF
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    matcher = KF.LoFTR(pretrained="outdoor").to(device).eval()

    def prep(img):
        s = side / max(img.shape[:2])
        g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        g = g[: g.shape[0] // 8 * 8, : g.shape[1] // 8 * 8]
        return torch.from_numpy(g).float()[None, None].to(device) / 255.0, s

    tr, sr = prep(ref)
    tt, st = prep(tgt)
    with torch.inference_mode():
        out = matcher({"image0": tr, "image1": tt})
    src = out["keypoints0"].cpu().numpy() / sr
    dst = out["keypoints1"].cpu().numpy() / st
    keep = out["confidence"].cpu().numpy() > 0.5
    return _fit(src[keep], dst[keep], "loftr", ransac_px=3.0 / st, tps_smoothing=tps_smoothing)


def _tile_offsets(warped: np.ndarray, curve: np.ndarray, tile: int, stride: int, max_shift: int, min_pts: int):
    """Sub-pixel (dx, dy) per tile that moves the label curve onto the most ink.

    Returns tile centres (N, 2), offsets (N, 2) and peak clarity (N,) =
    best score / median score over all shifts (high = unambiguous).
    """
    from .labels import trace_darkness

    D = trace_darkness(warped, sigma=1.0)
    ys, xs = np.nonzero(curve > 0.6)
    H, W = curve.shape
    shifts = np.arange(-max_shift, max_shift + 1)
    n = shifts.size
    centres, offs, clarity = [], [], []

    def para(a, b, c):
        den = a - 2 * b + c
        return 0.0 if den == 0 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))

    for ty in range(0, max(1, H - tile // 2), stride):
        for tx in range(0, max(1, W - tile // 2), stride):
            sel = (ys >= ty) & (ys < ty + tile) & (xs >= tx) & (xs < tx + tile)
            if sel.sum() < min_pts:
                continue
            py, px = ys[sel], xs[sel]
            S = np.empty((n, n))
            for i, dy in enumerate(shifts):
                yy = np.clip(py + dy, 0, H - 1)
                for j, dx in enumerate(shifts):
                    S[i, j] = D[yy, np.clip(px + dx, 0, W - 1)].mean()
            i, j = np.unravel_index(int(np.argmax(S)), S.shape)
            sdy = shifts[i] + (para(S[i - 1, j], S[i, j], S[i + 1, j]) if 0 < i < n - 1 else 0.0)
            sdx = shifts[j] + (para(S[i, j - 1], S[i, j], S[i, j + 1]) if 0 < j < n - 1 else 0.0)
            centres.append((px.mean(), py.mean()))
            offs.append((sdx, sdy))
            clarity.append(S[i, j] / (np.median(S) + 1e-6))
    return np.array(centres).reshape(-1, 2), np.array(offs).reshape(-1, 2), np.array(clarity)


def alignment_offsets(warped: np.ndarray, curve: np.ndarray, tile: int = 256, max_shift: int = 6,
                      min_pts: int = 150) -> np.ndarray:
    """Per-tile residual misalignment between warped image ink and the label curve (QC).

    A well-registered pair has every offset near (0, 0) whatever the ink contrast
    of the scan/photo. Returns (n_tiles, 2).
    """
    return _tile_offsets(warped, curve, tile, tile, max_shift, min_pts)[1]


def refine_with_labels(reg: Registration, tgt: np.ndarray, curve: np.ndarray, iters: int = 2, tile: int = 160,
                       stride: int = 80, max_shift: int = 8, min_clarity: float = 1.5,
                       smoothing: float = 5.0) -> Registration:
    """Remove local residual misalignment with a smooth correction field fitted to
    per-tile label-to-ink offsets (in the ref frame). Mutates and returns reg."""
    for _ in range(iters):
        w = warp_to_ref(tgt, reg, curve.shape)
        c, o, k = _tile_offsets(w, curve, tile, stride, max_shift, min_pts=80)
        keep = k >= min_clarity
        if keep.sum() < 10:
            break
        reg.ref_corrections.append(
            RBFInterpolator(c[keep], o[keep], kernel="thin_plate_spline", smoothing=smoothing, degree=1)
        )
    return reg


def _locally_consistent(centres: np.ndarray, offs: np.ndarray, radius: float, tol: float) -> np.ndarray:
    """Keep tiles whose offset agrees (within tol px) with the median of their spatial
    neighbours. A page-wide median would reject real local distortion, e.g. a scan
    stretched near one edge, which is exactly what this refinement must capture."""
    keep = np.zeros(len(centres), bool)
    for i in range(len(centres)):
        nb = np.linalg.norm(centres - centres[i], axis=1) <= radius
        nb[i] = False
        if nb.sum() < 2:
            continue
        keep[i] = np.linalg.norm(offs[i] - np.median(offs[nb], 0)) <= tol
    return keep


def refine_with_template_grid(reg: Registration, tgt: np.ndarray, template_grid: np.ndarray, iters: int = 2,
                              tile: int = 192, stride: int = 96, max_shift: int = 12, min_peak: float = 0.3,
                              smoothing: float = 20.0) -> Registration:
    """Label-free refinement for pages with a known grid (test-time template mode).

    For each tile, normalised cross-correlation (cv2.matchTemplate) between the
    template's grid response and the warped image's grid response, over shifts of
    +/- max_shift px. The 5 mm major lines make the peak unique within +/-19 px.
    The sub-pixel tile offsets are fitted with a smooth TPS correction field
    (same mechanism as refine_with_labels). Mutates and returns reg.
    """
    from .rectify import grid_response

    H, W = template_grid.shape
    A = template_grid.astype(np.float32)
    for _ in range(iters):
        B = grid_response(warp_to_ref(tgt, reg, (H, W))).astype(np.float32)
        Bp = cv2.copyMakeBorder(B, max_shift, max_shift, max_shift, max_shift, cv2.BORDER_CONSTANT, value=0)
        centres, offs = [], []
        for ty in range(0, H - tile + 1, stride):
            for tx in range(0, W - tile + 1, stride):
                a = A[ty:ty + tile, tx:tx + tile]
                if a.std() < 1e-3:
                    continue
                b = Bp[ty:ty + tile + 2 * max_shift, tx:tx + tile + 2 * max_shift]
                r = cv2.matchTemplate(b, a, cv2.TM_CCOEFF_NORMED)
                _, peak, _, (j, i) = cv2.minMaxLoc(r)
                if peak < min_peak or not (0 < i < r.shape[0] - 1 and 0 < j < r.shape[1] - 1):
                    continue

                def para(m, c, p):
                    den = m - 2 * c + p
                    return 0.0 if den == 0 else float(np.clip(0.5 * (m - p) / den, -0.5, 0.5))

                dy = i - max_shift + para(r[i - 1, j], r[i, j], r[i + 1, j])
                dx = j - max_shift + para(r[i, j - 1], r[i, j], r[i, j + 1])
                centres.append((tx + tile / 2, ty + tile / 2))
                offs.append((dx, dy))
        if len(centres) < 10:
            break
        c, o = np.array(centres), np.array(offs)
        keep = _locally_consistent(c, o, radius=2.5 * stride, tol=3.0)
        reg.ref_corrections.append(
            RBFInterpolator(c[keep], o[keep], kernel="thin_plate_spline", smoothing=smoothing, degree=1))
    return reg


def warp_to_ref(tgt: np.ndarray, reg: Registration, ref_shape: tuple[int, int], grid_step: int = 16,
                interp: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Resample the target image into the reference frame (ref_shape = (H, W))."""
    H, W = ref_shape
    gx, gy = np.meshgrid(np.arange(0, W + grid_step, grid_step, dtype=np.float32),
                         np.arange(0, H + grid_step, grid_step, dtype=np.float32))
    pts = np.stack([gx.ravel(), gy.ravel()], 1)
    m = reg.map_points(pts).astype(np.float32)
    # Upsample the coarse field by exact lookup (cv2.resize would shift by its pixel-centre convention)
    fx, fy = np.meshgrid(np.arange(W, dtype=np.float32) / grid_step, np.arange(H, dtype=np.float32) / grid_step)
    mx = cv2.remap(m[:, 0].reshape(gx.shape), fx, fy, cv2.INTER_LINEAR)
    my = cv2.remap(m[:, 1].reshape(gx.shape), fx, fy, cv2.INTER_LINEAR)
    return cv2.remap(tgt, mx, my, interp, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
