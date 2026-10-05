"""End-to-end digitiser: image -> rectified page -> 2-channel segmentation ->
layout -> Viterbi extraction -> per-lead quality.

Two rectification modes:
  template  register against the ecg-image-kit page template (competition layout)
  generic   page corners + deskew + grid scale (any printed 3x4 page)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .digitise import digitise_probs
from .extract import LeadTrace
from .layout.detected import (estimate_rotation_from_traces, estimate_scale_from_detections, geom_from_boxes,
                              pulse_gain_correction)
from .layout.fixed import build_geom, estimate_layout
from .quality import LeadQuality, assess_lead
from .rectify import find_page_quad, rectify, warp_quad
from .rectify import grid_response
from .registration import refine_with_template_grid, register_sift, sift_features, warp_to_ref
from .render import PageGeom

CANONICAL_PX_PER_MM = 200 / 25.4


@dataclass
class Canonical:
    """Canonical page frame: the template image and the fitted layout constants."""

    template: np.ndarray  # BGR, 1700x2200
    x0: float
    px_per_mm: float
    baselines: list[float]

    @classmethod
    def load(cls, folder: str | Path) -> "Canonical":
        folder = Path(folder)
        lay = json.loads((folder / "canonical_layout.json").read_text())
        return cls(cv2.imread(str(folder / "template.png")), lay["x0"], lay["px_per_mm"], lay["baselines"])

    def geom(self) -> PageGeom:
        h, w = self.template.shape[:2]
        return build_geom(self.x0, self.px_per_mm, self.baselines, w, h)


@dataclass
class Result:
    signals: dict[str, np.ndarray]  # lead -> mV over its visible window (II: 10 s)
    fs: int
    traces: dict[str, LeadTrace]
    quality: dict[str, LeadQuality]
    rectified: np.ndarray  # canonical-frame BGR image
    probs: np.ndarray  # (2, H, W)
    geom: PageGeom
    mode: str


class Digitiser:
    def __init__(self, predict_fn, canonical: Canonical, quality_cfg: dict | None = None, layout_detector=None,
                 ensemble_signal: str = "first", lead_model=None, device: str = "cpu", quality_model=None):
        """predict_fn(rgb_page) -> (2, H, W) probabilities (torch or ONNX backend), or a list
        of such functions: an ensemble. The signal comes from the averaged probabilities;
        per-member signals give each lead's disagreement-based predicted SNR (quality flag).
        quality_cfg: thresholds for assess_lead (calibrated on validation, see
        scripts/calibrate_quality.py).
        layout_detector: optional layout.yolo.LayoutDetector; in generic mode it supplies
        lead boxes, names and calibration pulses for any layout (else a 3x4 page is assumed).
        ensemble_signal: "first" = signal from the first (best) model, the others only feed
        the disagreement-based quality flags; "mean" = signal from averaged probabilities.
        On held-out data averaging U-Net with SegFormer did not help (18.1 vs 18.3 dB), so
        "first" is the default."""
        self.ensemble_signal = ensemble_signal
        # LeadNet (segment/leadnet.py): per-lead extraction for generic mode with detected boxes.
        # Far better than the shared curve map on overlapping layouts (12x1: median lead SNR
        # 14.8 -> 26.8 dB on held-out synthetic pages); template mode keeps the page model,
        # which is better on the competition pages (18.4 vs 16.8 dB).
        self.lead_model, self.device = lead_model, device
        self.quality_model = quality_model  # quality.QualityModel (calibrated), optional
        self.detector = layout_detector
        self.predicts = list(predict_fn) if isinstance(predict_fn, (list, tuple)) else [predict_fn]
        self.quality_cfg = quality_cfg or {}
        self.canon = canonical
        self._tfeats = sift_features(canonical.template)
        self._tgrid = grid_response(canonical.template)

    def rectify_template(self, img: np.ndarray) -> np.ndarray | None:
        reg = register_sift(self.canon.template, img, ref_feats=self._tfeats, tps_smoothing=1e3)
        if reg is None or reg.n_inliers < 40:
            return None
        reg = refine_with_template_grid(reg, img, self._tgrid)
        return warp_to_ref(img, reg, self.canon.template.shape[:2])

    def rectify_generic(self, img: np.ndarray) -> np.ndarray:
        r = rectify(img)
        s = CANONICAL_PX_PER_MM / r.px_per_mm
        return cv2.resize(r.image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)

    def rectify_by_content(self, img: np.ndarray, page_width: int = 2200, min_angle: float = 0.15,
                           min_scale_err: float = 0.02):
        """Generic rectification measured from the ECG itself (needs the layout detector).

        1. warp the paper sheet flat if its outline is visible, resize to the standard width
        2. pass 1: detect leads/pulses, predict the curve map; rotation from the traces'
           baseline slopes, scale from pulse heights (1 mV = 10 mm) and lead widths
           (2.5/5/10 s); grid heuristics are not used (they fail on dense 12x1 pages)
        3. if the page is tilted or off-scale, correct it and detect again
        Returns (page, detections on that page).
        """
        quad = find_page_quad(img)
        page = warp_quad(img, quad)[0] if quad is not None else img
        s0 = page_width / page.shape[1]
        page = cv2.resize(page, None, fx=s0, fy=s0, interpolation=cv2.INTER_AREA if s0 < 1 else cv2.INTER_LINEAR)
        dets = self.detector.leads(page)
        curve = self.predicts[0](cv2.cvtColor(page, cv2.COLOR_BGR2RGB))[0]
        angle = estimate_rotation_from_traces(curve, [d.box for d in dets]) or 0.0
        scale = estimate_scale_from_detections([d.box for d in dets], [d.pulse_box for d in dets if d.pulse_box is not None],
                                               CANONICAL_PX_PER_MM) or 1.0
        if abs(angle) < min_angle and abs(scale - 1) < min_scale_err:
            return page, dets
        h, w = page.shape[:2]
        nw, nh = int(round(w * scale)), int(round(h * scale))
        M = cv2.getRotationMatrix2D((w / 2, h / 2), -angle, scale)
        M[0, 2] += nw / 2 - w / 2
        M[1, 2] += nh / 2 - h / 2
        page = cv2.warpAffine(page, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return page, self.detector.leads(page)

    def __call__(self, img_bgr: np.ndarray, fs: int = 500, mode: str = "template",
                 adapt_layout: bool = False) -> Result:
        page = self.rectify_template(img_bgr) if mode == "template" else None
        used = "template" if page is not None else "generic"
        dets = None
        if page is None:
            if self.detector is not None:
                page, dets = self.rectify_by_content(img_bgr)
            else:
                page = self.rectify_generic(img_bgr)
        rgb = cv2.cvtColor(page, cv2.COLOR_BGR2RGB)
        member_probs = [p(rgb) for p in self.predicts]
        probs = np.mean(member_probs, 0) if (len(member_probs) > 1 and self.ensemble_signal == "mean") \
            else member_probs[0]
        gain = 1.0
        if used == "template" and not adapt_layout:
            geom = self.canon.geom()
        elif used == "generic" and self.detector is not None:
            dets = dets if dets is not None else self.detector.leads(page)
            geom = geom_from_boxes([(d.name, d.box) for d in dets], CANONICAL_PX_PER_MM, *page.shape[:2])
            gain = pulse_gain_correction([d.pulse_box for d in dets if d.pulse_box is not None], CANONICAL_PX_PER_MM)
            det_box = {}
            for g in geom.leads:  # geom_from_boxes keeps reading order; match boxes by x/y overlap
                det_box[g.lead] = min((d.box for d in dets), key=lambda b: abs(b[0] - g.x0) + abs(b[2] - g.x1)
                                      + abs(0.5 * (b[1] + b[3]) - 0.5 * (g.y0 + g.y1)))
        else:
            try:
                geom = estimate_layout(probs[0], CANONICAL_PX_PER_MM)
            except ValueError:
                geom = self.canon.geom()
        if used == "generic" and self.detector is not None and self.lead_model is not None:
            from .segment.leadnet import extract_with_leadnet

            traces = {g.lead: extract_with_leadnet(self.lead_model, rgb, g, geom.px_per_mm, fs, device=self.device,
                                                   box=det_box[g.lead]) for g in geom.leads}
        else:
            traces = digitise_probs(probs[0], geom, fs)
        traces = {l: tr for l, tr in traces.items() if not l.endswith("_short")}
        if gain != 1.0:
            for tr in traces.values():
                tr.signal_mv = (tr.signal_mv * gain).astype(np.float32)
        members = {l: [] for l in traces}
        if len(member_probs) > 1:
            for mp in member_probs:
                for l, tr in digitise_probs(mp[0], geom, fs).items():
                    if l in members:
                        members[l].append(tr.signal_mv)
        quality = {l: assess_lead(tr, members[l] or None, model=self.quality_model, **self.quality_cfg)
                   for l, tr in traces.items()}
        return Result({l: tr.signal_mv for l, tr in traces.items()}, fs, traces, quality, page, probs, geom, used)
