import cv2
import numpy as np
import pytest

from ecgdigit.layout.detected import estimate_rotation_from_traces, estimate_scale_from_detections
from ecgdigit.render import render_column_target, render_ecg, synthetic_ecg


@pytest.mark.parametrize("angle", [-2.0, 1.0, 0.0])
def test_rotation_recovered_from_traces(angle):
    sig = synthetic_ecg(500, seed=1)
    img, mask, geom = render_ecg(sig, 500, px_per_mm=8.0)
    curve = render_column_target(sig, 500, geom)
    h, w = curve.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)  # cv2: positive = counter-clockwise
    rot = cv2.warpAffine(curve, M, (w, h))
    boxes = [np.array([g.x0, g.y0, g.x1, g.y1]) for g in geom.leads]
    est = estimate_rotation_from_traces(rot, boxes)
    assert est is not None and abs(est - angle) < 0.3


def test_scale_from_pulses_and_widths():
    ppmm = 200 / 25.4
    s = 0.9  # page 10 % too small
    leads = [np.array([100, 0, 100 + 2.5 * 25 * ppmm * s, 50]), np.array([100, 60, 100 + 10 * 25 * ppmm * s, 110])]
    pulses = [np.array([50, 0, 90, 10 * ppmm * s + 2.0])]
    assert abs(estimate_scale_from_detections(leads, pulses, ppmm) - 1 / s) < 0.01
