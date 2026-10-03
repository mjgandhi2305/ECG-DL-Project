"""Render a known ECG -> treat the rendered targets as perfect network outputs -> extract.

Checks that the geometry, Viterbi extraction and calibration add very little
error by themselves, so later SNR losses can be attributed to segmentation.
"""

import cv2
import numpy as np
import pytest

from ecgdigit.constants import LEADS
from ecgdigit.extract import extract_lead, viterbi_path
from ecgdigit.layout.fixed import estimate_layout
from ecgdigit.metrics import record_snr
from ecgdigit.render import render_column_target, render_ecg, synthetic_ecg

FS = 500


def _gt_and_pred(signals, traces, fs):
    """Ground truth / prediction dicts in the competition's per-lead windows."""
    gt, pred = {}, {}
    for tr in traces:
        if tr.lead in pred and tr.t1 - tr.t0 < 10:  # keep the full rhythm strip for II
            continue
        i0, i1 = int(round(tr.t0 * fs)), int(round(tr.t1 * fs))
        gt[tr.lead] = signals[i0:i1, LEADS.index(tr.lead)]
        pred[tr.lead] = tr.signal_mv
    return gt, pred


def _prob_from_mask(mask):
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.7).clip(0, 1) * 0.98 + 0.01


def _curve(sig, geom):
    return render_column_target(sig, FS, geom) * 0.98 + 0.01


def test_viterbi_follows_a_line():
    prob = np.full((50, 100), 0.01)
    rows = (25 + 10 * np.sin(np.linspace(0, 6, 100))).astype(int)
    prob[rows, np.arange(100)] = 0.99
    assert np.array_equal(viterbi_path(prob), rows)


@pytest.mark.parametrize("seed", [0, 1])
def test_roundtrip_with_true_geometry(seed):
    sig = synthetic_ecg(FS, seed=seed)
    img, mask, geom = render_ecg(sig, FS, px_per_mm=8.0, draw_labels=False, draw_calibration=False)
    curve = _curve(sig, geom)
    traces = [extract_lead(curve, g, geom.px_per_mm, FS) for g in geom.leads]
    gt, pred = _gt_and_pred(sig, traces, FS)
    res = record_snr(gt, pred, FS)
    assert res["snr_db"] > 20, res


def test_layout_from_stroke_mask_is_close():
    sig = synthetic_ecg(FS, seed=3)
    img, mask, geom_true = render_ecg(sig, FS, px_per_mm=8.0, draw_labels=False, draw_calibration=True)
    geom = estimate_layout(_prob_from_mask(mask), px_per_mm=8.0)
    assert abs(geom.px_per_mm - 8.0) < 0.15
    for g, t in zip(geom.leads, geom_true.leads):
        assert g.lead == t.lead
        assert abs(g.x0 - t.x0) < 8 and abs(g.x1 - t.x1) < 8 and abs(g.baseline_y - t.baseline_y) < 8


@pytest.mark.parametrize("seed", [3, 4])
def test_roundtrip_with_layout_from_curve(seed):
    # The curve map has no stroke thickness, so its extent fixes the 10 s time scale
    # exactly; a 0.15% scale error alone already costs ~8 dB on the rhythm strip.
    sig = synthetic_ecg(FS, seed=seed)
    img, mask, geom_true = render_ecg(sig, FS, px_per_mm=8.0, draw_labels=False, draw_calibration=True)
    curve = _curve(sig, geom_true)
    geom = estimate_layout(curve, px_per_mm=8.0)
    assert abs(geom.px_per_mm - 8.0) < 0.01
    traces = [extract_lead(curve, g, geom.px_per_mm, FS) for g in geom.leads]
    gt, pred = _gt_and_pred(sig, traces, FS)
    assert record_snr(gt, pred, FS)["snr_db"] > 20
