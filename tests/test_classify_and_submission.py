import numpy as np

from ecgdigit.classify.ptbxl import apply_layout, layout_mask
from ecgdigit.constants import LEADS
from ecgdigit.digitise import match_lengths


def test_layout_mask_matches_3x4_plus_rhythm():
    m = layout_mask(1000)
    assert m.shape == (12, 1000)
    assert m[LEADS.index("II")].sum() == 1000  # full rhythm strip
    for lead, window in [("I", (0, 250)), ("aVR", (250, 500)), ("V1", (500, 750)), ("V6", (750, 1000))]:
        row = m[LEADS.index(lead)]
        assert row.sum() == 250 and row[window[0]:window[1]].all()


def test_apply_layout_zeroes_hidden_part_and_removes_offset():
    x = np.full((12, 1000), 3.0, np.float32)  # constant offset only
    y = apply_layout(x)
    assert np.allclose(y, 0.0)
    x[LEADS.index("V1"), 600] = 4.0
    y = apply_layout(x)
    assert y[LEADS.index("V1"), :500].sum() == 0 and y[LEADS.index("V1"), 600] > 0


def test_match_lengths_resamples_to_exact_row_counts():
    pred = {"I": np.linspace(0, 1, 1250), "II": np.linspace(0, 1, 5000)}
    out = match_lengths(pred, {"I": 2562, "II": 10250})
    assert out["I"].size == 2562 and out["II"].size == 10250
    assert np.isclose(out["I"][0], 0) and np.isclose(out["I"][-1], 1)
