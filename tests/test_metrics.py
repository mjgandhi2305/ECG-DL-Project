"""Our copy of the official metric must reproduce the doctest values from the Kaggle notebook."""

import numpy as np
import pandas as pd

from ecgdigit.metrics import align_signals, score

_IDS = (
    [f"343_{i}_{l}" for l in ["I", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"] for i in range(3)]
    + [f"343_{i}_II" for i in range(12)]
)
_VALS = [0.1, 0.3, 0.4, 0.6, 0.6, 0.4, 0.2, 0.3, 0.4, 0.5, 0.2, 0.7, 0.2, 0.3, 0.4, 0.8, 0.6, 0.7, 0.2, 0.3, -0.1,
         0.5, 0.6, 0.7, 0.2, 0.9, 0.4, 0.5, 0.6, 0.7, 0.1, 0.3, 0.4, 0.6, 0.6, 0.4, 0.2, 0.3, 0.4, 0.5, 0.2, 0.7,
         0.2, 0.3, 0.4]


def _solution():
    return pd.DataFrame({"id": _IDS, "fs": [1] * len(_IDS), "value": _VALS})


def test_official_doctest_values():
    sol = _solution()
    sub = sol.copy()
    assert round(score(sol, sub, "id"), 4) == 60.0
    sub.loc[0, "value"] = 0.9
    assert round(score(sol, sub, "id"), 4) == 13.6291
    sub.loc[4, "value"] = 0.3
    assert round(score(sol, sub, "id"), 4) == 13.0576


def test_alignment_removes_offset_and_shift():
    label = np.array([0, 0, 1, 2, 1, 0.0, 0.0])
    pred = np.array([1, 2, 1, 0, 0, 0, 0.0]) + 10
    out = align_signals(label, pred)
    assert np.allclose(out, [np.nan, np.nan, 1, 2, 1, 0, 0], equal_nan=True)
