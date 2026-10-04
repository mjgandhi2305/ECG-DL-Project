import json

import numpy as np

from ecgdigit.extract import LeadTrace
from ecgdigit.quality import QualityModel, assess_lead, quality_features


def _trace(coverage, amp=1.0):
    sig = (amp * np.sin(np.linspace(0, 20, 1250))).astype(np.float32)
    return LeadTrace("V1", 5.0, 7.5, sig, np.ones(10), coverage, 0.9)


def test_quality_model_thresholds(tmp_path):
    # toy model: P(unreliable) rises as coverage falls (single-model feature set: coverage, conf, log amp)
    m = {"w": [-4.0, 0.0, 0.0], "b": 0.0, "mu": [0.9, 0.0, 0.0], "sd": [0.05, 1.0, 1.0],
         "t_unreadable": 0.9, "t_check": 0.5}
    p = tmp_path / "q.json"
    p.write_text(json.dumps({"bad_db": 3.0, "models": {"single": m, "ensemble": m}}))
    qm = QualityModel(p)
    assert assess_lead(_trace(0.99), model=qm).status == "ok"
    assert assess_lead(_trace(0.88), model=qm).status == "check"
    assert assess_lead(_trace(0.70), model=qm).status == "unreadable"


def test_features_handle_infinite_ensemble_snr():
    f = quality_features(0.95, 0.8, 1.2, float("inf"))
    assert np.all(np.isfinite(f)) and f[3] == 40.0
