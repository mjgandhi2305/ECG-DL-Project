"""Per-lead quality flags: say "re-take, lead V3 unreadable" instead of guessing.

v1 combines evidence from a single model (how much of the lead the extracted
path covers with confident trace, and whether the amplitude is plausible).
When several models / TTA passes are available, their disagreement gives a
predicted SNR per lead (ensemble_snr_db), the stronger signal. Thresholds are
defaults to be calibrated on the validation split (true SNR vs these features).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .extract import LeadTrace


@dataclass
class LeadQuality:
    status: str  # "ok" | "check" | "unreadable"
    coverage: float
    mean_conf: float
    ensemble_snr_db: float | None
    reasons: list[str]
    p_unreliable: float | None = None  # calibrated P(true lead SNR < 3 dB), when a QualityModel is used


def quality_features(coverage: float, mean_conf: float, amp_mv: float, ens_snr_db: float | None = None) -> np.ndarray:
    """Per-lead feature vector shared by calibration (scripts/calibrate_quality.py) and inference."""
    f = [coverage, mean_conf, np.log1p(np.clip(amp_mv, 0, 20))]
    if ens_snr_db is not None:
        e = float(np.clip(np.nan_to_num(ens_snr_db, nan=-10.0, posinf=40.0, neginf=-10.0), -10, 40))
        f += [e, e * coverage]
    return np.asarray(f, np.float64)


class QualityModel:
    """Logistic P(lead unreliable) calibrated on validation leads (quality_model.json)."""

    def __init__(self, path):
        import json
        from pathlib import Path

        self.cfg = json.loads(Path(path).read_text())

    def p_unreliable(self, feats: np.ndarray, ensemble: bool) -> tuple[float, dict]:
        m = self.cfg["models"]["ensemble" if ensemble else "single"]
        z = float(np.dot((feats - np.array(m["mu"])) / np.array(m["sd"]), m["w"]) + m["b"])
        return 1.0 / (1.0 + np.exp(-z)), m


def ensemble_snr_db(member_signals: list[np.ndarray]) -> float:
    """Predicted SNR from disagreement: power of the mean signal over the mean
    squared deviation of members from it (each member mean-centred, as the metric
    removes vertical offsets)."""
    X = np.stack([s - np.mean(s) for s in member_signals])
    mean = X.mean(0)
    noise = ((X - mean) ** 2).mean()
    return float(10 * np.log10((mean**2).mean() / max(noise, 1e-12)))


def assess_lead(tr: LeadTrace, members: list[np.ndarray] | None = None, model: QualityModel | None = None,
                min_coverage: float = 0.6, ok_coverage: float = 0.85, min_snr: float = 5.0, ok_snr: float = 12.0,
                max_abs_mv: float = 6.0) -> LeadQuality:
    """Flag a lead ok / check / unreadable. With a calibrated QualityModel the decision
    comes from P(unreliable) at thresholds chosen on validation; otherwise from simple
    coverage / disagreement thresholds. Implausible amplitude always forces at least 'check'."""
    reasons = []
    esnr = ensemble_snr_db(members) if members is not None and len(members) >= 2 else None
    p = None
    if model is not None:
        p, m = model.p_unreliable(quality_features(tr.coverage, tr.mean_conf, float(np.ptp(tr.signal_mv)), esnr),
                                  ensemble=esnr is not None)
        status = "unreadable" if p >= m["t_unreadable"] else "check" if p >= m["t_check"] else "ok"
        if status != "ok":
            reasons.append(f"estimated {p:.0%} chance this lead is unreliable")
    else:
        status = "ok"
        if tr.coverage < min_coverage:
            status, reasons = "unreadable", reasons + [f"trace found in only {tr.coverage:.0%} of the lead"]
        elif tr.coverage < ok_coverage:
            status, reasons = "check", reasons + [f"trace gaps ({tr.coverage:.0%} coverage)"]
        if esnr is not None:
            if esnr < min_snr:
                status, reasons = "unreadable", reasons + [f"models disagree (predicted SNR {esnr:.1f} dB)"]
            elif esnr < ok_snr and status == "ok":
                status, reasons = "check", reasons + [f"moderate model disagreement ({esnr:.1f} dB)"]
    if np.max(np.abs(tr.signal_mv - np.median(tr.signal_mv))) > max_abs_mv:
        status = "unreadable" if status == "unreadable" else "check"
        reasons.append("implausible amplitude (likely jumped to another trace)")
    return LeadQuality(status, tr.coverage, tr.mean_conf, esnr, reasons, p)


def summary(q: dict[str, LeadQuality]) -> str:
    bad = [l for l, v in q.items() if v.status == "unreadable"]
    chk = [l for l, v in q.items() if v.status == "check"]
    if bad:
        return f"Re-take the photo: lead(s) {', '.join(bad)} unreadable."
    if chk:
        return f"Usable, but check lead(s) {', '.join(chk)}."
    return "All 12 leads read with good confidence."
