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


def ensemble_snr_db(member_signals: list[np.ndarray]) -> float:
    """Predicted SNR from disagreement: power of the mean signal over the mean
    squared deviation of members from it (each member mean-centred, as the metric
    removes vertical offsets)."""
    X = np.stack([s - np.mean(s) for s in member_signals])
    mean = X.mean(0)
    noise = ((X - mean) ** 2).mean()
    return float(10 * np.log10((mean**2).mean() / max(noise, 1e-12)))


def assess_lead(tr: LeadTrace, members: list[np.ndarray] | None = None, min_coverage: float = 0.6,
                ok_coverage: float = 0.85, min_snr: float = 5.0, ok_snr: float = 12.0,
                max_abs_mv: float = 6.0) -> LeadQuality:
    reasons = []
    status = "ok"
    if tr.coverage < min_coverage:
        status, reasons = "unreadable", reasons + [f"trace found in only {tr.coverage:.0%} of the lead"]
    elif tr.coverage < ok_coverage:
        status, reasons = "check", reasons + [f"trace gaps ({tr.coverage:.0%} coverage)"]
    if np.max(np.abs(tr.signal_mv - np.median(tr.signal_mv))) > max_abs_mv:
        status = "unreadable" if status == "unreadable" else "check"
        reasons.append("implausible amplitude (likely jumped to another trace)")
    esnr = None
    if members is not None and len(members) >= 2:
        esnr = ensemble_snr_db(members)
        if esnr < min_snr:
            status, reasons = "unreadable", reasons + [f"models disagree (predicted SNR {esnr:.1f} dB)"]
        elif esnr < ok_snr and status == "ok":
            status, reasons = "check", reasons + [f"moderate model disagreement ({esnr:.1f} dB)"]
    return LeadQuality(status, tr.coverage, tr.mean_conf, esnr, reasons)


def summary(q: dict[str, LeadQuality]) -> str:
    bad = [l for l, v in q.items() if v.status == "unreadable"]
    chk = [l for l, v in q.items() if v.status == "check"]
    if bad:
        return f"Re-take the photo: lead(s) {', '.join(bad)} unreadable."
    if chk:
        return f"Usable, but check lead(s) {', '.join(chk)}."
    return "All 12 leads read with good confidence."
