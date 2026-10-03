"""Competition metric (modified SNR) and array-level helpers.

`align_signals`, `compute_power`, `compute_snr` and `score` are copied from the
official Kaggle metric notebook `metric/physionet-ecg-signal-extraction-metric`
(pulled 2026-10-03) so local validation matches the leaderboard. Summary:
  * each lead may shift in time by up to +/-0.2 s (cross-correlation) and by any
    vertical offset, and both are optimised away;
  * signal and noise power are summed over the 12 leads, giving one linear SNR per image;
  * final score = 10*log10(mean of the per-image linear SNRs), floored at -384.
"""

from __future__ import annotations

from typing import Mapping, Tuple

import numpy as np
import pandas as pd
import scipy.optimize
import scipy.signal

from .constants import LEADS

MAX_TIME_SHIFT = 0.2
PERFECT_SCORE = 1e6


class ParticipantVisibleError(Exception):
    pass


# ----------------------------------------------------------------------------- official
def compute_power(label: np.ndarray, prediction: np.ndarray) -> Tuple[float, float]:
    if label.ndim != 1 or prediction.ndim != 1:
        raise ParticipantVisibleError("Inputs must be 1-dimensional arrays.")
    finite_mask = np.isfinite(prediction)
    if not np.any(finite_mask):
        raise ParticipantVisibleError("The 'prediction' array contains no finite values (all NaN or inf).")
    prediction[~np.isfinite(prediction)] = 0
    noise = label - prediction
    return np.sum(label**2), np.sum(noise**2)


def compute_snr(signal: float, noise: float) -> float:
    if noise == 0:
        return PERFECT_SCORE
    if signal == 0:
        return 0
    return min(signal / noise, PERFECT_SCORE)


def align_signals(label: np.ndarray, pred: np.ndarray, max_shift: float = float("inf")) -> np.ndarray:
    if np.any(~np.isfinite(label)):
        raise ParticipantVisibleError("values in label should all be finite")
    if np.sum(np.isfinite(pred)) == 0:
        raise ParticipantVisibleError("prediction can not all be infinite")
    label_arr = np.asarray(label, dtype=np.float64)
    pred_arr = np.asarray(pred, dtype=np.float64)
    correlation = scipy.signal.correlate(label_arr - label_arr.mean(), pred_arr - pred_arr.mean(), mode="full")
    n_label, n_pred = label_arr.size, pred_arr.size
    lags = scipy.signal.correlation_lags(n_label, n_pred, mode="full")
    valid = (lags >= -max_shift) & (lags <= max_shift)
    max_corr = np.nanmax(correlation[valid])
    best_idx = min(np.flatnonzero(correlation == max_corr), key=lambda i: abs(lags[i]))
    time_shift = lags[best_idx]
    start_pad = max(time_shift, 0)
    s0 = max(-time_shift, 0)
    s1 = min(n_label - time_shift, n_pred)
    end_pad = max(n_label - n_pred - time_shift, 0)
    aligned = np.concatenate((np.full(start_pad, np.nan), pred_arr[s0:s1], np.full(end_pad, np.nan)))

    def objective(v_shift):
        return np.nansum((label_arr - (aligned - v_shift)) ** 2)

    if np.any(np.isfinite(label_arr) & np.isfinite(aligned)):
        aligned -= scipy.optimize.minimize_scalar(objective, method="Brent").x
    return aligned


def _calculate_image_score(group: pd.DataFrame) -> float:
    fs_vals = group["fs"].unique()
    if len(fs_vals) != 1:
        raise ParticipantVisibleError("Sampling frequency should be consistent across each ecg")
    fs = fs_vals[0]
    if fs != int(len(group[group["lead"] == "II"]) / 10):
        raise ParticipantVisibleError("The sequence_length should be sampling frequency * 10s")
    sum_signal = sum_noise = 0
    for lead in LEADS:
        sub = group[group["lead"] == lead]
        aligned = align_signals(sub["value_true"].values, sub["value_pred"].values, int(fs * MAX_TIME_SHIFT))
        p_s, p_n = compute_power(sub["value_true"].values, aligned)
        sum_signal += p_s
        sum_noise += p_n
    return compute_snr(sum_signal, sum_noise)


def score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str = "id") -> float:
    """Official leaderboard score. Row ids look like '{image_id}_{row}_{lead}'."""
    for df in (solution, submission):
        if row_id_column_name not in df.columns:
            raise ParticipantVisibleError(f"'{row_id_column_name}' column not found in DataFrame.")
        if df["value"].isna().any():
            raise ParticipantVisibleError("NaN exists in solution/submission")
        if not np.isfinite(df["value"]).all():
            raise ParticipantVisibleError("Infinity exists in solution/submission")
    merged = pd.merge(solution, submission[["id", "value"]], on=row_id_column_name, suffixes=("_true", "_pred"))
    parts = merged[row_id_column_name].str.split("_")
    merged["image_id"] = parts.str[0]
    merged["row_id"] = parts.str[1].astype("int64")
    merged["lead"] = parts.str[2]
    merged.sort_values(by=["image_id", "row_id", "lead"], inplace=True)
    image_scores = merged.groupby("image_id").apply(_calculate_image_score, include_groups=False)
    return max(float(10 * np.log10(image_scores.mean())), -384)


# ----------------------------------------------------------------------------- helpers
def record_snr(gt: Mapping[str, np.ndarray], pred: Mapping[str, np.ndarray], fs: int) -> dict:
    """Score one record given per-lead arrays (same scoring as the leaderboard).

    Returns {'snr_linear', 'snr_db', 'per_lead_db'}; per-lead dB is only for diagnostics.
    """
    sum_s = sum_n = 0.0
    per_lead = {}
    for lead in LEADS:
        label = np.asarray(gt[lead], np.float64)
        p = np.asarray(pred[lead], np.float64).copy()
        aligned = align_signals(label, p, int(fs * MAX_TIME_SHIFT))
        p_s, p_n = compute_power(label, aligned)
        sum_s += p_s
        sum_n += p_n
        per_lead[lead] = 10 * np.log10(max(compute_snr(p_s, p_n), 1e-38))
    lin = compute_snr(sum_s, sum_n)
    return {"snr_linear": lin, "snr_db": 10 * np.log10(max(lin, 1e-38)), "per_lead_db": per_lead}


def dataset_score(record_linear_snrs: list[float]) -> float:
    """Leaderboard aggregation: dB of the mean linear SNR."""
    return max(float(10 * np.log10(np.mean(record_linear_snrs))), -384)
