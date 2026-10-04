"""Calibrate the per-lead quality flags against true per-lead SNR on the validation split.

Input: per_lead.csv from eval_end_to_end.py (one row per lead per image: true SNR in dB
and the quality features: path coverage, mean confidence, ensemble predicted SNR).
A lead is "bad" if its true SNR < --bad-db and "good" if >= --good-db.

Picks the assess_lead thresholds:
  unreadable  ensemble_snr_db < min_snr  or  coverage < min_coverage   (F1-optimal for "bad")
  check       ensemble_snr_db < ok_snr   or  coverage < ok_coverage    (F1-optimal for "not good")
and reports each feature's AUROC for finding bad leads plus the confusion matrix of the
calibrated flags. Writes quality.json (kwargs for quality.assess_lead / Digitiser(quality_cfg=...)).

    python scripts/calibrate_quality.py --per-lead eval_val/per_lead.csv --out quality.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score


def best_threshold(score: np.ndarray, positive: np.ndarray, grid: np.ndarray) -> tuple[float, float]:
    """Threshold t on 'score < t => positive' that maximises F1."""
    f1 = [f1_score(positive, score < t, zero_division=0) for t in grid]
    k = int(np.argmax(f1))
    return float(grid[k]), float(f1[k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-lead", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bad-db", type=float, default=3.0)
    ap.add_argument("--good-db", type=float, default=10.0)
    a = ap.parse_args()

    df = pd.read_csv(a.per_lead).dropna(subset=["true_db"])
    df = df[np.isfinite(df.true_db)]
    bad = (df.true_db < a.bad_db).to_numpy()
    not_good = (df.true_db < a.good_db).to_numpy()
    report = {"n_leads": int(len(df)), "frac_bad": float(bad.mean()), "frac_not_good": float(not_good.mean())}

    feats = [f for f in ("ensemble_snr_db", "coverage", "mean_conf") if f in df and df[f].notna().any()]
    report["auroc_bad"] = {f: float(roc_auc_score(bad, -df[f].fillna(df[f].min()))) for f in feats if 0 < bad.mean() < 1}
    report["spearman_true_vs"] = {f: float(df[[f, "true_db"]].corr("spearman").iloc[0, 1]) for f in feats}

    cfg = {}
    if "ensemble_snr_db" in feats:
        e = df.ensemble_snr_db.fillna(-99).to_numpy()
        cfg["min_snr"], report["f1_bad_snr"] = best_threshold(e, bad, np.arange(-5, 30.5, 0.5))
        cfg["ok_snr"], report["f1_notgood_snr"] = best_threshold(e, not_good, np.arange(cfg["min_snr"], 40.5, 0.5))
    c = df.coverage.to_numpy()
    cfg["min_coverage"], report["f1_bad_cov"] = best_threshold(c, bad, np.arange(0.05, 1.0, 0.025))
    cfg["ok_coverage"], report["f1_notgood_cov"] = best_threshold(c, not_good, np.arange(cfg["min_coverage"], 1.0, 0.025))

    # confusion of calibrated flags vs truth
    unread = c < cfg["min_coverage"]
    check = c < cfg["ok_coverage"]
    if "min_snr" in cfg:
        unread |= e < cfg["min_snr"]
        check |= e < cfg["ok_snr"]
    pred = np.where(unread, "unreadable", np.where(check, "check", "ok"))
    truth = np.where(bad, "bad", np.where(not_good, "mid", "good"))
    report["confusion"] = pd.crosstab(pd.Series(truth, name="true"), pd.Series(pred, name="flag")).to_dict()
    report["median_true_db_by_flag"] = {k: float(np.median(df.true_db[pred == k])) for k in np.unique(pred)}

    json.dump(cfg, open(a.out, "w"), indent=2)
    print(json.dumps({"quality_cfg": cfg, **report}, indent=2))


if __name__ == "__main__":
    main()
