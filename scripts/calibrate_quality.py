"""Calibrate the per-lead quality flags against true per-lead SNR.

Input: per_lead.csv from eval_end_to_end.py (one row per lead per image: true SNR in dB
and the quality features: ensemble predicted SNR (U-Net vs SegFormer disagreement),
path coverage, mean confidence, peak-to-peak amplitude). A lead is "bad" if its true
SNR < --bad-db.

Fits a logistic model P(bad | features) on the validation leads, in two variants:
  ensemble  features include the U-Net/SegFormer disagreement (needs both models)
  single    without it (one model, e.g. the app's default)
Operating points are chosen on validation:
  unreadable  P >= t_u, where validation precision reaches --unreadable-precision
  check       P >= t_c, where validation recall of bad leads reaches --check-recall
Reports AUROC / precision / recall on --test leads (never used for fitting).
Writes a JSON consumed by quality.QualityModel (pure numpy at inference).

    python scripts/calibrate_quality.py --val eval_val/per_lead.csv --test eval_test/per_lead.csv \
        --out artifacts/quality/quality_model.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgdigit.quality import quality_features  # noqa: E402


def frame_features(d: pd.DataFrame, use_ensemble: bool) -> np.ndarray:
    return np.stack([quality_features(r.coverage, r.mean_conf, r.amp_mv,
                                      r.ensemble_snr_db if use_ensemble else None) for r in d.itertuples()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bad-db", type=float, default=3.0)
    ap.add_argument("--unreadable-precision", type=float, default=0.5)
    ap.add_argument("--check-recall", type=float, default=0.6)
    a = ap.parse_args()

    va, te = pd.read_csv(a.val), pd.read_csv(a.test)
    va, te = va[np.isfinite(va.true_db)], te[np.isfinite(te.true_db)]
    yv, yt = (va.true_db < a.bad_db).to_numpy(), (te.true_db < a.bad_db).to_numpy()
    out = {"bad_db": a.bad_db, "models": {}}
    report = {"val_leads": int(len(va)), "test_leads": int(len(te)), "val_frac_bad": float(yv.mean()),
              "test_frac_bad": float(yt.mean())}
    for variant, use_ens in (("ensemble", True), ("single", False)):
        Xv, Xt = frame_features(va, use_ens), frame_features(te, use_ens)
        mu, sd = Xv.mean(0), Xv.std(0) + 1e-9
        lr = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced").fit((Xv - mu) / sd, yv)
        pv = lr.predict_proba((Xv - mu) / sd)[:, 1]
        pt = lr.predict_proba((Xt - mu) / sd)[:, 1]
        prec, rec, thr = precision_recall_curve(yv, pv)
        ok_p = np.where(prec[:-1] >= a.unreadable_precision)[0]
        t_u = float(thr[ok_p[0]]) if ok_p.size else float(thr[-1])
        ok_r = np.where(rec[:-1] >= a.check_recall)[0]
        t_c = float(thr[ok_r[-1]]) if ok_r.size else float(thr[0])
        t_c = min(t_c, t_u)
        out["models"][variant] = {"w": lr.coef_[0].tolist(), "b": float(lr.intercept_[0]), "mu": mu.tolist(),
                                  "sd": sd.tolist(), "t_unreadable": t_u, "t_check": t_c}
        u, c = pt >= t_u, (pt >= t_c) & (pt < t_u)
        report[variant] = {
            "test_auroc_bad": float(roc_auc_score(yt, pt)),
            "unreadable": {"test_precision": float(yt[u].mean()) if u.any() else None,
                           "test_recall": float(u[yt].mean()), "frac_flagged": float(u.mean())},
            "check_or_worse": {"test_recall": float((pt >= t_c)[yt].mean()), "frac_flagged": float((pt >= t_c).mean())},
            "median_true_db": {"ok": float(np.median(te.true_db[pt < t_c])), "check": float(np.median(te.true_db[c]))
                               if c.any() else None, "unreadable": float(np.median(te.true_db[u])) if u.any() else None},
        }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
