"""End-to-end evaluation on held-out competition records (PTB-XL folds 9/10).

For every held-out record and image type:
  1. digitise the raw image (template or generic rectification, no labels used)
  2. score the signal with the competition metric
  3. classify the digitised signal and the original signal (both layout-masked, 100 Hz)
Reports SNR per image type, and the diagnosis agreement between digitised and original
(per-class AUROC against the true PTB-XL labels for both, Cohen's kappa at the tuned
thresholds, mean |p_digitised - p_original|). This is the application-level proof.

    python scripts/eval_end_to_end.py --data-root <competition> --ptbxl <ptbxl root> \
        --splits splits.csv --seg-model model_ts.pt --canonical <dir> --classifier clf_best.pt \
        --split test --out eval_test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly
from sklearn.metrics import cohen_kappa_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgdigit.classify.model import xresnet1d50, xresnet1d101  # noqa: E402
from ecgdigit.classify.ptbxl import CLASSES, apply_layout, load_labels  # noqa: E402
from ecgdigit.constants import LEADS  # noqa: E402
from ecgdigit.data.kaggle_ecg import IMAGE_TYPES, KaggleECG  # noqa: E402
from ecgdigit.digitise import gt_windows  # noqa: E402
from ecgdigit.metrics import dataset_score, record_snr  # noqa: E402
from ecgdigit.pipeline import Canonical, Digitiser  # noqa: E402
from ecgdigit.segment.infer import predict_page  # noqa: E402


def to_100hz_masked(windows: dict[str, np.ndarray], fs: int) -> np.ndarray:
    """Per-lead visible windows at fs -> (12, 1000) layout-masked 100 Hz array."""
    from math import gcd

    x = np.zeros((12, 1000), np.float32)
    starts = {"I": 0, "II": 0, "III": 0, "aVR": 250, "aVL": 250, "aVF": 250,
              "V1": 500, "V2": 500, "V3": 500, "V4": 750, "V5": 750, "V6": 750}
    g = gcd(100, fs)
    for l, v in windows.items():
        y = resample_poly(np.asarray(v, np.float64), 100 // g, fs // g).astype(np.float32)
        s = starts[l]
        n = min(y.size, 1000 - s)
        x[LEADS.index(l), s:s + n] = y[:n]
    return apply_layout(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--ptbxl", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--seg-model", required=True, nargs="+", help="TorchScript file(s); several = ensemble")
    ap.add_argument("--canonical", required=True)
    ap.add_argument("--classifier", required=True, help="classify.train best.pt")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--mode", default="template", choices=["template", "generic"])
    ap.add_argument("--types", default=",".join(IMAGE_TYPES))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-local", action="store_true", help="skip records whose images are not on disk")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    segs = [torch.jit.load(m, map_location=device).eval() for m in a.seg_model]
    dig = Digitiser([(lambda rgb, s=s: predict_page(s, rgb, device=device, amp=device == "cuda")) for s in segs],
                    Canonical.load(a.canonical))
    ck = torch.load(a.classifier, map_location="cpu", weights_only=False)
    clf = {"xresnet1d50": xresnet1d50, "xresnet1d101": xresnet1d101}[ck["arch"]](12, len(CLASSES))
    clf.load_state_dict(ck["model"])
    clf = clf.to(device).eval()
    thr = ck.get("thresholds", {c: 0.5 for c in CLASSES})

    def classify(x):
        with torch.no_grad():
            return torch.sigmoid(clf(torch.from_numpy(x[None]).to(device))).cpu().numpy()[0]

    splits = pd.read_csv(a.splits)
    ids = splits.loc[splits.split == a.split, ["id", "ecg_id"]].itertuples(index=False)
    ids = list(ids)[: a.limit] if a.limit else list(ids)
    labels = load_labels(a.ptbxl)
    ds = KaggleECG(a.data_root)
    if a.only_local:
        ids = [(r, e) for r, e in ids if (Path(a.data_root) / "train" / str(r) / f"{r}-0001.png").exists()]
    rows, lead_rows = [], []
    t0 = time.time()
    for k, (rid, ecg_id) in enumerate(ids, 1):
        rec = ds.record(int(rid))
        gt = gt_windows(rec.signals)
        p_orig = classify(to_100hz_masked(gt, rec.fs))
        for t in a.types.split(","):
            if not rec.image_path(t).exists():
                continue
            try:
                res = dig(rec.image(t), fs=rec.fs, mode=a.mode)
                snr = record_snr(gt, res.signals, rec.fs)
                p_dig = classify(to_100hz_masked(res.signals, rec.fs))
                n_bad = sum(q.status == "unreadable" for q in res.quality.values())
                for l, q in res.quality.items():  # per-lead features vs true SNR, for calibrate_quality.py
                    lead_rows.append({"id": rid, "type": t, "lead": l, "true_db": snr["per_lead_db"].get(l),
                                      "coverage": q.coverage, "mean_conf": q.mean_conf,
                                      "ensemble_snr_db": q.ensemble_snr_db, "status": q.status,
                                      "amp_mv": float(np.ptp(res.signals[l]))})
            except Exception as e:  # keep evaluating; record the failure
                print("failed", rid, t, repr(e), flush=True)
                snr, p_dig, n_bad = {"snr_linear": 0.0, "snr_db": float("-inf"), "per_lead_db": {}}, p_orig * np.nan, 12
            row = {"id": rid, "ecg_id": ecg_id, "type": t, "snr_db": snr["snr_db"], "snr_linear": snr["snr_linear"],
                   "n_unreadable": n_bad, **{f"lead_db_{l}": v for l, v in snr["per_lead_db"].items()}}
            for j, c in enumerate(CLASSES):
                row[f"y_{c}"] = int(labels.loc[ecg_id, c])
                row[f"p_orig_{c}"] = float(p_orig[j])
                row[f"p_dig_{c}"] = float(p_dig[j])
            rows.append(row)
        print(f"[{k}/{len(ids)}] {rid} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_image.csv", index=False)
    pd.DataFrame(lead_rows).to_csv(out / "per_lead.csv", index=False)

    summary = {"split": a.split, "mode": a.mode, "n_records": len(ids), "n_images": len(df),
               "snr_db_overall": dataset_score(df.snr_linear.tolist()),
               "snr_db_by_type": {t: dataset_score(g.snr_linear.tolist()) for t, g in df.groupby("type")}}
    ok = df[np.isfinite(df[[f"p_dig_{c}" for c in CLASSES]]).all(1)]
    agree = {}
    for c in CLASSES:
        y = ok[f"y_{c}"]
        entry = {"mean_abs_dp": float((ok[f"p_dig_{c}"] - ok[f"p_orig_{c}"]).abs().mean()),
                 "kappa": float(cohen_kappa_score(ok[f"p_orig_{c}"] >= thr[c], ok[f"p_dig_{c}"] >= thr[c]))}
        if y.nunique() == 2:
            entry["auc_original"] = float(roc_auc_score(y, ok[f"p_orig_{c}"]))
            entry["auc_digitised"] = float(roc_auc_score(y, ok[f"p_dig_{c}"]))
        agree[c] = entry
    summary["classifier_agreement"] = agree
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
