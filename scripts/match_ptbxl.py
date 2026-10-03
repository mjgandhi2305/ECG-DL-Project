"""Map every competition record to its PTB-XL ecg_id and build the train/val/test split.

The competition ECGs are resampled PTB-XL records (the image header shows
"ID: NNNNN_hr"). We match by signal: the competition's 10 s lead II, resampled to
100 Hz and z-normalised, is correlated against lead II of all 21,799 PTB-XL
records100 files. The PTB-XL stratified folds then give the split:
    folds 1-8 -> train, fold 9 -> val, fold 10 -> test
which is shared by the digitiser and the downstream classifier (no leakage).

    python scripts/match_ptbxl.py --comp-root data/raw --ptbxl data/ptbxl/ptbxl-1.0.3 --out splits/splits.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import resample_poly

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def znorm(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(axis=-1, keepdims=True)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def to_100hz(x: np.ndarray, fs: int) -> np.ndarray:
    from math import gcd

    g = gcd(100, fs)
    y = resample_poly(x, 100 // g, fs // g)
    return np.pad(y, (0, max(0, 1000 - y.size)))[:1000]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comp-root", required=True)
    ap.add_argument("--ptbxl", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    db = pd.read_csv(Path(a.ptbxl) / "ptbxl_database.csv", index_col="ecg_id")
    print(f"loading {len(db)} PTB-XL records (100 Hz lead II)...", flush=True)
    fp = np.zeros((len(db), 1000), np.float32)
    for k, f in enumerate(db.filename_lr):
        sig, _ = wfdb.rdsamp(str(Path(a.ptbxl) / f), channels=[1])  # lead II
        fp[k] = np.nan_to_num(sig[:1000, 0])
    fp = znorm(fp)

    comp = pd.read_csv(Path(a.comp_root) / "train.csv")
    rows = []
    for r in comp.itertuples():
        f = Path(a.comp_root) / "train" / str(r.id) / f"{r.id}.csv"
        if not f.exists():
            rows.append({"id": r.id, "ecg_id": -1, "corr": np.nan, "corr2": np.nan})
            continue
        sig = pd.read_csv(f)[LEADS].to_numpy(np.float64)
        q = znorm(to_100hz(np.nan_to_num(sig[:, 1]), int(r.fs))[None])[0]
        cand = np.argsort(fp @ q)[-5:][::-1]
        # re-rank the top-5 lead-II candidates on all 12 leads (visible windows only)
        comp100 = np.stack([to_100hz(np.nan_to_num(sig[:, j]), int(r.fs)) for j in range(12)], 1)
        vis = np.stack([to_100hz(np.isfinite(sig[:, j]).astype(float), int(r.fs)) > 0.5 for j in range(12)], 1)
        scores = []
        for k in cand:
            ref, _ = wfdb.rdsamp(str(Path(a.ptbxl) / db.filename_lr.iloc[k]))
            ref = np.nan_to_num(ref[:1000])
            # median of per-lead correlations: robust to one corrupted lead (e.g. a 32 mV V6 artefact)
            per_lead = [float(znorm(comp100[vis[:, j], j][None])[0] @ znorm(ref[vis[:, j], j][None])[0])
                        for j in range(12) if vis[:, j].sum() > 50]
            scores.append(float(np.median(per_lead)))
        order = np.argsort(scores)[::-1]
        rows.append({"id": r.id, "ecg_id": int(db.index[cand[order[0]]]), "corr": scores[order[0]],
                     "corr2": scores[order[1]]})
    m = pd.DataFrame(rows)
    m = m.merge(db[["strat_fold", "age", "sex"]], left_on="ecg_id", right_index=True, how="left")
    m["split"] = np.select([m.strat_fold <= 8, m.strat_fold == 9, m.strat_fold == 10], ["train", "val", "test"], "unmatched")
    # accept a match when it is strong and clearly ahead of the runner-up
    m.loc[(m["corr"] < 0.75) | (m["corr"] - m["corr2"] < 0.1), "split"] = "unmatched"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(a.out, index=False)
    print(m.split.value_counts())
    print("corr quantiles:", m["corr"].quantile([0, 0.01, 0.5]).round(4).to_dict(),
          " second-best median:", round(float(m["corr2"].median()), 3))


if __name__ == "__main__":
    main()
