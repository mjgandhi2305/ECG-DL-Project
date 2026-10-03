"""Write a competition submission: digitise every test image -> submission.csv.

    python scripts/predict_submission.py --data-root <competition dir> \
        --model model_ts.pt --canonical <dir with template.png + canonical_layout.json> \
        --out submission.csv [--device cuda]

Runs offline: needs only torch (TorchScript model), opencv, numpy, scipy, pandas.
Each lead is resampled to exactly test.csv's number_of_rows. If an image fails,
its rows are written as zeros, so the file always passes the scorer's NaN check.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgdigit.digitise import match_lengths  # noqa: E402
from ecgdigit.pipeline import Canonical, Digitiser  # noqa: E402
from ecgdigit.segment.infer import predict_page  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", required=True, help="TorchScript file")
    ap.add_argument("--canonical", required=True)
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--mode", default="template", choices=["template", "generic"])
    a = ap.parse_args()

    root = Path(a.data_root)
    test = pd.read_csv(root / "test.csv")
    model = torch.jit.load(a.model, map_location=a.device).eval()
    amp = a.device.startswith("cuda")
    dig = Digitiser(lambda rgb: predict_page(model, rgb, device=a.device, amp=amp), Canonical.load(a.canonical))

    t0 = time.time()
    with open(a.out, "w") as f:
        f.write("id,value\n")
        for k, (rec_id, grp) in enumerate(test.groupby("id", sort=False), 1):
            fs = int(grp.fs.iloc[0])
            lengths = dict(zip(grp.lead, grp.number_of_rows.astype(int)))
            try:
                img = cv2.imread(str(root / "test" / f"{rec_id}.png"), cv2.IMREAD_COLOR)
                res = dig(img, fs=fs, mode=a.mode)
                sig = match_lengths(res.signals, lengths)
                sig = {l: np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) for l, v in sig.items()}
            except Exception:
                traceback.print_exc()
                sig = {l: np.zeros(n) for l, n in lengths.items()}
            for lead in grp.lead:
                v = sig[lead]
                f.write("".join(f"{rec_id}_{i}_{lead},{x:.4f}\n" for i, x in enumerate(v)))
            print(f"[{k}/{test.id.nunique()}] {rec_id} done ({time.time() - t0:.0f}s)", flush=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
