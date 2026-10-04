"""Phase 2: train the YOLO layout detector and the lead-name reader on synthetic pages.

    python scripts/train_layout.py --synth <dir> [<dir> ...] --out runs/layout \
        [--model yolo11s.pt --imgsz 1280 --epochs 60 --batch 8]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgdigit.layout.lead_names import name_crops_from_synthetic, train_name_reader  # noqa: E402
from ecgdigit.layout.yolo import build_yolo_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", nargs="+", required=True, help="make_synthetic.py output dirs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name-epochs", type=int, default=15)
    ap.add_argument("--max-name-pages", type=int, default=None)
    ap.add_argument("--yolo-root", default="/tmp/yolo_ds", help="where the symlinked YOLO dataset is built")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    results = {}

    # 1) lead-name reader (fast)
    X, y, pid = name_crops_from_synthetic([Path(s) for s in a.synth], a.max_name_pages)
    print(f"name crops: {len(X)}", flush=True)
    results.update(train_name_reader(X, y, pid, out, epochs=a.name_epochs, device=device))

    # 2) YOLO detector
    from ultralytics import YOLO

    data = build_yolo_dataset(a.synth, a.yolo_root)
    model = YOLO(a.model)
    # no flips (text/leads have orientation), little rotation: pages are deskewed first
    r = model.train(data=str(data), imgsz=a.imgsz, epochs=a.epochs, batch=a.batch, workers=a.workers,
                    device=0 if device == "cuda" else device, project=str(out), name="yolo", exist_ok=True,
                    fliplr=0.0, flipud=0.0, degrees=2.0, mosaic=0.5, scale=0.3, translate=0.05, plots=True)
    metrics = model.val(data=str(data), imgsz=a.imgsz, batch=a.batch, device=0 if device == "cuda" else device)
    results.update({"yolo_map50": float(metrics.box.map50), "yolo_map50_95": float(metrics.box.map),
                    "yolo_per_class_map50_95": {n: float(v) for n, v in zip(["lead", "pulse", "name"], metrics.box.maps)}})
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
