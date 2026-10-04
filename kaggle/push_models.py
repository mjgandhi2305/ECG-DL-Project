"""Upload inference artefacts as the private Kaggle dataset `mitengandhi/ecgdigit-models`.

Contents: model_ts.pt (TorchScript), optional model.onnx, canonical/ (template.png +
canonical_layout.json). The offline submission kernel (ecg-submit) attaches it.

    python kaggle/push_models.py --ckpt outputs/ecg-train-unet/run_unet/best.pt \
        --canonical artifacts/canonical -m "unet v1"
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgdigit.segment.export import export_onnx, export_torchscript, load_checkpoint  # noqa: E402

DATASET_ID = "mitengandhi/ecgdigit-models"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--canonical", required=True)
    ap.add_argument("--onnx", action="store_true")
    ap.add_argument("--extra", nargs="*", default=[], help="name=checkpoint pairs exported as <name>_ts.pt (ensemble members)")
    ap.add_argument("-m", "--message", default="update models")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "ecgdigit-models"
        stage.mkdir()
        model = load_checkpoint(a.ckpt)
        export_torchscript(model, stage / "model_ts.pt")
        if a.onnx:
            export_onnx(model, stage / "model.onnx")
        for pair in a.extra:
            name, ck = pair.split("=", 1)
            export_torchscript(load_checkpoint(ck), stage / f"{name}_ts.pt")
        shutil.copytree(a.canonical, stage / "canonical")
        (stage / "dataset-metadata.json").write_text(json.dumps(
            {"title": "ecgdigit-models", "id": DATASET_ID, "licenses": [{"name": "CC0-1.0"}]}, indent=2))
        st = subprocess.run(["kaggle", "datasets", "status", DATASET_ID], capture_output=True, text=True)
        if st.returncode == 0 and "ready" in st.stdout.lower():
            cmd = ["kaggle", "datasets", "version", "-p", str(stage), "-m", a.message, "-r", "zip"]
        else:
            cmd = ["kaggle", "datasets", "create", "-p", str(stage), "-r", "zip"]  # private by default
        print(" ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
