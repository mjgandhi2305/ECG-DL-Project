"""Upload the repo's code (src/, scripts/, configs/) as a private Kaggle dataset.

Kaggle kernels attach it as `mitengandhi/ecgdigit-code` and import from <root>/src.
Run after every code change that a kernel needs:

    python kaggle/push_code.py -m "describe the change"
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from accounts import USER, kaggle_env  # noqa: E402

DATASET_ID = f"{USER}/ecgdigit-code"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--message", default="update code")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "ecgdigit-code"
        for d in ("src", "scripts", "configs", "third_party_patches"):
            shutil.copytree(REPO / d, stage / d, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
        shutil.copy(REPO / "pyproject.toml", stage / "pyproject.toml")
        (stage / "ECGDIGIT_CODE").write_text("marker file used by ecgdigit.kaggle_env.code_root()\n")
        (stage / "dataset-metadata.json").write_text(json.dumps(
            {"title": "ecgdigit-code", "id": DATASET_ID, "licenses": [{"name": "CC0-1.0"}]}, indent=2))
        exists = subprocess.run(["kaggle", "datasets", "status", DATASET_ID], capture_output=True, text=True,
                                env=kaggle_env())
        if exists.returncode == 0 and "ready" in exists.stdout.lower():
            cmd = ["kaggle", "datasets", "version", "-p", str(stage), "-m", a.message, "-r", "zip"]
        else:
            cmd = ["kaggle", "datasets", "create", "-p", str(stage), "-r", "zip"]  # private by default
        print(" ".join(cmd))
        subprocess.run(cmd, check=True, env=kaggle_env())


if __name__ == "__main__":
    main()
