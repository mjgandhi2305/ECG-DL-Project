"""Upload a local folder as a private Kaggle dataset on the selected account.

    python kaggle/push_dataset.py <folder> <slug> [-m message]
    ECG_KAGGLE_ACCOUNT=second python kaggle/push_dataset.py ...
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from accounts import USER, kaggle_env  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("slug")
    ap.add_argument("-m", "--message", default="update")
    a = ap.parse_args()
    folder = Path(a.folder)
    ds_id = f"{USER}/{a.slug}"
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"title": a.slug, "id": ds_id, "licenses": [{"name": "CC0-1.0"}]}, indent=2))
    st = subprocess.run(["kaggle", "datasets", "status", ds_id], capture_output=True, text=True, env=kaggle_env())
    if st.returncode == 0 and "ready" in st.stdout.lower():
        cmd = ["kaggle", "datasets", "version", "-p", str(folder), "-m", a.message, "-r", "zip"]
    else:
        cmd = ["kaggle", "datasets", "create", "-p", str(folder), "-r", "zip"]  # private by default
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=kaggle_env())


if __name__ == "__main__":
    main()
