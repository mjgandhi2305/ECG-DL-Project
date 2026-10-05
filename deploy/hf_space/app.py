"""Hugging Face Space entry point: ECG photo -> digital 12-lead ECG.

The Space bundles the `ecgdigit` package, the Gradio UI (app_ui.py) and the trained
models (artifacts/), as assembled by deploy/push_space.py from the main repository.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from app_ui import build  # noqa: E402
from ecgdigit.app_backend import ECGApp  # noqa: E402

# synthetic pages rendered by deploy/make_examples.sh from held-out PTB-XL records (fold 10)
EXAMPLES = [("afib_3x4+II_photo.jpg", "Template"), ("mi_6x2+II.jpg", "Generic"),
            ("normal_12x1.jpg", "Generic"), ("mi_lvh_3x4+3R.jpg", "Generic")]
examples = [[str(ROOT / "examples" / f), 500, mode] for f, mode in EXAMPLES if (ROOT / "examples" / f).exists()]
demo = build(ECGApp(ROOT / "artifacts"), examples=examples or None)

if __name__ == "__main__":
    demo.launch()
