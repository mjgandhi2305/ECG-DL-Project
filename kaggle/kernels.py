"""Define, write and push the project's Kaggle kernels (all private).

    python kaggle/kernels.py write                 # (re)generate kaggle/kernels/<slug>/
    python kaggle/kernels.py push ecg-match-ptbxl  # upload + run one kernel
    python kaggle/kernels.py status                # run status of every kernel
    python kaggle/kernels.py output ecg-train-unet # download a kernel's output to outputs/<slug>/
    ECG_KAGGLE_ACCOUNT=second python kaggle/kernels.py push ecg-synth-lead-0   # second account (see accounts.py)

Every kernel attaches the code dataset (kaggle/push_code.py) and imports from it.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from accounts import ACCOUNT, USER, kaggle_env  # noqa: E402

COMP = "physionet-ecg-image-digitization"
CODE_DS = f"{USER}/ecgdigit-code"
MODELS_DS = f"{USER}/ecgdigit-models"  # TorchScript weights + canonical template (kaggle/push_models.py)
PTBXL_DS = "garethwmch/ptb-xl-1-0-3"  # PTB-XL 1.0.3; checksums verified against PhysioNet's SHA256SUMS
N_LABEL_SHARDS = 4
HERE = Path(__file__).resolve().parent
KDIR = HERE / ("kernels" if ACCOUNT == "main" else f"kernels_{ACCOUNT}")

BOOT = '''import glob, os, subprocess, sys
from pathlib import Path

code = next(Path(p).parent for p in glob.glob("/kaggle/input/**/ECGDIGIT_CODE", recursive=True))
sys.path.insert(0, str(code / "src"))
os.environ["PYTHONPATH"] = str(code / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
from ecgdigit import kaggle_env as K


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


'''

TRAIN_BODY = '''sh("pip install -q segmentation-models-pytorch==0.5.0 albumentations==2.0.8")
comp = K.competition_root()
labels = K.merge_label_dirs("/tmp/labels")  # symlinks outside /kaggle/working (not saved as output)
splits = K.find_file("splits.csv")
sh(f"python -m ecgdigit.segment.train --config {code}/configs/{CONFIG}.yaml --labels {labels} "
   f"--data-root {comp} --splits {splits} --out /kaggle/working/run_{CONFIG}")
'''


def kernels() -> dict[str, dict]:
    ks = {
        "ecg-match-ptbxl": dict(
            title="ecg-match-ptbxl", gpu=False,
            datasets=[CODE_DS, PTBXL_DS], kernels=[],
            body='''sh("pip install -q wfdb")
sh(f"python {code}/scripts/match_ptbxl.py --comp-root {K.competition_root()} --ptbxl {K.ptbxl_root()} "
   f"--out /kaggle/working/splits.csv")
'''),
    }
    for i in range(N_LABEL_SHARDS):
        ks[f"ecg-make-labels-{i}"] = dict(
            title=f"ecg-make-labels-{i}", gpu=False, datasets=[CODE_DS], kernels=[],
            body=f'''sh(f"python {{code}}/scripts/make_labels.py --data-root {{K.competition_root()}} "
   f"--out /kaggle/working/labels --workers 4 --shard {i}/{N_LABEL_SHARDS}")
''')
    # Re-run the 40 records whose clean-render geometry fit locked onto the header text
    # (fixed by initialising from the known baselines); merge_label_dirs lets it override.
    fix_ids = (HERE / "fix_ids.txt").read_text().strip()
    ks["ecg-make-labels-fix"] = dict(
        title="ecg-make-labels-fix", gpu=False, datasets=[CODE_DS], kernels=[],
        body=f'''sh(f"python {{code}}/scripts/make_labels.py --data-root {{K.competition_root()}} "
   f"--out /kaggle/working/labels --workers 4 --ids {fix_ids}")
''')
    # Synthetic pages (ecg-image-kit needs Python 3.10 + TF 2.14; Kaggle runs 3.13, so build a
    # separate interpreter with uv). Signals from PTB-XL folds 1-8.
    synth_setup = '''sh("pip install -q uv")
sh("uv python install 3.10 && uv venv /tmp/kitenv --python 3.10 -q")
sh(f"bash {code}/scripts/setup_ecg_image_kit.sh /tmp/ecg-image-kit")
sh("uv pip install -q --python /tmp/kitenv/bin/python -r /tmp/ecg-image-kit/codes/ecg-image-generator/requirements.txt "
   "https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.0/en_core_sci_sm-0.5.0.tar.gz")
'''
    for slug, n_total, shard, n_shards in [("ecg-synth-smoke", 8, 0, 1)] + [(f"ecg-synth-{i}", 10000, i, 4) for i in range(4)]:
        ks[slug] = dict(
            title=slug, gpu=False, datasets=[CODE_DS, PTBXL_DS], kernels=[],
            body=synth_setup + f'''sh(f"/tmp/kitenv/bin/python {{code}}/scripts/make_synthetic.py --ptbxl {{K.ptbxl_root()}} "
   f"--kit /tmp/ecg-image-kit --out /kaggle/working/synthetic --n {n_total} --shard {shard}/{n_shards} --workers 4")
''')
    label_kernels = [f"{USER}/ecg-make-labels-{i}" for i in range(N_LABEL_SHARDS)] + [f"{USER}/ecg-match-ptbxl"]
    for cfg in ("unet", "segformer"):
        ks[f"ecg-train-{cfg}"] = dict(
            title=f"ecg-train-{cfg}", gpu=True, datasets=[CODE_DS], kernels=label_kernels,
            body=f'CONFIG = "{cfg}"\n' + TRAIN_BODY)
    ks["ecg-train-classifier"] = dict(
        title="ecg-train-classifier", gpu=True, datasets=[CODE_DS, PTBXL_DS], kernels=[f"{USER}/ecg-match-ptbxl"],
        body='''sh("pip install -q wfdb")
sh(f"python -m ecgdigit.classify.train --ptbxl {K.ptbxl_root()} --splits {K.find_file('splits.csv')} "
   f"--out /kaggle/working/run_clf --epochs 40 --cache /tmp/ptbxl100.npy")
''')
    # Application-level proof on held-out records (PTB-XL folds 9/10): SNR per type + diagnosis agreement
    ks["ecg-eval"] = dict(
        title="ecg-eval", gpu=True, datasets=[CODE_DS, PTBXL_DS, MODELS_DS],
        kernels=[f"{USER}/ecg-match-ptbxl", f"{USER}/ecg-train-classifier"],
        body='''sh("pip install -q wfdb")
models = K.find_file("model_ts.pt").parent
for split in ("val", "test"):
    sh(f"python {code}/scripts/eval_end_to_end.py --data-root {K.competition_root()} --ptbxl {K.ptbxl_root()} "
       f"--splits {K.find_file('splits.csv')} --seg-model {models}/model_ts.pt {models}/segformer_ts.pt "
       f"--canonical {models}/canonical "
       f"--classifier {K.find_file('best.pt')} --split {split} --out /kaggle/working/eval_{split}")
''')
    # Phase 2: YOLO layout detector + lead-name reader on the synthetic pages
    ks["ecg-train-layout"] = dict(
        title="ecg-train-layout", gpu=True, datasets=[CODE_DS], kernels=[f"{USER}/ecg-synth-{i}" for i in range(4)],
        body='''sh("pip install -q ultralytics")
roots = " ".join(str(r) for r in K.synthetic_roots())
sh(f"python {code}/scripts/train_layout.py --synth {roots} --out /kaggle/working/layout --epochs 60 --batch 8 --imgsz 1280")
''')
    # --- second account: per-lead synthetic batch (12x1-heavy) + LeadNet (no competition data needed)
    for i in range(4):
        ks[f"ecg-synth-lead-{i}"] = dict(
            title=f"ecg-synth-lead-{i}", gpu=False, datasets=[CODE_DS, PTBXL_DS], kernels=[], accounts={"second"},
            competition=False,
            body=synth_setup + f'''sh(f"/tmp/kitenv/bin/python {{code}}/scripts/make_synthetic.py --ptbxl {{K.ptbxl_root()}} "
   f"--kit /tmp/ecg-image-kit --out /kaggle/working/synthetic --n 4000 --shard {i}/4 --workers 4 "
   f"--per-lead --layout-weights 0.2,0.2,0.2,0.4 --seed 7")
''')
    ks["ecg-train-leadnet"] = dict(
        title="ecg-train-leadnet", gpu=True, datasets=[CODE_DS], kernels=[f"{USER}/ecg-synth-lead-{i}" for i in range(4)],
        accounts={"second"}, competition=False,
        body='''sh("pip install -q segmentation-models-pytorch==0.5.0 albumentations==2.0.8")
roots = " ".join(str(r) for r in K.synthetic_roots())
sh(f"python -m ecgdigit.segment.train_leadnet --synth {roots} --out /kaggle/working/leadnet --epochs 25 "
   f"--samples-per-epoch 6000 --batch 12")
''')
    # second account: YOLO layout detector on the per-lead synthetic pages (they carry YOLO boxes too);
    # shards 1-3 finished first, so start with those
    ks["ecg-train-layout-b"] = dict(
        title="ecg-train-layout-b", gpu=True, datasets=[CODE_DS], kernels=[f"{USER}/ecg-synth-lead-{i}" for i in (1, 2, 3)],
        accounts={"second"}, competition=False,
        body='''sh("pip install -q ultralytics")
roots = " ".join(str(r) for r in K.synthetic_roots())
sh(f"python {code}/scripts/train_layout.py --synth {roots} --out /kaggle/working/layout --epochs 60 --batch 8 --imgsz 1280")
''')
    # main account: fine-tune LeadNet on competition pages + oversampled synthetic replay (12x1-heavy)
    ks["ecg-train-leadnet-ft"] = dict(
        title="ecg-train-leadnet-ft", gpu=True, datasets=[CODE_DS, f"{USER}/ecgdigit-leadnet-ft"],
        kernels=label_kernels + [f"{USER}/ecg-make-labels-fix"],
        body='''sh("pip install -q segmentation-models-pytorch==0.5.0 albumentations==2.0.8")
comp = K.competition_root()
labels = K.merge_label_dirs("/tmp/labels")
syn = " ".join(str(r) for r in K.synthetic_roots())
sh(f"python -m ecgdigit.segment.train_leadnet --synth {syn} --labels {labels} --data-root {comp} "
   f"--splits {K.find_file('splits.csv')} --init {K.find_file('leadnet_init.pt')} --synth-repeat 8 "
   f"--out /kaggle/working/leadnet_ft --epochs 10 --samples-per-epoch 6000 --batch 12 --lr 1e-4")
''')
    # Offline code-competition submission: no internet, only torch/cv2/numpy/scipy/pandas needed.
    ks["ecg-submit"] = dict(
        title="ecg-submit", gpu=True, internet=False, datasets=[CODE_DS, MODELS_DS], kernels=[],
        body='''models = K.find_file("model_ts.pt").parent
sh(f"python {code}/scripts/predict_submission.py --data-root {K.competition_test_root()} "
   f"--model {models}/model_ts.pt --canonical {models}/canonical --out /kaggle/working/submission.csv")
''')
    return ks


def mine() -> dict[str, dict]:
    """Kernels that run on the selected account (default: main only)."""
    return {s: k for s, k in kernels().items() if ACCOUNT in k.get("accounts", {"main"})}


def write():
    for slug, k in mine().items():
        d = KDIR / slug
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.py").write_text(BOOT + k["body"])
        meta = {
            "id": f"{USER}/{slug}", "title": k["title"], "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": "true", "enable_gpu": str(k["gpu"]).lower(),
            "enable_tpu": "false", "enable_internet": str(k.get("internet", True)).lower(), "dataset_sources": k["datasets"],
            "competition_sources": [COMP] if k.get("competition", True) else [], "kernel_sources": k["kernels"],
            "model_sources": [],
        }
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        print("wrote", d)


def kaggle(*args) -> int:
    print("$ kaggle", " ".join(args), flush=True)
    return subprocess.run(["kaggle", *args], env=kaggle_env()).returncode


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "write"
    slugs = sys.argv[2:] or list(mine())
    if cmd == "write":
        write()
    elif cmd == "push":
        write()
        for s in slugs:
            extra = ["--accelerator", "NvidiaTeslaT4"] if mine()[s]["gpu"] else []
            kaggle("kernels", "push", "-p", str(KDIR / s), *extra)
    elif cmd == "status":
        for s in slugs:
            kaggle("kernels", "status", f"{USER}/{s}")
    elif cmd == "output":
        for s in slugs:
            out = HERE.parent / "outputs" / s
            out.mkdir(parents=True, exist_ok=True)
            kaggle("kernels", "output", f"{USER}/{s}", "-p", str(out))
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
