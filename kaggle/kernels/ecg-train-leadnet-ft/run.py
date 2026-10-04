import glob, os, subprocess, sys
from pathlib import Path

code = next(Path(p).parent for p in glob.glob("/kaggle/input/**/ECGDIGIT_CODE", recursive=True))
sys.path.insert(0, str(code / "src"))
os.environ["PYTHONPATH"] = str(code / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
from ecgdigit import kaggle_env as K


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh("pip install -q segmentation-models-pytorch==0.5.0 albumentations==2.0.8")
comp = K.competition_root()
labels = K.merge_label_dirs("/tmp/labels")
syn = " ".join(str(r) for r in K.synthetic_roots())
sh(f"python -m ecgdigit.segment.train_leadnet --synth {syn} --labels {labels} --data-root {comp} "
   f"--splits {K.find_file('splits.csv')} --init {K.find_file('leadnet_init.pt')} --synth-repeat 8 "
   f"--out /kaggle/working/leadnet_ft --epochs 10 --samples-per-epoch 6000 --batch 12 --lr 1e-4")
