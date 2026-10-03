import glob, os, subprocess, sys
from pathlib import Path

code = next(Path(p).parent for p in glob.glob("/kaggle/input/**/ECGDIGIT_CODE", recursive=True))
sys.path.insert(0, str(code / "src"))
os.environ["PYTHONPATH"] = str(code / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
from ecgdigit import kaggle_env as K


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


CONFIG = "segformer"
sh("pip install -q segmentation-models-pytorch==0.5.0 albumentations==2.0.8")
comp = K.competition_root()
labels = K.merge_label_dirs("/tmp/labels")  # symlinks outside /kaggle/working (not saved as output)
splits = K.find_file("splits.csv")
sh(f"python -m ecgdigit.segment.train --config {code}/configs/{CONFIG}.yaml --labels {labels} "
   f"--data-root {comp} --splits {splits} --out /kaggle/working/run_{CONFIG}")
