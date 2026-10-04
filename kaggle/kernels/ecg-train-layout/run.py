import glob, os, subprocess, sys
from pathlib import Path

code = next(Path(p).parent for p in glob.glob("/kaggle/input/**/ECGDIGIT_CODE", recursive=True))
sys.path.insert(0, str(code / "src"))
os.environ["PYTHONPATH"] = str(code / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
from ecgdigit import kaggle_env as K


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh("pip install -q ultralytics")
roots = " ".join(str(r) for r in K.synthetic_roots())
sh(f"python {code}/scripts/train_layout.py --synth {roots} --out /kaggle/working/layout --epochs 60 --batch 8 --imgsz 1280")
