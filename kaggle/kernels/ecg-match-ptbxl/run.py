import glob, os, subprocess, sys
from pathlib import Path

code = next(Path(p).parent for p in glob.glob("/kaggle/input/**/ECGDIGIT_CODE", recursive=True))
sys.path.insert(0, str(code / "src"))
os.environ["PYTHONPATH"] = str(code / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
from ecgdigit import kaggle_env as K


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh("pip install -q wfdb")
sh(f"python {code}/scripts/match_ptbxl.py --comp-root {K.competition_root()} --ptbxl {K.ptbxl_root()} "
   f"--out /kaggle/working/splits.csv")
