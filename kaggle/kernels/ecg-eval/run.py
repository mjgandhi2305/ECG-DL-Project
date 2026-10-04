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
models = K.find_file("model_ts.pt").parent
for split in ("val", "test"):
    sh(f"python {code}/scripts/eval_end_to_end.py --data-root {K.competition_root()} --ptbxl {K.ptbxl_root()} "
       f"--splits {K.find_file('splits.csv')} --seg-model {models}/model_ts.pt {models}/segformer_ts.pt "
       f"--canonical {models}/canonical "
       f"--classifier {K.find_file('best.pt')} --split {split} --out /kaggle/working/eval_{split}")
