import glob, os, subprocess, sys
from pathlib import Path

code = next(Path(p).parent for p in glob.glob("/kaggle/input/**/ECGDIGIT_CODE", recursive=True))
sys.path.insert(0, str(code / "src"))
os.environ["PYTHONPATH"] = str(code / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
from ecgdigit import kaggle_env as K


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


models = K.find_file("model_ts.pt").parent
sh(f"python {code}/scripts/predict_submission.py --data-root {K.competition_test_root()} "
   f"--model {models}/model_ts.pt --canonical {models}/canonical --out /kaggle/working/submission.csv")
