import glob, os, subprocess, sys
from pathlib import Path

code = next(Path(p).parent for p in glob.glob("/kaggle/input/**/ECGDIGIT_CODE", recursive=True))
sys.path.insert(0, str(code / "src"))
os.environ["PYTHONPATH"] = str(code / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
from ecgdigit import kaggle_env as K


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh("pip install -q uv")
sh("uv python install 3.10 && uv venv /tmp/kitenv --python 3.10 -q")
sh(f"bash {code}/scripts/setup_ecg_image_kit.sh /tmp/ecg-image-kit")
sh("uv pip install -q --python /tmp/kitenv/bin/python -r /tmp/ecg-image-kit/codes/ecg-image-generator/requirements.txt "
   "https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.0/en_core_sci_sm-0.5.0.tar.gz")
sh(f"/tmp/kitenv/bin/python {code}/scripts/make_synthetic.py --ptbxl {K.ptbxl_root()} "
   f"--kit /tmp/ecg-image-kit --out /kaggle/working/synthetic --n 10000 --shard 3/4 --workers 4")
