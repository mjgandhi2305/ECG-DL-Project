import glob, os, subprocess, sys
from pathlib import Path

code = next(Path(p).parent for p in glob.glob("/kaggle/input/**/ECGDIGIT_CODE", recursive=True))
sys.path.insert(0, str(code / "src"))
os.environ["PYTHONPATH"] = str(code / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
from ecgdigit import kaggle_env as K


def sh(cmd):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


sh(f"python {code}/scripts/make_labels.py --data-root {K.competition_root()} "
   f"--out /kaggle/working/labels --workers 4 --ids 31175200,35187032,54505697,314575601,330177955,347249497,384858464,516558408,544348010,546219911,624700902,735091708,1006867983,1536586741,1593926574,1644219523,1661642513,1678324396,1893309127,2153013146,2179729742,2264751328,2275052032,2299138053,2322831046,2496700414,2662049656,2685679008,2727522926,2958306479,3071846840,3165279151,3304771430,3394549140,3487334519,3657702924,3775310332,3962635978,3963055797,4268977943")
