"""Assemble the Hugging Face Space from this repository and upload it.

Staging layout (what the Space runs):
    app.py, README.md, requirements.txt, packages.txt   from deploy/hf_space/
    app_ui.py                                           app/app.py (the Gradio UI)
    ecgdigit/                                           src/ecgdigit
    artifacts/                                          trained models, allow-listed from artifacts/app
    examples/*.jpg                                      deploy/make_examples.sh output (synthetic, PTB-XL)

The page template must be the ecg-image-kit build (scripts/make_template.py --kit-renders):
the script refuses to upload the competition-derived one.

    python deploy/push_space.py --dry-run           # stage only, then: python <stage>/app.py
    python deploy/push_space.py                     # stage + upload (token from `hf auth login`)
"""

from __future__ import annotations

import argparse
import filecmp
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ARTIFACTS = ["model.onnx", "segformer_ts.pt", "yolo.pt", "name_reader.pt", "leadnet.pt", "classifier.onnx",
             "classifier.json", "quality_model.json", "canonical/template.png", "canonical/canonical_layout.json"]
SPACE_FILES = ["app.py", "README.md", "requirements.txt", "packages.txt"]


def stage(out: Path, artifacts: Path, examples: Path, competition_template: Path) -> Path:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in SPACE_FILES:
        shutil.copy2(REPO / "deploy" / "hf_space" / f, out / f)
    shutil.copy2(REPO / "app" / "app.py", out / "app_ui.py")
    shutil.copytree(REPO / "src" / "ecgdigit", out / "ecgdigit", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    tpl = artifacts / "canonical" / "template.png"
    if competition_template.exists() and filecmp.cmp(tpl, competition_template, shallow=False):
        raise SystemExit(f"{tpl} is the competition-derived template; rebuild it with "
                         "scripts/make_template.py --kit-renders before publishing")
    for f in ARTIFACTS:
        (out / "artifacts" / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(artifacts / f, out / "artifacts" / f)
    jpgs = sorted(examples.glob("*.jpg"))
    if not jpgs:
        raise SystemExit(f"no example pages in {examples}; run deploy/make_examples.sh")
    (out / "examples").mkdir()
    for p in jpgs:
        shutil.copy2(p, out / "examples" / p.name)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"staged {out} ({size:.0f} MB, {len(jpgs)} examples)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="mjgandhi2305/ecg-photo-digitiser")
    ap.add_argument("--artifacts", default=str(REPO / "artifacts" / "app"))
    ap.add_argument("--examples", default=str(REPO / "artifacts" / "space_examples"))
    ap.add_argument("--competition-template", default=str(REPO / "artifacts" / "canonical" / "template.png"))
    ap.add_argument("--stage", default=str(REPO / "outputs" / "hf_space"))
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="stage only, do not upload")
    a = ap.parse_args()
    out = stage(Path(a.stage), Path(a.artifacts), Path(a.examples), Path(a.competition_template))
    if a.dry_run:
        return
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(a.repo_id, repo_type="space", space_sdk="gradio", private=a.private, exist_ok=True)
    api.upload_folder(repo_id=a.repo_id, repo_type="space", folder_path=str(out),
                      commit_message="Deploy ECG photo digitiser", delete_patterns=["*"])
    print(f"pushed: https://huggingface.co/spaces/{a.repo_id}")


if __name__ == "__main__":
    main()
