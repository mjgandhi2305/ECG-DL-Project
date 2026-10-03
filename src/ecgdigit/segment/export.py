"""Export trained segmentation models for dependency-free inference.

TorchScript: needs only torch at inference (used by the offline Kaggle submission).
ONNX: used by the Gradio app with onnxruntime.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .models import build_model


def load_checkpoint(path: str | Path, device: str = "cpu") -> torch.nn.Module:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg["model"], pretrained=False, **cfg.get("model_kw", {}))
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


def export_torchscript(model: torch.nn.Module, out: str | Path, tile=(512, 1024)) -> Path:
    model = model.eval().cpu()
    with torch.no_grad():
        ts = torch.jit.trace(model, torch.randn(1, 3, *tile), strict=False)
    ts.save(str(out))
    return Path(out)


def export_onnx(model: torch.nn.Module, out: str | Path, tile=(512, 1024), opset: int = 17) -> Path:
    model = model.eval().cpu()
    torch.onnx.export(model, torch.randn(1, 3, *tile), str(out), input_names=["image"], output_names=["logits"],
                      opset_version=opset, dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                      external_data=False)  # one self-contained file
    return Path(out)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--torchscript")
    ap.add_argument("--onnx")
    a = ap.parse_args()
    m = load_checkpoint(a.ckpt)
    if a.torchscript:
        print("torchscript ->", export_torchscript(m, a.torchscript))
    if a.onnx:
        print("onnx ->", export_onnx(m, a.onnx))
