"""Tiled full-page inference with overlap blending (PyTorch or ONNX Runtime)."""

from __future__ import annotations

import numpy as np
import torch

from .data import to_tensor


def _starts(total: int, tile: int, overlap: int) -> list[int]:
    if total <= tile:
        return [0]
    step = tile - overlap
    s = list(range(0, total - tile, step))
    return s + [total - tile]


def _blend_window(h: int, w: int, ramp: int) -> np.ndarray:
    """Weights that fall off linearly over `ramp` px at tile borders."""
    def ramp1d(n):
        r = np.ones(n, np.float32)
        k = min(ramp, n // 2)
        if k > 0:
            r[:k] = np.linspace(1.0 / k, 1.0, k)
            r[-k:] = r[:k][::-1]
        return r
    return np.outer(ramp1d(h), ramp1d(w))


@torch.inference_mode()
def predict_page(model, img_rgb: np.ndarray, tile=(512, 1024), overlap: int = 128, device: str = "cpu",
                 batch: int = 4, amp: bool = False) -> np.ndarray:
    """Return (2, H, W) sigmoid probabilities for a full RGB page."""
    H, W = img_rgb.shape[:2]
    th, tw = min(tile[0], H // 32 * 32), min(tile[1], W // 32 * 32)
    x = to_tensor(img_rgb)
    acc = np.zeros((2, H, W), np.float32)
    wsum = np.zeros((H, W), np.float32)
    win = _blend_window(th, tw, overlap // 2)
    coords = [(y, xx) for y in _starts(H, th, overlap) for xx in _starts(W, tw, overlap)]
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]
        xb = torch.stack([x[:, y:y + th, xx:xx + tw] for y, xx in cs]).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device.startswith("cuda")):
            pb = torch.sigmoid(model(xb).float()).cpu().numpy()
        for (y, xx), p in zip(cs, pb):
            acc[:, y:y + th, xx:xx + tw] += p * win
            wsum[y:y + th, xx:xx + tw] += win
    return acc / np.maximum(wsum, 1e-6)


def predict_page_onnx(session, img_rgb: np.ndarray, tile=(512, 1024), overlap: int = 128) -> np.ndarray:
    """Same as predict_page but with an onnxruntime InferenceSession (batch 1)."""
    H, W = img_rgb.shape[:2]
    th, tw = min(tile[0], H // 32 * 32), min(tile[1], W // 32 * 32)
    x = to_tensor(img_rgb).numpy()
    acc = np.zeros((2, H, W), np.float32)
    wsum = np.zeros((H, W), np.float32)
    win = _blend_window(th, tw, overlap // 2)
    name = session.get_inputs()[0].name
    for y in _starts(H, th, overlap):
        for xx in _starts(W, tw, overlap):
            logits = session.run(None, {name: x[None, :, y:y + th, xx:xx + tw]})[0][0]
            acc[:, y:y + th, xx:xx + tw] += (1 / (1 + np.exp(-logits))) * win
            wsum[y:y + th, xx:xx + tw] += win
    return acc / np.maximum(wsum, 1e-6)
