"""Segmentation networks with a shared interface.

Both take a (B, 3, H, W) float image normalised with ImageNet stats and return
(B, 2, H, W) logits at full input resolution:
    channel 0 = column-wise curve heatmap (used for signal extraction)
    channel 1 = full-stroke trace mask (auxiliary; layout, quality, overlay)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_CHANNELS = 2
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_unet(encoder: str = "resnet34", pretrained: bool = True) -> nn.Module:
    import segmentation_models_pytorch as smp

    return smp.Unet(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None, in_channels=3,
                    classes=OUT_CHANNELS, decoder_attention_type="scse")


class SegFormerFullRes(nn.Module):
    """HuggingFace SegFormer plus a light full-resolution refinement head.

    SegFormer predicts at 1/4 resolution, which is too coarse for 1-2 px traces.
    We upsample its logits and fuse them with shallow full-resolution image features
    through a few convs, so the comparison with U-Net isn't decided by output stride alone.
    """

    def __init__(self, backbone: str = "nvidia/mit-b2", pretrained: bool = True, refine_ch: int = 32):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        if pretrained:
            self.seg = SegformerForSemanticSegmentation.from_pretrained(
                backbone, num_labels=OUT_CHANNELS, ignore_mismatched_sizes=True)
        else:
            self.seg = SegformerForSemanticSegmentation(SegformerConfig.from_pretrained(backbone, num_labels=OUT_CHANNELS))
        self.stem = nn.Sequential(
            nn.Conv2d(3, refine_ch, 3, padding=1), nn.BatchNorm2d(refine_ch), nn.ReLU(inplace=True),
            nn.Conv2d(refine_ch, refine_ch, 3, padding=1), nn.BatchNorm2d(refine_ch), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Conv2d(refine_ch + OUT_CHANNELS, refine_ch, 3, padding=1), nn.BatchNorm2d(refine_ch), nn.ReLU(inplace=True),
            nn.Conv2d(refine_ch, OUT_CHANNELS, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        coarse = self.seg(pixel_values=x).logits
        up = F.interpolate(coarse, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return up + self.head(torch.cat([self.stem(x), up], 1))


def build_model(name: str, pretrained: bool = True, **kw) -> nn.Module:
    if name == "unet":
        return build_unet(kw.get("encoder", "resnet34"), pretrained)
    if name == "segformer":
        return SegFormerFullRes(kw.get("backbone", "nvidia/mit-b2"), pretrained)
    raise ValueError(f"unknown model {name!r}")
