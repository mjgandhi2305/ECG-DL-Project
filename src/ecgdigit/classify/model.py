"""xresnet1d: the 1D ResNet family that leads the PTB-XL benchmark (Strodthoff et al. 2020),
following fastai's xresnet (bag-of-tricks stem, avg-pool shortcut downsampling, zero-init last BN)."""

from __future__ import annotations

import torch
import torch.nn as nn


def _conv(ni, nf, ks=5, stride=1, act=True, zero_bn=False):
    bn = nn.BatchNorm1d(nf)
    nn.init.constant_(bn.weight, 0.0 if zero_bn else 1.0)
    layers = [nn.Conv1d(ni, nf, ks, stride=stride, padding=ks // 2, bias=False), bn]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ResBlock(nn.Module):
    def __init__(self, expansion, ni, nh, stride=1, ks=5):
        super().__init__()
        nf, ni = nh * expansion, ni * expansion
        if expansion == 1:
            self.convs = nn.Sequential(_conv(ni, nh, ks, stride), _conv(nh, nf, ks, act=False, zero_bn=True))
        else:
            self.convs = nn.Sequential(_conv(ni, nh, 1), _conv(nh, nh, ks, stride),
                                       _conv(nh, nf, 1, act=False, zero_bn=True))
        self.pool = nn.AvgPool1d(2, ceil_mode=True) if stride != 1 else nn.Identity()
        self.idconv = _conv(ni, nf, 1, act=False) if ni != nf else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.convs(x) + self.idconv(self.pool(x)))


class XResNet1d(nn.Module):
    def __init__(self, n_in=12, n_out=6, layers=(3, 4, 6, 3), expansion=4, ks=5, widths=(64, 128, 256, 512),
                 dropout=0.5):
        super().__init__()
        stem = [_conv(n_in, 32, ks, stride=2), _conv(32, 32, ks), _conv(32, 64, ks), nn.MaxPool1d(3, 2, 1)]
        blocks, ni = [], 64 // expansion
        for i, (n, w) in enumerate(zip(layers, widths)):
            for j in range(n):
                blocks.append(ResBlock(expansion, ni if j == 0 else w, w, stride=2 if (j == 0 and i > 0) else 1, ks=ks))
            ni = w
        self.body = nn.Sequential(*stem, *blocks)
        nf = widths[-1] * expansion
        self.head = nn.Sequential(nn.BatchNorm1d(2 * nf), nn.Dropout(dropout), nn.Linear(2 * nf, n_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(x)
        h = torch.cat([h.mean(-1), h.amax(-1)], 1)  # concat avg + max pooling
        return self.head(h)


def xresnet1d50(n_in=12, n_out=6) -> XResNet1d:
    return XResNet1d(n_in, n_out, layers=(3, 4, 6, 3))


def xresnet1d101(n_in=12, n_out=6) -> XResNet1d:
    return XResNet1d(n_in, n_out, layers=(3, 4, 23, 3))
