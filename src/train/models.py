"""Models & losses (Week 5): Standard U-Net and Ensemble ARUNet (torch CPU).

ARUNet = residual-correction U-Net with attention gates and a compound loss
(MSE + bias + FSS + delayed tail-loss) adapted to GEFSv12 ensemble summaries:
the network predicts a *correction* to the ensemble-mean APCP channel rather
than the rainfall field outright, so the raw baseline is the zero-correction
special case.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class AttentionGate(nn.Module):
    """Additive attention gate (x = skip features, g = coarser features)."""

    def __init__(self, c_skip: int, c_g: int, c_int: int):
        super().__init__()
        self.wx = nn.Conv2d(c_skip, c_int, 1)
        self.wg = nn.Conv2d(c_g, c_int, 1)
        self.psi = nn.Conv2d(c_int, 1, 1)

    def forward(self, x, g):
        a = torch.sigmoid(self.psi(F.relu(self.wx(x) + self.wg(g), inplace=True)))
        return x * a


class UNetSmall(nn.Module):
    """Compact U-Net: 3 downsampling levels, group-norm-free, CPU-friendly."""

    def __init__(self, in_ch: int, out_ch: int = 1, base: int = 8):
        super().__init__()
        self.d1 = ConvBlock(in_ch, base)
        self.d2 = ConvBlock(base, base * 2)
        self.d3 = ConvBlock(base * 2, base * 4)
        self.bot = ConvBlock(base * 4, base * 8)
        self.u3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.c3 = ConvBlock(base * 8, base * 4)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.c2 = ConvBlock(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.c1 = ConvBlock(base * 2, base)
        self.head = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        if ph or pw:  # 3 pool levels require H, W divisible by 8
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        y = self._core(x)
        if ph or pw:
            y = y[..., :h, :w]
        return y

    def _core(self, x):
        x1 = self.d1(x)
        x2 = self.d2(F.max_pool2d(x1, 2))
        x3 = self.d3(F.max_pool2d(x2, 2))
        b = self.bot(F.max_pool2d(x3, 2))
        y = self.c3(torch.cat([self.u3(b), x3], dim=1))
        y = self.c2(torch.cat([self.u2(y), x2], dim=1))
        y = self.c1(torch.cat([self.u1(y), x1], dim=1))
        return self.head(y)


class ARUNet(UNetSmall):
    """Ensemble ARUNet: attention gates + residual correction on the
    ensemble-mean APCP channel (``residual_channel``, default 16)."""

    def __init__(self, in_ch: int, base: int = 8, residual_channel: int = 16):
        super().__init__(in_ch, out_ch=1, base=base)
        self.residual_channel = residual_channel
        self.g3 = AttentionGate(base * 4, base * 4, base * 2)
        self.g2 = AttentionGate(base * 2, base * 2, base)
        self.g1 = AttentionGate(base, base, base // 2 or 1)

    def _core(self, x):
        x1 = self.d1(x)
        x2 = self.d2(F.max_pool2d(x1, 2))
        x3 = self.d3(F.max_pool2d(x2, 2))
        b = self.bot(F.max_pool2d(x3, 2))
        y = self.u3(b)
        y = self.c3(torch.cat([self.g3(x3, y), y], dim=1))
        y = self.u2(y)
        y = self.c2(torch.cat([self.g2(x2, y), y], dim=1))
        y = self.u1(y)
        y = self.c1(torch.cat([self.g1(x1, y), y], dim=1))
        correction = self.head(y)
        return x[:, self.residual_channel:self.residual_channel + 1, :, :] + correction


class CompoundLoss(nn.Module):
    """MSE + bias^2 + FSS (5x5 fractional coverage) + delayed tail loss."""

    def __init__(self, w_mse: float = 1.0, w_bias: float = 0.5, w_fss: float = 0.5,
                 w_tail: float = 1.0, tail_q: float = 0.9, fss_window: int = 5):
        super().__init__()
        self.w = (w_mse, w_bias, w_fss, w_tail)
        self.tail_q = tail_q
        self.fss_window = fss_window

    def forward(self, pred, target):
        mse = F.mse_loss(pred, target)
        bias = (pred.mean() - target.mean()) ** 2
        thr = torch.quantile(target.detach().flatten(), self.tail_q)
        wet = target >= thr
        tail = F.mse_loss(pred[wet], target[wet]) if wet.any() else torch.zeros((), device=pred.device)
        p_frac = F.avg_pool2d((pred > 0.1).float(), self.fss_window)
        t_frac = F.avg_pool2d((target > 0.1).float(), self.fss_window)
        fss = ((p_frac - t_frac) ** 2).mean()
        return (self.w[0] * mse + self.w[1] * bias + self.w[2] * fss
                + self.w[3] * tail), {"mse": float(mse), "bias": float(bias),
                                      "fss": float(fss), "tail": float(tail)}


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np_seed(seed)
    torch.manual_seed(seed)


def np_seed(seed: int) -> None:
    np.random.seed(seed)
