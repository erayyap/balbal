from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .layers import apply_rope, lengths_to_valid


class Stem8x(nn.Module):
    """Three stride-2 convs (first full, then depthwise-separable), causal in time: 10 ms -> 80 ms; mel 80 -> 40 -> 20 -> 10.
    cfg.stem_downsample = 2 drops the third conv: 10 ms -> 40 ms (mel 80 -> 40 -> 20)."""

    def __init__(self, cfg):
        super().__init__()
        c = cfg.stem_channels
        self.n_down = cfg.stem_downsample
        self.conv1 = nn.Conv2d(1, c, 3, stride=2)
        self.dw2, self.pw2 = nn.Conv2d(c, c, 3, stride=2, groups=c), nn.Conv2d(c, c, 1)
        if self.n_down == 3:
            self.dw3, self.pw3 = nn.Conv2d(c, c, 3, stride=2, groups=c), nn.Conv2d(c, c, 1)
        f = cfg.n_mels
        for _ in range(self.n_down):
            f = (f + 2 - 3) // 2 + 1
        self.out = nn.Linear(c * f, cfg.d_model)

    @staticmethod
    def _down(x, conv, lengths):
        x = conv(F.pad(x, (1, 1, 2, 0)))  # (F left, F right, T left, T right): causal in time
        lengths = torch.div(lengths + 1, 2, rounding_mode="floor")
        valid = lengths_to_valid(lengths, x.shape[2])[:, None, :, None]
        return x * valid.to(x.dtype), lengths

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor):
        x = feats.transpose(1, 2).unsqueeze(1)  # (B, 1, T, F)
        x, lengths = self._down(x, self.conv1, lengths)
        x = F.relu(x)
        x, lengths = self._down(x, self.dw2, lengths)
        x = F.relu(self.pw2(x))
        if self.n_down == 3:
            x, lengths = self._down(x, self.dw3, lengths)
            x = F.relu(self.pw3(x))
        b, c, t, f = x.shape
        return self.out(x.permute(0, 2, 1, 3).reshape(b, t, c * f)), lengths


class SelfAttention(nn.Module):
    def __init__(self, d: int, h: int, gated: bool, dropout: float):
        super().__init__()
        self.h, self.dk = h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.q_norm, self.k_norm = nn.RMSNorm(self.dk, eps=1e-6), nn.RMSNorm(self.dk, eps=1e-6)
        self.gate = nn.Linear(d, h) if gated else None
        self.dropout = dropout

    def forward(self, x, cos, sin, attn_mask):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(self.q_norm(q), cos, sin), apply_rope(self.k_norm(k), cos, sin)
        o = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        o = o.transpose(1, 2)  # (B, T, H, dk)
        if self.gate is not None:
            o = o * torch.sigmoid(self.gate(x)).unsqueeze(-1).to(o.dtype)
        return self.out(o.reshape(B, T, D))
