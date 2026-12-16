"""Shared layers: log-mel front end, RMSNorm/SwiGLU, rotary embeddings, masks."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def _hz_to_mel(f):
    f = torch.as_tensor(f, dtype=torch.float64)
    f_sp, min_log_hz, min_log_mel, logstep = 200.0 / 3, 1000.0, 15.0, math.log(6.4) / 27.0
    return torch.where(
        f >= min_log_hz, min_log_mel + torch.log(f.clamp_min(1e-10) / min_log_hz) / logstep, f / f_sp
    )


def _mel_to_hz(m):
    f_sp, min_log_hz, min_log_mel, logstep = 200.0 / 3, 1000.0, 15.0, math.log(6.4) / 27.0
    return torch.where(m >= min_log_mel, min_log_hz * torch.exp(logstep * (m - min_log_mel)), f_sp * m)


def mel_filterbank(sr: int, n_fft: int, n_mels: int) -> torch.Tensor:
    """librosa-style slaney mel filterbank (htk=False, norm='slaney'), (n_mels, n_fft // 2 + 1)."""
    mels = torch.linspace(float(_hz_to_mel(0.0)), float(_hz_to_mel(sr / 2)), n_mels + 2, dtype=torch.float64)
    hz = _mel_to_hz(mels)
    fft_freqs = torch.linspace(0, sr / 2, n_fft // 2 + 1, dtype=torch.float64)
    fdiff = hz[1:] - hz[:-1]
    ramps = hz[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = torch.clamp(torch.minimum(lower, upper), min=0)
    weights *= (2.0 / (hz[2 : n_mels + 2] - hz[:n_mels]))[:, None]
    return weights.float()


class LogMel(nn.Module):
    """Same features as the balbal/manas front end (no normalisation): waveform (B, S) -> (B, n_mels, T), lengths."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("window", torch.hann_window(cfg.win_length, periodic=False), persistent=False)
        self.register_buffer("fb", mel_filterbank(cfg.sample_rate, cfg.n_fft, cfg.n_mels), persistent=False)

    def forward(self, wave: torch.Tensor, lengths: torch.Tensor):
        c = self.cfg
        x = wave.float()
        seq_len = (
            torch.div(lengths + c.n_fft // 2 * 2 - c.n_fft, c.hop_length, rounding_mode="floor").long() + 1
        )
        timemask = torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None]
        x = torch.cat((x[:, :1], x[:, 1:] - c.preemph * x[:, :-1]), dim=1).masked_fill(~timemask, 0.0)
        causal = getattr(c, "stft_causal", False)
        if causal:  # v2: frame i ends at sample (i + 1) * hop, no lookahead
            x = torch.nn.functional.pad(x, (c.n_fft - c.hop_length, 0))
            seq_len = (
                torch.div(lengths - c.hop_length, c.hop_length, rounding_mode="floor").clamp_min(0).long() + 1
            )
        with torch.autocast(x.device.type, enabled=False):
            spec = torch.stft(
                x,
                n_fft=c.n_fft,
                hop_length=c.hop_length,
                win_length=c.win_length,
                center=not causal,
                window=self.window,
                return_complex=True,
                pad_mode="constant",
            )
            power = spec.real.pow(2) + spec.imag.pow(2)
            mel = torch.matmul(self.fb, power)
        feats = torch.log(mel + c.log_zero_guard)
        seq_len = seq_len.clamp(max=feats.shape[-1])
        pad = torch.arange(feats.shape[-1], device=x.device)[None] >= seq_len[:, None]
        return feats.masked_fill(pad[:, None, :], 0.0), seq_len


class SwiGLU(nn.Module):
    def __init__(self, d: int, mult: float, dropout: float = 0.0):
        super().__init__()
        hidden = max(64, int(round(d * mult / 64)) * 64)
        self.w12 = nn.Linear(d, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


def rope_tables(positions: torch.Tensor, head_dim: int, theta: float):
    """positions (..., L) float -> cos, sin (..., L, head_dim // 2). Fractional positions allowed (decoder time anchors)."""
    inv = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim)
    )
    ang = positions.float()[..., None] * inv
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x (B, H, L, D); cos/sin broadcastable to (B, 1, L, D/2). Half-split rotation, computed in fp32."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    out = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.to(x.dtype)


def chunk_allowed(T: int, chunk: int, left: int, device) -> torch.Tensor:
    """(T, T) bool, True = query i may attend key j: same chunk or up to `left` frames (rounded to chunks) earlier. Chunk-causal."""
    idx = torch.div(torch.arange(T, device=device), chunk, rounding_mode="floor")
    diff = idx[:, None] - idx[None, :]
    return (diff >= 0) & (diff <= left // chunk)


def lengths_to_valid(lengths: torch.Tensor, T: int) -> torch.Tensor:
    return torch.arange(T, device=lengths.device)[None] < lengths[:, None]
