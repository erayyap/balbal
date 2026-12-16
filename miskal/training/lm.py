"""Compact <= 2 MB subword language models for loopctc_v2 shallow fusion:
  - Option A (NgramLM, .nglm): pruned + 8-bit quantized Kneser-Ney subword 4-gram LM.
  - Option B (TernaryTransformerLM, .tlm): BitNet-b1.58 ternary Transformer LM
    (SubLN, GQA, RoPE, gated ReLU^2 FFN, learnable per-row ternary scales, tied INT4 g64 emb/head,
     5-trits-per-byte raw packing with zero external dependencies).

Both expose a unified stateful interface for batched shallow fusion in LoopCTC.rnnt_beam_nbest:
  - lm.vocab_size  (int V; BOS/EOS token id is V)
  - lm.root_state_and_lp() -> (state, log_probs_or_None)
  - lm.step_batch(parent_states, tokens) -> (new_states, log_probs_or_None)
  - lm.score_candidates(states, cand_ids) -> Tensor(N, K) float32 log-probs (used by NgramLM)
"""

from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAGIC_NGLM = b"NGLM"
MAGIC_TLM = b"TLM1"


# ==============================================================================
# Option A: Pruned + Quantized Subword 4-gram LM (.nglm)
# ==============================================================================


def _pack_u40(arr: np.ndarray) -> bytes:
    """Pack uint64 array of <=40-bit integers into 5 bytes/entry (little-endian)."""
    arr = np.ascontiguousarray(arr, dtype=np.uint64)
    raw = arr.view(np.uint8).reshape(-1, 8)[:, :5]
    return np.ascontiguousarray(raw).tobytes()


def _unpack_u40(buf: bytes, n: int) -> np.ndarray:
    if n == 0:
        return np.empty(0, dtype=np.uint64)
    out = np.zeros((n, 8), dtype=np.uint8)
    out[:, :5] = np.frombuffer(buf, dtype=np.uint8).reshape(n, 5)
    return out.view(np.uint64).reshape(n)


def _pack_u48(arr: np.ndarray) -> bytes:
    """Pack uint64 array of <=48-bit integers into 6 bytes/entry (little-endian)."""
    arr = np.ascontiguousarray(arr, dtype=np.uint64)
    raw = arr.view(np.uint8).reshape(-1, 8)[:, :6]
    return np.ascontiguousarray(raw).tobytes()


def _unpack_u48(buf: bytes, n: int) -> np.ndarray:
    if n == 0:
        return np.empty(0, dtype=np.uint64)
    out = np.zeros((n, 8), dtype=np.uint8)
    out[:, :6] = np.frombuffer(buf, dtype=np.uint8).reshape(n, 6)
    return out.view(np.uint64).reshape(n)


class NgramLM:
    """Pruned + 8-bit quantized subword 4-gram LM with Kneser-Ney backoff."""

    full_vocab_step = False  # Uses score_candidates() on top acoustic candidates instead of full V vector

    def __init__(
        self,
        vocab_size: int,
        uni_lp: np.ndarray,
        uni_bo: np.ndarray,
        bi_lp: dict[int, float],
        bi_bo: dict[int, float],
        tri_lp: dict[int, float],
        tri_bo: dict[int, float],
        four_lp: dict[int, float],
        header: dict | None = None,
    ):
        self.vocab_size = int(vocab_size)
        self.bos_eos = self.vocab_size
        self.uni_lp = uni_lp.astype(np.float32, copy=False)
        self.uni_bo = uni_bo.astype(np.float32, copy=False)
        self.bi_lp = bi_lp
        self.bi_bo = bi_bo
        self.tri_lp = tri_lp
        self.tri_bo = tri_bo
        self.four_lp = four_lp
        self.header = header or {}

    def log_prob(self, ctx: tuple[int, ...], w: int) -> float:
        """Exact backoff log P(w | ctx) in nats. ctx is tuple of last 1..3 tokens (BOS at start)."""
        n = len(ctx)
        if n >= 3:
            c0, c1, c2 = ctx[-3], ctx[-2], ctx[-1]
            k4 = (c0 << 36) | (c1 << 24) | (c2 << 12) | w
            p = self.four_lp.get(k4)
            if p is not None:
                return p
            bo3 = self.tri_bo.get((c0 << 24) | (c1 << 12) | c2, 0.0)
            k3 = (c1 << 24) | (c2 << 12) | w
            p = self.tri_lp.get(k3)
            if p is not None:
                return bo3 + p
            bo2 = self.bi_bo.get((c1 << 12) | c2, 0.0)
            k2 = (c2 << 12) | w
            p = self.bi_lp.get(k2)
            if p is not None:
                return bo3 + bo2 + p
            return bo3 + bo2 + float(self.uni_bo[c2]) + float(self.uni_lp[w])
        if n == 2:
            c1, c2 = ctx[-2], ctx[-1]
            k3 = (c1 << 24) | (c2 << 12) | w
            p = self.tri_lp.get(k3)
            if p is not None:
                return p
            bo2 = self.bi_bo.get((c1 << 12) | c2, 0.0)
            k2 = (c2 << 12) | w
            p = self.bi_lp.get(k2)
            if p is not None:
                return bo2 + p
            return bo2 + float(self.uni_bo[c2]) + float(self.uni_lp[w])
        if n == 1:
            c2 = ctx[-1]
            k2 = (c2 << 12) | w
            p = self.bi_lp.get(k2)
            if p is not None:
                return p
            return float(self.uni_bo[c2]) + float(self.uni_lp[w])
        return float(self.uni_lp[w])

    def root_state_and_lp(self):
        return (self.bos_eos,), None

    def step_batch(self, parent_states: list[tuple[int, ...]], tokens: list[int]):
        new_states = [(st[-2:] + (int(tk),)) for st, tk in zip(parent_states, tokens)]
        return new_states, None

    def score_candidates(self, states: list[tuple[int, ...]], cand_ids: list[list[int]]) -> list[list[float]]:
        lp = self.log_prob
        V = self.vocab_size
        out = []
        for st, cands in zip(states, cand_ids):
            out.append([0.0 if tk == V else lp(st, tk) for tk in cands])
        return out

    def eval_tokens_nll(self, tokens: np.ndarray, max_tokens: int = 0) -> tuple[float, float, int]:
        """Compute mean NLL (nats/token) and perplexity on flat uint16 stream separated by bos_eos."""
        bos = self.bos_eos
        lp = self.log_prob
        n = len(tokens) if max_tokens <= 0 else min(len(tokens), max_tokens)
        ctx: tuple[int, ...] = (bos,)
        nll = 0.0
        cnt = 0
        for i in range(n):
            w = int(tokens[i])
            if i == 0 and w == bos:
                ctx = (bos,)
                continue
            nll -= lp(ctx, w)
            cnt += 1
            if w == bos:
                ctx = (bos,)
            else:
                ctx = ctx[-2:] + (w,)
        mean_nll = nll / max(cnt, 1)
        return mean_nll, math.exp(min(mean_nll, 50.0)), cnt

    @staticmethod
    def save(
        path: str,
        vocab_size: int,
        uni_lp: np.ndarray,
        uni_bo: np.ndarray,
        bi_keys: np.ndarray,
        bi_lp: np.ndarray,
        bi_bo: np.ndarray,
        tri_keys: np.ndarray,
        tri_lp: np.ndarray,
        tri_bo: np.ndarray,
        four_keys: np.ndarray,
        four_lp: np.ndarray,
        lp_range: tuple[float, float] = (-16.0, 0.0),
        bo_range: tuple[float, float] = (-10.0, 4.0),
        extra: dict | None = None,
    ) -> dict:
        lp_min, lp_max = lp_range
        bo_min, bo_max = bo_range

        def q8(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
            scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
            return np.round(scaled * 255.0).astype(np.uint8)

        hdr = {
            "v": 1,
            "vocab_size": int(vocab_size),
            "bos_eos": int(vocab_size),
            "order": 4,
            "lp_min": lp_min,
            "lp_max": lp_max,
            "bo_min": bo_min,
            "bo_max": bo_max,
            "counts": [int(vocab_size + 1), int(len(bi_keys)), int(len(tri_keys)), int(len(four_keys))],
            **(extra or {}),
        }
        hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        payload = bytearray()
        payload += q8(uni_lp, lp_min, lp_max).tobytes()
        payload += q8(uni_bo, bo_min, bo_max).tobytes()
        payload += np.ascontiguousarray(bi_keys, dtype=np.uint32).tobytes()
        payload += q8(bi_lp, lp_min, lp_max).tobytes()
        payload += q8(bi_bo, bo_min, bo_max).tobytes()
        payload += _pack_u40(tri_keys)
        payload += q8(tri_lp, lp_min, lp_max).tobytes()
        payload += q8(tri_bo, bo_min, bo_max).tobytes()
        payload += _pack_u48(four_keys)
        payload += q8(four_lp, lp_min, lp_max).tobytes()

        blob = MAGIC_NGLM + struct.pack("<I", len(hb)) + hb + bytes(payload)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(blob)
        return {
            "file_bytes": len(blob),
            "file_mb": round(len(blob) / 1e6, 4),
            "header_bytes": 8 + len(hb),
            "counts": hdr["counts"],
        }

    @classmethod
    def load(cls, path: str) -> "NgramLM":
        blob = open(path, "rb").read()
        assert blob[:4] == MAGIC_NGLM, f"not an NGLM file: {path}"
        hlen = struct.unpack("<I", blob[4:8])[0]
        hdr = json.loads(blob[8 : 8 + hlen].decode("utf-8"))
        off = 8 + hlen
        V = int(hdr["vocab_size"])
        n1, n2, n3, n4 = hdr["counts"]
        lp_min, lp_max = float(hdr["lp_min"]), float(hdr["lp_max"])
        bo_min, bo_max = float(hdr["bo_min"]), float(hdr["bo_max"])

        def dq8(buf: bytes, lo: float, hi: float) -> np.ndarray:
            return lo + np.frombuffer(buf, dtype=np.uint8).astype(np.float32) * ((hi - lo) / 255.0)

        uni_lp = dq8(blob[off : off + n1], lp_min, lp_max)
        off += n1
        uni_bo = dq8(blob[off : off + n1], bo_min, bo_max)
        off += n1

        bi_k = np.frombuffer(blob[off : off + n2 * 4], dtype=np.uint32)
        off += n2 * 4
        bi_l = dq8(blob[off : off + n2], lp_min, lp_max)
        off += n2
        bi_b = dq8(blob[off : off + n2], bo_min, bo_max)
        off += n2

        tri_k = _unpack_u40(blob[off : off + n3 * 5], n3)
        off += n3 * 5
        tri_l = dq8(blob[off : off + n3], lp_min, lp_max)
        off += n3
        tri_b = dq8(blob[off : off + n3], bo_min, bo_max)
        off += n3

        four_k = _unpack_u48(blob[off : off + n4 * 6], n4)
        off += n4 * 6
        four_l = dq8(blob[off : off + n4], lp_min, lp_max)
        off += n4
        assert off == len(blob), f"trailing bytes in NGLM: {off} vs {len(blob)}"

        bi_lp = dict(zip(bi_k.tolist(), bi_l.tolist()))
        bi_bo = dict(zip(bi_k.tolist(), bi_b.tolist()))
        tri_lp = dict(zip(tri_k.tolist(), tri_l.tolist()))
        tri_bo = dict(zip(tri_k.tolist(), tri_b.tolist()))
        four_lp = dict(zip(four_k.tolist(), four_l.tolist()))
        return cls(V, uni_lp, uni_bo, bi_lp, bi_bo, tri_lp, tri_bo, four_lp, header=hdr)


# ==============================================================================
# Option B: BitNet-b1.58 Ternary Transformer LM (.tlm)
# ==============================================================================


def pack_trits_base3(codes: np.ndarray) -> bytes:
    """Pack int8 ternary codes in {-1, 0, +1} into exact 5 trits/byte (1.60 bits/weight)."""
    flat = (codes.reshape(-1).astype(np.int16) + 1).astype(np.uint8)  # {0, 1, 2}
    n = flat.size
    rem = n % 5
    if rem:
        flat = np.concatenate([flat, np.ones(5 - rem, dtype=np.uint8)])  # pad with 0-code (sym 1)
    g = flat.reshape(-1, 5)
    packed = g[:, 0] + 3 * g[:, 1] + 9 * g[:, 2] + 27 * g[:, 3] + 81 * g[:, 4]
    return packed.astype(np.uint8).tobytes()


def unpack_trits_base3(buf: bytes, n: int) -> np.ndarray:
    """Unpack base-3 bytes back to int8 ternary codes in {-1, 0, +1}."""
    p = np.frombuffer(buf, dtype=np.uint8).astype(np.int16)
    s0 = p % 3
    p = p // 3
    s1 = p % 3
    p = p // 3
    s2 = p % 3
    p = p // 3
    s3 = p % 3
    p = p // 3
    s4 = p % 3
    out = np.stack([s0, s1, s2, s3, s4], axis=-1).reshape(-1)[:n] - 1
    return out.astype(np.int8)


def pack_int4_nibbles(codes: np.ndarray) -> bytes:
    """Pack int8 codes in [-7, +7] into 4-bit unsigned nibbles (u = q + 7), 2 per byte."""
    flat = (codes.reshape(-1).astype(np.int16) + 7).astype(np.uint8)
    if flat.size % 2:
        flat = np.concatenate([flat, np.array([7], dtype=np.uint8)])
    pairs = flat.reshape(-1, 2)
    packed = pairs[:, 0] | (pairs[:, 1] << 4)
    return packed.astype(np.uint8).tobytes()


def unpack_int4_nibbles(buf: bytes, n: int) -> np.ndarray:
    p = np.frombuffer(buf, dtype=np.uint8)
    lo = (p & 0x0F).astype(np.int16) - 7
    hi = (p >> 4).astype(np.int16) - 7
    out = np.stack([lo, hi], axis=-1).reshape(-1)[:n]
    return out.astype(np.int8)


def quantize_int4_g64(
    w: torch.Tensor, group_size: int = 64
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric INT4 [-7, 7] group-64 with fp16 per-group scales (matches loopctc_v2.quant)."""
    x = w.detach().float()
    n = x.numel()
    flat = x.reshape(-1)
    pad = (group_size - n % group_size) % group_size
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    g = flat.view(-1, group_size)
    s16 = (g.abs().amax(dim=-1, keepdim=True) / 7.0).to(torch.float16)
    s = s16.float()
    ok = s > 0
    q = torch.clamp(torch.round(g / torch.where(ok, s, torch.ones_like(s))), -7, 7)
    q = torch.where(ok, q, torch.zeros_like(q))
    w_hat = (q * s).reshape(-1)[:n].reshape(w.shape)
    return w_hat, q.to(torch.int8).reshape(-1)[:n], s16.squeeze(-1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(orig_dtype)


class TernaryLinear(nn.Module):
    """BitNet-b1.58 ternary linear layer with scale-equivariant learnable per-row multiplier `alpha`
    (effective scale s = |alpha| * absmean_row(W), rounded to fp16 in forward for bit-exact .tlm export)
    and optional Tequila dead-zone gradient bias (annealed to 0 before export)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        # Learnable per-row scale multiplier (1.0 = exact BitNet absmean; WD=0, scale-equivariant with WD on weight)
        self.alpha = nn.Parameter(torch.ones(out_features))
        self.qat_enabled: bool = False
        self.tequila_lam: float = 0.0
        self.is_materialized: bool = False
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    @torch.no_grad()
    def init_alpha_from_weight(self):
        self.alpha.fill_(1.0)

    def _effective_scale(self, wf: torch.Tensor) -> torch.Tensor:
        absmean = wf.detach().abs().mean(dim=-1).clamp(min=1e-5)
        g_scale = 1.0 / math.sqrt(self.in_features)
        a_scaled = self.alpha.float() * g_scale + (self.alpha.float() * (1.0 - g_scale)).detach()
        s_raw = (a_scaled.abs().clamp(min=0.25, max=4.0) * absmean).clamp(min=1e-5)
        s16 = s_raw.to(torch.float16).float()
        return s_raw + (s16 - s_raw).detach()

    def quantize_weight(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (w_hat fp32, codes int8 {-1,0,+1}, scale fp16 (out_features,))."""
        wf = self.weight.detach().float()
        if self.is_materialized:
            s16 = self.alpha.detach().float().clamp(min=1e-5).to(torch.float16)
        else:
            absmean = wf.abs().mean(dim=-1).clamp(min=1e-5)
            s16 = (
                (self.alpha.detach().float().abs().clamp(min=0.25, max=4.0) * absmean)
                .clamp(min=1e-5)
                .to(torch.float16)
            )
        s = s16.float()[:, None]
        q = torch.clamp(torch.round(wf / s), -1.0, 1.0)
        w_hat = q * s
        return w_hat, q.to(torch.int8), s16

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_materialized or not self.qat_enabled:
            return F.linear(x, self.weight.to(x.dtype))
        wf = self.weight.float()
        s = self._effective_scale(wf)[:, None]
        q = torch.clamp(torch.round(wf / s.detach()), -1.0, 1.0)
        # Exact forward = s * q; exact STE d(w_q)/d(wf) = 1, d(w_q)/d(s) = q (always right sign, scale-equivariant with WD)
        w_q = s * q + (wf - wf.detach())
        out = F.linear(x, w_q.to(x.dtype))
        if self.tequila_lam > 0.0 and self.training:
            # Tequila (arXiv 2509.23809): direct gradient to dead-zone weights (q == 0), zero at eval/export
            dead_mask = (q == 0).float()
            dead_bias = (wf * dead_mask).sum(dim=-1) * self.tequila_lam
            out = out + dead_bias.to(out.dtype)
        return out


def _precompute_rope(dim: int, max_seq_len: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()  # (max_seq_len, dim/2)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D), cos/sin: (T, D/2) or (B, 1, T, D/2)
    x1, x2 = x[..., ::2], x[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack((y1, y2), dim=-1).flatten(-2)


@dataclass
class TernaryTransformerConfig:
    vocab_size: int = 2048  # SPM pieces 0..V-1; BOS/EOS = V
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 2
    d_ff: int = 736
    max_seq_len: int = 256
    emb_group_size: int = 64
    rope_base: float = 10000.0

    @property
    def vocab_lm(self) -> int:
        return self.vocab_size + 1

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TernaryTransformerConfig":
        fields = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in fields})


class TernaryBlock(nn.Module):
    """BitNet-b1.58 Transformer block: Pre-Norm + GQA + RoPE + SubLN + Gated ReLU^2 FFN + SubLN."""

    def __init__(self, cfg: TernaryTransformerConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.d_head = cfg.d_head
        self.kv_rep = cfg.n_heads // cfg.n_kv_heads
        self.norm1 = RMSNorm(cfg.d_model)
        self.q_proj = TernaryLinear(cfg.d_model, cfg.n_heads * cfg.d_head)
        self.k_proj = TernaryLinear(cfg.d_model, cfg.n_kv_heads * cfg.d_head)
        self.v_proj = TernaryLinear(cfg.d_model, cfg.n_kv_heads * cfg.d_head)
        self.sub_attn_norm = RMSNorm(cfg.d_model)
        self.o_proj = TernaryLinear(cfg.d_model, cfg.d_model)

        self.norm2 = RMSNorm(cfg.d_model)
        self.gate_proj = TernaryLinear(cfg.d_model, cfg.d_ff)
        self.up_proj = TernaryLinear(cfg.d_model, cfg.d_ff)
        self.sub_ffn_norm = RMSNorm(cfg.d_ff)
        self.down_proj = TernaryLinear(cfg.d_ff, cfg.d_model)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        if self.kv_rep > 1:
            k = k.repeat_interleave(self.kv_rep, dim=1)
            v = v.repeat_interleave(self.kv_rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o_proj(self.sub_attn_norm(y))

        h2 = self.norm2(x)
        ff = F.relu(self.gate_proj(h2)).square() * self.up_proj(h2)
        x = x + self.down_proj(self.sub_ffn_norm(ff))
        return x

    def forward_step(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_past: torch.Tensor | None,
        v_past: torch.Tensor | None,
        attn_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-token incremental decode: x (N, 1, D), cos/sin (N, 1, 1, d_h/2)."""
        N, _, D = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(N, 1, self.n_heads, self.d_head).transpose(1, 2)
        k_new = self.k_proj(h).view(N, 1, self.n_kv_heads, self.d_head).transpose(1, 2)
        v_new = self.v_proj(h).view(N, 1, self.n_kv_heads, self.d_head).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k_new = _apply_rope(k_new, cos, sin)
        if k_past is not None:
            k_all = torch.cat([k_past, k_new], dim=2)
            v_all = torch.cat([v_past, v_new], dim=2)
        else:
            k_all, v_all = k_new, v_new
        if self.kv_rep > 1:
            k_e = k_all.repeat_interleave(self.kv_rep, dim=1)
            v_e = v_all.repeat_interleave(self.kv_rep, dim=1)
        else:
            k_e, v_e = k_all, v_all
        y = F.scaled_dot_product_attention(q, k_e, v_e, attn_mask=attn_mask, is_causal=False)
        y = y.transpose(1, 2).contiguous().view(N, 1, D)
        x = x + self.o_proj(self.sub_attn_norm(y))

        h2 = self.norm2(x)
        ff = F.relu(self.gate_proj(h2)).square() * self.up_proj(h2)
        x = x + self.down_proj(self.sub_ffn_norm(ff))
        return x, k_new.squeeze(2), v_new.squeeze(2)  # k_new/v_new: (N, n_kv, d_h)


class TernaryTransformerLM(nn.Module):
    """<= 2 MB BitNet-b1.58 Ternary Transformer LM with tied INT4 g64 embeddings."""

    full_vocab_step = True

    def __init__(self, cfg: TernaryTransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.vocab_size = cfg.vocab_size
        self.bos_eos = cfg.vocab_size
        self.tok_emb = nn.Embedding(cfg.vocab_lm, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([TernaryBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        cos, sin = _precompute_rope(cfg.d_head, cfg.max_seq_len, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.emb_qat_enabled: bool = False
        self.is_materialized: bool = False
        self._root_cache: tuple | None = None

    def clear_cache(self):
        self._root_cache = None

    def set_qat(
        self, ternary: bool = True, emb_int4: bool = True, tequila_lam: float = 0.0, init_alpha: bool = False
    ):
        self.emb_qat_enabled = emb_int4
        for m in self.modules():
            if isinstance(m, TernaryLinear):
                if init_alpha and not m.qat_enabled and ternary:
                    m.init_alpha_from_weight()
                m.qat_enabled = ternary
                m.tequila_lam = tequila_lam

    def set_tequila_lam(self, lam: float):
        for m in self.modules():
            if isinstance(m, TernaryLinear):
                m.tequila_lam = lam

    def _emb_weight(self) -> torch.Tensor:
        w = self.tok_emb.weight
        if self.is_materialized or not self.emb_qat_enabled:
            return w
        w_hat = quantize_int4_g64(w, self.cfg.emb_group_size)[0].to(w.dtype)
        return w + (w_hat - w).detach()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: (B, T) -> logits (B, T, V_lm)."""
        B, T = ids.shape
        ew = self._emb_weight()
        x = F.embedding(ids, ew)
        if T <= self.rope_cos.shape[0]:
            cos = self.rope_cos[:T].to(x.dtype)[None, None, :, :]
            sin = self.rope_sin[:T].to(x.dtype)[None, None, :, :]
        else:
            c_ext, s_ext = _precompute_rope(self.cfg.d_head, T, self.cfg.rope_base)
            cos = c_ext.to(device=x.device, dtype=x.dtype)[None, None, :, :]
            sin = s_ext.to(device=x.device, dtype=x.dtype)[None, None, :, :]
        for blk in self.blocks:
            x = blk(x, cos, sin)
        x = self.final_norm(x)
        return F.linear(x, ew.to(x.dtype))

    @torch.no_grad()
    def _eval_step_batch(
        self, states: list[tuple[int, torch.Tensor | None, torch.Tensor | None]], tokens: list[int]
    ):
        """Advance N KV-cache states by 1 token each.
        State = (pos, k_cache (L, n_kv, pos, d_h), v_cache (L, n_kv, pos, d_h))."""
        N = len(tokens)
        dev = self.tok_emb.weight.device
        L = self.cfg.n_layers
        n_kv = self.cfg.n_kv_heads
        d_h = self.cfg.d_head
        max_len = self.cfg.max_seq_len

        poss = [min(st[0], max_len - 1) for st in states]
        max_past = max(poss)
        tok_t = torch.tensor(tokens, dtype=torch.long, device=dev).unsqueeze(1)  # (N, 1)
        ew = self._emb_weight()
        x = F.embedding(tok_t, ew)  # (N, 1, D)

        pos_t = torch.tensor(poss, dtype=torch.long, device=dev)
        cos = self.rope_cos[pos_t].to(x.dtype)[:, None, None, :]  # (N, 1, 1, d_h/2)
        sin = self.rope_sin[pos_t].to(x.dtype)[:, None, None, :]

        if max_past > 0:
            # Build padded past KV tensors & causal validity mask
            k_past_all = torch.zeros(L, N, n_kv, max_past, d_h, dtype=x.dtype, device=dev)
            v_past_all = torch.zeros(L, N, n_kv, max_past, d_h, dtype=x.dtype, device=dev)
            attn_mask = torch.full((N, 1, 1, max_past + 1), float("-inf"), dtype=x.dtype, device=dev)
            for i, (p, kc, vc) in enumerate(states):
                pl = min(p, max_past)
                if pl > 0 and kc is not None:
                    k_past_all[:, i, :, :pl, :] = kc[:, :, -pl:, :]
                    v_past_all[:, i, :, :pl, :] = vc[:, :, -pl:, :]
                    attn_mask[i, 0, 0, :pl] = 0.0
                attn_mask[i, 0, 0, max_past] = 0.0  # current token always visible
        else:
            k_past_all = None
            v_past_all = None
            attn_mask = None

        k_news = []
        v_news = []
        for li, blk in enumerate(self.blocks):
            kp = k_past_all[li] if k_past_all is not None else None
            vp = v_past_all[li] if v_past_all is not None else None
            x, kn, vn = blk.forward_step(x, cos, sin, kp, vp, attn_mask)
            k_news.append(kn)
            v_news.append(vn)

        x = self.final_norm(x).squeeze(1)  # (N, D)
        logits = F.linear(x, ew.to(x.dtype)).float()
        lp = logits.log_softmax(dim=-1)  # (N, V_lm)

        k_stack = torch.stack(k_news, dim=0)  # (L, N, n_kv, d_h)
        v_stack = torch.stack(v_news, dim=0)
        new_states = []
        keep_max = max_len - 1
        for i, (p, kc, vc) in enumerate(states):
            kn_i = k_stack[:, i, :, :].unsqueeze(2)  # (L, n_kv, 1, d_h)
            vn_i = v_stack[:, i, :, :].unsqueeze(2)
            if kc is None:
                nkc, nvc = kn_i, vn_i
            else:
                nkc = torch.cat([kc, kn_i], dim=2)[:, :, -keep_max:, :]
                nvc = torch.cat([vc, vn_i], dim=2)[:, :, -keep_max:, :]
            new_states.append((min(p + 1, keep_max), nkc, nvc))
        return new_states, lp

    @torch.no_grad()
    def root_state_and_lp(self):
        dev = self.tok_emb.weight.device
        if self._root_cache is None or self._root_cache[1].device != dev:
            sts, lp = self._eval_step_batch([(0, None, None)], [self.bos_eos])
            self._root_cache = (sts[0], lp[0])
        return self._root_cache

    @torch.no_grad()
    def step_batch(self, parent_states: list, tokens: list[int]):
        return self._eval_step_batch(parent_states, tokens)

    def n_params(self) -> dict[str, int]:
        ternary_n = sum(m.weight.numel() for m in self.modules() if isinstance(m, TernaryLinear))
        emb_n = self.tok_emb.weight.numel()
        scale_n = sum(m.alpha.numel() for m in self.modules() if isinstance(m, TernaryLinear))
        norm_n = sum(m.weight.numel() for m in self.modules() if isinstance(m, RMSNorm))
        return {
            "ternary": ternary_n,
            "emb_int4_tied": emb_n,
            "scales_fp16": scale_n,
            "norms_fp16": norm_n,
            "total": ternary_n + emb_n + scale_n + norm_n,
        }

    @torch.no_grad()
    def export_tlm_bytes(self, extra: dict | None = None) -> tuple[bytes, dict]:
        """Pack model into self-contained TLM1 bytes (base-3 5 trits/byte + INT4 nibbles + fp16)."""
        payload = bytearray()
        entries = []
        tot = {"ternary_codes": 0, "ternary_scales": 0, "emb_codes": 0, "emb_scales": 0, "norms": 0}

        # 1. Tied embedding (INT4 g64)
        _, eq, es16 = quantize_int4_g64(self.tok_emb.weight.detach().cpu(), self.cfg.emb_group_size)
        ec_bytes = pack_int4_nibbles(eq.numpy())
        es_bytes = es16.numpy().astype(np.float16).tobytes()
        entries.append(
            {
                "name": "tok_emb.weight",
                "fmt": "int4",
                "shape": list(self.tok_emb.weight.shape),
                "group": self.cfg.emb_group_size,
                "n": int(eq.numel()),
                "off": len(payload),
                "len": len(ec_bytes),
                "soff": len(payload) + len(ec_bytes),
                "slen": len(es_bytes),
            }
        )
        payload += ec_bytes + es_bytes
        tot["emb_codes"] += len(ec_bytes)
        tot["emb_scales"] += len(es_bytes)

        # 2. Ternary linear layers
        for name, m in self.named_modules():
            if isinstance(m, TernaryLinear):
                _, tq, ts16 = m.quantize_weight()
                tc_bytes = pack_trits_base3(tq.cpu().numpy())
                ts_bytes = ts16.cpu().numpy().astype(np.float16).tobytes()
                entries.append(
                    {
                        "name": f"{name}.weight",
                        "fmt": "ternary",
                        "shape": list(m.weight.shape),
                        "n": int(tq.numel()),
                        "off": len(payload),
                        "len": len(tc_bytes),
                        "soff": len(payload) + len(tc_bytes),
                        "slen": len(ts_bytes),
                    }
                )
                payload += tc_bytes + ts_bytes
                tot["ternary_codes"] += len(tc_bytes)
                tot["ternary_scales"] += len(ts_bytes)

        # 3. RMSNorm fp16 weights
        norm_names = []
        norm_shapes = []
        norm_arrs = []
        for name, m in self.named_modules():
            if isinstance(m, RMSNorm):
                norm_names.append(f"{name}.weight")
                norm_shapes.append(list(m.weight.shape))
                norm_arrs.append(m.weight.detach().cpu().to(torch.float16).numpy().reshape(-1))
        norm_bytes = np.concatenate(norm_arrs).tobytes() if norm_arrs else b""
        norms_meta = {"off": len(payload), "len": len(norm_bytes), "names": norm_names, "shapes": norm_shapes}
        payload += norm_bytes
        tot["norms"] = len(norm_bytes)

        hdr = {"v": 1, "config": self.cfg.to_dict(), "tensors": entries, "norms": norms_meta, **(extra or {})}
        hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        blob = MAGIC_TLM + struct.pack("<I", len(hb)) + hb + bytes(payload)
        stats = {
            "file_bytes": len(blob),
            "file_mb": round(len(blob) / 1e6, 4),
            "header_bytes": 8 + len(hb),
            **tot,
            "params": self.n_params(),
        }
        return blob, stats

    @torch.no_grad()
    def export_tlm(self, path: str, extra: dict | None = None) -> dict:
        """Pack model into self-contained .tlm file (base-3 5 trits/byte + INT4 nibbles + fp16)."""
        blob, stats = self.export_tlm_bytes(extra=extra)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(blob)
        return stats

    @staticmethod
    def load_tlm_state_dict(
        blob: bytes, calibrate_alpha: bool = False
    ) -> tuple[TernaryTransformerConfig, dict[str, torch.Tensor], dict]:
        """Unpack TLM1 bytes -> (cfg, fp32 state_dict, header).
        If calibrate_alpha=True, sets each TernaryLinear alpha = (s / absmean(w)).clamp(0.25, 4.0) so enabling QAT
        on the loaded weights reproduces q * s bit-exactly."""
        if blob[:4] == b"TLM2":  # lossless repack (pack3.py) -> the exact TLM1 bytes
            from .pack3 import tlm2_to_tlm1

            blob = tlm2_to_tlm1(blob)
        assert blob[:4] == MAGIC_TLM, "not a TLM1 payload"
        hlen = struct.unpack("<I", blob[4:8])[0]
        hdr = json.loads(blob[8 : 8 + hlen].decode("utf-8"))
        base = 8 + hlen
        cfg = TernaryTransformerConfig.from_dict(hdr["config"])
        sd: dict[str, torch.Tensor] = {}

        for t in hdr["tensors"]:
            cb = blob[base + t["off"] : base + t["off"] + t["len"]]
            sb = blob[base + t["soff"] : base + t["soff"] + t["slen"]]
            s = torch.from_numpy(np.frombuffer(sb, dtype=np.float16).copy()).float()
            shape = tuple(t["shape"])
            n = int(t["n"])
            if t["fmt"] == "int4":
                q = torch.from_numpy(unpack_int4_nibbles(cb, n)).float()
                g = int(t["group"])
                pad = (g - n % g) % g
                if pad:
                    q = torch.cat([q, q.new_zeros(pad)])
                w = (q.view(-1, g) * s[:, None]).reshape(-1)[:n].reshape(shape)
                sd[t["name"]] = w
            elif t["fmt"] == "ternary":
                q = torch.from_numpy(unpack_trits_base3(cb, n)).float().reshape(shape)
                w = q * s[:, None]
                sd[t["name"]] = w
                if calibrate_alpha:
                    absmean = w.abs().mean(dim=-1).clamp(min=1e-5)
                    sd[t["name"].replace(".weight", ".alpha")] = (s / absmean).clamp(min=0.25, max=4.0)
                else:
                    sd[t["name"].replace(".weight", ".alpha")] = s
            else:
                raise ValueError(f"Unknown TLM format: {t['fmt']}")

        nm = hdr["norms"]
        raw_n = np.frombuffer(blob[base + nm["off"] : base + nm["off"] + nm["len"]], dtype=np.float16).copy()
        pos = 0
        for name, shape in zip(nm["names"], nm["shapes"]):
            k = int(math.prod(shape))
            sd[name] = torch.from_numpy(raw_n[pos : pos + k]).float().reshape(shape)
            pos += k

        return cfg, sd, hdr

    @classmethod
    def load_tlm_bytes(
        cls, blob: bytes, device: str | torch.device = "cpu", for_training: bool = False
    ) -> "TernaryTransformerLM":
        cfg, sd, _ = cls.load_tlm_state_dict(blob, calibrate_alpha=for_training)
        model = cls(cfg)
        model.load_state_dict(sd, strict=True)
        if for_training:
            model.is_materialized = False
            model.emb_qat_enabled = True
            for m in model.modules():
                if isinstance(m, TernaryLinear):
                    m.is_materialized = False
                    m.qat_enabled = True
                    m.tequila_lam = 0.0
            model.to(device)
        else:
            model.is_materialized = True
            model.emb_qat_enabled = False
            for m in model.modules():
                if isinstance(m, TernaryLinear):
                    m.is_materialized = True
                    m.qat_enabled = False
                    m.tequila_lam = 0.0
            model.to(device).eval()
        model.clear_cache()
        return model

    @classmethod
    def load_tlm(
        cls, path: str, device: str | torch.device = "cpu", for_training: bool = False
    ) -> "TernaryTransformerLM":
        blob = open(path, "rb").read()
        assert blob[:4] in (MAGIC_TLM, b"TLM2"), f"not a TLM1/TLM2 file: {path}"
        return cls.load_tlm_bytes(blob, device=device, for_training=for_training)

    def quantized_state_dict(self) -> dict[str, torch.Tensor]:
        """Reference fp32 quantized weights matching export_tlm_bytes / load_tlm_state_dict(calibrate_alpha=False)."""
        out: dict[str, torch.Tensor] = {}
        out["tok_emb.weight"] = quantize_int4_g64(
            self.tok_emb.weight.detach().cpu(), self.cfg.emb_group_size
        )[0]
        for name, m in self.named_modules():
            if isinstance(m, TernaryLinear):
                w_hat, _, s16 = m.quantize_weight()
                out[f"{name}.weight"] = w_hat
                out[f"{name}.alpha"] = s16.float()
            elif isinstance(m, RMSNorm):
                out[f"{name}.weight"] = m.weight.detach().cpu().to(torch.float16).float()
        return out


def load_vocab_lm_checkpoint(
    path: str, device: str | torch.device = "cpu", for_training: bool = False
) -> TernaryTransformerLM:
    """Load a TernaryTransformerLM from either a packed .tlm file OR a PyTorch .pt training checkpoint."""
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic in (MAGIC_TLM, b"TLM2"):
        return TernaryTransformerLM.load_tlm(path, device=device, for_training=for_training)
    ck = torch.load(path, map_location="cpu")
    cfg = TernaryTransformerConfig.from_dict(ck["config"])
    sd = ck["model"] if "model" in ck else ck
    model = TernaryTransformerLM(cfg)
    model.load_state_dict(sd, strict=True)
    model.is_materialized = False
    model.set_qat(ternary=True, emb_int4=True, tequila_lam=0.0, init_alpha=False)
    model.to(device)
    if not for_training:
        model.eval()
    model.clear_cache()
    return model


def load_lm(path: str, device: str | torch.device = "cpu"):
    """Auto-detect .nglm (Option A) or .tlm (Option B) and load."""
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic == MAGIC_NGLM:
        return NgramLM.load(path)
    if magic in (MAGIC_TLM, b"TLM2"):
        return TernaryTransformerLM.load_tlm(path, device=device)
    raise ValueError(f"Unrecognized LM file magic {magic!r} in {path}")
