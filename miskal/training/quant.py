"""Mixed-bit quantization for loopctc_v2 (QAT fake-quant + code extraction shared with export_v2).

Policy (param_kind), by parameter name / shape:
  big   = the big block matmuls (attn.qkv / attn.out / ff*.w12 / ff*.w3 / conv.pw1 / conv.pw2): cfg.quant_big
          ternary {-1,0,+1} with fp16 absmean scale per group (cfg.ternary_group = 64 flattened, or 0 = per output row)
          int3 in [-3,3] g64 (absmax/3), or int4 [-7,7] g64 (absmax/7)
  int4  = every other matrix with ndim >= 2 and numel >= 4096 (conv stem, CTC head, predictor embedding, joint layers): int4 [-7,7] g64
  fp16  = everything else (norms, biases, depthwise kernels, attention gate, FiLM, loop_emb, fb_scale, small convs)
QAT stages: set_qat(big=..., int4=...) flips fake-quant for each class independently; activation only changes forward
(functional_call with a fake-quant parameter dict), never parameters / optimizer state.
Scales are rounded to fp16 BEFORE quantizing, so the exported codes x fp16 scales reproduce the fake-quant weights bit-exactly.
"""

from __future__ import annotations


import torch
from torch import nn

GROUP_SIZE = 64
QUANT_MIN_NUMEL = 4096
BIG_SUFFIXES = (
    "attn.qkv.weight",
    "attn.out.weight",
    "ff1.w12.weight",
    "ff1.w3.weight",
    "ff2.w12.weight",
    "ff2.w3.weight",
    "conv.pw1.weight",
    "conv.pw2.weight",
)
FP16_FORCED = (".conv.dw.weight", "attn.gate.weight", "core_film", "loop_emb", "fb_scale")


def param_kind(name: str, p: torch.Tensor) -> str:
    if name.startswith("kd_proj."):
        return "kd"  # teacher-KD heads: train only, never quantized / exported / counted in the size
    if name.startswith("vocab_lm."):
        return (
            "lm"  # internal factorized TernaryTransformerLM: handles its own BitNet-b1.58 QAT & TLM1 packing
        )
    if name.endswith(BIG_SUFFIXES) and p.ndim == 2:
        return "big"
    if p.ndim >= 2 and p.numel() >= QUANT_MIN_NUMEL and not any(f in name for f in FP16_FORCED):
        return "int4"
    return "fp16"


def kind_format(kind: str, cfg, name: str = "") -> tuple[str, int]:
    """-> (format name, group size; 0 = per output row). Formats: ternary | int3 | int4 (big matmuls: ffn / attn+conv-pw may differ)."""
    if kind == "big":
        q = (cfg.quant_ffn if ".ff" in name else cfg.quant_attn) or cfg.quant_big
        return q, (cfg.ternary_group if q in ("ternary", "int3") else GROUP_SIZE)
    return "int4", GROUP_SIZE


_QMAX = {"int4": 7, "int3": 3, "ternary": 1}
_ALPHABET = {"int4": 15, "int3": 7, "ternary": 3}  # symbols = q + qmax


def int3_c_of(cfg, fmt: str) -> float:
    return float(getattr(cfg, "int3_scale", 0.0) or 0.0) if fmt == "int3" else 0.0


def quantize(
    w: torch.Tensor, fmt: str, group: int, int3_c: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """-> (w_hat fp32 same shape as w, codes int8 flat (q in [-qmax, qmax], unpadded), scales fp16 (n_groups,)). Deterministic, exact."""
    x = w.detach().float()
    n = x.numel()
    if group == 0:  # per output row
        g = x.reshape(x.shape[0], -1)
    else:
        flat = x.reshape(-1)
        pad = (group - n % group) % group
        if pad:
            flat = torch.cat([flat, flat.new_zeros(pad)])
        g = flat.view(-1, group)
    qmax = _QMAX[fmt]
    if fmt == "ternary":
        s16 = g.abs().mean(dim=-1, keepdim=True).to(torch.float16)
    elif fmt == "int3" and int3_c > 0:
        s16 = (int3_c * g.pow(2).mean(dim=-1, keepdim=True).sqrt()).to(torch.float16)
    else:
        s16 = (g.abs().amax(dim=-1, keepdim=True) / qmax).to(torch.float16)
    s = s16.float()
    ok = s > 0
    q = torch.clamp(torch.round(g / torch.where(ok, s, torch.ones_like(s))), -qmax, qmax)
    q = torch.where(ok, q, torch.zeros_like(q))
    w_hat = (q * s).reshape(-1)[:n].reshape(w.shape)
    return w_hat, q.to(torch.int8).reshape(-1)[:n], s16.squeeze(-1)


def fake_quant(w: torch.Tensor, fmt: str, group: int, int3_c: float = 0.0) -> torch.Tensor:
    """STE: forward = quantized weight, backward = identity."""
    w_hat = quantize(w, fmt, group, int3_c)[0].to(w.dtype)
    return w + (w_hat - w).detach()


def fake_quant_state(
    model: nn.Module, big: bool = True, int4: bool = True, group_size: int = GROUP_SIZE
) -> dict[str, torch.Tensor]:
    """Parameter+buffer dict for torch.func.functional_call with STE fake-quant on the selected classes."""
    cfg = model.cfg
    state: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        k = param_kind(name, p)
        if k == "big" and big:
            fmt, g = kind_format(k, cfg, name)
            state[name] = fake_quant(p, fmt, g, int3_c_of(cfg, fmt))
        elif k == "int4" and int4:
            state[name] = fake_quant(p, "int4", group_size)
        else:
            state[name] = p
    for name, b in model.named_buffers():
        state[name] = b
    return state


class _STE(torch.autograd.Function):
    """Returns the (cached, constant) quantized weight; the gradient goes straight to the fp32 master weight (same STE as fake_quant)."""

    @staticmethod
    def forward(ctx, w, w_hat):
        ctx.dt = w.dtype
        return w_hat.view_as(w_hat)

    @staticmethod
    def backward(ctx, g):
        return g.to(ctx.dt), None


_BF16_OK = (".weight",)


def fake_quant_state_cached(
    model: nn.Module, big: bool = True, int4: bool = True, group_size: int = GROUP_SIZE, bf16: bool = True
) -> dict[str, torch.Tensor]:
    """--fast qat_cache: quantize once per optimizer update (model.qat_new_update() after every opt.step) instead of once per micro-batch, and, when bf16,
    hand the matmul weights to autocast already in bf16 (autocast cannot cache the cast of a non-leaf, so the plain path re-casts every weight at every use,
    6 loops x 2 core blocks). Pre-cast only tensors consumed by F.linear / F.conv under autocast (block matmuls, CTC head, stem); the RNN-T tensors stay fp32
    (embedding lookup + fp32 grad accumulation across chunks)."""
    cfg = model.cfg
    cache = model.__dict__.get("_qat_cache")
    key = (big, int4, group_size, bf16)
    if cache is None or cache[0] != key:
        w_hats = {}
        with torch.no_grad():
            for name, p in model.named_parameters():
                k = param_kind(name, p)
                if k == "big" and big:
                    fmt, g = kind_format(k, cfg, name)
                elif k == "int4" and int4:
                    fmt, g = "int4", group_size
                else:
                    continue
                w = quantize(p, fmt, g, int3_c_of(cfg, fmt))[0].to(p.dtype)
                if bf16 and (k == "big" or name.startswith(("head", "stem"))):
                    w = w.to(torch.bfloat16)
                w_hats[name] = w
        model.__dict__["_qat_cache"] = cache = (key, w_hats)
    state: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        state[name] = _STE.apply(p, cache[1][name]) if name in cache[1] else p
    for name, b in model.named_buffers():
        state[name] = b
    return state


def quantized_weights(model: nn.Module, group_size: int = GROUP_SIZE) -> dict[str, torch.Tensor]:
    """Reference (fp32) weights after full quantization, small tensors rounded to fp16: what export_v2 must decode bit-exactly."""
    cfg = model.cfg
    out = {}
    for name, p in model.named_parameters():
        k = param_kind(name, p)
        if k in ("kd", "lm"):
            continue
        if k == "fp16":
            out[name] = p.detach().cpu().to(torch.float16).float()
        else:
            fmt, g = kind_format(k, cfg, name)
            out[name] = quantize(p.detach().cpu(), fmt, g if k == "big" else group_size, int3_c_of(cfg, fmt))[
                0
            ]
    if getattr(cfg, "factorized_lm", False) and hasattr(model, "vocab_lm"):
        for k_lm, v_lm in model.vocab_lm.quantized_state_dict().items():
            out[f"vocab_lm.{k_lm}"] = v_lm
    return out
