"""Looped Conformer for speech recognition.
The English model uses a 1024-piece vocabulary and a joint RNN-T and CTC objective.
  log-mel (balbal front end) -> causal 8x conv stem (80 ms frames) -> prelude (unique blocks) -> e
  h_0 = e;  h_i = Core(h_{i-1} + e + loop_emb[i])  for i = 1..L   (Core = a few unique blocks, the SAME weights every loop)
  logits_i = Head(Coda(h_i))                                          (coda + CTC head shared by every loop)
Training samples L per update (same L on every rank: drawn from the update counter) and supervises the last loop plus one random earlier
loop (deep supervision), so any loop count is a valid exit at inference: more loops = more compute = (hopefully) better accuracy.
Blocks = diffctc_v1 Conformer blocks (macaron SwiGLU, RMSNorm, RoPE + QK-norm attention with a sigmoid head gate, depthwise conv);
the conv here is centred (offline model) unless conv_causal.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, fields

import torch
from torch import nn
from torch.nn import functional as F

from . import fastflags
from .encoder import SelfAttention, Stem8x
from .layers import LogMel, SwiGLU, lengths_to_valid, rope_tables


@dataclass
class LoopCTCConfig:
    sample_rate: int = 16000
    n_mels: int = 80
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    preemph: float = 0.97
    log_zero_guard: float = 2.0**-24
    stft_causal: bool = False

    vocab_size: int = 2048
    d_model: int = 320
    n_heads: int = 5
    ff_mult: float = 8 / 3
    macaron: bool = True  # True = macaron double SwiGLU (v0 default); False = single SwiGLU after Attn+Conv
    conv_kernel: int = 15
    conv_causal: bool = False
    stem_channels: int = 128
    stem_downsample: int = 3  # 80 ms frames (2 = 40 ms frames; pair with prelude_down_after > 0)
    n_prelude: int = 2
    prelude_down_after: int = (
        0  # 0 = off; k > 0 = apply Down2 after prelude block k-1 (multi-rate prelude -> 80 ms core)
    )
    n_core: int = 2
    n_coda: int = 1
    head_rank: int = 0  # 0 = full Linear(d, V+1); >0 = low-rank bottleneck Linear(d, r) -> Linear(r, V+1)
    loops_min: int = 2
    loops_max: int = 8
    loops_eval: int = 6
    state_norm: bool = (
        False  # RMSNorm on the carried state before each loop (Huginn-style): h = norm(h) + e + loop_emb[i]
    )
    post_norm: bool = True  # True = Post-RMSNorm n5 at end of every Block (v0 default); False = Pre-Norm blocks (pair with state_norm=True)
    clean_loop0: bool = False  # True = loop 0 receives e + loop_emb[0] (not 2*e) and masks pad_l before core
    loop_emb_std: float = 0.0  # init std for loop_emb (0.0 = zeros, v0 default)
    loop_film: bool = False  # True = per-loop, per-core-block sublayer AdaRMSNorm FiLM modulation (zero-init)
    ctc_feedback: bool = (
        False  # True = tied CTC-posterior self-conditioning fed across loops (zero-init scale)
    )
    ctc_fb_aux_weight: float = (
        0.0  # aux CTC loss weight on pre-coda feedback logits during training (used in train.py)
    )
    core_rate: int = (
        1  # 1 = flat loop at 80 ms; 2 = U-Net: loop at 160 ms, upsample + skip to 80 ms before the coda
    )
    up_init: str = "zero"  # core_rate=2 up_proj weight init: 'zero' (v0 default) or 'kaiming'
    deep_sup_weight: float = 0.5  # weight of the extra (earlier-loop) CTC loss
    rope_theta: float = 10000.0
    dropout: float = 0.1
    gated_attn: bool = True
    spec_time_masks: int = 10
    spec_freq_masks: int = 2
    # --- v2 ---
    quant_big: str = "ternary"  # low-bit format of the big block matmuls (attn qkv/out, ff w12/w3, conv pw1/pw2): ternary | int3 | int4
    quant_ffn: str = (
        ""  # '' = quant_big; else format of the SwiGLU matmuls (hybrid: quant_ffn=ternary, quant_attn=int3)
    )
    quant_attn: str = ""  # '' = quant_big; else format of attn qkv/out + conv pw1/pw2
    int3_scale: float = 0.0  # int3 scale: 0 = absmax/3 (old behaviour); >0 = per-group/row scale c x RMS
    ternary_group: int = 0  # scale group of ternary/int3 (flattened); 0 = one fp16 scale per output row (Neon review: 0.08 MB vs 0.62 MB at g64)
    rnnt: bool = False  # hybrid CTC + RNN-T (stateless predictor, tanh joint, blank = last index)
    lambda_ctc: float = 0.3  # weight of the CTC terms (last + deep-sup) when rnnt is on: total = rnnt + 0.3 ctc + 0.15 ctc_extra + ctc_fb_aux_weight ctc_fb
    pred_dim: int = 256
    joint_dim: int = 256
    rnnt_chunk_elems: float = 1.5e8  # max B*T*(U+1)*(V+1) per checkpointed joint/loss chunk
    spec_mask_mean: bool = False  # True = fill SpecAugment masks with per-utterance valid mean instead of 0.0 (unnormalized LogMel mean ~ -12)
    # --- factorized transducer with internal TernaryTransformerLM (default off = bit-identical legacy behaviour) ---
    factorized_lm: bool = False  # True = host TernaryTransformerLM inside Transducer vocab branch (blank branch = existing stateless pred+joint)
    lm_config: dict | None = None  # TernaryTransformerConfig dict when factorized_lm=True
    lm_beta_init: float = 0.4  # initial value of learnable scalar lm_beta on vocab branch

    @property
    def blank(self) -> int:
        return self.vocab_size

    @classmethod
    def from_dict(cls, d: dict) -> "LoopCTCConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def to_dict(self) -> dict:
        return asdict(self)


class ConvModule(nn.Module):
    def __init__(self, d: int, k: int, causal: bool):
        super().__init__()
        self.k, self.causal = k, causal
        self.pw1 = nn.Linear(d, 2 * d, bias=False)
        self.dw = nn.Conv1d(d, d, k, groups=d)
        self.norm = nn.RMSNorm(d, eps=1e-6)
        self.pw2 = nn.Linear(d, d, bias=False)

    def forward(self, x, pad):
        x = F.glu(self.pw1(x), dim=-1).masked_fill(pad[..., None], 0.0).transpose(1, 2)
        x = F.pad(x, (self.k - 1, 0) if self.causal else ((self.k - 1) // 2, self.k // 2))
        return self.pw2(F.silu(self.norm(self.dw(x).transpose(1, 2))))


class Block(nn.Module):
    def __init__(self, cfg: LoopCTCConfig):
        super().__init__()
        d = cfg.d_model
        self.macaron = cfg.macaron
        if self.macaron:
            self.n1, self.ff1 = nn.RMSNorm(d, eps=1e-6), SwiGLU(d, cfg.ff_mult, cfg.dropout)
        self.n2, self.attn = (
            nn.RMSNorm(d, eps=1e-6),
            SelfAttention(d, cfg.n_heads, cfg.gated_attn, cfg.dropout),
        )
        self.n3, self.conv = nn.RMSNorm(d, eps=1e-6), ConvModule(d, cfg.conv_kernel, cfg.conv_causal)
        self.n4, self.ff2 = nn.RMSNorm(d, eps=1e-6), SwiGLU(d, cfg.ff_mult, cfg.dropout)
        self.n5 = nn.RMSNorm(d, eps=1e-6) if cfg.post_norm else nn.Identity()
        self.drop = nn.Dropout(cfg.dropout)

    @staticmethod
    def _mod(
        norm: nn.Module, x: torch.Tensor, s: torch.Tensor | None, b: torch.Tensor | None
    ) -> torch.Tensor:
        y = norm(x)
        if s is not None:
            y = torch.addcmul(b, y, s)
        return y

    def forward(self, x, cos, sin, attn_mask, pad, film: tuple[torch.Tensor, torch.Tensor] | None = None):
        fs, fb = (None, None) if film is None else film
        if self.macaron:
            x = x + 0.5 * self.drop(
                self.ff1(self._mod(self.n1, x, None if fs is None else fs[0], None if fb is None else fb[0]))
            )
            x = x + self.drop(
                self.attn(
                    self._mod(self.n2, x, None if fs is None else fs[1], None if fb is None else fb[1]),
                    cos,
                    sin,
                    attn_mask,
                )
            )
            x = x + self.drop(
                self.conv(
                    self._mod(self.n3, x, None if fs is None else fs[2], None if fb is None else fb[2]), pad
                )
            )
            x = x + 0.5 * self.drop(
                self.ff2(self._mod(self.n4, x, None if fs is None else fs[3], None if fb is None else fb[3]))
            )
        else:
            x = x + self.drop(
                self.attn(
                    self._mod(self.n2, x, None if fs is None else fs[0], None if fb is None else fb[0]),
                    cos,
                    sin,
                    attn_mask,
                )
            )
            x = x + self.drop(
                self.conv(
                    self._mod(self.n3, x, None if fs is None else fs[1], None if fb is None else fb[1]), pad
                )
            )
            x = x + self.drop(
                self.ff2(self._mod(self.n4, x, None if fs is None else fs[2], None if fb is None else fb[2]))
            )
        return self.n5(x)


def spec_augment(
    feats,
    lengths,
    rng: random.Random,
    freq_masks=2,
    freq_width=27,
    time_masks=10,
    time_width=0.05,
    mask_mean: bool = False,
):
    """Same random draws as the per-sample loop version, applied with one vectorised where() (no per-sample GPU syncs/launches)."""
    B, Fm, T = feats.shape
    ns = [int(x) for x in lengths.tolist()]  # one device->host copy
    if fastflags.on(
        "specaug_lists"
    ):  # same draws in the same order; python lists -> ONE tensor each instead of 4*B*k item assignments
        F0, FW, T0, TW = [], [], [], []
        for n in ns:
            r0, r1 = [], []
            for k in range(freq_masks):
                w = rng.randint(0, freq_width)
                r0.append(rng.randint(0, max(0, Fm - w)))
                r1.append(w)
            F0.append(r0 or [0])
            FW.append(r1 or [0])
            tw = max(1, int(time_width * n))
            r0, r1 = [], []
            for k in range(time_masks):
                w = rng.randint(0, tw)
                r0.append(rng.randint(0, max(0, n - w)))
                r1.append(w)
            T0.append(r0 or [0])
            TW.append(r1 or [0])
        f0s, fw, t0s, tw_ = (torch.tensor(x, dtype=torch.float32) for x in (F0, FW, T0, TW))
    else:
        f0s = torch.zeros(B, max(freq_masks, 1))
        fw = torch.zeros(B, max(freq_masks, 1))
        t0s = torch.zeros(B, max(time_masks, 1))
        tw_ = torch.zeros(B, max(time_masks, 1))
        for b, n in enumerate(ns):
            for k in range(freq_masks):
                w = rng.randint(0, freq_width)
                f0s[b, k] = rng.randint(0, max(0, Fm - w))
                fw[b, k] = w
            tw = max(1, int(time_width * n))
            for k in range(time_masks):
                w = rng.randint(0, tw)
                t0s[b, k] = rng.randint(0, max(0, n - w))
                tw_[b, k] = w
    dev = feats.device
    f0s, fw, t0s, tw_ = f0s.to(dev), fw.to(dev), t0s.to(dev), tw_.to(dev)
    nt = torch.tensor(ns, device=dev)
    fr = torch.arange(Fm, device=dev)[None, None, :]
    tr = torch.arange(T, device=dev)[None, None, :]
    mf = ((fr >= f0s[..., None]) & (fr < (f0s + fw)[..., None])).any(1)  # (B, Fm)
    mt = ((tr >= t0s[..., None]) & (tr < (t0s + tw_)[..., None])).any(1)  # (B, T)
    valid = torch.arange(T, device=dev)[None] < nt[:, None]  # (B, T)
    mask = (mf[:, :, None] & valid[:, None, :]) | mt[:, None, :]
    if mask_mean:
        fill = (feats * valid[:, None, :]).sum((1, 2)) / (
            Fm * nt.clamp(min=1)
        )  # per-utterance mean over valid frames
        fill = torch.where(nt > 0, fill, torch.zeros_like(fill))[:, None, None].to(feats.dtype)
    else:
        fill = 0.0
    return torch.where(mask, fill, feats)


class Down2(nn.Module):
    """Zipformer SimpleDownsample-style: learned softmax-weighted average of each frame pair (odd tail repeats the last frame)."""

    def __init__(self, d: int):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(2))

    def forward(self, x, pad):
        B, T, D = x.shape
        if T % 2:
            x = torch.cat([x, x[:, -1:]], 1)
            pad = torch.cat([pad, pad[:, -1:]], 1)
        w = torch.softmax(self.w, 0).to(x.dtype)
        y = x.view(B, -1, 2, D)
        y = w[0] * y[:, :, 0] + w[1] * y[:, :, 1]
        pad2 = pad.view(B, -1, 2).all(-1)  # valid if either source frame is valid
        return y, pad2


class Transducer(nn.Module):
    """Stateless predictor (embedding + context-2 grouped Conv1d, icefall style) + tanh joint. Index V (= blank) doubles as the start-of-sequence token."""

    def __init__(self, d: int, V: int, E: int, J: int):
        super().__init__()
        self.V = V
        self.emb = nn.Embedding(V + 1, E)
        self.conv = nn.Conv1d(E, E, 2, groups=E // 4)
        self.pred_proj = nn.Linear(E, J)
        self.enc_proj = nn.Linear(d, J)
        self.out = nn.Linear(J, V + 1)

    def weights(self):
        return (
            self.emb.weight,
            self.conv.weight,
            self.conv.bias,
            self.pred_proj.weight,
            self.pred_proj.bias,
            self.enc_proj.weight,
            self.enc_proj.bias,
            self.out.weight,
            self.out.bias,
        )


def t_pred(W, ctx):
    """ctx (..., 2) long = (y_{u-2}, y_{u-1}) -> pred_proj(relu(conv(emb))) (..., J)."""
    emb, cw, cb, pw, pb = W[:5]
    e = F.embedding(ctx, emb)  # (..., 2, E)
    shp = ctx.shape[:-1]
    g = F.relu(
        F.conv1d(e.reshape(-1, 2, e.shape[-1]).transpose(1, 2), cw, cb, groups=cw.shape[0] // cw.shape[1])
    ).squeeze(-1)
    return F.linear(g, pw, pb).reshape(*shp, -1)


def t_enc(W, enc):
    return F.linear(enc, W[5], W[6])


def t_joint(W, ep, pp):
    return F.linear(torch.tanh(ep + pp), W[7], W[8])


def _rnnt_chunk(enc, enc_len, tgt, tgt_len, *W, V: int):
    """Per-utterance RNN-T NLL (summed over the utterance; normalised per token by the caller) for one chunk. enc (b, T, d) (T = max len in chunk), tgt (b, U) padded (U = max len)."""
    import torchaudio

    b, U = tgt.shape
    padded = torch.cat([tgt.new_full((b, 2), V), tgt], 1)
    ctx = torch.stack([padded[:, : U + 1], padded[:, 1 : U + 2]], -1)  # (b, U+1, 2)
    pp = t_pred(W, ctx)  # (b, U+1, J)
    ep = t_enc(W, enc)  # (b, T, J)
    # torchaudio's CUDA kernel is broken for zero-length targets (random loss, inf gradients; checked 2026-12-12 on torch/torchaudio 2.7.1),
    # so empty-transcript rows get their exact loss directly: the all-blank path, -sum_t log p(blank | t, start context).
    loss = torch.zeros(b, dtype=torch.float32, device=enc.device)
    ne = tgt_len > 0
    idx = ne.nonzero().squeeze(1)
    idx0 = (~ne).nonzero().squeeze(1)
    if idx.numel():
        el, tl = enc_len[idx], tgt_len[idx]
        Tn, Un = int(el.max()), int(tl.max())  # torchaudio needs max lengths == tensor dims
        logits = t_joint(W, ep[idx, :Tn][:, :, None, :], pp[idx, : Un + 1][:, None, :, :]).float()
        l = torchaudio.functional.rnnt_loss(
            logits, tgt[idx, :Un].int(), el.int(), tl.int(), blank=V, reduction="none", fused_log_softmax=True
        )
        loss = loss.index_put((idx,), l)
    if idx0.numel():
        lp = t_joint(W, ep[idx0], pp[idx0][:, :1, :]).float().log_softmax(-1)[..., V]  # (k, T)
        m = (torch.arange(lp.shape[1], device=enc.device)[None, :] < enc_len[idx0][:, None]).float()
        loss = loss.index_put((idx0,), -(lp * m).sum(1))
    return loss


def _rnnt_chunk_fast(enc, el, tgt, tl, nz, z, Tn, Un, *W, V: int):
    """Same maths as _rnnt_chunk, but every shape/index decision comes from CPU-known values (no .nonzero()/int(max) syncs, no per-row copies).
    nz / z = device index tensors of the non-empty / empty rows, or None when ALL rows are non-empty (plain slices, no gather); Tn, Un python ints."""
    import torchaudio

    b, U = tgt.shape
    padded = torch.cat([tgt.new_full((b, 2), V), tgt], 1)
    ctx = torch.stack([padded[:, : U + 1], padded[:, 1 : U + 2]], -1)
    pp = t_pred(W, ctx)
    ep = t_enc(W, enc)
    if nz is None:
        logits = t_joint(W, ep[:, :Tn][:, :, None, :], pp[:, : Un + 1][:, None, :, :]).float()
        return torchaudio.functional.rnnt_loss(
            logits, tgt[:, :Un].int(), el.int(), tl.int(), blank=V, reduction="none", fused_log_softmax=True
        )
    loss = torch.zeros(b, dtype=torch.float32, device=enc.device)
    if Tn > 0:
        logits = t_joint(W, ep[nz, :Tn][:, :, None, :], pp[nz, : Un + 1][:, None, :, :]).float()
        l = torchaudio.functional.rnnt_loss(
            logits,
            tgt[nz, :Un].int(),
            el[nz].int(),
            tl[nz].int(),
            blank=V,
            reduction="none",
            fused_log_softmax=True,
        )
        loss = loss.index_put((nz,), l)
    if z is not None:
        lp = t_joint(W, ep[z], pp[z][:, :1, :]).float().log_softmax(-1)[..., V]
        m = (torch.arange(lp.shape[1], device=enc.device)[None, :] < el[z][:, None]).float()
        loss = loss.index_put((z,), -(lp * m).sum(1))
    return loss


class _FusedRNNT(torch.autograd.Function):
    """Sum of per-utterance RNN-T NLL over chunks; d(loss)/d(enc, W) computed chunk by chunk inside forward and stored
    (size of enc + W only), so no chunk's joint/logit/gradient buffers outlive that chunk. DDP-safe: gradients reach the
    parameters through the normal graph in backward()."""

    @staticmethod
    def forward(ctx, enc, n80, plan, V, *W):
        g_enc = torch.zeros_like(enc)
        g_W = [torch.zeros_like(w) for w in W]
        Wd = [w.detach().requires_grad_(True) for w in W]
        total = torch.zeros((), dtype=torch.float32, device=enc.device)
        with torch.enable_grad():
            for i, j, tmax, umax, tk in plan:
                if isinstance(tk, dict):  # fast plan: tensors built once per batch from CPU lengths
                    ec = enc[i:j, :tmax].detach().requires_grad_(True)
                    l = _rnnt_chunk_fast(
                        ec, tk["el"], tk["tgt"], tk["tl"], tk["nz"], tk["z"], tk["Tn"], tk["Un"], *Wd, V=V
                    ).sum()
                else:
                    tgt = torch.zeros(j - i, umax, dtype=torch.long, device=enc.device)
                    for r, t in enumerate(tk):
                        if t:
                            tgt[r, : len(t)] = torch.tensor(t, device=enc.device)
                    tl = torch.tensor([len(t) for t in tk], device=enc.device)
                    el = n80[i:j].clamp(min=1, max=tmax)
                    ec = enc[i:j, :tmax].detach().requires_grad_(True)
                    l = _rnnt_chunk(ec, el, tgt, tl, *Wd, V=V).sum()
                gs = torch.autograd.grad(l, [ec] + Wd, allow_unused=True)
                g_enc[i:j, :tmax] += gs[0]
                for gw, g in zip(g_W, gs[1:]):
                    if g is not None:
                        gw += g
                total = total + l.detach().float()
                del l, gs, ec
        ctx.save_for_backward(g_enc, *g_W)
        return total

    @staticmethod
    def backward(ctx, go):
        g_enc, *g_W = ctx.saved_tensors
        return (g_enc * go.to(g_enc.dtype), None, None, None, *[g * go.to(g.dtype) for g in g_W])


def _rnnt_chunk_fac(enc, enc_len, tgt, tgt_len, lm_lp, lm_beta, *W, V: int):
    """Factorized transducer chunk RNN-T NLL: z_vocab(t,u,v) = z_am(t,u,v) + lm_beta * lm_lp(u,v), z_blank unchanged.
    lm_lp: (b, U+1, V) float32 log P_LM(v | y_<u) computed ONCE per utterance."""
    import torchaudio

    b, U = tgt.shape
    padded = torch.cat([tgt.new_full((b, 2), V), tgt], 1)
    ctx = torch.stack([padded[:, : U + 1], padded[:, 1 : U + 2]], -1)
    pp = t_pred(W, ctx)
    ep = t_enc(W, enc)
    loss = torch.zeros(b, dtype=torch.float32, device=enc.device)
    ne = tgt_len > 0
    idx = ne.nonzero().squeeze(1)
    idx0 = (~ne).nonzero().squeeze(1)
    if idx.numel():
        el, tl = enc_len[idx], tgt_len[idx]
        Tn, Un = int(el.max()), int(tl.max())
        lm_bias = F.pad((lm_beta.float() * lm_lp[idx, : Un + 1].float())[:, None, :, :], (0, 1))
        logits = t_joint(W, ep[idx, :Tn][:, :, None, :], pp[idx, : Un + 1][:, None, :, :]).float() + lm_bias
        l = torchaudio.functional.rnnt_loss(
            logits, tgt[idx, :Un].int(), el.int(), tl.int(), blank=V, reduction="none", fused_log_softmax=True
        )
        loss = loss.index_put((idx,), l)
    if idx0.numel():
        lm_bias0 = F.pad((lm_beta.float() * lm_lp[idx0, :1].float()), (0, 1))
        lp = (t_joint(W, ep[idx0], pp[idx0][:, :1, :]).float() + lm_bias0).log_softmax(-1)[..., V]
        m = (torch.arange(lp.shape[1], device=enc.device)[None, :] < enc_len[idx0][:, None]).float()
        loss = loss.index_put((idx0,), -(lp * m).sum(1))
    return loss


def _rnnt_chunk_fast_fac(enc, el, tgt, tl, nz, z, Tn, Un, lm_lp, lm_beta, *W, V: int):
    """Fast-plan factorized transducer chunk RNN-T NLL (zero CPU syncs)."""
    import torchaudio

    b, U = tgt.shape
    padded = torch.cat([tgt.new_full((b, 2), V), tgt], 1)
    ctx = torch.stack([padded[:, : U + 1], padded[:, 1 : U + 2]], -1)
    pp = t_pred(W, ctx)
    ep = t_enc(W, enc)
    if nz is None:
        lm_bias = F.pad((lm_beta.float() * lm_lp[:, : Un + 1].float())[:, None, :, :], (0, 1))
        logits = t_joint(W, ep[:, :Tn][:, :, None, :], pp[:, : Un + 1][:, None, :, :]).float() + lm_bias
        return torchaudio.functional.rnnt_loss(
            logits, tgt[:, :Un].int(), el.int(), tl.int(), blank=V, reduction="none", fused_log_softmax=True
        )
    loss = torch.zeros(b, dtype=torch.float32, device=enc.device)
    if Tn > 0:
        lm_bias = F.pad((lm_beta.float() * lm_lp[nz, : Un + 1].float())[:, None, :, :], (0, 1))
        logits = t_joint(W, ep[nz, :Tn][:, :, None, :], pp[nz, : Un + 1][:, None, :, :]).float() + lm_bias
        l = torchaudio.functional.rnnt_loss(
            logits,
            tgt[nz, :Un].int(),
            el[nz].int(),
            tl[nz].int(),
            blank=V,
            reduction="none",
            fused_log_softmax=True,
        )
        loss = loss.index_put((nz,), l)
    if z is not None:
        lm_bias0 = F.pad((lm_beta.float() * lm_lp[z, :1].float()), (0, 1))
        lp = (t_joint(W, ep[z], pp[z][:, :1, :]).float() + lm_bias0).log_softmax(-1)[..., V]
        m = (torch.arange(lp.shape[1], device=enc.device)[None, :] < el[z][:, None]).float()
        loss = loss.index_put((z,), -(lp * m).sum(1))
    return loss


class _FusedRNNTFactorized(torch.autograd.Function):
    """Chunk-bounded fused RNN-T loss for factorized transducer: passes gradients back to enc, lm_lp (if unfrozen), lm_beta, and W."""

    @staticmethod
    def forward(ctx, enc, n80, plan, V, lm_lp, lm_beta, *W):
        g_enc = torch.zeros_like(enc)
        need_lm = lm_lp.requires_grad
        need_beta = lm_beta.requires_grad
        g_lm = torch.zeros_like(lm_lp) if need_lm else None
        g_beta = torch.zeros_like(lm_beta) if need_beta else None
        g_W = [torch.zeros_like(w) for w in W]
        Wd = [w.detach().requires_grad_(True) for w in W]
        bd = lm_beta.detach().requires_grad_(need_beta)
        total = torch.zeros((), dtype=torch.float32, device=enc.device)
        with torch.enable_grad():
            for i, j, tmax, umax, tk in plan:
                ec = enc[i:j, :tmax].detach().requires_grad_(True)
                lmc = lm_lp[i:j, : umax + 1].detach().requires_grad_(need_lm)
                if isinstance(tk, dict):
                    l = _rnnt_chunk_fast_fac(
                        ec,
                        tk["el"],
                        tk["tgt"],
                        tk["tl"],
                        tk["nz"],
                        tk["z"],
                        tk["Tn"],
                        tk["Un"],
                        lmc,
                        bd,
                        *Wd,
                        V=V,
                    ).sum()
                else:
                    tgt = torch.zeros(j - i, umax, dtype=torch.long, device=enc.device)
                    for r, t in enumerate(tk):
                        if t:
                            tgt[r, : len(t)] = torch.tensor(t, device=enc.device)
                    tl = torch.tensor([len(t) for t in tk], device=enc.device)
                    el = n80[i:j].clamp(min=1, max=tmax)
                    l = _rnnt_chunk_fac(ec, el, tgt, tl, lmc, bd, *Wd, V=V).sum()
                req = [ec]
                idx_lm = idx_beta = -1
                if need_lm:
                    idx_lm = len(req)
                    req.append(lmc)
                if need_beta:
                    idx_beta = len(req)
                    req.append(bd)
                idx_w0 = len(req)
                req.extend(Wd)
                gs = torch.autograd.grad(l, req, allow_unused=True)
                if gs[0] is not None:
                    g_enc[i:j, :tmax] += gs[0]
                if idx_lm >= 0 and gs[idx_lm] is not None:
                    g_lm[i:j, : umax + 1] += gs[idx_lm]
                if idx_beta >= 0 and gs[idx_beta] is not None:
                    g_beta += gs[idx_beta]
                for gw, g in zip(g_W, gs[idx_w0:]):
                    if g is not None:
                        gw += g
                total = total + l.detach().float()
                del l, gs, ec, lmc
        ctx.save_for_backward(g_enc, g_lm, g_beta, *g_W)
        return total

    @staticmethod
    def backward(ctx, go):
        g_enc, g_lm, g_beta, *g_W = ctx.saved_tensors
        return (
            g_enc * go.to(g_enc.dtype),
            None,
            None,
            None,
            (None if g_lm is None else g_lm * go.to(g_lm.dtype)),
            (None if g_beta is None else g_beta * go.to(g_beta.dtype)),
            *[g * go.to(g.dtype) for g in g_W],
        )


class LoopCTC(nn.Module):
    def __init__(self, cfg: LoopCTCConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        if cfg.prelude_down_after < 0 or cfg.prelude_down_after > cfg.n_prelude:
            raise ValueError(
                f"prelude_down_after must be in [0, n_prelude={cfg.n_prelude}], got {cfg.prelude_down_after}"
            )
        self.frontend = LogMel(cfg)
        self.stem = Stem8x(cfg)
        self.prelude = nn.ModuleList([Block(cfg) for _ in range(cfg.n_prelude)])
        if cfg.prelude_down_after > 0:
            self.prelude_down = Down2(d)
        self.core = nn.ModuleList([Block(cfg) for _ in range(cfg.n_core)])
        self.coda = nn.ModuleList([Block(cfg) for _ in range(cfg.n_coda)])
        self.loop_emb = nn.Parameter(torch.zeros(cfg.loops_max, d))
        if cfg.loop_emb_std > 0:
            nn.init.normal_(self.loop_emb, std=cfg.loop_emb_std)
        if cfg.loop_film:
            n_sub = 4 if cfg.macaron else 3
            self.core_film = nn.Parameter(torch.zeros(cfg.loops_max, cfg.n_core, n_sub, 2, d))
        if cfg.ctc_feedback:
            self.fb_norm = nn.RMSNorm(d, eps=1e-6, elementwise_affine=False)
            self.fb_scale = nn.Parameter(torch.zeros(d))
        self.skip_norm = None
        if cfg.core_rate == 2:
            self.down = Down2(d)
            self.up_proj = nn.Linear(d, d, bias=False)
            if cfg.up_init == "zero":
                nn.init.zeros_(self.up_proj.weight)
            elif cfg.up_init != "kaiming":
                raise ValueError(f"up_init must be zero or kaiming, got {cfg.up_init}")
            if not cfg.post_norm:
                self.skip_norm = nn.RMSNorm(d, eps=1e-6)
        if cfg.state_norm:
            self.state_norm = nn.RMSNorm(d, eps=1e-6)
        self.head_norm = nn.RMSNorm(d, eps=1e-6)
        if cfg.head_rank > 0:
            self.head_in = nn.Linear(d, cfg.head_rank, bias=False)
            self.head_out = nn.Linear(cfg.head_rank, cfg.vocab_size + 1)
        else:
            self.head = nn.Linear(d, cfg.vocab_size + 1)
        if cfg.rnnt:
            self.rnnt = Transducer(d, cfg.vocab_size, cfg.pred_dim, cfg.joint_dim)
        if cfg.factorized_lm:
            if not cfg.rnnt:
                raise ValueError("factorized_lm=True requires rnnt=True")
            from .lm import TernaryTransformerConfig, TernaryTransformerLM

            lm_d = dict(cfg.lm_config or {})
            lm_d["vocab_size"] = cfg.vocab_size
            self.vocab_lm = TernaryTransformerLM(TernaryTransformerConfig.from_dict(lm_d))
            cfg.lm_config = self.vocab_lm.cfg.to_dict()
            self.lm_beta = nn.Parameter(torch.tensor(float(cfg.lm_beta_init), dtype=torch.float32))
        self.head_dim = d // cfg.n_heads
        self._qat_big = False
        self._qat_int4 = False
        self._qat_group_size = 64
        self.kd_core_taps, self.kd_final_tap, self.kd_pre_coda = (
            (),
            -1,
            False,
        )  # teacher-KD taps; empty = off (add_kd)

    def add_kd(self, core_taps: tuple, final: bool, k: int, pre_coda: bool = False):
        """Teacher feature distillation heads (train only; call AFTER construction so the main weights keep their init). Tap order = teacher tap order:
        core_taps (loop indices a, 1-based, <= loops_min so every sampled L has them) first, then the final state when final (post-coda head_norm(coda(h_L))
        by default, or pre-coda h_L when pre_coda=True so coda stays free for RNN-T/CTC).
        Adds self.kd_proj (ModuleList of Linear(d_model, k)); its params are named kd_proj.* and are skipped by export / size / quant accounting."""
        core_taps = tuple(int(a) for a in core_taps)
        if any(a < 1 or a > self.cfg.loops_min for a in core_taps):
            raise ValueError(f"kd core taps must be in [1, loops_min={self.cfg.loops_min}], got {core_taps}")
        d = self.cfg.d_model
        self.kd_proj = nn.ModuleList([nn.Linear(d, k) for _ in range(len(core_taps) + int(final))])
        self.kd_core_taps, self.kd_final_tap, self.kd_pre_coda = (
            core_taps,
            (len(core_taps) if final else -1),
            bool(pre_coda),
        )

    def kd_state(self) -> dict:
        return {k: v for k, v in self.state_dict().items() if k.startswith("kd_proj.")}

    def model_state(self) -> dict:
        """state_dict without the KD heads (what exports / evals / strict loaders expect)."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("kd_proj.")}

    def qat_new_update(self):
        """--fast qat_cache: drop the per-update quantized-weight cache (call after every optimizer step / weight load)."""
        self.__dict__["_qat_cache"] = None
        if getattr(self.cfg, "factorized_lm", False) and hasattr(self, "vocab_lm"):
            self.vocab_lm.clear_cache()

    def load_vocab_lm(self, path: str, for_training: bool = True):
        """Load weights into self.vocab_lm from a .tlm or .pt checkpoint (requires cfg.factorized_lm=True)."""
        if not self.cfg.factorized_lm or not hasattr(self, "vocab_lm"):
            raise ValueError("load_vocab_lm requires cfg.factorized_lm=True")
        from .lm import load_vocab_lm_checkpoint

        dev = self.rnnt.enc_proj.weight.device
        src = load_vocab_lm_checkpoint(path, device=dev, for_training=for_training)
        if src.cfg.to_dict() != self.vocab_lm.cfg.to_dict():
            self.vocab_lm = src
            self.cfg.lm_config = src.cfg.to_dict()
        else:
            self.vocab_lm.load_state_dict(src.state_dict(), strict=True)
            self.vocab_lm.is_materialized = src.is_materialized
            self.vocab_lm.emb_qat_enabled = src.emb_qat_enabled
            for dst_m, src_m in zip(self.vocab_lm.modules(), src.modules()):
                if hasattr(dst_m, "qat_enabled") and hasattr(src_m, "qat_enabled"):
                    dst_m.is_materialized = src_m.is_materialized
                    dst_m.qat_enabled = src_m.qat_enabled
                    dst_m.tequila_lam = src_m.tequila_lam
        self.vocab_lm.clear_cache()
        self.qat_new_update()
        return self.vocab_lm

    def set_qat(self, big: bool = False, int4: bool = False, group_size: int = 64):
        """Stage flags only (no parameter / optimizer-state mutation): big = low-bit big matmuls (ternary/int3), int4 = int4 g64 on the sensitive tensors."""
        self._qat_big, self._qat_int4, self._qat_group_size = bool(big), bool(int4), group_size

    def _project_logits(self, z: torch.Tensor) -> torch.Tensor:
        if self.cfg.head_rank > 0:
            return self.head_out(self.head_in(z))
        return self.head(z)

    def _feedback_embed(self, probs: torch.Tensor) -> torch.Tensor:
        if self.cfg.head_rank > 0:
            return F.linear(F.linear(probs, self.head_out.weight.t()), self.head_in.weight.t())
        return F.linear(probs, self.head.weight.t())

    def n_params(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("kd_proj."))

    def _ctx(self, x, lengths):
        T = x.shape[1]
        valid = lengths_to_valid(lengths, T)
        pad = ~valid
        cos, sin = rope_tables(torch.arange(T, device=x.device), self.head_dim, self.cfg.rope_theta)
        mask = (
            (valid[:, None, None, :] | pad[:, None, :, None])
            if fastflags.on("ctx_nosync")
            else (None if bool(valid.all()) else (valid[:, None, None, :] | pad[:, None, :, None]))
        )
        return cos[None, None], sin[None, None], mask, pad

    def features(self, wave, wave_lengths, rng: random.Random | None = None):
        feats, flen = self.frontend(wave, wave_lengths)
        if rng is not None and self.training:
            feats = spec_augment(
                feats,
                flen,
                rng,
                self.cfg.spec_freq_masks,
                27,
                self.cfg.spec_time_masks,
                0.05,
                self.cfg.spec_mask_mean,
            )
        return feats, flen

    def forward(
        self,
        wave,
        wave_lengths,
        loops: int | None = None,
        exits: tuple | None = None,
        rng: random.Random | None = None,
        trace: list | None = None,
        ablate: tuple = (),
        fb_trace: list | None = None,
        _in_qat: bool = False,
        rnnt_targets: list | None = None,
        decode: str | None = None,
        beam: int = 4,
        kd_trace: list | None = None,
        blank_bias: float = 0.0,
        beam_merge: str = "none",
        ctc_weight: float = 0.0,
        enc_trace: list | None = None,
        lm=None,
        lm_weight: float = 0.0,
        ins_bonus: float = 0.0,
        lm_text_in: torch.Tensor | None = None,
        lm_text_out: list | None = None,
    ):
        """-> (list of (loop index, logits (B, T80, V + 1))), frame lengths. exits = 1-based loop indices to read out (default: last).
        rnnt_targets (list of token lists) -> also returns the RNN-T loss (mean over utterances of loss / n_tokens) on the LAST exit as a 3rd element.
        decode in {'rnnt_greedy', 'rnnt_beam'} -> returns hyps (token lists, last exit) as a 3rd element."""
        if (self._qat_big or self._qat_int4) and not _in_qat:
            from .quant import fake_quant_state, fake_quant_state_cached

            if fastflags.on("qat_cache") and self.training and torch.is_grad_enabled():
                fq = fake_quant_state_cached(
                    self,
                    big=self._qat_big,
                    int4=self._qat_int4,
                    group_size=self._qat_group_size,
                    bf16=(not fastflags.on("qat_cache_fp32")) and torch.is_autocast_enabled(),
                )
            else:
                fq = fake_quant_state(
                    self, big=self._qat_big, int4=self._qat_int4, group_size=self._qat_group_size
                )
            return torch.func.functional_call(
                self,
                fq,
                (wave, wave_lengths),
                {
                    "loops": loops,
                    "exits": exits,
                    "rng": rng,
                    "trace": trace,
                    "ablate": ablate,
                    "fb_trace": fb_trace,
                    "_in_qat": True,
                    "rnnt_targets": rnnt_targets,
                    "decode": decode,
                    "beam": beam,
                    "kd_trace": kd_trace,
                    "blank_bias": blank_bias,
                    "beam_merge": beam_merge,
                    "ctc_weight": ctc_weight,
                    "enc_trace": enc_trace,
                    "lm": lm,
                    "lm_weight": lm_weight,
                    "ins_bonus": ins_bonus,
                    "lm_text_in": lm_text_in,
                    "lm_text_out": lm_text_out,
                },
            )
        L = loops or self.cfg.loops_eval
        exits = set(exits or (L,))
        feats, flen = self.features(wave, wave_lengths, rng)
        x, n80 = self.stem(feats, flen)
        cos, sin, mask, pad = self._ctx(x, n80)
        for bi, blk in enumerate(self.prelude):
            x = blk(x, cos, sin, mask, pad)
            if self.cfg.prelude_down_after > 0 and (bi + 1) == self.cfg.prelude_down_after:
                x = x.masked_fill(pad[..., None], 0.0)
                x, pad = self.prelude_down(x, pad)
                n80 = (n80 + 1) // 2
                cos, sin, mask, pad = self._ctx(x, n80)
                x = x.masked_fill(pad[..., None], 0.0)
        e80 = x.masked_fill(pad[..., None], 0.0)
        if self.cfg.core_rate == 2:
            e, pad_l = self.down(e80, pad)
            e = e.masked_fill(pad_l[..., None], 0.0)
            n_l = (n80 + 1) // 2
            cos_l, sin_l, mask_l, pad_l = self._ctx(e, n_l)
        else:
            e, pad_l, cos_l, sin_l, mask_l = e80, pad, cos, sin, mask
        h, outs, enc_last = e, [], None
        T80 = e80.shape[1]
        for i in range(L):
            li_clamped = min(i, self.cfg.loops_max - 1)
            e_in = 0.0 if "e" in ablate else e
            emb_in = 0.0 if "emb" in ablate else self.loop_emb[li_clamped]
            if self.cfg.clean_loop0 and i == 0:
                h = (e_in if isinstance(e_in, torch.Tensor) else torch.zeros_like(e)) + emb_in
            else:
                fb_in = 0.0
                if i > 0 and self.cfg.ctc_feedback and "fb" not in ablate:
                    fb_logits = self._project_logits(self.head_norm(h))
                    if fb_trace is not None:
                        fb_trace.append((i, fb_logits))
                    p_fb = F.softmax(fb_logits.float(), dim=-1).to(h.dtype)
                    fb_in = self.fb_norm(self._feedback_embed(p_fb)) * self.fb_scale.to(h.dtype)
                if self.cfg.state_norm:
                    h = self.state_norm(h)
                h = h + e_in + emb_in + fb_in
            if self.cfg.clean_loop0:
                h = h.masked_fill(pad_l[..., None], 0.0)
            if self.cfg.loop_film and "film" not in ablate:
                fi = self.core_film[li_clamped].to(h.dtype)
                film_s, film_b = 1.0 + fi[:, :, 0], fi[:, :, 1]
            else:
                film_s = film_b = None
            for bi, blk in enumerate(self.core):
                h = blk(h, cos_l, sin_l, mask_l, pad_l, None if film_s is None else (film_s[bi], film_b[bi]))
            h = h.masked_fill(pad_l[..., None], 0.0)
            if trace is not None:
                trace.append((h.detach().float(), pad_l))
            if (
                kd_trace is not None and (i + 1) in self.kd_core_taps
            ):  # teacher feature distillation (train only): core state after loop i+1
                hk = h if self.cfg.core_rate != 2 else h.repeat_interleave(2, dim=1)[:, :T80]
                kd_trace.append(
                    (self.kd_core_taps.index(i + 1), self.kd_proj[self.kd_core_taps.index(i + 1)](hk))
                )
            if (
                kd_trace is not None and self.kd_final_tap >= 0 and self.kd_pre_coda and (i + 1) == max(exits)
            ):  # KD: final core state before coda
                hk = h if self.cfg.core_rate != 2 else h.repeat_interleave(2, dim=1)[:, :T80]
                kd_trace.append((self.kd_final_tap, self.kd_proj[self.kd_final_tap](hk)))
            if i + 1 in exits:
                if self.cfg.core_rate == 2:
                    base = self.skip_norm(e80) if self.skip_norm is not None else e80
                    z = base + self.up_proj(h.repeat_interleave(2, dim=1)[:, :T80])
                    z = z.masked_fill(pad[..., None], 0.0)
                else:
                    z = h
                for blk in self.coda:
                    z = blk(z, cos, sin, mask, pad)
                zn = self.head_norm(z)
                enc_last = zn
                if enc_trace is not None:
                    enc_trace.append((i + 1, zn))
                if (
                    kd_trace is not None
                    and self.kd_final_tap >= 0
                    and not self.kd_pre_coda
                    and (i + 1) == max(exits)
                ):  # KD: final pre-head state of the last exit
                    kd_trace.append((self.kd_final_tap, self.kd_proj[self.kd_final_tap](zn)))
                outs.append((i + 1, self._project_logits(zn)))
        if lm_text_in is not None and lm_text_out is not None and self.cfg.factorized_lm:
            lm_text_out.append(self.vocab_lm(lm_text_in))
        if rnnt_targets is not None:
            return outs, n80, self.rnnt_loss(enc_last, n80, rnnt_targets)
        if decode is not None:
            if decode == "rnnt_greedy":
                hyps = self.rnnt_greedy(enc_last, n80, blank_bias=blank_bias)
            else:
                ctc_lg = outs[-1][1] if ctc_weight != 0.0 else None
                hyps = self.rnnt_beam(
                    enc_last,
                    n80,
                    beam=beam,
                    blank_bias=blank_bias,
                    beam_merge=beam_merge,
                    ctc_logits=ctc_lg,
                    ctc_weight=ctc_weight,
                    lm=lm,
                    lm_weight=lm_weight,
                    ins_bonus=ins_bonus,
                )
            return outs, n80, hyps
        return outs, n80

    # ---- RNN-T ----
    def rnnt_loss(self, enc, n80, toks):
        """Chunked joint/loss with each chunk's gradient computed in the forward pass (fused loss): peak memory ~ one chunk of
        B*T*(U+1)*(V+1) fp32, independent of the number of chunks; same value/gradient as the unchunked loss. Replaces the
        checkpointed version below, whose backward kept every chunk's torchaudio gradient buffer alive (OOM on 5090, 2026-12-12)."""
        V = self.cfg.vocab_size
        W = self.rnnt.weights()
        plan = self._rnnt_plan(n80, toks, V)
        if not self.cfg.factorized_lm:
            total = _FusedRNNT.apply(enc, n80, plan, V, *W)
            return total / max(1, sum(len(t) for t in toks))
        import numpy as np

        B = len(toks)
        umax = max((len(t) for t in toks), default=0)
        lm_arr = np.full((B, umax + 1), V, dtype=np.int64)
        for r, t in enumerate(toks):
            if t:
                lm_arr[r, 1 : 1 + len(t)] = t
        lm_in = torch.from_numpy(lm_arr)
        lm_in = (lm_in.pin_memory() if enc.device.type == "cuda" else lm_in).to(enc.device, non_blocking=True)
        lm_trainable = torch.is_grad_enabled() and any(p.requires_grad for p in self.vocab_lm.parameters())
        if lm_trainable:
            lm_lp = F.log_softmax(self.vocab_lm(lm_in).float(), dim=-1)[..., :V]
        else:
            with torch.no_grad():
                lm_lp = F.log_softmax(self.vocab_lm(lm_in).float(), dim=-1)[..., :V]
        total = _FusedRNNTFactorized.apply(enc, n80, plan, V, lm_lp, self.lm_beta, *W)
        return total / max(1, sum(len(t) for t in toks))

    def _rnnt_plan(self, n80, toks, V):
        lens = [int(x) for x in n80.tolist()]
        budget = self.cfg.rnnt_chunk_elems
        B = len(toks)
        plan, i = [], 0
        while i < B:
            j, tmax, umax = i, 0, 0
            while j < B:
                t2, u2 = max(tmax, lens[j]), max(umax, len(toks[j]))
                if j > i and (j - i + 1) * t2 * (u2 + 1) * (V + 1) > budget:
                    break
                tmax, umax = t2, u2
                j += 1
            plan.append((i, j, max(tmax, 1), umax, [toks[r] for r in range(i, j)]))
            i = j
        if fastflags.on("rnnt_plan"):
            self._rnnt_plan_tensors(plan, lens, toks, n80.device)
        return plan

    @staticmethod
    def _rnnt_plan_tensors(plan, lens, toks, device):
        """--fast rnnt_plan: build every chunk's target / length tensors from CPU data with ONE host->device copy for the whole micro-batch."""
        import numpy as np

        B = len(toks)
        tl_all = np.fromiter((len(t) for t in toks), dtype=np.int64, count=B)
        Um = max(1, int(tl_all.max()) if B else 1)
        pk = np.zeros((B, Um + 2), dtype=np.int64)
        for r, t in enumerate(toks):
            if t:
                pk[r, : len(t)] = t
        pk[:, Um] = tl_all
        pk[:, Um + 1] = np.maximum(np.asarray(lens, dtype=np.int64), 1)
        pkd = torch.from_numpy(pk)
        pkd = (pkd.pin_memory() if device.type == "cuda" else pkd).to(device, non_blocking=True)
        for n, (i, j, tmax, umax, tk) in enumerate(plan):
            tln, eln = tl_all[i:j], pk[i:j, Um + 1]
            ne = tln > 0
            if ne.all():
                nz = z = None
                Tn, Un = int(eln.max()), int(tln.max())
            else:
                nzi, zi = np.nonzero(ne)[0], np.nonzero(~ne)[0]
                nz = torch.from_numpy(nzi).to(device) if len(nzi) else None
                z = torch.from_numpy(zi).to(device)
                if nz is None:
                    nz = torch.zeros(0, dtype=torch.long, device=device)
                Tn, Un = (int(eln[nzi].max()), int(tln[nzi].max())) if len(nzi) else (0, 0)
            plan[n] = (
                i,
                j,
                tmax,
                umax,
                dict(
                    tgt=pkd[i:j, :umax],
                    tl=pkd[i:j, Um],
                    el=pkd[i:j, Um + 1].clamp(max=tmax),
                    nz=nz,
                    z=z,
                    Tn=Tn,
                    Un=Un,
                ),
            )

    def rnnt_loss_ckpt(self, enc, n80, toks):
        """OLD (kept for the equivalence test only): chunked + checkpointed joint/loss. Its backward is NOT chunk-bounded."""
        from torch.utils.checkpoint import checkpoint

        V = self.cfg.vocab_size
        W = self.rnnt.weights()
        B = len(toks)
        lens = [int(x) for x in n80.tolist()]
        budget = self.cfg.rnnt_chunk_elems
        total, i = 0.0, 0
        while i < B:
            j, tmax, umax = i, 0, 0
            while j < B:
                t2, u2 = max(tmax, lens[j]), max(umax, len(toks[j]))
                if j > i and (j - i + 1) * t2 * (u2 + 1) * (V + 1) > budget:
                    break
                tmax, umax = t2, u2
                j += 1
            tmax = max(tmax, 1)
            tgt = torch.zeros(j - i, umax, dtype=torch.long, device=enc.device)
            for r in range(i, j):
                if toks[r]:
                    tgt[r - i, : len(toks[r])] = torch.tensor(toks[r], device=enc.device)
            tl = torch.tensor([len(toks[r]) for r in range(i, j)], device=enc.device)
            el = n80[i:j].clamp(min=1, max=tmax)
            l = checkpoint(_rnnt_chunk, enc[i:j, :tmax], el, tgt, tl, *W, V=V, use_reentrant=False)
            total = total + l.sum()
            i = j
        return total / max(1, sum(len(t) for t in toks))  # per token, like F.ctc_loss(reduction='mean')

    @torch.no_grad()
    def rnnt_greedy(self, enc, n80, max_sym: int = 3, blank_bias: float = 0.0):
        V = self.cfg.vocab_size
        W = self.rnnt.weights()
        B, T, _ = enc.shape
        ep = t_enc(W, enc)
        c1 = torch.full((B,), V, dtype=torch.long, device=enc.device)
        c2 = c1.clone()
        pp = t_pred(W, torch.stack([c2, c1], -1))
        use_ilm = bool(self.cfg.factorized_lm)
        if use_ilm:
            beta = float(self.lm_beta.item())
            r_st, r_lp = self.vocab_lm.root_state_and_lp()
            if r_lp.device != enc.device:
                r_lp = r_lp.to(enc.device)
            ilm_sts = [r_st] * B
            ilm_lps = r_lp[:V].unsqueeze(0).expand(B, V).clone()
        steps_k, steps_e = [], []
        for t in range(T):
            act = n80 > t
            if not bool(act.any()):
                break
            for _ in range(max_sym):
                lg = t_joint(W, ep[:, t], pp)
                if use_ilm:
                    lg = lg.float()
                    lg[:, :V] = lg[:, :V] + beta * ilm_lps
                if blank_bias != 0.0:
                    if not use_ilm:
                        lg = lg.clone()
                    lg[..., V] = lg[..., V] + blank_bias
                k = lg.argmax(-1)
                emit = (k != V) & act
                if not bool(emit.any()):
                    break
                steps_k.append(k)
                steps_e.append(emit)
                c2 = torch.where(emit, c1, c2)
                c1 = torch.where(emit, k, c1)
                pp = t_pred(W, torch.stack([c2, c1], -1))
                if use_ilm:
                    e_idx = emit.nonzero(as_tuple=False).squeeze(1).tolist()
                    e_toks = [int(k[b]) for b in e_idx]
                    n_sts, n_lps = self.vocab_lm.step_batch([ilm_sts[b] for b in e_idx], e_toks)
                    if n_lps.device != enc.device:
                        n_lps = n_lps.to(enc.device)
                    for ii, b in enumerate(e_idx):
                        ilm_sts[b] = n_sts[ii]
                        ilm_lps[b] = n_lps[ii, :V]
        hyps = [[] for _ in range(B)]
        if steps_k:
            K = torch.stack(steps_k).cpu().tolist()
            E = torch.stack(steps_e).cpu().tolist()
            for ks, es in zip(K, E):
                for b in range(B):
                    if es[b]:
                        hyps[b].append(ks[b])
        return hyps

    @torch.no_grad()
    def rnnt_beam_nbest(
        self,
        enc,
        n80,
        beam: int = 4,
        blank_bias: float = 0.0,
        beam_merge: str = "none",
        lm=None,
        lm_weight: float = 0.0,
        ins_bonus: float = 0.0,
    ):
        """Batched modified beam search (at most one symbol per frame) returning N-best lists per utterance:
        list[list[tuple[list[int], float]]] sorted by descending score.
        beam_merge: 'none' (no prefix merging, exact legacy semantics), 'sum' (logaddexp over identical token prefixes),
        'max' (Viterbi deduplication keeping highest-scoring alignment per unique token prefix).
        Optional shallow fusion: lm (NgramLM or TernaryTransformerLM), lm_weight (default 0.0 = off),
        ins_bonus (per-nonblank-token insertion/length bonus, default 0.0 = off)."""
        import math

        if beam_merge not in ("none", "sum", "max"):
            raise ValueError(f"beam_merge must be none|sum|max, got {beam_merge!r}")
        V = self.cfg.vocab_size
        W = self.rnnt.weights()
        B, T, _ = enc.shape
        dev = enc.device
        ep = t_enc(W, enc)  # (B, T, J)
        use_ilm = bool(self.cfg.factorized_lm)
        use_lm = lm is not None and lm_weight != 0.0
        if beam_merge == "none" and not use_lm and not use_ilm:
            score = torch.full((B, beam), float("-inf"), device=dev)
            score[:, 0] = 0.0
            hist = torch.full((B, beam, T + 1), V, dtype=torch.long, device=dev)  # V = padding / sos
            cnt = torch.zeros(B, beam, dtype=torch.long, device=dev)
            ar = torch.arange(beam, device=dev)
            for t in range(T):
                act = n80 > t
                if not bool(act.any()):
                    break
                p1 = torch.where(
                    cnt >= 1,
                    hist.gather(2, (cnt - 1).clamp(min=0)[..., None]).squeeze(-1),
                    torch.full_like(cnt, V),
                )
                p2 = torch.where(
                    cnt >= 2,
                    hist.gather(2, (cnt - 2).clamp(min=0)[..., None]).squeeze(-1),
                    torch.full_like(cnt, V),
                )
                pp = t_pred(W, torch.stack([p2, p1], -1))  # (B, beam, J)
                lg = t_joint(W, ep[:, t, None, :], pp).float()  # (B, beam, V+1)
                if blank_bias != 0.0:
                    lg[..., V] = lg[..., V] + blank_bias
                lp = lg.log_softmax(-1)
                if ins_bonus != 0.0:
                    lp[..., :V] = lp[..., :V] + ins_bonus
                cand = (score[..., None] + lp).reshape(B, -1)
                top, idx = cand.topk(beam, dim=-1)
                par, tok = idx // (V + 1), idx % (V + 1)
                a = act[:, None]
                par = torch.where(a, par, ar[None].expand(B, beam))
                tok = torch.where(a, tok, torch.full_like(tok, V))
                new_score = torch.where(a, top, score)
                nh = hist.gather(1, par[..., None].expand(B, beam, T + 1)).clone()
                nc = cnt.gather(1, par)
                emit = tok != V
                pos = nc.clamp(max=T)
                cur = nh.gather(2, pos[..., None]).squeeze(-1)
                nh.scatter_(2, pos[..., None], torch.where(emit, tok, cur)[..., None])
                hist, cnt, score = nh, nc + emit.long(), new_score
            sc_l = score.cpu().tolist()
            h_l = hist.cpu().tolist()
            c_l = cnt.cpu().tolist()
            out = []
            for b in range(B):
                items = [
                    (h_l[b][k][: c_l[b][k]], sc_l[b][k]) for k in range(beam) if sc_l[b][k] > float("-inf")
                ]
                items.sort(key=lambda x: x[1], reverse=True)
                out.append(items or [([], 0.0)])
            return out

        # Prefix-trie beam search (exact O(1) prefix identity + lazy trie-node LM caching: LM runs only once per survived new token)
        parents = [[-1] for _ in range(B)]
        toks_nd = [[-1] for _ in range(B)]
        ctx2 = [[V] for _ in range(B)]
        ctx1 = [[V] for _ in range(B)]
        children = [{} for _ in range(B)]
        beams = [[(0, 0.0)] for _ in range(B)]
        n80_l = [int(x) for x in n80.tolist()]
        K_exp = min(max(beam * 2, 8), V + 1)
        if use_ilm:
            ilm_beta = float(self.lm_beta.item())
            ilm_r_st, ilm_r_lp = self.vocab_lm.root_state_and_lp()
            if ilm_r_lp.device != dev:
                ilm_r_lp = ilm_r_lp.to(dev)
            ilm_states = [[ilm_r_st] for _ in range(B)]
            ilm_lps = [[ilm_r_lp] for _ in range(B)]
        if use_lm:
            root_st, root_lp = lm.root_state_and_lp()
            if root_lp is not None:
                root_lp = root_lp.to(dev)
            lm_states = [[root_st] for _ in range(B)]
            lm_lps = [[root_lp] for _ in range(B)]
            lm_full = bool(getattr(lm, "full_vocab_step", False))
        for t in range(T):
            act = [b for b in range(B) if n80_l[b] > t]
            if not act:
                break
            if use_ilm:
                need_b, need_nid, need_pst, need_tok = [], [], [], []
                seen_new = set()
                for b in act:
                    for nid, _ in beams[b]:
                        if ilm_states[b][nid] is None and (b, nid) not in seen_new:
                            seen_new.add((b, nid))
                            par = parents[b][nid]
                            need_b.append(b)
                            need_nid.append(nid)
                            need_pst.append(ilm_states[b][par])
                            need_tok.append(toks_nd[b][nid])
                if need_b:
                    new_sts, new_lps = self.vocab_lm.step_batch(need_pst, need_tok)
                    if new_lps.device != dev:
                        new_lps = new_lps.to(dev)
                    for i, (b, nid) in enumerate(zip(need_b, need_nid)):
                        ilm_states[b][nid] = new_sts[i]
                        ilm_lps[b][nid] = new_lps[i]
            if use_lm:
                # Lazily advance LM state only for newly survived prefix nodes (never on blank frames or pruned candidates)
                need_b, need_nid, need_pst, need_tok = [], [], [], []
                seen_new = set()
                for b in act:
                    for nid, _ in beams[b]:
                        if lm_states[b][nid] is None and (b, nid) not in seen_new:
                            seen_new.add((b, nid))
                            par = parents[b][nid]
                            need_b.append(b)
                            need_nid.append(nid)
                            need_pst.append(lm_states[b][par])
                            need_tok.append(toks_nd[b][nid])
                if need_b:
                    new_sts, new_lps = lm.step_batch(need_pst, need_tok)
                    if new_lps is not None and new_lps.device != dev:
                        new_lps = new_lps.to(dev)
                    for i, (b, nid) in enumerate(zip(need_b, need_nid)):
                        lm_states[b][nid] = new_sts[i]
                        if new_lps is not None:
                            lm_lps[b][nid] = new_lps[i]
            flat_b, flat_nid, flat_sc, flat_c2, flat_c1 = [], [], [], [], []
            for b in act:
                for nid, sc in beams[b]:
                    flat_b.append(b)
                    flat_nid.append(nid)
                    flat_sc.append(sc)
                    flat_c2.append(ctx2[b][nid])
                    flat_c1.append(ctx1[b][nid])
            bt = torch.tensor(flat_b, dtype=torch.long, device=dev)
            ct = torch.stack(
                [
                    torch.tensor(flat_c2, dtype=torch.long, device=dev),
                    torch.tensor(flat_c1, dtype=torch.long, device=dev),
                ],
                -1,
            )
            pp = t_pred(W, ct)
            lg = t_joint(W, ep[bt, t], pp).float()
            if use_ilm:
                ilm_mat = torch.stack([ilm_lps[b][nid] for b, nid in zip(flat_b, flat_nid)], dim=0)
                lg[:, :V] = lg[:, :V] + ilm_beta * ilm_mat[:, :V]
            if blank_bias != 0.0:
                lg[:, V] = lg[:, V] + blank_bias
            lp = lg.log_softmax(-1)
            if use_lm and lm_full:
                lm_mat = torch.stack([lm_lps[b][nid] for b, nid in zip(flat_b, flat_nid)], dim=0)
                lp[:, :V] = lp[:, :V] + lm_weight * lm_mat[:, :V] + ins_bonus
                tv, ti = lp.topk(K_exp, dim=-1)
                tv_l, ti_l = tv.cpu().tolist(), ti.cpu().tolist()
            elif use_lm:
                # Sparse/n-gram LM: score top-K_pre acoustic non-blank candidates + blank, then pick top K_exp
                K_pre = min(max(K_exp * 4, 32), V)
                nb_v, nb_i = lp[:, :V].topk(K_pre, dim=-1)
                bl_v = lp[:, V].cpu().tolist()
                nb_v_l, nb_i_l = nb_v.cpu().tolist(), nb_i.cpu().tolist()
                act_sts = [lm_states[b][nid] for b, nid in zip(flat_b, flat_nid)]
                lm_sc_l = lm.score_candidates(act_sts, nb_i_l)
                tv_l, ti_l = [], []
                for row_i in range(len(flat_b)):
                    cands = [(bl_v[row_i], V)]
                    for ac_v, tk, lms in zip(nb_v_l[row_i], nb_i_l[row_i], lm_sc_l[row_i]):
                        cands.append((ac_v + lm_weight * lms + ins_bonus, tk))
                    cands.sort(key=lambda x: x[0], reverse=True)
                    top_c = cands[:K_exp]
                    tv_l.append([x[0] for x in top_c])
                    ti_l.append([x[1] for x in top_c])
            else:
                if ins_bonus != 0.0:
                    lp[:, :V] = lp[:, :V] + ins_bonus
                tv, ti = lp.topk(K_exp, dim=-1)
                tv_l, ti_l = tv.cpu().tolist(), ti.cpu().tolist()
            if beam_merge == "none":
                by_b_list = {b: [] for b in act}
                for row_i, b in enumerate(flat_b):
                    nid, base_sc = flat_nid[row_i], flat_sc[row_i]
                    ch, lst = children[b], by_b_list[b]
                    for v_sc, tk in zip(tv_l[row_i], ti_l[row_i]):
                        ns = base_sc + v_sc
                        if tk == V:
                            nnid = nid
                        else:
                            key = (nid, tk)
                            nnid = ch.get(key)
                            if nnid is None:
                                nnid = len(parents[b])
                                ch[key] = nnid
                                parents[b].append(nid)
                                toks_nd[b].append(tk)
                                ctx2[b].append(ctx1[b][nid])
                                ctx1[b].append(tk)
                                if use_ilm:
                                    ilm_states[b].append(None)
                                    ilm_lps[b].append(None)
                                if use_lm:
                                    lm_states[b].append(None)
                                    lm_lps[b].append(None)
                        lst.append((nnid, ns))
                for b in act:
                    beams[b] = sorted(by_b_list[b], key=lambda kv: kv[1], reverse=True)[:beam]
            else:
                by_b = {b: {} for b in act}
                for row_i, b in enumerate(flat_b):
                    nid, base_sc = flat_nid[row_i], flat_sc[row_i]
                    ch, d = children[b], by_b[b]
                    for v_sc, tk in zip(tv_l[row_i], ti_l[row_i]):
                        ns = base_sc + v_sc
                        if tk == V:
                            nnid = nid
                        else:
                            key = (nid, tk)
                            nnid = ch.get(key)
                            if nnid is None:
                                nnid = len(parents[b])
                                ch[key] = nnid
                                parents[b].append(nid)
                                toks_nd[b].append(tk)
                                ctx2[b].append(ctx1[b][nid])
                                ctx1[b].append(tk)
                                if use_ilm:
                                    ilm_states[b].append(None)
                                    ilm_lps[b].append(None)
                                if use_lm:
                                    lm_states[b].append(None)
                                    lm_lps[b].append(None)
                        prev = d.get(nnid)
                        if prev is None:
                            d[nnid] = ns
                        elif beam_merge == "max":
                            if ns > prev:
                                d[nnid] = ns
                        else:
                            d[nnid] = (
                                (prev + math.log1p(math.exp(ns - prev)))
                                if prev >= ns
                                else (ns + math.log1p(math.exp(prev - ns)))
                            )
                for b in act:
                    beams[b] = sorted(by_b[b].items(), key=lambda kv: kv[1], reverse=True)[:beam]
        out = []
        for b in range(B):
            items = []
            for nid, sc in beams[b]:
                seq = []
                cur = nid
                while cur > 0:
                    seq.append(toks_nd[b][cur])
                    cur = parents[b][cur]
                seq.reverse()
                items.append((seq, sc))
            out.append(items or [([], 0.0)])
        return out

    @torch.no_grad()
    def score_nbest_ctc(self, ctc_logits, n80, nbest):
        """Exact full-utterance CTC log-likelihood log P_CTC(y | x) for each (seq, rnnt_score) in nbest.
        Impossible sequences (e.g. len(seq) > T) receive -inf (zero_infinity=False)."""
        V = self.cfg.vocab_size
        ctc_lp = ctc_logits.float().log_softmax(-1)  # (B, T, V+1)
        dev = ctc_lp.device
        n80_l = [int(x) for x in n80.tolist()]
        out = []
        for b, items in enumerate(nbest):
            tlen = n80_l[b]
            cl = ctc_lp[b, :tlen].unsqueeze(1)  # (tlen, 1, V+1)
            tlen_t = torch.tensor([tlen], dtype=torch.long, device=dev)
            blank_sum = float(ctc_lp[b, :tlen, V].sum()) if tlen > 0 else 0.0
            scores = []
            for seq, _ in items:
                if not seq:
                    scores.append(blank_sum)
                elif len(seq) > tlen:
                    scores.append(float("-inf"))
                else:
                    tgt = torch.tensor(seq, dtype=torch.long, device=dev)
                    ulen_t = torch.tensor([len(seq)], dtype=torch.long, device=dev)
                    nll = float(
                        F.ctc_loss(cl, tgt, tlen_t, ulen_t, blank=V, reduction="sum", zero_infinity=False)
                    )
                    scores.append(-nll)
            out.append(scores)
        return out

    @torch.no_grad()
    def rnnt_beam(
        self,
        enc,
        n80,
        beam: int = 4,
        blank_bias: float = 0.0,
        beam_merge: str = "none",
        ctc_logits: torch.Tensor | None = None,
        ctc_weight: float = 0.0,
        lm=None,
        lm_weight: float = 0.0,
        ins_bonus: float = 0.0,
    ):
        """Batched modified beam search with optional blank_bias, prefix merging ('none'|'sum'|'max'),
        exact N-best CTC rescoring (ctc_weight > 0), and shallow-fusion LM (lm_weight, ins_bonus)."""
        nbest = self.rnnt_beam_nbest(
            enc,
            n80,
            beam=beam,
            blank_bias=blank_bias,
            beam_merge=beam_merge,
            lm=lm,
            lm_weight=lm_weight,
            ins_bonus=ins_bonus,
        )
        if ctc_weight == 0.0:
            return [items[0][0] for items in nbest]
        if ctc_logits is None:
            ctc_logits = self._project_logits(enc)
        ctc_scores = self.score_nbest_ctc(ctc_logits, n80, nbest)
        out = []
        for items, cscs in zip(nbest, ctc_scores):
            best_sc = float("-inf")
            best_seq = items[0][0]
            for (seq, rsc), csc in zip(items, cscs):
                tot = rsc + ctc_weight * csc
                if tot > best_sc:
                    best_sc = tot
                    best_seq = seq
            out.append(best_seq)
        return out

    @torch.no_grad()
    def vocab_lm_prefix_lps(self, seqs: list[tuple[int, ...]]) -> dict[tuple[int, ...], torch.Tensor]:
        """Compute internal vocab_lm log_softmax(dim=-1)[..., :V] for every unique prefix of `seqs` in ONE batched forward.
        Returns {prefix_tuple: (V,) float32 tensor on vocab_lm device}. Reused across offsets in 2-offset rescoring."""
        if not self.cfg.factorized_lm or not seqs:
            return {}
        V = self.cfg.vocab_size
        dev = self.vocab_lm.tok_emb.weight.device
        umax = max((len(s) for s in seqs), default=0)
        lm_in = torch.full((len(seqs), umax + 1), V, dtype=torch.long, device=dev)
        for r, s in enumerate(seqs):
            if s:
                lm_in[r, 1 : 1 + len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
        lps = F.log_softmax(self.vocab_lm(lm_in).float(), dim=-1)[..., :V]
        pref_lp: dict[tuple[int, ...], torch.Tensor] = {}
        for r, s in enumerate(seqs):
            for u in range(len(s) + 1):
                pref = s[:u]
                if pref not in pref_lp:
                    pref_lp[pref] = lps[r, u]
        return pref_lp

    @torch.no_grad()
    def score_candidates_exact(
        self,
        enc_1: torch.Tensor,
        ctc_lp_1: torch.Tensor | None,
        seqs: list[tuple[int, ...]],
        ctc_weight: float = 0.0,
        blank_bias: float = 0.0,
        pref_lp: dict[tuple[int, ...], torch.Tensor] | None = None,
    ) -> dict[tuple[int, ...], float]:
        """Exact multi-emission RNN-T log P(y|x) (+ optional ctc_weight * exact CTC log P(y|x)) for one clip & one offset.
        Works for both standard transducers (deduped by 2-gram context) and factorized_lm transducers (deduped by full prefix
        with internal vocab_lm + lm_beta baked into joint logits before log_softmax)."""
        import math
        import numpy as np

        V = self.cfg.vocab_size
        W = self.rnnt.weights()
        dev = enc_1.device
        T = int(enc_1.shape[0])
        ep = t_enc(W, enc_1)  # (T, J)
        use_ilm = bool(self.cfg.factorized_lm)
        if use_ilm:
            beta = float(self.lm_beta.item())
            if pref_lp is None:
                pref_lp = self.vocab_lm_prefix_lps(seqs)
            node_map: dict[tuple[int, ...], int] = {}
            ctx_list: list[tuple[int, int]] = []
            lm_list: list[torch.Tensor] = []
            seq_node_ids: list[list[int]] = []
            for seq in seqs:
                padded = (V, V) + seq
                nids = []
                for u in range(len(seq) + 1):
                    pref = seq[:u]
                    nid = node_map.get(pref)
                    if nid is None:
                        nid = len(ctx_list)
                        node_map[pref] = nid
                        ctx_list.append((padded[u], padded[u + 1]))
                        lm_list.append(pref_lp[pref].to(dev))
                    nids.append(nid)
                seq_node_ids.append(nids)
            lm_mat = torch.stack(lm_list, dim=0)  # (P, V)
        else:
            ctx_map: dict[tuple[int, int], int] = {}
            ctx_list = []
            seq_node_ids = []
            for seq in seqs:
                padded = (V, V) + seq
                nids = []
                for u in range(len(seq) + 1):
                    c = (padded[u], padded[u + 1])
                    nid = ctx_map.get(c)
                    if nid is None:
                        nid = len(ctx_list)
                        ctx_map[c] = nid
                        ctx_list.append(c)
                    nids.append(nid)
                seq_node_ids.append(nids)
            lm_mat = None
        ctx_t = torch.tensor(ctx_list, dtype=torch.long, device=dev)
        pp = t_pred(W, ctx_t)  # (C, J)
        C = len(ctx_list)
        lp_all = np.empty((T, C, V + 1), dtype=np.float32)
        for i0 in range(0, C, 64):
            i1 = min(C, i0 + 64)
            lg = t_joint(W, ep[:, None, :], pp[None, i0:i1, :]).float()
            if use_ilm:
                lg[:, :, :V] = lg[:, :, :V] + beta * lm_mat[None, i0:i1, :]
            if blank_bias != 0.0:
                lg[:, :, V] = lg[:, :, V] + blank_bias
            lp_all[:, i0:i1, :] = F.log_softmax(lg, dim=-1).cpu().numpy()
        scores: dict[tuple[int, ...], float] = {}
        ctc_cpu = ctc_lp_1.float().cpu() if (ctc_weight != 0.0 and ctc_lp_1 is not None) else None
        for seq, nids in zip(seqs, seq_node_ids):
            U = len(seq)
            nids_arr = np.asarray(nids, dtype=np.int64)
            lp_b = lp_all[:, nids_arr, V].astype(np.float64)
            if U > 0:
                tok_arr = np.asarray(seq, dtype=np.int64)
                lp_y = lp_all[:, nids_arr[:U], tok_arr].astype(np.float64)
            else:
                lp_y = np.zeros((T, 0), dtype=np.float64)
            sr = rnnt_forward_exact_np(lp_b, lp_y)
            if ctc_weight != 0.0 and ctc_cpu is not None:
                if U == 0:
                    sc = float(ctc_cpu[:, V].sum())
                elif U > T:
                    sc = -1e30
                else:
                    tgt = torch.tensor(seq, dtype=torch.long)
                    cl = F.ctc_loss(
                        ctc_cpu[:, None, :],
                        tgt,
                        torch.tensor([T], dtype=torch.long),
                        torch.tensor([U], dtype=torch.long),
                        blank=V,
                        reduction="sum",
                        zero_infinity=False,
                    )
                    v = -float(cl)
                    sc = v if math.isfinite(v) else -1e30
                scores[seq] = sr + ctc_weight * sc
            else:
                scores[seq] = sr
        return scores


def rnnt_forward_exact_np(lp_b, lp_y) -> float:
    """Exact multi-emission RNN-T log P(y|x) via vectorized anti-diagonal DP.
    lp_b: (T, U+1) float64 blank log-probs; lp_y: (T, U) float64 emit log-probs."""
    import numpy as np

    T, Up1 = lp_b.shape
    U = Up1 - 1
    if U == 0:
        return float(lp_b[:, 0].sum())
    alpha = np.full((T, Up1), -1e30, dtype=np.float64)
    alpha[0, 0] = 0.0
    for d in range(1, T + U):
        t_lo = max(0, d - U)
        t_hi = min(T - 1, d)
        ts = np.arange(t_lo, t_hi + 1)
        us = d - ts
        v = np.full(len(ts), -1e30, dtype=np.float64)
        mv = ts > 0
        if mv.any():
            v[mv] = alpha[ts[mv] - 1, us[mv]] + lp_b[ts[mv] - 1, us[mv]]
        h = np.full(len(ts), -1e30, dtype=np.float64)
        mh = us > 0
        if mh.any():
            h[mh] = alpha[ts[mh], us[mh] - 1] + lp_y[ts[mh], us[mh] - 1]
        alpha[ts, us] = np.logaddexp(v, h)
    return float(alpha[T - 1, U] + lp_b[T - 1, U])


def ctc_loss(logits, lengths, targets, target_lengths, blank: int):
    lp = logits.float().log_softmax(-1).transpose(0, 1)
    return F.ctc_loss(lp, targets, lengths, target_lengths, blank=blank, reduction="mean", zero_infinity=True)


def greedy(logits, lengths, blank: int, blank_bias: float = 0.0) -> list:
    if blank_bias != 0.0:
        logits = logits.clone()
        logits[..., blank] = logits[..., blank] + blank_bias
    ids = logits.argmax(-1).cpu()
    out = []
    for b in range(ids.shape[0]):
        seq, prev = [], -1
        for t in ids[b, : int(lengths[b])].tolist():
            if t != prev and t != blank:
                seq.append(t)
            prev = t
        out.append(seq)
    return out


def kd_loss(preds: list, target: torch.Tensor, kd_n: torch.Tensor, n80: torch.Tensor, mode: str = "l1cos"):
    """Encoder feature distillation (adapted from n4ze3m/tiny-eco train_encoder.py, Apache-2.0: per-frame L1 + (1 - cosine), masked mean over valid frames, mean over taps).
    preds: list of (B, T80, k) student projections (one per tap); target (B, Tt, n_taps * k) float teacher PCA targets (already dequantised);
    kd_n (B,) teacher frames per clip (0 = clip has no features -> no loss); n80 (B,) student frames. -> (loss, n_valid_frames)."""
    k = preds[0].shape[-1]
    T = min(preds[0].shape[1], target.shape[1])
    ar = torch.arange(T, device=target.device)[None]
    valid = ((ar < kd_n[:, None]) & (ar < n80[:, None])).float()
    tot = 0.0
    for j, p in enumerate(preds):
        got = p[:, :T].float()
        want = target[:, :T, j * k : (j + 1) * k].float()
        d = 0.0
        if mode in ("l1", "l1cos"):
            d = d + (got - want).abs().mean(-1)
        if mode in ("cos", "l1cos"):
            d = d + 1 - F.cosine_similarity(got, want, dim=-1, eps=1e-6)
        tot = tot + (d * valid).sum() / valid.sum().clamp(min=1.0)
    return tot / len(preds), valid.sum()
