"""loopctc_v2 compressed export: one file, entropy-coded quantized codes (static per-tensor frequency model, rANS via `constriction`;
zstd -19 on the symbol bytes as the floor; each tensor stores whichever is smaller) + fp16 scales + fp16 small tensors.
The reported size is the bytes of that file.

  python -m training.export_v2 --ckpt RUN/final.pt --out RUN/final.lct2 [--check]
  python -m training.export_v2 --verify FILE.lct2 [--ckpt RUN/final.pt]       # decode and compare bit-exactly with fake-quant

File layout: b'LCT2' | u8 header codec (0 raw json, 1 zstd) | u32 header length | header | payload.
read_v2 also reads LCT3, the lossless repack of pack3.py (python -m training.pack3 IN.lct2 OUT.lct2).
Header JSON: {config, tensors: [{name, fmt, shape, group, n, codec, K, counts, off, len, soff, slen}], small: {...}}.
"""

from __future__ import annotations

import argparse, json, math, os, struct

import numpy as np
import torch

from .model import LoopCTC, LoopCTCConfig
from .quant import GROUP_SIZE, int3_c_of, kind_format, param_kind, quantize, quantized_weights

MAGIC = b"LCT2"
QMAX = {"int4": 7, "int3": 3, "ternary": 1}
K_OF = {"int4": 15, "int3": 7, "ternary": 3}


def _zstd(b: bytes, level: int = 19) -> bytes:
    import zstandard

    return zstandard.ZstdCompressor(level=level).compress(b)


def _unzstd(b: bytes) -> bytes:
    import zstandard

    return zstandard.ZstdDecompressor().decompress(b, max_output_size=1 << 31)


def _probs(counts: list[int]) -> np.ndarray:
    c = np.asarray(counts, dtype=np.float64) + 1.0  # +1 smoothing: every symbol keeps nonzero probability
    return (c / c.sum()).astype(np.float32)


def rans_encode(sym: np.ndarray, counts: list[int]) -> bytes:
    import constriction

    m = constriction.stream.model.Categorical(_probs(counts), perfect=False)
    enc = constriction.stream.stack.AnsCoder()
    enc.encode_reverse(sym.astype(np.int32), m)
    return enc.get_compressed().tobytes()


def rans_decode(buf: bytes, n: int, counts: list[int]) -> np.ndarray:
    import constriction

    m = constriction.stream.model.Categorical(_probs(counts), perfect=False)
    dec = constriction.stream.stack.AnsCoder(np.frombuffer(buf, dtype=np.uint32).copy())
    return dec.decode(m, n).astype(np.uint8)


def export_model(
    model: LoopCTC, path: str, group_size: int = GROUP_SIZE, coder: str = "auto", extra: dict | None = None
) -> dict:
    """Write `path`; -> stats (file_bytes, per-coder totals, raw packed bytes, bits per weight)."""
    cfg = model.cfg
    payload = bytearray()
    tens = []
    tot = dict(rans=0, zstd=0, raw_packed=0, scales=0, small=0, n_codes=0)
    small_names, small_arrs = [], []
    for name, p in model.named_parameters():
        k = param_kind(name, p)
        if k in ("kd", "lm"):
            continue  # teacher-KD heads are train-only; vocab_lm packs via TLM1 below
        if k == "fp16":
            small_names.append(name)
            small_arrs.append(p.detach().cpu().to(torch.float16).contiguous().numpy().reshape(-1))
            continue
        fmt, g = kind_format(k, cfg, name)
        g = g if k == "big" else group_size
        assert not any(
            f in name
            for f in (
                "core_film",
                "conv.dw",
                "loop_emb",
                "attn.gate",
                "fb_scale",
                ".n1.",
                ".n2.",
                ".n3.",
                ".n4.",
                ".n5.",
                "norm",
            )
        ), f"precision map violated: {name} would be quantized"
        _, codes, s16 = quantize(p.detach().cpu(), fmt, g, int3_c_of(cfg, fmt))
        sym = (codes.to(torch.int16) + QMAX[fmt]).to(torch.uint8).numpy()
        counts = np.bincount(sym, minlength=K_OF[fmt]).tolist()
        zb = _zstd(sym.tobytes())
        rb = rans_encode(sym, counts)
        use = "rans" if (coder == "rans" or (coder == "auto" and len(rb) <= len(zb))) else "zstd"
        cb = rb if use == "rans" else zb
        sb = s16.numpy().astype(np.float16).tobytes()
        ent = dict(
            name=name,
            fmt=fmt,
            shape=list(p.shape),
            group=g,
            n=int(sym.size),
            codec=use,
            K=K_OF[fmt],
            counts=counts if use == "rans" else None,
            off=len(payload),
            len=len(cb),
            soff=len(payload) + len(cb),
            slen=len(sb),
        )
        payload += cb
        payload += sb
        tens.append(ent)
        tot["rans"] += len(rb)
        tot["zstd"] += len(zb)
        tot["scales"] += len(sb)
        tot["n_codes"] += int(sym.size)
        tot["raw_packed"] += {
            "ternary": math.ceil(sym.size / 5),
            "int3": math.ceil(sym.size * 3 / 8),
            "int4": math.ceil(sym.size / 2),
        }[fmt]
    sblob = np.concatenate(small_arrs).tobytes() if small_arrs else b""
    zs = _zstd(sblob)
    small_codec = "zstd" if len(zs) < len(sblob) else "raw"
    sb_out = zs if small_codec == "zstd" else sblob
    small = dict(
        codec=small_codec,
        off=len(payload),
        len=len(sb_out),
        names=small_names,
        shapes=[list(dict(model.named_parameters())[n].shape) for n in small_names],
    )
    payload += sb_out
    tot["small"] = len(sb_out)
    vocab_lm_meta = None
    vocab_lm_bytes = 0
    if getattr(cfg, "factorized_lm", False) and hasattr(model, "vocab_lm"):
        tlm_blob, tlm_stats = model.vocab_lm.export_tlm_bytes()
        vocab_lm_meta = {"off": len(payload), "len": len(tlm_blob)}
        payload += tlm_blob
        vocab_lm_bytes = len(tlm_blob)
    hdr_dict = {"v": 2, "config": cfg.to_dict(), "tensors": tens, "small": small, **(extra or {})}
    if vocab_lm_meta is not None:
        hdr_dict["vocab_lm"] = vocab_lm_meta
    header = json.dumps(hdr_dict, separators=(",", ":")).encode()
    zh = _zstd(header)
    hcodec, hb = (1, zh) if len(zh) < len(header) else (0, header)
    blob = MAGIC + struct.pack("<BI", hcodec, len(hb)) + hb + bytes(payload)
    with open(path, "wb") as f:
        f.write(blob)
    hdr = 9 + len(hb)
    n_all = model.n_params()
    out_stats = dict(
        file_bytes=len(blob),
        file_mb=round(len(blob) / 1e6, 4),
        header_bytes=hdr,
        scale_bytes=tot["scales"],
        small_bytes=tot["small"],
        code_bytes_rans=tot["rans"],
        code_bytes_zstd=tot["zstd"],
        code_bytes_raw_packed=tot["raw_packed"],
        total_rans_only_mb=round(
            (hdr + tot["rans"] + tot["scales"] + tot["small"] + vocab_lm_bytes) / 1e6, 4
        ),
        total_zstd_only_mb=round(
            (hdr + tot["zstd"] + tot["scales"] + tot["small"] + vocab_lm_bytes) / 1e6, 4
        ),
        total_raw_packed_mb=round(
            (hdr + tot["raw_packed"] + tot["scales"] + tot["small"] + vocab_lm_bytes) / 1e6, 4
        ),
        bits_per_code_rans=round(8 * tot["rans"] / max(1, tot["n_codes"]), 4),
        params=n_all,
        bits_per_param=round(8 * len(blob) / n_all, 3),
    )
    if vocab_lm_bytes:
        out_stats["vocab_lm_bytes"] = vocab_lm_bytes
        out_stats["acoustic_bytes"] = len(blob) - vocab_lm_bytes
    return out_stats


def read_v2(path: str) -> tuple[dict, dict[str, torch.Tensor], dict]:
    """-> (config dict, dequantized fp32 state dict, header)."""
    blob = open(path, "rb").read()
    if blob[:4] == b"LCT3":  # lossless repack (pack3.py): same tensors
        from .pack3 import lct3_to_lct2

        blob = lct3_to_lct2(blob)
    assert blob[:4] == MAGIC, "not an LCT2 file"
    hcodec, hlen = struct.unpack("<BI", blob[4:9])
    hb = blob[9 : 9 + hlen]
    header = json.loads(_unzstd(hb) if hcodec == 1 else hb)
    base = 9 + hlen
    sd: dict[str, torch.Tensor] = {}
    for t in header["tensors"]:
        cb = blob[base + t["off"] : base + t["off"] + t["len"]]
        sym = (
            rans_decode(cb, t["n"], t["counts"])
            if t["codec"] == "rans"
            else np.frombuffer(_unzstd(cb), dtype=np.uint8)
        )
        q = torch.from_numpy(sym.astype(np.int16) - QMAX[t["fmt"]]).float()
        s = torch.from_numpy(
            np.frombuffer(blob[base + t["soff"] : base + t["soff"] + t["slen"]], dtype=np.float16).copy()
        ).float()
        shape, g, n = tuple(t["shape"]), t["group"], t["n"]
        if g == 0:
            w = (q.view(shape[0], -1) * s[:, None]).reshape(shape)
        else:
            pad = (g - n % g) % g
            if pad:
                q = torch.cat([q, q.new_zeros(pad)])
            w = (q.view(-1, g) * s[:, None]).reshape(-1)[:n].reshape(shape)
        sd[t["name"]] = w
    sm = header["small"]
    sbuf = blob[base + sm["off"] : base + sm["off"] + sm["len"]]
    if sm["codec"] == "zstd":
        sbuf = _unzstd(sbuf)
    arr = np.frombuffer(sbuf, dtype=np.float16)
    o = 0
    for name, shape in zip(sm["names"], sm["shapes"]):
        n = int(np.prod(shape)) if shape else 1
        sd[name] = torch.from_numpy(arr[o : o + n].astype(np.float32).copy()).reshape(shape)
        o += n
    if "vocab_lm" in header and header["vocab_lm"]:
        from .lm import TernaryTransformerLM

        vm = header["vocab_lm"]
        tlm_blob = blob[base + vm["off"] : base + vm["off"] + vm["len"]]
        _, lm_sd, _ = TernaryTransformerLM.load_tlm_state_dict(tlm_blob, calibrate_alpha=False)
        for k_lm, v_lm in lm_sd.items():
            sd[f"vocab_lm.{k_lm}"] = v_lm
    return header["config"], sd, header


def load_model_v2(path: str, dtype: torch.dtype = torch.float32) -> LoopCTC:
    cfg, sd, _ = read_v2(path)
    m = LoopCTC(LoopCTCConfig.from_dict(cfg))
    m.load_state_dict({k: v.to(dtype) for k, v in sd.items()}, strict=True)
    if getattr(m.cfg, "factorized_lm", False) and hasattr(m, "vocab_lm"):
        from .lm import TernaryLinear

        m.vocab_lm.is_materialized = True
        m.vocab_lm.emb_qat_enabled = False
        for mod in m.vocab_lm.modules():
            if isinstance(mod, TernaryLinear):
                mod.is_materialized = True
                mod.qat_enabled = False
                mod.tequila_lam = 0.0
        m.vocab_lm.clear_cache()
    return m


def is_v2_file(path: str) -> bool:
    with open(path, "rb") as f:
        return f.read(4) in (MAGIC, b"LCT3")


def verify(model: LoopCTC, path: str) -> dict:
    """Bit-exact: decoded weights == fake-quant weights (small tensors: fp16-rounded). Raises on mismatch."""
    _, sd, _ = read_v2(path)
    ref = quantized_weights(model)
    assert set(sd) == set(ref), f"tensor sets differ: {set(sd) ^ set(ref)}"
    worst = 0.0
    for k, v in ref.items():
        e = float((sd[k] - v).abs().max())
        worst = max(worst, e)
        assert torch.equal(sd[k], v), f"{k}: decoded != fake-quant (max abs err {e})"
    return {"max_abs_err_vs_fake_quant": worst, "tensors": len(ref)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--verify", default="")
    ap.add_argument("--coder", default="auto", choices=["auto", "rans", "zstd"])
    ap.add_argument("--check", action="store_true")
    ap.add_argument(
        "--pack3",
        action="store_true",
        help="write the smaller lossless LCT3 container (pack3.py); needs a reader that knows LCT3",
    )
    a = ap.parse_args()
    model = None
    if a.ckpt:
        ck = torch.load(a.ckpt, map_location="cpu")
        model = LoopCTC(LoopCTCConfig.from_dict(ck["config"]))
        model.load_state_dict({k: v for k, v in ck["model"].items() if not k.startswith("kd_proj.")})
        model.eval()
    if a.out:
        st = export_model(model, a.out, coder=a.coder, extra={"step": ck.get("step")})
        if a.pack3:
            from .pack3 import lct2_to_lct3

            b3 = lct2_to_lct3(open(a.out, "rb").read())
            with open(a.out, "wb") as f:
                f.write(b3)
            st["lct2_bytes"], st["file_bytes"], st["file_mb"] = (
                st["file_bytes"],
                len(b3),
                round(len(b3) / 1e6, 4),
            )
        print(json.dumps({"event": "EXPORT_V2", "out": a.out, **st}), flush=True)
        a.verify = a.verify or (a.out if a.check else "")
    if a.verify:
        r = verify(model, a.verify) if model is not None else {"size_bytes": os.path.getsize(a.verify)}
        print(json.dumps({"event": "VERIFY_V2", "file": a.verify, **r}), flush=True)


if __name__ == "__main__":
    main()
