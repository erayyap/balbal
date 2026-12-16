"""Lossless repacking of loopctc_v2 files into smaller containers (opt-in; every decoded weight stays bit-identical).

LCT3 (`.lct2` file, magic b'LCT3'): the LCT2 tensors with
  - the fp16 scales of all quantized tensors in one stream, split into byte planes (low bytes, then high bytes) + zstd
  - the fp16 small tensors the same way
  - the built-in LM (factorized transducer) as TLM2
  Layout: b'LCT3' | u8 header codec (1 zstd) | u32 header length | header | payload; payload = the code streams of the
  tensors (unchanged), then the scales stream, the small stream and the TLM2 blob. Header = the LCT2 header with "v": 3,
  tensor soff/slen pointing into the decoded scales stream, and "scales" / "small" / "vocab_lm" giving codec, off, len, raw_len.
TLM2 (`.tlm` file or LCT3 vocab_lm, magic b'TLM2'): a TLM1 blob with the ternary codes (5 trits per byte) and int4 nibbles
  rANS-coded per tensor (static model, the exporter's coder), all fp16 sections (scales, norms) in one byte-plane zstd
  stream and the TLM1 JSON header stored verbatim in a zstd header; decodes to the exact TLM1 bytes.

Readers: export_v2.read_v2 / load_model_v2 (LCT3 -> equivalent LCT2 blob), lm.TernaryTransformerLM (TLM2 -> TLM1),
the Rust runtime (both). Old readers reject the new magics instead of misreading them.

  python -m training.pack3 IN.lct2 OUT.lct2     # LCT2 -> LCT3, then checks that every tensor decodes identically
  python -m training.pack3 IN.tlm OUT.tlm       # TLM1 -> TLM2, then checks the round trip byte for byte
"""

from __future__ import annotations

import json, struct, sys

import numpy as np

MAGIC_LCT2, MAGIC_LCT3 = b"LCT2", b"LCT3"
MAGIC_TLM1, MAGIC_TLM2 = b"TLM1", b"TLM2"
ZLEVEL = 22


def _z(b: bytes) -> bytes:
    import zstandard

    return zstandard.ZstdCompressor(level=ZLEVEL).compress(b)


def _uz(b: bytes) -> bytes:
    import zstandard

    return zstandard.ZstdDecompressor().decompress(b, max_output_size=1 << 31)


def _rans_encode(sym: np.ndarray, counts: list[int]) -> bytes:
    from .export_v2 import rans_encode

    return rans_encode(sym, counts)


def _rans_decode(buf: bytes, n: int, counts: list[int]) -> np.ndarray:
    from .export_v2 import rans_decode

    return rans_decode(buf, n, counts)


# ---- fp16 streams: byte planes + zstd ----


def planes(b: bytes) -> bytes:
    a = np.frombuffer(b, dtype=np.uint8).reshape(-1, 2)
    return a[:, 0].tobytes() + a[:, 1].tobytes()


def unplanes(b: bytes) -> bytes:
    a = np.frombuffer(b, dtype=np.uint8)
    h = a.size // 2
    out = np.empty(a.size, dtype=np.uint8)
    out[0::2] = a[:h]
    out[1::2] = a[h:]
    return out.tobytes()


def enc_f16(b: bytes) -> tuple[str, bytes]:
    """-> (codec, bytes): the smallest of planes-zstd, zstd, raw."""
    cands = [("raw", b), ("zstd", _z(b))]
    if len(b) % 2 == 0:
        cands.append(("planes-zstd", _z(planes(b))))
    return min(cands, key=lambda c: len(c[1]))


def dec_f16(codec: str, b: bytes) -> bytes:
    if codec == "raw":
        return b
    if codec == "zstd":
        return _uz(b)
    if codec == "planes-zstd":
        return unplanes(_uz(b))
    raise ValueError(f"unknown stream codec {codec}")


# ---- symbol streams: rANS (static counts) or zstd ----


def enc_sym(sym: np.ndarray, k: int) -> dict:
    counts = np.bincount(sym, minlength=k).tolist()
    rb = _rans_encode(sym, counts)
    zb = _z(sym.astype(np.uint8).tobytes())
    if len(rb) <= len(zb):
        return {"codec": "rans", "counts": counts, "blob": rb}
    return {"codec": "zstd", "counts": None, "blob": zb}


def dec_sym(codec: str, blob: bytes, n: int, counts) -> np.ndarray:
    if codec == "rans":
        return _rans_decode(blob, n, counts)
    return np.frombuffer(_uz(blob), dtype=np.uint8)


_POW3 = np.array([1, 3, 9, 27, 81], dtype=np.uint16)


def trits_of(b: bytes) -> np.ndarray:
    """5 base-3 digits per byte, least significant first (lm.pack_trits_base3 order)."""
    p = np.frombuffer(b, dtype=np.uint8).astype(np.uint16)
    return ((p[:, None] // _POW3[None, :]) % 3).astype(np.uint8).reshape(-1)


def bytes_of_trits(s: np.ndarray) -> bytes:
    return (s.reshape(-1, 5).astype(np.uint16) * _POW3[None, :]).sum(axis=1).astype(np.uint8).tobytes()


def nibbles_of(b: bytes) -> np.ndarray:
    p = np.frombuffer(b, dtype=np.uint8)
    return np.stack([p & 0x0F, p >> 4], axis=-1).reshape(-1).astype(np.uint8)


def bytes_of_nibbles(s: np.ndarray) -> bytes:
    s = s.reshape(-1, 2)
    return (s[:, 0] | (s[:, 1] << 4)).astype(np.uint8).tobytes()


# ---- TLM2 ----


def tlm1_to_tlm2(blob: bytes) -> bytes:
    assert blob[:4] == MAGIC_TLM1, "not a TLM1 blob"
    hlen = struct.unpack("<I", blob[4:8])[0]
    htext = blob[8 : 8 + hlen].decode("utf-8")
    hdr = json.loads(htext)
    pay = blob[8 + hlen :]
    code_ranges, f16_ranges = [], []
    for t in hdr["tensors"]:
        code_ranges.append((t["off"], t["len"], {"ternary": "trit5", "int4": "nib4"}.get(t["fmt"], "raw")))
        f16_ranges.append((t["soff"], t["slen"]))
    nm = hdr.get("norms") or {}
    if nm.get("len"):
        f16_ranges.append((nm["off"], nm["len"]))
    covered = np.zeros(len(pay), dtype=bool)
    out = bytearray()
    codes = []
    for off, ln, kind in code_ranges:
        seg = pay[off : off + ln]
        if kind == "trit5" and seg and max(seg) >= 243:
            kind = "raw"
        if kind == "raw":
            continue  # left uncovered: goes to the raw stream below
        sym = trits_of(seg) if kind == "trit5" else nibbles_of(seg)
        e = enc_sym(sym, 3 if kind == "trit5" else 16)
        codes.append(
            {
                "off": off,
                "len": ln,
                "kind": kind,
                "codec": e["codec"],
                "counts": e["counts"],
                "eoff": len(out),
                "elen": len(e["blob"]),
            }
        )
        out += e["blob"]
        covered[off : off + ln] = True
    f16_ranges = [r for r in f16_ranges if r[1] > 0 and r[1] % 2 == 0]
    f16_ranges.sort()
    f16 = b"".join(pay[o : o + n] for o, n in f16_ranges)
    for o, n in f16_ranges:
        covered[o : o + n] = True
    fc, fb = enc_f16(f16)
    f16_meta = {"ranges": f16_ranges, "codec": fc, "eoff": len(out), "elen": len(fb)}
    out += fb
    raw_ranges, i = [], 0
    while i < len(pay):  # whatever is left (none for TLM files written by lm.export_tlm_bytes)
        if covered[i]:
            i += 1
            continue
        j = i
        while j < len(pay) and not covered[j]:
            j += 1
        raw_ranges.append((i, j - i))
        i = j
    rawb = b"".join(pay[o : o + n] for o, n in raw_ranges)
    rc, rb = ("zstd", _z(rawb)) if rawb else ("raw", b"")
    if len(rb) >= len(rawb):
        rc, rb = "raw", rawb
    raw_meta = {"ranges": raw_ranges, "codec": rc, "eoff": len(out), "elen": len(rb)}
    out += rb
    h2 = {"v": 2, "tlm1_header": htext, "plen": len(pay), "codes": codes, "f16": f16_meta, "raw": raw_meta}
    zh = _z(json.dumps(h2, separators=(",", ":")).encode())
    return MAGIC_TLM2 + struct.pack("<I", len(zh)) + zh + bytes(out)


def tlm2_to_tlm1(blob: bytes) -> bytes:
    assert blob[:4] == MAGIC_TLM2, "not a TLM2 blob"
    hlen = struct.unpack("<I", blob[4:8])[0]
    h2 = json.loads(_uz(blob[8 : 8 + hlen]))
    enc = blob[8 + hlen :]
    pay = bytearray(h2["plen"])
    for c in h2["codes"]:
        nsym = c["len"] * (5 if c["kind"] == "trit5" else 2)
        sym = dec_sym(c["codec"], enc[c["eoff"] : c["eoff"] + c["elen"]], nsym, c["counts"])
        pay[c["off"] : c["off"] + c["len"]] = (
            bytes_of_trits(sym) if c["kind"] == "trit5" else bytes_of_nibbles(sym)
        )
    for key in ("f16", "raw"):
        m = h2[key]
        if not m["ranges"]:
            continue
        data = dec_f16(m["codec"], enc[m["eoff"] : m["eoff"] + m["elen"]])
        p = 0
        for o, n in m["ranges"]:
            pay[o : o + n] = data[p : p + n]
            p += n
    hb = h2["tlm1_header"].encode("utf-8")
    return MAGIC_TLM1 + struct.pack("<I", len(hb)) + hb + bytes(pay)


def as_tlm1(blob: bytes) -> bytes:
    """TLM1 or TLM2 blob -> TLM1 blob."""
    return tlm2_to_tlm1(blob) if blob[:4] == MAGIC_TLM2 else blob


# ---- LCT3 ----


def _split(blob: bytes, magic: bytes) -> tuple[dict, bytes]:
    assert blob[:4] == magic, f"not an {magic.decode()} file"
    hcodec, hlen = struct.unpack("<BI", blob[4:9])
    hb = blob[9 : 9 + hlen]
    return json.loads(_uz(hb) if hcodec == 1 else hb), blob[9 + hlen :]


def _join(magic: bytes, header: dict, payload: bytes) -> bytes:
    h = json.dumps(header, separators=(",", ":")).encode()
    zh = _z(h)
    hcodec, hb = (1, zh) if len(zh) < len(h) else (0, h)
    return magic + struct.pack("<BI", hcodec, len(hb)) + hb + payload


def lct2_to_lct3(blob: bytes) -> bytes:
    hdr, pay = _split(blob, MAGIC_LCT2)
    out = bytearray()
    scales = bytearray()
    tens = []
    for t in hdr["tensors"]:
        t = dict(t)
        cb = pay[t["off"] : t["off"] + t["len"]]
        sb = pay[t["soff"] : t["soff"] + t["slen"]]
        t["off"], t["len"] = len(out), len(cb)
        t["soff"], t["slen"] = len(scales), len(sb)
        out += cb
        scales += sb
        tens.append(t)
    h3 = {k: v for k, v in hdr.items() if k not in ("tensors", "small", "vocab_lm")}
    h3["v"] = 3
    h3["tensors"] = tens
    sc, sbytes = enc_f16(bytes(scales))
    h3["scales"] = {"codec": sc, "off": len(out), "len": len(sbytes), "raw_len": len(scales)}
    out += sbytes
    sm = dict(hdr["small"])
    raw_small = pay[sm["off"] : sm["off"] + sm["len"]]
    if sm["codec"] == "zstd":
        raw_small = _uz(raw_small)
    smc, smb = enc_f16(raw_small)
    sm.update(codec=smc, off=len(out), len=len(smb), raw_len=len(raw_small))
    h3["small"] = sm
    out += smb
    if hdr.get("vocab_lm"):
        vm = hdr["vocab_lm"]
        t1 = pay[vm["off"] : vm["off"] + vm["len"]]
        t2 = tlm1_to_tlm2(t1)
        fmt, vb = ("tlm2", t2) if len(t2) < len(t1) else ("tlm1", t1)
        h3["vocab_lm"] = {"off": len(out), "len": len(vb), "fmt": fmt}
        out += vb
    return _join(MAGIC_LCT3, h3, bytes(out))


def lct3_to_lct2(blob: bytes) -> bytes:
    """An LCT2 blob with the same tensors (small tensors stored raw, built-in LM as TLM1); not byte-identical to the
    original LCT2 file, but every tensor decodes to the same values."""
    h3, pay = _split(blob, MAGIC_LCT3)
    sm3 = h3["scales"]
    scales = dec_f16(sm3["codec"], pay[sm3["off"] : sm3["off"] + sm3["len"]])
    out = bytearray()
    tens = []
    for t in h3["tensors"]:
        t = dict(t)
        cb = pay[t["off"] : t["off"] + t["len"]]
        sb = scales[t["soff"] : t["soff"] + t["slen"]]
        t["off"], t["len"] = len(out), len(cb)
        out += cb
        t["soff"], t["slen"] = len(out), len(sb)
        out += sb
        tens.append(t)
    h2 = {k: v for k, v in h3.items() if k not in ("tensors", "small", "scales", "vocab_lm")}
    h2["v"] = 2
    h2["tensors"] = tens
    sm = dict(h3["small"])
    raw_small = dec_f16(sm["codec"], pay[sm["off"] : sm["off"] + sm["len"]])
    sm.pop("raw_len", None)
    sm.update(codec="raw", off=len(out), len=len(raw_small))
    h2["small"] = sm
    out += raw_small
    if h3.get("vocab_lm"):
        vm = h3["vocab_lm"]
        vb = pay[vm["off"] : vm["off"] + vm["len"]]
        t1 = tlm2_to_tlm1(vb) if vm.get("fmt") == "tlm2" else vb
        h2["vocab_lm"] = {"off": len(out), "len": len(t1)}
        out += t1
    return _join(MAGIC_LCT2, h2, bytes(out))


def as_lct2(blob: bytes) -> bytes:
    """LCT2 or LCT3 blob -> LCT2 blob."""
    return lct3_to_lct2(blob) if blob[:4] == MAGIC_LCT3 else blob


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    src, dst = sys.argv[1], sys.argv[2]
    blob = open(src, "rb").read()
    if blob[:4] == MAGIC_TLM1:
        out = tlm1_to_tlm2(blob)
        assert tlm2_to_tlm1(out) == blob, "TLM2 round trip differs"
        check = "tlm1 bytes identical"
    elif blob[:4] == MAGIC_LCT2:
        out = lct2_to_lct3(blob)
        import tempfile, os, torch
        from .export_v2 import read_v2

        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.lct2"), os.path.join(d, "b.lct2")
            open(a, "wb").write(blob)
            open(b, "wb").write(out)
            ca, sa, _ = read_v2(a)
            cb, sb, _ = read_v2(b)
        assert ca == cb and set(sa) == set(sb), "config or tensor set differs"
        for k in sa:
            assert sa[k].shape == sb[k].shape and torch.equal(sa[k], sb[k]), f"{k} differs"
        check = f"{len(sa)} tensors identical"
    else:
        raise SystemExit(f"{src}: not an LCT2 or TLM1 file (already repacked?)")
    with open(dst, "wb") as f:
        f.write(out)
    print(
        json.dumps(
            {
                "in": src,
                "in_bytes": len(blob),
                "out": dst,
                "out_bytes": len(out),
                "saved_bytes": len(blob) - len(out),
                "check": check,
            }
        )
    )


if __name__ == "__main__":
    main()
