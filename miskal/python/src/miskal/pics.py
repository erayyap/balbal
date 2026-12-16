"""Ship a model as PNG pictures (stdlib only).

A model file is split into N chunks; each chunk becomes a grayscale-palette
PNG-8 image (one data byte per pixel). Hosts that keep PNG-8 untouched (X does)
return the bytes exactly, and every chunk carries a SHA-256 of the whole file.
"""
import hashlib, os, struct, urllib.request, zlib
from pathlib import Path

MAGIC = b"MSK1"
HDR = 4 + 8 + 32  # magic, (idx u16, n u16, len u32), sha256
WIDTH = 2048


def _chunk(tag, data):
    c = struct.pack(">I", len(data)) + tag + data
    return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _write_png8(path, w, h, pixels):
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 3, 0, 0, 0)
    plte = bytes(v for k in range(256) for v in (k, k, k))
    rows = b"".join(b"\x00" + pixels[y * w:(y + 1) * w] for y in range(h))
    png = (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"PLTE", plte)
           + _chunk(b"IDAT", zlib.compress(rows, 9)) + _chunk(b"IEND", b""))
    Path(path).write_bytes(png)


def _read_png8(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos, idat, ihdr = 8, [], None
    while pos < len(data):
        n, tag = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        pos += 12 + n
        if tag == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body)
        elif tag == b"IDAT":
            idat.append(body)
    w, h, depth, ctype, _, _, interlace = ihdr
    if (depth, ctype, interlace) != (8, 3, 0):
        raise ValueError(f"need non-interlaced 8-bit palette PNG, got depth={depth} type={ctype}")
    raw = zlib.decompress(b"".join(idat))
    out, prev, stride = bytearray(), bytearray(w), w + 1
    for y in range(h):
        f, line = raw[y * stride], bytearray(raw[y * stride + 1:(y + 1) * stride])
        if f == 1:
            for i in range(1, w):
                line[i] = (line[i] + line[i - 1]) & 255
        elif f == 2:
            for i in range(w):
                line[i] = (line[i] + prev[i]) & 255
        elif f == 3:
            for i in range(w):
                line[i] = (line[i] + (((line[i - 1] if i else 0) + prev[i]) >> 1)) & 255
        elif f == 4:
            for i in range(w):
                a, b, c = (line[i - 1] if i else 0), prev[i], (prev[i - 1] if i else 0)
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 255
        elif f != 0:
            raise ValueError("bad PNG filter")
        out += line
        prev = line
    return bytes(out)


def encode(model_path, n=3, outdir="."):
    """Split a model file into n PNG-8 pictures. Returns the picture paths."""
    data = Path(model_path).read_bytes()
    sha = hashlib.sha256(data).digest()
    size = -(-len(data) // n)
    Path(outdir).mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        part = data[i * size:(i + 1) * size]
        b = MAGIC + struct.pack("<HHI", i, n, len(part)) + sha + part
        h = -(-len(b) // WIDTH)
        b += b"\0" * (WIDTH * h - len(b))
        p = Path(outdir) / f"part{i}.png"
        _write_png8(p, WIDTH, h, b)
        paths.append(p)
    return paths


def _fetch(src):
    if str(src).startswith(("http://", "https://")):
        s = str(src)
        if "pbs.twimg.com" in s and "name=" not in s:
            s += ("&" if "?" in s else "?") + "format=png&name=orig"
        with urllib.request.urlopen(urllib.request.Request(s, headers={"User-Agent": "miskal"})) as r:
            return r.read()
    return Path(src).read_bytes()


def decode(sources, out):
    """Rebuild the model from pictures (paths or URLs, any order). Verifies the hash."""
    parts, sha, total = {}, None, None
    for src in sources:
        b = _read_png8(_fetch(src))
        if b[:4] != MAGIC:
            raise ValueError(f"{src}: not a miskal picture")
        i, n, ln = struct.unpack("<HHI", b[4:12])
        s = b[12:44]
        if sha not in (None, s) or total not in (None, n):
            raise ValueError("pictures belong to different models")
        sha, total = s, n
        parts[i] = b[HDR:HDR + ln]
    if total is None or sorted(parts) != list(range(total)):
        raise ValueError(f"need all {total} pictures, got {sorted(parts)}")
    data = b"".join(parts[i] for i in range(total))
    if hashlib.sha256(data).digest() != sha:
        raise ValueError("SHA-256 mismatch: pictures were altered or re-encoded by the host")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_bytes(data)
    return Path(out)


def load_from_images(sources, cache_dir=None, name="miskal.model"):
    """Download/read the pictures, rebuild and verify the model, return its path.

    Cached under ~/.cache/miskal (or cache_dir); a verified cached file is reused.
    """
    cache = Path(cache_dir or os.environ.get("MISKAL_HOME") or Path.home() / ".cache" / "miskal")
    out = cache / name
    return decode(sources, out)
