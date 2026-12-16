"""Audio input: WAV is read here (PCM 8/16/24/32-bit or float, any rate and channel count); anything else goes through FFmpeg.
The result is mono float32 at the file's own rate; the engine resamples."""
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np


def parse_wav(data):
    """WAV bytes -> (mono float32, rate), or None when this is not a WAV encoding read here."""
    if len(data) < 12 or data[:4] != b'RIFF' or data[8:12] != b'WAVE': return None
    position, fmt, body = 12, None, None
    while position + 8 <= len(data):
        tag, size = struct.unpack('<4sI', data[position:position + 8])
        chunk = data[position + 8:position + 8 + size]
        if tag == b'fmt ' and len(chunk) >= 16:
            code, channels, rate = struct.unpack('<HHI', chunk[:8])
            bits = struct.unpack('<H', chunk[14:16])[0]
            if code == 0xFFFE and len(chunk) >= 26: code = struct.unpack('<H', chunk[24:26])[0]
            fmt = code, channels, rate, bits
        elif tag == b'data':
            body = chunk
        position += 8 + size + (size & 1)
    if fmt is None or body is None: return None
    code, channels, rate, bits = fmt
    if not channels or not rate or (code, bits) not in {(1, 8), (1, 16), (1, 24), (1, 32), (3, 32), (3, 64)}: return None
    body = body[:len(body) - len(body) % (bits // 8 * channels)]
    if code == 3:
        x = np.frombuffer(body, f'<f{bits // 8}').astype(np.float32)
    elif bits == 8:
        x = (np.frombuffer(body, np.uint8).astype(np.float32) - 128) / 128
    elif bits == 24:
        b = np.frombuffer(body, np.uint8).reshape(-1, 3).astype(np.int32)
        x = (((b[:, 0] << 8 | b[:, 1] << 16 | b[:, 2] << 24) >> 8) / 8388608).astype(np.float32)
    else:
        x = (np.frombuffer(body, f'<i{bits // 8}') / float(1 << (bits - 1))).astype(np.float32)
    if channels > 1: x = x.reshape(-1, channels).mean(axis=1, dtype=np.float32)
    return np.ascontiguousarray(x, np.float32), rate


def read_audio(path):
    """(mono float32, sample rate) of an audio or video file."""
    path = Path(path).expanduser()
    parsed = parse_wav(path.read_bytes()) if path.suffix.lower() in ('.wav', '.wave', '') else None
    if parsed: return parsed
    if not shutil.which('ffmpeg'): raise ValueError(f'reading {path.name} needs FFmpeg on PATH (WAV files do not)')
    done = subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-protocol_whitelist', 'file,pipe', '-i',
                           str(path.resolve(strict=True)), '-map', '0:a:0', '-vn', '-ac', '1', '-c:a', 'pcm_f32le', '-f', 'wav', 'pipe:1'],
                          capture_output=True, timeout=600)
    parsed = None if done.returncode else parse_wav(done.stdout)
    if not parsed: raise ValueError('audio conversion failed: ' + done.stderr.decode(errors='replace').strip()[-500:])
    return parsed


def as_mono(audio):
    """A waveform array ([samples] or [samples, channels]; float, or integer PCM) -> mono float32 in [-1, 1]."""
    x = np.asarray(audio)
    if x.dtype == np.uint8: x = (x.astype(np.float32) - 128) / 128
    elif np.issubdtype(x.dtype, np.signedinteger): x = x.astype(np.float32) / float(np.iinfo(x.dtype).max + 1)
    x = np.asarray(x, np.float32)
    if x.ndim == 2: x = x.mean(axis=1, dtype=np.float32)
    if x.ndim != 1: raise ValueError('audio must be [samples] or [samples, channels]')
    return np.ascontiguousarray(x)
