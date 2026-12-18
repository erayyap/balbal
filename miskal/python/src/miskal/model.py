"""The miskal Rust engine (miskal/ in github.com/erayyap/balbal), prebuilt in miskal/_native, called through ctypes."""
import ctypes
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

from . import hub
from .audio import as_mono, read_audio

NATIVE = Path(__file__).resolve().parent / '_native'
# Audio longer than PIECE_SECONDS is cut at its quietest 100 ms between PIECE_MIN_SECONDS and PIECE_SECONDS; the pieces are decoded
# one by one. Quiet pieces are checked for energy variation before decoding.
PIECE_SECONDS, PIECE_MIN_SECONDS, SILENCE_DB = 40., 25., -65.
RATES = (1000, 768000)


def _x86_v3():
    """True when this x86-64 CPU runs the AVX2 + FMA build."""
    if sys.platform == 'win32':
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))   # PF_AVX2_INSTRUCTIONS_AVAILABLE
    try:
        flags = set(next(line for line in open('/proc/cpuinfo', encoding='utf-8') if line.startswith('flags')).split(':', 1)[1].split())
    except (OSError, StopIteration):
        return False
    return {'avx2', 'bmi1', 'bmi2', 'f16c', 'fma', 'movbe'} <= flags


def library_path():
    """The engine library for this platform and CPU (MISKAL_LIB names another build)."""
    if os.getenv('MISKAL_LIB'): return Path(os.environ['MISKAL_LIB'])
    if sys.platform == 'darwin': return NATIVE / 'liblct_engine.dylib'
    name = 'lct_engine' if sys.platform == 'win32' else 'liblct_engine'
    suffix = '.dll' if sys.platform == 'win32' else '.so'
    if platform.machine().lower() in ('x86_64', 'amd64'): name += '_v3' if _x86_v3() else '_v2'
    return NATIVE / (name + suffix)


_lib = None


def library():
    global _lib
    if _lib is None:
        path = library_path()
        if not path.is_file():
            raise OSError(f'miskal: no engine library for this platform ({path.name}); build miskal/ from '
                          'github.com/erayyap/balbal and set MISKAL_LIB to the library')
        lib = ctypes.CDLL(str(path))
        lib.lct_load_json.restype = ctypes.c_void_p
        lib.lct_load_json.argtypes = [ctypes.c_char_p] * 3
        lib.lct_transcribe_pcm.restype = ctypes.c_void_p   # char *, freed with lct_free_string
        lib.lct_transcribe_pcm.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]
        lib.lct_free_string.restype = None
        lib.lct_free_string.argtypes = [ctypes.c_void_p]
        lib.lct_free.restype = None
        lib.lct_free.argtypes = [ctypes.c_void_p]
        lib.lct_last_error.restype = ctypes.c_char_p
        lib.lct_version.restype = ctypes.c_char_p
        _lib = lib
    return _lib


def engine_version():
    return library().lct_version().decode()


def default_threads(model):
    return int(os.getenv('MISKAL_THREADS') or min(hub.MODELS[model]['threads'], os.cpu_count() or 1))


def pieces(wave, rate, size=PIECE_SECONDS, least=PIECE_MIN_SECONDS):
    """Start / end samples of the pieces of a long waveform; audio up to `size` seconds is one piece."""
    n, step, out, start = len(wave), max(1, rate // 10), [], 0
    while n - start > size * rate:
        low, high = start + int(least * rate), start + int(size * rate)
        frames = wave[low:high][:(high - low) // step * step].reshape(-1, step)
        cut = low + int(np.argmin((frames.astype(np.float64) ** 2).mean(1))) * step + step // 2
        out.append((start, cut)); start = cut
    out.append((start, n))
    return out


def loud(wave, floor_db=SILENCE_DB):
    """True when the RMS reaches floor_db dBFS."""
    if not len(wave): return False
    rms = float(np.sqrt(np.mean(np.square(wave, dtype=np.float64))))
    return rms > 0 and 20 * np.log10(rms) >= floor_db


def _prepare_piece(wave, rate):
    """Keep ordinary audio unchanged. Rescue quiet, varying speech before native RMS normalization."""
    if loud(wave):
        return wave
    # Require at least two 20 ms frames 6 dB above the piece RMS. This rejects
    # stationary hiss, DC and isolated clicks without boosting the noise floor.
    width = max(1, rate // 50)
    frames = len(wave) // width
    if frames < 2:
        return None
    power = np.square(wave, dtype=np.float64)
    mean = power.mean()
    if mean < 1e-9:  # -90 dBFS, near the 16-bit quantization floor
        return None
    energy = power[:frames * width].reshape(frames, width).mean(axis=1)
    if np.count_nonzero(energy >= 4 * mean) < 2:
        return None
    # 30 dB brings the piece above the native -65 dBFS normalization floor.
    return wave * 32


class Model:
    """A loaded model. Load once, reuse.

    model       'miskal-en' (default, 5.9 MB) or 'miskal-en-lm' (+ 1.9 MB language model, more accurate, slower)
    threads     engine threads (default: MISKAL_THREADS, else 3 for miskal-en and 1 for miskal-en-lm); process-wide, the last loaded
                model's setting holds
    model_dir   a folder holding the model's files, instead of the download
    model_file  a .fry or legacy .lct2 weights file to use instead of the downloaded one (for example one rebuilt by load_from_images)
    cache_dir   where downloads go (default: MISKAL_HOME, else ~/.cache/miskal)
    settings    engine decoder options over the model's own, e.g. {'beam': 4} or {'preset': None} for greedy decoding
    """

    def __init__(self, model=hub.DEFAULT_MODEL, threads=None, model_dir=None, model_file=None, cache_dir=None, settings=None, device=None):
        self._handle = None
        hub.files(model)   # raises for an unknown name before anything is downloaded
        spec = hub.MODELS[model]
        folder = Path(model_dir) if model_dir is not None else hub.download(model, cache_dir=cache_dir)
        weights = Path(model_file) if model_file is not None else folder / spec['model']
        if model_file is None and not weights.is_file() and weights.with_suffix('.lct2').is_file():
            weights = weights.with_suffix('.lct2')
        self.name, self.threads = model, max(1, int(threads or default_threads(model)))
        options = {k: v for k, v in {**spec['options'], **(settings or {})}.items() if v is not None}
        self.device = str(device or os.getenv('MISKAL_DEVICE') or 'cpu').lower()
        if self.device != 'cpu': options['device'] = self.device
        options['threads'] = self.threads
        if spec['lm'] and options.get('preset'): options['lm'] = str(folder / spec['lm'])
        for path in (weights, folder / spec['tokenizer'], *([folder / spec['lm']] if 'lm' in options else [])):
            if not path.is_file(): raise FileNotFoundError(f'miskal: no such file: {path}')
        self._lib = library()
        self._handle = self._lib.lct_load_json(str(weights).encode(), str(folder / spec['tokenizer']).encode(), json.dumps(options).encode())
        if not self._handle: raise ValueError(f'miskal: {self._lib.lct_last_error().decode(errors="replace")}')

    def __del__(self):
        handle, self._handle = getattr(self, '_handle', None), None
        if handle: self._lib.lct_free(handle)

    def __repr__(self):
        return f'miskal.Model({self.name!r}, device={self.device!r}, threads={self.threads})'

    def _decode(self, wave, rate):
        out = self._lib.lct_transcribe_pcm(self._handle, wave.ctypes.data_as(ctypes.c_void_p), len(wave), rate)
        if not out: raise ValueError(f'miskal: {self._lib.lct_last_error().decode(errors="replace") or "decoding failed"}')
        try:
            return ctypes.string_at(out).decode('utf-8', errors='replace').strip()
        finally:
            self._lib.lct_free_string(out)

    def stream(self, sample_rate=16000, **options):
        """Live mono audio. Times in seconds: chunk=.32, endpoint=.5, max_segment=8."""
        from ._stream import LiveStream
        return LiveStream(self._stream_text, sample_rate, **options)

    def _stream_text(self, wave, rate):
        return self._decode(wave, rate) if loud(wave) else ''

    def transcribe_stream(self, pieces, sample_rate=16000, **options):
        """Yield partial and final events from an iterable of PCM chunks."""
        stream = self.stream(sample_rate, **options)
        for piece in pieces:
            yield from stream.accept(piece)
        yield from stream.finish()

    def transcribe(self, audio, sample_rate=None):
        """Speech -> {'text', 'no_speech', 'duration_seconds', 'inference_seconds', 'realtime_factor', 'model'}.
        audio: a file path, or a waveform array at `sample_rate` (default 16000). Text is lowercase, numbers as words, no punctuation."""
        if isinstance(audio, (str, os.PathLike)):
            wave, rate = read_audio(audio)
        else:
            wave, rate = as_mono(audio), int(sample_rate or 16000)
        if not len(wave) or not np.isfinite(wave).all(): raise ValueError('miskal: empty or non-finite audio')
        if not RATES[0] <= rate <= RATES[1]: raise ValueError(f'miskal: unsupported sample rate {rate}')
        started = time.perf_counter()
        chunks = (_prepare_piece(wave[a:b], rate) for a, b in pieces(wave, rate))
        texts = [self._decode(chunk, rate) for chunk in chunks if chunk is not None]
        elapsed = time.perf_counter() - started
        text = ' '.join(t for t in texts if t)
        return dict(text=text, no_speech=not text, duration_seconds=len(wave) / rate, inference_seconds=elapsed,
                    realtime_factor=len(wave) / rate / elapsed if elapsed else None, model=self.name)


def load(model=hub.DEFAULT_MODEL, **options):
    """Model(model, **options)."""
    return Model(model, **options)


_loaded = {}


def transcribe(audio, sample_rate=None, model=hub.DEFAULT_MODEL, *, device=None):
    """One-call form: the model is loaded on first use and kept."""
    key = model, device or os.getenv('MISKAL_DEVICE') or 'cpu'
    if key not in _loaded: _loaded[key] = Model(model, device=key[1])
    return _loaded[key].transcribe(audio, sample_rate)
