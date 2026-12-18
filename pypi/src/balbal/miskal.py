"""miskal: tiny speech recognition models (miskal-en 5.9 MB, miskal-en-lm 7.7 MB) on the miskal Rust engine, through the same
balbal API.

    model = balbal.load('miskal-en')            # or miskal-en-lm (+ 1.9 MB language model)
    print(model.transcribe('speech.wav')['text'])

The engine is liblct_engine (miskal/ in github.com/erayyap/balbal), prebuilt in balbal/_native: Linux / Windows x86-64 as an
x86-64-v3 (AVX2 + FMA) and an x86-64-v2 build, picked per CPU like the operator library (the GEMM kernels pick AVX-512 VNNI /
AVX-VNNI / AVX2 at run time either way); macOS arm64 runs its portable kernels. BALBAL_MISKAL_LIB points at another build.

Each registry model decodes with the settings behind its reported scores (hub.MISKAL: RNN-T beam 8, three encoder passes with
0 / 427 / 853 samples of front padding rescored together, input RMS-normalised to -20 dBFS; the -lm models add their language
model). Output: lowercase words, numbers as words, no punctuation (a model of a language with an ITN in balbal.lang gets it unless
itn=False).
Live audio uses segment mode. No per-word timestamps or hotwords. Audio longer than
PIECE_SECONDS is cut at its quietest 100 ms between PIECE_MIN_SECONDS and PIECE_SECONDS of each piece and the pieces are
decoded one by one.
"""
from __future__ import annotations
import ctypes
import json
import os
from pathlib import Path
import sys
import time
import warnings

import numpy as np

from . import hub, lang
from .audio import SAMPLE_RATE, canonical_audio, read_audio
from .engine import Model, cpu_level, default_threads

HERE = Path(__file__).resolve().parent
# Long audio: decoding 2.5 min in one pass costs a lot (VoxPopuli joined into 8 x 2.5 min, miskal-en WER / CER: one pass 11.91 / -,
# 30 s pieces 8.38 / 4.13, 40 s 8.13 / 4.09, 60 s 8.38, 90 s 9.74). 40 s keeps every clip of the reported test sets whole.
PIECE_SECONDS, PIECE_MIN_SECONDS = 40., 25.
# A piece below this RMS (dBFS) is silence: not decoded, empty text. The engine's RMS normalisation leaves such input as it is, and
# miskal-en writes a short phrase over it ('okay' over 3 s of digital silence). Louder non-speech (noise, hum) is decoded as it is
# and can come out as a short phrase too ('thank you'): no_speech only says the text is empty (no word confidences here).
SILENCE_DB = -65.


def library_path():
    """The engine library for this platform and CPU (BALBAL_MISKAL_LIB overrides)."""
    if os.getenv('BALBAL_MISKAL_LIB'): return Path(os.environ['BALBAL_MISKAL_LIB'])
    if sys.platform == 'darwin': return HERE / '_native' / 'liblct_engine.dylib'
    level = 'v2' if cpu_level() == 'v2' else 'v3'
    if sys.platform == 'win32': return HERE / '_native' / f'lct_engine_{level}.dll'
    return HERE / '_native' / f'liblct_engine_{level}.so'


_lib = None


def library():
    global _lib
    if _lib is None:
        path = library_path()
        if not path.is_file():
            raise OSError(f'the miskal engine library is missing ({path.name}); this balbal build has no miskal engine for '
                          f'{sys.platform}. Build miskal/ from github.com/erayyap/balbal and set BALBAL_MISKAL_LIB to its library.')
        lib = ctypes.CDLL(str(path))
        lib.lct_load_json.restype = ctypes.c_void_p
        lib.lct_load_json.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        lib.lct_transcribe_pcm.restype = ctypes.c_void_p   # char *, freed with lct_free_string
        lib.lct_transcribe_pcm.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.c_uint32]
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


def pieces(wave, size=PIECE_SECONDS, least=PIECE_MIN_SECONDS):
    """Start / end samples of the pieces of a long waveform: each piece ends at the quietest 100 ms (lowest RMS) between `least` and
    `size` seconds after its start; the last piece runs to the end. Audio up to `size` seconds is one piece."""
    n, step, out, start = len(wave), SAMPLE_RATE // 10, [], 0
    while n - start > size * SAMPLE_RATE:
        lo, hi = start + int(least * SAMPLE_RATE), start + int(size * SAMPLE_RATE)
        frames = wave[lo:hi][:(hi - lo) // step * step].reshape(-1, step)
        cut = lo + int(np.argmin((frames.astype(np.float64) ** 2).mean(1))) * step + step // 2
        out.append((start, cut)); start = cut
    out.append((start, n))
    return out


def loud(wave, floor_db=SILENCE_DB):
    """True when the waveform's RMS reaches floor_db dBFS (else it is silence)."""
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


class MiskalModel(Model):
    """A loaded miskal model; made by balbal.load / balbal.Model for a miskal name (Model(...) returns this class for them).

    model      'miskal-en' or 'miskal-en-lm' (+ 1.9 MB language model)
    threads    engine threads (default: BALBAL_THREADS, else min(8, CPU count); the three encoder passes run in parallel, so more
               than 3 rarely help). The engine's thread count is process-wide: the last loaded model's setting holds
    model_dir  a local folder with the model's files (hub.MISKAL names them) instead of the download
    revision   Hugging Face revision (default: the one this release was tested with)
    settings   decoder options over the model's own (hub.MISKAL 'options'), e.g. {'beam': 4} or {'preset': None} for greedy decoding
    runtime    ignored (one engine); the result says 'miskal'
    """

    def __init__(self, model='miskal-en', runtime='fast', threads=None, model_dir=None, revision=None, cache_dir=None, settings=None, device=None):
        name = hub.model_name(model)
        if name not in hub.MISKAL: raise ValueError(f'{model!r} is not a miskal model ({", ".join(hub.MISKAL)})')
        spec = hub.MISKAL[name]
        self.source, self.revision, self.cache_dir = name, revision, cache_dir
        self.threads = int(threads or default_threads())
        self.model_dir = Path(model_dir) if model_dir is not None else hub.download(name, revision=revision, cache_dir=cache_dir)
        self.model = self.family = name
        self.languages = list(spec['languages'])
        self.language = lang.get(self.languages[0])
        self.info = dict(model=name, name=name, languages=self.languages, itn=self.languages[0] if self.language.itn else None,
                         long_windows=(PIECE_SECONDS, 0.), frame_samples=None)
        self._itn = lang.itn_functions(self.info['itn'])
        self.runtime, self.hop, self.decoder = 'miskal', None, None
        self.settings = {**spec['options'], **(settings or {})}
        options = {k: v for k, v in self.settings.items() if v is not None}
        self.device = str(device or os.getenv('BALBAL_DEVICE') or 'cpu').lower()
        if self.device != 'cpu': options['device'] = self.device
        options['threads'] = self.threads
        if spec.get('lm'): options['lm'] = str(self.model_dir / spec['lm'])
        lib = library()
        weights = self.model_dir / spec['model']
        if not weights.is_file() and weights.with_suffix('.lct2').is_file():
            weights = weights.with_suffix('.lct2')
        self._handle = lib.lct_load_json(str(weights).encode(), str(self.model_dir / spec['tokenizer']).encode(),
                                         json.dumps(options).encode())
        if not self._handle: raise ValueError(f'miskal: {lib.lct_last_error().decode(errors="replace")}')
        self._lib = lib

    def __del__(self):
        handle, self._handle = getattr(self, '_handle', None), None
        if handle: self._lib.lct_free(handle)

    def __repr__(self):
        return f'balbal.Model({self.model!r}, runtime=\'miskal\', device={self.device!r}, threads={self.threads})'

    def text(self, wave):
        """Mono float32 16 kHz waveform -> the engine's text (lowercase words), one decode."""
        wave = np.ascontiguousarray(wave, dtype=np.float32)
        out = self._lib.lct_transcribe_pcm(self._handle, wave.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(wave), SAMPLE_RATE)
        if not out: raise ValueError(f'miskal: {self._lib.lct_last_error().decode(errors="replace") or "decoding failed"}')
        try:
            return ctypes.string_at(out).decode('utf-8', errors='replace').strip()
        finally:
            self._lib.lct_free_string(out)

    def transcribe(self, audio, sample_rate=None, *, hotwords=None, itn=True, chunk_seconds=None, overlap_seconds=None):
        """Speech -> {'text', 'words' (empty: no word timings), 'no_speech' (the text is empty: silence, or nothing
        decoded), 'duration_seconds', 'inference_seconds', 'realtime_factor', 'model', 'runtime'}. audio: a file path or a waveform array at `sample_rate` (default 16000), as balbal.Model.transcribe.
        hotwords: not supported (ignored with a warning). chunk_seconds: longest piece (default PIECE_SECONDS)."""
        if isinstance(audio, (str, os.PathLike)):
            wave = read_audio(audio)
        else:
            wave = canonical_audio(audio, sample_rate or SAMPLE_RATE)
        if hotwords: warnings.warn('balbal: miskal models do not take hotwords; ignored')
        size = float(chunk_seconds or PIECE_SECONDS)
        t0 = time.perf_counter()
        cuts = pieces(wave, size, min(PIECE_MIN_SECONDS, size * 2 / 3))
        chunks = (_prepare_piece(wave[a:b], SAMPLE_RATE) for a, b in cuts)
        texts = [self.text(chunk) for chunk in chunks if chunk is not None]
        elapsed = time.perf_counter() - t0
        text = ' '.join(t for t in texts if t)
        if itn and self._itn: text = self._itn[0](text)
        return dict(text=text, words=[], no_speech=not text, model=self.model, runtime=self.runtime, duration_seconds=len(wave) / SAMPLE_RATE,
                    inference_seconds=elapsed, realtime_factor=len(wave) / SAMPLE_RATE / elapsed if elapsed else None)

    def forward(self, wave):
        raise NotImplementedError('miskal models have no CTC emission output here; use transcribe()')

    def _require_streaming(self):
        return  # segment streaming uses text(), without CTC emissions

    def _stream_text(self, wave, rate):
        return self.text(wave) if loud(wave) else ''
