# miskal

Tiny English speech recognition with a 5.9 MB model and a Rust engine. The default CPU path needs only NumPy. Neither PyTorch nor ONNX Runtime is required.

```bash
pip install miskal
miskal run speech.wav
```

The first run downloads the model (5.9 MB, once) from [freyavoice/miskal-en](https://huggingface.co/freyavoice/miskal-en).

### Optional NVIDIA GPU on Linux

Install CUDA 12 or 13 with matching cuBLAS on the shared library path. Use `miskal run --provider cuda speech.wav`, `miskal.load(device="cuda:0")` or set `MISKAL_DEVICE=cuda`. CUDA requests fail if the runtime cannot load. The Rust engine keeps FP32 projection weights on GPU and reuses input and output buffers. Attention, nonlinearities and decoding stay on CPU. Transfers can make this slower than CPU, especially for short clips. FP32 projections can produce different transcripts from the default int8 CPU kernels.

The name comes from the *miskal*, an old unit for weighing gold and pearls: small, but worth something.

| Model | Download | Mean WER / CER over 7 English test sets | Speed |
|---|---|---|---|
| **miskal-en** (default) | 5.9 MB | 11.34 / 6.30 % | 130x real time (3 threads) |
| **miskal-en-lm** | 7.7 MB | 10.67 / 6.15 % | 50x real time (1 thread) |

Speed on a desktop CPU with AVX-512 (Ryzen AI MAX+ 395). Scores per test set are on the model page.

Output is lowercase English: numbers as words, no punctuation, no word timestamps. Noise without speech can come out as a short
phrase ("thank you"); silence gives empty text.

## Live transcription

Both English models accept live mono audio. Feed float samples in [-1, 1], int16 arrays or little-endian int16 bytes.

```python
import miskal

model = miskal.load()
stream = model.stream(sample_rate=16000)
import sys
for piece in iter(lambda: sys.stdin.buffer.read(1600), b''):
    for event in stream.accept(piece):
        print(event)
for event in stream.finish():
    print(event)
print(stream.transcript())
```

For an iterable of chunks, use `for event in model.transcribe_stream(chunks): ...`.
From a shell, pipe raw PCM into `miskal live --sample-rate 16000` for one JSON event per line.

Each update re-decodes the open segment every `chunk` seconds (default 0.32, rounded to a 20 ms frame).
Replace the current partial with each update. Its `stable` prefix is the agreement between two passes and can change.
A `final` closes the segment after a quiet pause (`endpoint=0.5`), at the length limit (`max_segment=8`, preferring
a short pause near the limit), or on `finish()`. Times are in seconds. Long uninterrupted speech can split mid-word.
The transcript contains finals only. Increasing `chunk` reduces CPU use at the cost of slower updates.

## Command line

```bash
miskal run speech.wav                       # text (also: miskal speech.wav)
miskal run -m miskal-en-lm a.wav b.wav      # with the language model
miskal run recordings/                      # every audio file in a folder
miskal run --json -o out/ recordings/       # one JSON file per audio file: text and timings
miskal download                             # fetch the model files now
```

WAV files are read directly; MP3, M4A, FLAC, OGG and video files need [FFmpeg](https://ffmpeg.org) on the PATH.

## Python

```python
import miskal

print(miskal.transcribe('speech.wav')['text'])

model = miskal.load('miskal-en-lm')                  # load once, reuse
result = model.transcribe(samples, sample_rate=8000) # a NumPy waveform at any sample rate
```

`transcribe` returns `text`, `no_speech`, `duration_seconds`, `inference_seconds`, `realtime_factor` and `model`. Audio longer
than 40 s is cut at quiet points and decoded piece by piece.

`MISKAL_HOME` moves the download folder (default `~/.cache/miskal`), `MISKAL_THREADS` sets the engine threads. To work offline,
run `miskal download` once, or pass `model_dir=` / `--model-dir` with the model files.

## Platforms

Wheels for Linux (x86-64 and ARM64, glibc 2.28+), macOS (Apple Silicon and Intel) and Windows (x86-64), Python 3.9+.
The kernels are picked at run time: AVX2 / AVX-512 on x86-64, NEON (dot product, i8mm) on 64-bit ARM. On one thread of an
Apple M1 or of a Neoverse N2 server core miskal-en runs at 17x real time or better.

## A model made of pictures

The model file also survives as three PNG pictures (one byte per pixel, with a SHA-256 check):

```python
path = miskal.load_from_images(['part0.png', 'part1.png', 'part2.png'])   # paths or URLs
model = miskal.load(model_file=path)
```

`miskal pics-encode model.lct2 -n 3 -o pics/` writes such pictures.

## Source and license

The engine and this package are in [github.com/erayyap/balbal](https://github.com/erayyap/balbal/tree/main/miskal) under `miskal/`.
Code and miskal-en weights: Apache 2.0.
