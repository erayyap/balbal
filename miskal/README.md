# miskal

CPU runtime for **miskal**, a family of tiny speech recognition models (Turkish and English, 6 to 8 MB). Written in Rust:
WAV in, text out, with no Python, PyTorch or ONNX at runtime. One 1.5 MB binary, one `.lct2` model file and the SentencePiece `.model`.

The name comes from the *miskal*, an old unit for weighing gold and pearls: small, but worth something.

## Models

The weights are not public yet.

| Model | Size | Language model | Runs in this engine |
|---|---|---|---|
| miskal-en | 5.9 MB | none | yes |
| miskal-en-lm | 5.9 MB + 2.0 MB | external (`.tlm`) | not yet: the engine decodes without the language model |
| miskal-tr | ~6 MB | none | in preparation |
| miskal-tr-lm | 7.9 MB | inside the model | not yet |

## Build

```bash
cargo build --release          # target/release/lct, x86-64-v3 baseline (AVX2 + FMA), see .cargo/config.toml
cargo test --release           # codec, fp16, streaming-mel and tight-packing unit tests
# CPUs without AVX2: RUSTFLAGS="-C target-cpu=x86-64" cargo build --release
```

`./build_release.sh` runs the tests and writes stripped binaries to `dist/` (`lct-x86_64-v3`, and `lct-x86_64` for CPUs
without AVX2). The binary needs glibc 2.34 or newer (Ubuntu 22.04+). The SIMD kernels are picked at run time:
AVX-512 VNNI, AVX-VNNI, AVX2 or scalar. `LCT_ISA=avx512|avxvnni|avx2|scalar` overrides the choice.

## Use

```bash
lct transcribe MODEL.lct2 SPM.model a.wav b.wav            # prints one line per file
lct manifest   MODEL.lct2 SPM.model in.jsonl out.jsonl     # rows need audio_path; writes {id, hyp, ids}; speed + RSS on stderr
               [--jobs N]                                  #   N utterances at once, one model in RAM (throughput)
lct bench      MODEL.lct2 a.wav --repeat 3                 # best wall time, RTFx, RSS
lct info       MODEL.lct2                                  # params, weight RAM, RSS after load
```

Options: `--loops N` (default: the model's own setting), `--decoder rnnt|beam|ctc`, `--beam K`,
`--kernel int8|f32|ref`, `--tight`, `--threads N`, `--jobs N` (manifest).
`--threads N` lowers the latency of one utterance (same output for any N); `--jobs N` is for throughput.
Input: WAV (PCM 8/16/24/32-bit or float), any sample rate and channel count (mixed to mono, resampled to 16 kHz).
Output: lowercase, numbers as words, no punctuation.

Speed and memory (miskal-en, int8, one thread, AVX-512 VNNI desktop CPU): a 5.9 s clip decodes in 14 ms (about 400x real time);
12.7 MB resident after load, 15.8 MB peak. The model file is read one tensor at a time and WAV files are streamed into the
front end, so neither is ever held whole.

| `--kernel` | weights in RAM | activations | accuracy |
|---|---|---|---|
| `int8` (default) | packed 2-bit ternary, 4-bit int3/int4 | int8 per token (absmax) | same WER as the PyTorch reference on FLEURS-TR, CER +0.01 |
| `f32` | the same packed weights | f32 | token-identical to the PyTorch reference |
| `ref` | one int8 code per weight | f32, plain loops | token-identical to the PyTorch reference (slow; parity reference) |

`--tight` stores ternary weights at 1.6 bits (5 trits per byte) and int3 at 3 bits: bit-exact, slightly slower.
Every ISA path (AVX-512 VNNI, AVX-VNNI, AVX2, scalar) gives bit-identical output.

## C API

`cargo build --release` also builds `target/release/liblct_engine.so` and `.a`; the header is `include/lct.h`.

```c
LctHandle *h = lct_load("miskal-en.lct2", "spm-en-1024-v1.model", /*kernel int8*/ 0, /*tight*/ 0, /*beam*/ 0);
char *text = lct_transcribe_file(h, "a.wav");          /* or lct_transcribe_pcm(h, samples, n, sample_rate) */
puts(text); lct_free_string(text); lct_free(h);
```

One handle can serve several threads at once (the model is read-only). Example: `examples/c/transcribe.c`.

## Design

- `.lct2` loader: zstd header, rANS-coded weight codes (constriction 0.5.0), fp16 scales and small tensors.
  Tensors are decoded and packed one at a time; the heap is trimmed after load.
- Front end: pre-emphasis, centred STFT (Hann, f64 real FFT), slaney mel, log. `MelStream` gives the same frames from any
  piece sizes; files are streamed through it.
- Encoder: a stride-8 convolutional stem, a prelude block, a shared core block stack looped several times (FiLM loop
  conditioning, loop embeddings, a CTC feedback path between passes), a coda block. Blocks: macaron SwiGLU, attention with
  QK-norm, RoPE and a sigmoid head gate, GLU depthwise convolution.
- Decoder: stateless RNN-T (greedy, or modified beam), CTC greedy fallback; SentencePiece detokenizer read straight from the protobuf.
- Int8 GEMM: rows in SIMD lanes, activations broadcast 4 bytes at a time, `vpdpbusd` (AVX-512 VNNI / AVX-VNNI) or
  `vpmaddubsw` (AVX2). Weight codes are stored unsigned and the offset is removed exactly with per-group activation sums.
- Attention: f32, tiled, softmax and head gate fused, no T x T matrix.

## Files

`src/lct2.rs` loader, `src/config.rs`, `src/mel.rs`, `src/model.rs` (encoder + RNN-T), `src/kernels.rs` (packed GEMM),
`src/attn.rs`, `src/ops.rs`, `src/linear.rs`, `src/pool.rs` (thread pool), `src/spm.rs`, `src/wav.rs`, `src/prof.rs`,
`src/capi.rs` (C API), `src/main.rs` (CLI).

The code is under the repository's Apache 2.0 license.
