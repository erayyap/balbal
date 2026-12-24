# miskal

CPU runtime for **miskal**, a family of tiny speech recognition models (Turkish and English, 6 to 8 MB). Written in Rust:
WAV in, text out, with no Python, PyTorch or ONNX at runtime. One 1.6 MB binary, one `.fry` model file (plus a `.tlm`
language model for miskal-en-lm) and the SentencePiece `.model`.

The name comes from the *miskal*, an old unit for weighing gold and pearls: small, but worth something.

[Train Miskal English](training/) with PyTorch and export acoustic and language models for this runtime.

## Models

From Python or the command line, install the [`miskal` package](python/) (this engine prebuilt, model downloaded on first use):

```bash
pip install miskal
miskal run speech.wav
```

miskal-en (and miskal-en-lm) is on Hugging Face: [freyavoice/miskal-en](https://huggingface.co/freyavoice/miskal-en), Apache 2.0.

| Model | Size | Language model | Command |
|---|---|---|---|
| miskal-en | 5.9 MB | none | `lct transcribe miskal-en.fry spm-en-1024-v1.model a.wav` |
| miskal-en-lm | 5.9 MB + 1.9 MB | external (`.tlm`) | `... --preset en --lm miskal-en-lm.tlm` |
| miskal-tr | 5.9 MB | none | `lct transcribe miskal-tr.lct2 spm-tren-2048-v1.model a.wav --preset tr` |
| miskal-tr-lm | 7.7 MB | inside the model | `lct transcribe miskal-tr-lm.lct2 spm-tren-2048-v1.model a.wav --preset tr` |

Freya acoustic models use `.fry`. The engine reads the container version (`LCT2` or `LCT3`) from the header.
Existing `.lct2` files work unchanged. The English [v1 weights](https://huggingface.co/freyavoice/miskal-en/resolve/v1/miskal-en.lct2)
are byte-for-byte identical to `miskal-en.fry`.

## Build

```bash
cargo build --release          # target/release/lct, x86-64-v3 baseline (AVX2 + FMA), see .cargo/config.toml
cargo test --release           # codec, fp16, streaming-mel, tight-packing and attention-kernel unit tests
# CPUs without AVX2: RUSTFLAGS="-C target-cpu=x86-64" cargo build --release
```

`./build_release.sh` runs the tests and writes stripped binaries to `dist/` (`lct-x86_64-v3`, and `lct-x86_64` for CPUs
without AVX2). The binary needs glibc 2.34 or newer (Ubuntu 22.04+). The SIMD kernels are picked at run time:
AVX-512 VNNI, AVX-VNNI, AVX2 or scalar on x86-64; SMMLA (i8mm), SDOT (dot product) or plain NEON on 64-bit ARM.
`LCT_ISA=avx512|avxvnni|avx2|dotprod|neon|scalar` overrides the choice.

## Use

```bash
lct transcribe MODEL.fry SPM.model a.wav b.wav            # prints one line per file
lct manifest   MODEL.fry SPM.model in.jsonl out.jsonl     # rows need audio_path; writes {id, hyp, ids}; speed + RSS on stderr
               [--jobs N]                                  #   N utterances at once, one model in RAM (throughput)
lct bench      MODEL.fry a.wav --repeat 3                 # best wall time, RTFx, RSS
lct info       MODEL.fry [--lm FILE.tlm]                  # params, weight RAM, RSS after load, language models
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

## Language-model decoding

`--preset tr|en` runs the decoding behind the models' reported scores: RMS normalisation to -20 dBFS, three encoder passes
with 0 / 427 / 853 samples of front padding, 8 loops, RNN-T modified beam search (beam 8, "sum" prefix merging) with LM
fusion in every pass, then exact rescoring of the union of the three N-best lists (multi-emission RNN-T lattice + CTC,
averaged over the passes, + external LM + insertion bonus).

- `tr`: the language model inside miskal-tr-lm at its learned weight (0.82), CTC weight 0.2. On miskal-tr (no language
  model) the same preset is its reported beam-8, three-pass decode.
- `en`: needs `--lm miskal-en-lm.tlm`; LM weight 0.3, blank bias -0.5, CTC weight 0.5, insertion bonus 1.0.
- `--beam`, `--blank-bias`, `--loops`, `--offsets A,B,..`, `--ctc-weight`, `--lm-weight`, `--ins-bonus`, `--rms-db` override
  the preset.

`--kernel f32` gives the same tokens as the PyTorch decoder (FLEURS-TR 743 / 743 clips, VoxPopuli 628 / 628); the default
int8 kernels are within 0.01 WER. Speed (int8, AVX-512 VNNI desktop CPU): 62x real time on one thread and 126x on three
for miskal-tr-lm (`--threads N` runs the three passes in parallel, so more than 3 threads do not help); miskal-en-lm 40x /
63x on 38 s clips. RAM: 15 MB after load, 30 MB peak on FLEURS-TR (one thread). The C API runs the presets through `lct_load_json`.

## C API

`cargo build --release` also builds `target/release/liblct_engine.so` and `.a`; the header is `include/lct.h`.

```c
LctHandle *h = lct_load("miskal-en.fry", "spm-en-1024-v1.model", /*kernel int8*/ 0, /*tight*/ 0, /*beam*/ 0);
char *text = lct_transcribe_file(h, "a.wav");          /* or lct_transcribe_pcm(h, samples, n, sample_rate) */
puts(text); lct_free_string(text); lct_free(h);
```

One handle can serve several threads at once (the model is read-only). Example: `examples/c/transcribe.c`.

`lct_load_json(model, spm, options)` takes the CLI's decoding as a JSON object, e.g.
`{"preset": "en", "lm": "miskal-en-lm.tlm", "threads": 3}` or `{"preset": "tr", "blank_bias": -0.5, "ctc_weight": 0.5}` (miskal-en's
reported decoding); keys: `lm`, `preset`, `beam`, `blank_bias`, `ctc_weight`, `lm_weight`, `ins_bonus`, `loops`, `offsets`, `rms_db`,
`threads`, `kernel`, `tight`. On an error it returns NULL and `lct_last_error()` says why; `lct_version()` gives the engine version.

## Design

- `.fry` loader: zstd header, rANS-coded weight codes (constriction 0.5.0), fp16 scales and small tensors (LCT3: all scales
  in one byte-plane zstd stream, small tensors likewise, the built-in LM as TLM2).
  Tensors are decoded and packed one at a time; the heap is trimmed after load.
- Front end: pre-emphasis, centred STFT (Hann, f64 real FFT), slaney mel, log. `MelStream` gives the same frames from any
  piece sizes; files are streamed through it.
- Encoder: a stride-8 convolutional stem, a prelude block, a shared core block stack looped several times (FiLM loop
  conditioning, loop embeddings, a CTC feedback path between passes), a coda block. Blocks: macaron SwiGLU, attention with
  QK-norm, RoPE and a sigmoid head gate, GLU depthwise convolution.
- Decoder: stateless RNN-T (greedy, or modified beam), CTC greedy fallback; SentencePiece detokenizer read straight from the protobuf.
- Int8 GEMM: rows in SIMD lanes, activations broadcast 4 bytes at a time, `vpdpbusd` (AVX-512 VNNI / AVX-VNNI) or
  `vpmaddubsw` (AVX2). Weight codes are stored unsigned and the offset is removed exactly with per-group activation sums.
  On 64-bit ARM a row block is unpacked to signed int8 once per call and read with `smmla`, `sdot` or `smull`.
- Attention: f32, tiled, softmax and head gate fused, no T x T matrix.
- Language model (`.tlm`, or inside a factorized-transducer `.fry`): ternary Transformer (GQA, RoPE, SubLN, relu² FFN,
  tied int4 embedding) on the same packed kernels. LM decoding keeps one prefix trie for all passes and both LMs, advances
  the passes' beams frame by frame together, keeps LM states only for live prefixes, and computes rescoring lattice cells
  only where the lattice still carries mass (score change vs the full lattice about 5e-12).

## Files

`src/lct2.rs` loader, `src/config.rs`, `src/mel.rs`, `src/model.rs` (encoder + RNN-T), `src/kernels.rs` (packed GEMM), `src/kernels_neon.rs` (its ARM kernels),
`src/tlm.rs` (ternary LM), `src/lmdec.rs` (LM decoding), `src/attn.rs`, `src/ops.rs`, `src/linear.rs`, `src/pool.rs`
(thread pool), `src/spm.rs`, `src/wav.rs`, `src/prof.rs`,
`src/capi.rs` (C API), `src/main.rs` (CLI).

The code is under the repository's Apache 2.0 license.
