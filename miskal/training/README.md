# Train Miskal English

Run these commands from the directory containing the Miskal Cargo.toml. In Balbal, run
`cd miskal` first. Use Python 3.12 and matching PyTorch and torchaudio builds.
The trainer runs on one device and selects CUDA when available. Pass `--device cpu` to override it.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r training/requirements.txt
curl -fL https://huggingface.co/freyavoice/miskal-en/resolve/main/spm-en-1024-v1.model -o en.model
python -m training.smoke en.model
```

The smoke test runs one optimizer step for each model on two synthetic clips,
exports both models to a temporary directory and reloads them. Add
`--lct ./target/release/lct` to check that the Rust CLI can read both files.

## Prepare a manifest

Supply UTF-8 JSON Lines with one clip per line. Resolve relative paths from the
manifest directory. Use mono 16 kHz audio and normalized, nonempty transcripts.
Keep clips short and group similar durations to limit padding and RNN-T memory use.

```json
{"audio":"clips/001.wav","text":"hello world"}
{"audio":"clips/002.wav","text":"good morning"}
```

## Train and export

```bash
python -m training.train train.jsonl en.model runs/en --epochs 10 --batch-size 4
python -m training.export_v2 --ckpt runs/en/acoustic.pt --out runs/en/model.lct2 --pack3 --check
python -m training.train train.jsonl en.model runs/en --lm --epochs 10
lct transcribe runs/en/model.lct2 en.model speech.wav --preset en --lm runs/en/model.tlm
```

The acoustic trainer samples two to eight passes through the shared Conformer core.
It combines RNN-T loss with CTC losses at the last pass, an earlier pass and the
feedback projection. Mixed-bit quantization starts with ternary and INT3 matrices.
INT4 training starts in the last quarter of updates. Export checks every decoded
tensor against its quantized reference.

The optional language model uses the same tokenizer. With `--lm`, only the
`text` field is required. Split long lines into at most 255 pieces before training.
The trainer adds boundary tokens and writes a TLM2 file for shallow fusion.

Both commands start from random weights and replace their respective checkpoints
(`acoustic.pt` and `lm.pt`) after each epoch. Use a fresh directory for each run.
The JSON configurations come from the released English models. The single-device
trainer adapts the training objectives to local manifests. The example schedule
is a starting point. Reproducing the published scores would also require the
original data, training schedule and checkpoint averaging.
