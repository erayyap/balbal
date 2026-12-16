"""Exercise both trainers and reload their exports using synthetic audio."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .export_v2 import load_model_v2
from .lm import TernaryTransformerLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer")
    parser.add_argument("--lct", help="also inspect both exports with the compiled Rust CLI")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        inputs = out / "tiny.jsonl"
        rng = np.random.default_rng(42)
        with inputs.open("w", encoding="utf-8") as f:
            for i, text in enumerate(["hello", "hello world"]):
                audio = f"{i}.wav"
                sf.write(out / audio, rng.normal(0, 0.05, 16000 + i * 8000), 16000)
                print(json.dumps({"audio": audio, "text": text}), file=f)
        run = [sys.executable, "-m", "training.train", inputs, args.tokenizer, out, "--device", "cpu"]
        subprocess.run(run, check=True)
        subprocess.run(run + ["--lm"], check=True)
        path = out / "model.lct2"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "training.export_v2",
                "--ckpt",
                out / "acoustic.pt",
                "--out",
                path,
                "--pack3",
                "--check",
            ],
            check=True,
        )
        if args.lct:
            subprocess.run([args.lct, "info", path, "--lm", out / "model.tlm"], check=True)
        acoustic = load_model_v2(str(path))
        lm = TernaryTransformerLM.load_tlm(str(out / "model.tlm"))
        with torch.no_grad():
            outputs, _ = acoustic.eval()(torch.randn(1, 16000), torch.tensor([16000]))
            assert torch.isfinite(outputs[-1][1]).all()
            assert torch.isfinite(lm.eval()(torch.tensor([[1024, 1]]))).all()


if __name__ == "__main__":
    main()
