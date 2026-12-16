"""Single-device training for Miskal English and its optional language model."""

import argparse
import json
import random
from pathlib import Path

import sentencepiece as spm
import soundfile as sf
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from .lm import TernaryTransformerConfig, TernaryTransformerLM
from .model import LoopCTC, LoopCTCConfig, ctc_loss
from .pack3 import tlm1_to_tlm2


def acoustic_loss(model, batch, rng, device):
    cfg = model.cfg
    waves, tokens = zip(*batch)
    lengths = torch.tensor([len(w) for w in waves], device=device)
    wave = pad_sequence(waves, batch_first=True).to(device)
    targets = torch.tensor([t for row in tokens for t in row], device=device)
    sizes = torch.tensor([len(row) for row in tokens], device=device)

    loops = rng.randint(cfg.loops_min, cfg.loops_max)
    earlier = rng.randint(1, loops - 1)
    feedback = []
    outputs, frames, rnnt = model(
        wave,
        lengths,
        loops=loops,
        exits=(earlier, loops),
        rng=rng,
        fb_trace=feedback,
        rnnt_targets=list(tokens),
    )
    losses = {i: ctc_loss(x, frames, targets, sizes, cfg.blank) for i, x in outputs}
    loss = rnnt + cfg.lambda_ctc * (losses[loops] + cfg.deep_sup_weight * losses[earlier])
    if feedback:
        logits = dict(feedback).get(earlier, feedback[-1][1])
        loss = loss + cfg.ctc_fb_aux_weight * ctc_loss(logits, frames, targets, sizes, cfg.blank)
    return loss


def language_loss(model, batch, device):
    boundary = model.cfg.vocab_size
    rows = [torch.tensor([boundary, *ids, boundary]) for _, ids in batch]
    x = pad_sequence([r[:-1] for r in rows], batch_first=True, padding_value=boundary)
    y = pad_sequence([r[1:] for r in rows], batch_first=True, padding_value=-100)
    logits = model(x.to(device))
    return torch.nn.functional.cross_entropy(logits.transpose(1, 2), y.to(device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("tokenizer")
    parser.add_argument("output", type=Path)
    parser.add_argument("--lm", action="store_true")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs, batch size and learning rate must be positive")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = spm.SentencePieceProcessor(model_file=args.tokenizer)
    config = Path(__file__).with_name("lm-en.json" if args.lm else "miskal-en.json")
    settings = json.loads(config.read_text(encoding="utf-8"))
    if len(tokenizer) != settings["vocab_size"]:
        parser.error("expected a 1024-piece SentencePiece model")
    if args.lm:
        model = TernaryTransformerLM(TernaryTransformerConfig.from_dict(settings))
        model.set_qat(init_alpha=True)
    else:
        model = LoopCTC(LoopCTCConfig.from_dict(settings))
    model.to(args.device).train()

    def collate(rows):
        batch = []
        for row in rows:
            ids = tokenizer.encode(row["text"])
            if not ids:
                raise ValueError("empty transcript")
            wave = None
            if args.lm:
                if len(ids) + 1 > model.cfg.max_seq_len:
                    raise ValueError("split text into chunks of at most 255 pieces")
            else:
                path = args.manifest.parent / row["audio"]
                samples, rate = sf.read(path, dtype="float32")
                if rate != 16000 or samples.ndim != 1 or len(samples) < 512:
                    raise ValueError(f"{path}: expected mono 16 kHz audio of at least 512 samples")
                wave = torch.from_numpy(samples)
            batch.append((wave, ids))
        return batch

    with args.manifest.open(encoding="utf8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        parser.error("empty manifest")
    loader = DataLoader(rows, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.05)
    total = len(loader) * args.epochs
    warmup = min(3000, total // 10)
    decay = int(total * 0.75)
    args.output.mkdir(parents=True, exist_ok=True)
    step = 0
    for epoch in range(args.epochs):
        for batch in loader:
            scale = min(1.0, (step + 1) / max(1, warmup), (total - step) / (total - decay))
            opt.param_groups[0]["lr"] = args.lr * scale
            opt.zero_grad(set_to_none=True)
            if args.lm:
                loss = language_loss(model, batch, args.device)
            else:
                model.set_qat(big=True, int4=step >= decay)
                loss = acoustic_loss(model, batch, rng, args.device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            step += 1
            if step == 1 or step % 100 == 0 or step == total:
                print(f"epoch={epoch + 1} step={step}/{total} loss={loss.item():.4f}")
        name = "lm.pt" if args.lm else "acoustic.pt"
        torch.save({"config": settings, "model": model.state_dict(), "step": step}, args.output / name)
    if args.lm:
        blob, _ = model.export_tlm_bytes()
        (args.output / "model.tlm").write_bytes(tlm1_to_tlm2(blob))


if __name__ == "__main__":
    main()
