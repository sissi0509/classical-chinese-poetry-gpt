"""Fair comparison of models trained with different data layouts: score every val poem from its start.

Why: packed val windows start at random points, so the first characters of a cut poem are guessed with
almost no context; padded val always starts at the poem's first character. Here every model gets the
same test: each poem on its own row, predicted from its first character to its closing "\\n".
  packed / docmask models start from "\\n" (what precedes a poem in their training data);
  padded models start from <BOS>.
The loss is exact: summed over every character of every poem, divided by the number of characters.

Usage (from the repo root):
    .venv/bin/python evaluate.py checkpoints/long20k/ckpt.pt checkpoints/pad-20k/ckpt.pt checkpoints/docmask-20k/ckpt.pt
"""
import argparse
import math

import torch
import torch.nn.functional as F

from model import GPT, GPTConfig
from split import load_split
from tokenizer import CharTokenizer, poem_to_text


def poem_rows(poems, tok, start_id, fill_id, row_len=66):
    """One poem per row: start_id + poem text (ending in "\\n"), filled up with fill_id.
    -> x (num_poems, row_len - 1) inputs, y the same shifted by one; y = -100 (ignored) after the poem."""
    rows = torch.full((len(poems), row_len), fill_id, dtype=torch.long)
    y = torch.full((len(poems), row_len - 1), -100, dtype=torch.long)
    for i, poem in enumerate(poems):
        ids = tok.encode(poem_to_text(poem))
        if len(ids) + 1 > row_len:
            raise ValueError(f"poem {i} needs {len(ids) + 1} tokens, row_len is {row_len}")
        rows[i, 0] = start_id
        rows[i, 1:len(ids) + 1] = torch.tensor(ids)
        y[i, :len(ids)] = torch.tensor(ids)
    return rows[:, :-1], y


@torch.no_grad()
def poem_loss(model, x, y, batch_size=512, device="cpu"):
    """-> (average loss per target character, number of target characters) over all rows."""
    total, count = 0.0, 0
    for i in range(0, len(x), batch_size):
        xb, yb = x[i:i + batch_size].to(device), y[i:i + batch_size].to(device)
        logits, _ = model(xb)
        total += F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1),
                                 ignore_index=-100, reduction="sum").item()
        count += (yb != -100).sum().item()
    return total / count, count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--split", choices=("val", "test"), default="val", help="test = only for the final v1 eval")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    train, val, test = load_split()
    poems = val if args.split == "val" else test
    tok = CharTokenizer.load("data/vocab.json")
    print(f"{args.split}: {len(poems):,} poems, each scored from its first character   device: {device}")
    for path in args.checkpoints:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = GPT(GPTConfig(**ckpt["config"])).to(device).eval()
        model.load_state_dict(ckpt["model"])
        special = ckpt.get("special")
        start = special["bos"] if special else tok.stoi["\n"]
        x, y = poem_rows(poems, tok, start_id=start, fill_id=start, row_len=66)
        loss, n = poem_loss(model, x, y, device=device)
        print(f"{path}: per-poem loss {loss:.4f}  perplexity {math.exp(loss):.1f}  "
              f"({n:,} characters; training-time best val {ckpt['val_loss']:.4f} at step {ckpt['step']})")


if __name__ == "__main__":
    main()
