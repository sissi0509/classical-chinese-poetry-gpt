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
import json
from pathlib import Path

from split import checkpoint_data, data_paths, load_split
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


def encodable(poems, tok):
    """-> (poems whose every character is in the vocab, how many were left out). A v1 model can't
    read characters that only 元/明/清 poems use, so those poems are skipped for it (and counted)."""
    ok = [p for p in poems if all(c in tok.stoi for c in poem_to_text(p))]
    return ok, len(poems) - len(ok)


def combined(parts):
    """[(loss, characters), ...] -> (loss over all characters together, total characters)."""
    total = sum(n for _, n in parts)
    return sum(loss * n for loss, n in parts) / total, total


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
    ap.add_argument("--split", choices=("val", "test"), default="val", help="test = only for the final eval")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    part = 1 if args.split == "val" else 2
    v1_poems = load_split(data_paths("v1")[0])[part]                       # the poems every model has been tested on
    new_file = Path(data_paths("v2")[0]) / f"new_{args.split}.jsonl"       # 金/元/明/清 part of data v2
    new_poems = [json.loads(l) for l in open(new_file, encoding="utf-8")] if new_file.exists() else []
    print(f"{args.split}: v1 part {len(v1_poems):,} poems, new-era part {len(new_poems):,}; "
          f"each poem scored from its first character   device: {device}")
    for path in args.checkpoints:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = GPT(GPTConfig(**ckpt["config"])).to(device).eval()
        model.load_state_dict(ckpt["model"])
        data = checkpoint_data(ckpt)
        tok = CharTokenizer.load(data_paths(data)[1])
        special = ckpt.get("special")
        start = special["bos"] if special else tok.stoi["\n"]
        scores = {}
        for name, poems in (("v1", v1_poems), ("new", new_poems)):
            poems, skipped = encodable(poems, tok)
            if poems:
                x, y = poem_rows(poems, tok, start_id=start, fill_id=start, row_len=66)
                scores[name] = (*poem_loss(model, x, y, device=device), skipped)
        line = f"{path} (data {data}):"
        for name, (loss, n, skipped) in scores.items():
            line += f"  {name} {loss:.4f}" + (f" ({skipped:,} poems skipped: unknown characters)" if skipped else "")
        if len(scores) == 2:
            line += f"  combined {combined([scores['v1'][:2], scores['new'][:2]])[0]:.4f}"
        print(line + f"   (training-time best val {ckpt['val_loss']:.4f} at step {ckpt['step']})")


if __name__ == "__main__":
    main()
