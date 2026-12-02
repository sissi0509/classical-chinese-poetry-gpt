"""T5: score poems with the form checker. The train set is the yardstick; each model writes
batches of poems (one seed per batch, the same seeds for every model) and gets the same scores.

Every rate is out of ALL poems: a poem with the wrong shape counts as a fail for rhyme and tones too.
The tone score is the average over poems with the right shape.

Usage (from the repo root):
    .venv/bin/python score_samples.py --train                       # the yardstick: every train poem
    .venv/bin/python score_samples.py checkpoints/long20k/ckpt.pt checkpoints/docmask-20k/ckpt.pt
        -> writes checkpoints/<run>/t5_samples.jsonl (batch, seed, poem) and prints one table
"""
import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import torch

from checker import check, split_lines
from sample import Sampler

SEEDS = (1001, 1002, 1003, 1004, 1005)
RATES = ("shape", "rhyme", "tones", "tone_score", "repeat3")


def form_of(text):
    """-> "五绝" / "五律" / "七绝" / "七律", or None if the shape is wrong."""
    lines = split_lines(text.strip())
    if not lines or len(lines) not in (4, 8) or len({len(l) for l in lines}) != 1 or len(lines[0]) not in (5, 7):
        return None
    return ("五" if len(lines[0]) == 5 else "七") + ("绝" if len(lines) == 4 else "律")


def summarize(texts):
    results = [check(t) for t in texts]
    shaped = [r for r in results if r["shape"]]
    n = len(results)
    return {
        "poems": n,
        "shape": len(shaped) / n,
        "rhyme": sum(r["rhyme"] is True for r in results) / n,
        "tones": sum(r["tones"] is True for r in results) / n,
        "tone_score": statistics.mean(r["tone_score"] for r in shaped if r["tone_score"] is not None) if shaped else 0.0,
        "repeat3": sum(r["repeat"][1] >= 3 for r in results) / n,
        "forms": dict(Counter(f for f in map(form_of, texts) if f)),
    }


def write_batches(sampler, seeds=SEEDS, n=100, temperature=1.0, max_new_tokens=100, batched=False):
    """-> one list of n poems per seed; the seed is reset before each batch, so batches are repeatable.
    batched=True writes each batch's n poems side by side (~20-50x faster); same distribution, but other draws,
    so its poems differ from the one-at-a-time poems of the same seed."""
    batches = []
    for seed in seeds:
        torch.manual_seed(seed)
        if batched:
            batches.append(sampler.poems_batch(n, temperature, max_new_tokens))
        else:
            batches.append([sampler.poem(temperature, max_new_tokens) for _ in range(n)])
    return batches


def row(name, summaries):
    cells = []
    for key in RATES:
        vals = [s[key] for s in summaries]
        m, sd = statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)
        cells.append(f"{m:.3f} ± {sd:.3f}" if key == "tone_score" else f"{m:.1%} ± {sd:.1%}")
    forms = Counter()
    for s in summaries:
        forms.update(s["forms"])
    mix = " ".join(f"{f} {forms[f] / sum(s['poems'] for s in summaries):.0%}" for f in ("五绝", "五律", "七绝", "七律"))
    return f"| {name} | {sum(s['poems'] for s in summaries)} | " + " | ".join(cells) + f" | {mix} |"


def write_sample_set(sampler, out, seeds=SEEDS, n=100, temperature=1.0, max_new_tokens=100):
    """The standard sample set: n batched poems per seed -> out (one {"seed", "poem"} per line).
    -> the form table row, named after out's folder (the run)."""
    batches = write_batches(sampler, seeds, n, temperature, max_new_tokens, batched=True)
    with Path(out).open("w", encoding="utf-8") as f:
        for seed, batch in zip(seeds, batches):
            for poem in batch:
                f.write(json.dumps({"seed": seed, "poem": poem}, ensure_ascii=False) + "\n")
    return row(Path(out).parent.name, [summarize(b) for b in batches])


HEADER = ("| | poems | shape | rhyme | tones (all pass) | avg tone score | repeat ≥3 | form mix |\n"
          "|---|---|---|---|---|---|---|---|")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="*")
    ap.add_argument("--train", action="store_true", help="score every train poem (the yardstick)")
    ap.add_argument("-n", type=int, default=100, help="poems per batch")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--batched", action="store_true",
                    help="write each batch side by side (fast) -> checkpoints/<run>/t5_samples_batched.jsonl")
    args = ap.parse_args()
    print(HEADER)
    if args.train:
        from split import load_split
        from tokenizer import poem_to_text
        train, _, _ = load_split()
        print(row("train (all)", [summarize([poem_to_text(p).strip() for p in train])]))
    for path in args.checkpoints:
        sampler = Sampler.from_checkpoint(path)
        if args.batched:
            print(write_sample_set(sampler, Path(path).parent / "t5_samples_batched.jsonl", n=args.n,
                                   temperature=args.temperature), flush=True)
            continue
        batches = write_batches(sampler, n=args.n, temperature=args.temperature)
        with (Path(path).parent / "t5_samples.jsonl").open("w", encoding="utf-8") as f:
            for seed, batch in zip(SEEDS, batches):
                for poem in batch:
                    f.write(json.dumps({"seed": seed, "poem": poem}, ensure_ascii=False) + "\n")
        print(row(Path(path).parent.name, [summarize(b) for b in batches]), flush=True)


if __name__ == "__main__":
    main()
