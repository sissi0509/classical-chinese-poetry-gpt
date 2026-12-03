"""Copied-lines check (12-02, after round 7): how much of a model's output is memorised training text?

Reference = the v1 train poems (every round-7 model trained on them). Per model:
- copied lines: generated lines found word for word among the reference lines;
- seen phrases: 4-character spans inside a line that also occur inside some reference line.
Free poems = checkpoints/<run>/t5_samples_batched.jsonl (500); 藏头诗 (acrostic poems) = judge/acrostic_r7/{A,B,C}.

Usage (from the repo root; string matching only, run on the cluster like every eval):
    .venv/bin/python -m judge.copies
"""
import json
import random
import re
from pathlib import Path

MODELS = ("v1-60k", "v5-60k", "v2-60k")


def verse_lines(text):
    """'床前明月光，疑是地上霜。' -> ['床前明月光', '疑是地上霜']"""
    return [line for line in re.split(r"[，。！？；、：\s]+", text) if line]


def grams(lines, n=4):
    """All n-character spans inside each line (never across a line break)."""
    return [line[i:i + n] for line in lines for i in range(len(line) - n + 1)]


def reference(texts, n=4):
    """-> (set of lines, set of n-grams) of the reference poems."""
    lines = [line for t in texts for line in verse_lines(t)]
    return set(lines), set(grams(lines, n))


def copy_stats(texts, ref, n=4):
    ref_lines, ref_grams = ref
    lines = [line for t in texts for line in verse_lines(t)]
    gs = grams(lines, n)
    copied = sum(line in ref_lines for line in lines)
    seen = sum(g in ref_grams for g in gs)
    return {"lines": len(lines), "copied": copied, "copied_pct": 100 * copied / len(lines),
            "grams": len(gs), "seen_pct": 100 * seen / len(gs)}


def read(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    from split import load_split
    from tokenizer import poem_to_text
    train, val, _ = load_split()
    texts = [poem_to_text(p) for p in train]
    ref = reference(texts)
    acro = [r for name in "ABC" for r in read(f"judge/acrostic_r7/{name}/testset.jsonl")]
    real = copy_stats([poem_to_text(p) for p in random.Random(0).sample(val, 500)], ref)
    print(f"reference: {len(texts):,} v1 train poems, {len(ref[0]):,} distinct lines, {len(ref[1]):,} distinct 4-grams\n")
    print("| | free: copied lines | free: seen 4-char phrases | 藏头诗: copied lines | 藏头诗: seen 4-char phrases |")
    print("|---|---|---|---|---|")
    print(f"| real val poems (500, never trained on) | {real['copied']} / {real['lines']} ({real['copied_pct']:.1f}%) | "
          f"{real['seen_pct']:.1f}% | | |")
    for m in MODELS:
        f = copy_stats([r["poem"] for r in read(f"checkpoints/{m}/t5_samples_batched.jsonl")], ref)
        a = copy_stats([r["poem"] for r in acro if r["model"] == m], ref)
        print(f"| {m} | {f['copied']} / {f['lines']} ({f['copied_pct']:.1f}%) | {f['seen_pct']:.1f}% | "
              f"{a['copied']} / {a['lines']} ({a['copied_pct']:.1f}%) | {a['seen_pct']:.1f}% |")


if __name__ == "__main__":
    main()
