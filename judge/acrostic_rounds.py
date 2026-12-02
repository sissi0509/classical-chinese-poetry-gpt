"""藏头诗 test, round 4 (after v3-60k): 3 blind rounds over the same 50 heads, new seeds per round.

Round A = seed 2000 + i (the poems of the first test), B = 3000 + i, C = 4000 + i. Every round has the same
4 models x 50 heads, so each head is a paired contest inside every round.

Usage (from the repo root, after the poems exist in judge/acrostic/):
    .venv/bin/python -m judge.acrostic_rounds build    -> judge/acrostic_r4/{A,B,C}/{testset.jsonl, blind.txt}
    .venv/bin/python -m judge.acrostic_rounds code     -> code checks (shape, rhyme, tones, repeats) per model
"""
import json
import random
import sys
from pathlib import Path

from score_samples import summarize

SRC = Path("judge/acrostic")
OUT = Path("judge/acrostic_r4")
MODELS = ("v3-60k", "v2-60k", "v2-40k", "long20k")
ROUNDS = {"A": 2000, "B": 3000, "C": 4000}


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def round_poems(base):
    """All poems with this seed base for the 4 models (the first test's files have no "seed" field = 2000)."""
    rows = []
    for path in sorted(SRC.glob("poems*.jsonl")):
        for r in read(path):
            if r["model"] in MODELS and r.get("seed", 2000) == base:
                rows.append({**r, "seed": base})
    return rows


def build_round(rows, prefix, seed=0):
    """-> (testset with ids, blind text). Shuffled; the blind text shows id, head and poem, never the model."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    testset = [{"id": f"{prefix}{i:03d}", **r} for i, r in enumerate(rows, 1)]
    blind = "".join(f"{r['id']} [head {r['head']}] {r['poem']}\n" for r in testset)
    return testset, blind


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    for name, base in ROUNDS.items():
        rows = round_poems(base)
        if cmd == "build":
            counts = {m: sum(r["model"] == m for r in rows) for m in MODELS}
            assert all(c == 50 for c in counts.values()), f"round {name}: {counts}"
            testset, blind = build_round(rows, prefix=name, seed=base)
            (OUT / name).mkdir(parents=True, exist_ok=True)
            (OUT / name / "testset.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in testset), encoding="utf-8")
            (OUT / name / "blind.txt").write_text(blind, encoding="utf-8")
            print(f"round {name}: {len(testset)} poems -> {OUT / name}")
        elif cmd == "code":
            print(f"round {name} (seed {base} + i)")
            for m in MODELS:
                s = summarize([r["poem"] for r in rows if r["model"] == m])
                print(f"  {m:9} shape {s['shape']:.0%}  rhyme {s['rhyme']:.0%}  tones {s['tones']:.0%}  "
                      f"tone score {s['tone_score']:.3f}  repeat≥3 {s['repeat3']:.0%}")


if __name__ == "__main__":
    main()
