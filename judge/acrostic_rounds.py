"""藏头诗 test, round 4 (after v3-60k): 3 blind rounds over the same 50 heads, new seeds per round.

Round A = seed 2000 + i (the poems of the first test), B = 3000 + i, C = 4000 + i. Every round has the same
4 models x 50 heads, so each head is a paired contest inside every round.

Usage (from the repo root, after the poems exist in judge/acrostic/):
    .venv/bin/python -m judge.acrostic_rounds build    -> judge/acrostic_r4/{A,B,C}/{testset.jsonl, blind.txt}
    .venv/bin/python -m judge.acrostic_rounds code     -> code checks (shape, rhyme, tones, repeats) per model
    .venv/bin/python -m judge.acrostic_rounds taste    -> LLM-judge taste per model: per round, pooled, paired, wins
    add 5 after the command (e.g. `build 5`) for judge round 5: the v3 shape runs + v3-60k and v2-60k as anchors
    add 7 for round 7 (data v5): v1-60k first (the paired reference), v5-60k, v2-60k
    add 6 for round 6 (v4): M1/M2 + the 4 fine-tunes, v2-60k first (the paired reference)
"""
import json
import random
import sys
from pathlib import Path

import statistics

from judge.analyze import overall
from score_samples import summarize

SRC = Path("judge/acrostic")
OUT = Path("judge/acrostic_r4")
MODELS = ("v3-60k", "v2-60k", "v2-40k", "long20k")
ROUNDS = {"A": 2000, "B": 3000, "C": 4000}
JUDGE_ROUNDS = {          # judge round -> (output folder, models; the first model is the paired reference)
    "4": (OUT, MODELS),
    "5": (Path("judge/acrostic_r5"), ("v3-60k", "v2-60k", "v3-deep12", "v3-wide512", "v3-150k", "v3-win256")),
    "6": (Path("judge/acrostic_r6"), ("v2-60k", "v3-win256", "v4-mix-tags", "v4-mix-shared",
                                      "ft-v2-60k", "ft-v3-win256", "ft-m1", "ft-m2")),
    "7": (Path("judge/acrostic_r7"), ("v1-60k", "v5-60k", "v2-60k")),     # data v5 "same size"
}


def use_round(name):
    """Point build/code/taste at one judge round's models and folder."""
    global OUT, MODELS
    OUT, MODELS = JUDGE_ROUNDS[name]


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


def write_blind_batches(blind, folder, size=50):
    """The blind text in files of `size` lines (blind_batch1.txt, …): one fresh judge per file."""
    lines = blind.splitlines(keepends=True)
    for k in range(0, len(lines), size):
        (Path(folder) / f"blind_batch{k // size + 1}.txt").write_text("".join(lines[k:k + size]), encoding="utf-8")


def build_round(rows, prefix, seed=0):
    """-> (testset with ids, blind text). Shuffled; the blind text shows id, head and poem, never the model."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    testset = [{"id": f"{prefix}{i:03d}", **r} for i, r in enumerate(rows, 1)]
    blind = "".join(f"{r['id']} [head {r['head']}] {r['poem']}\n" for r in testset)
    return testset, blind


def load_judged():
    """-> rows of the 3 round testsets, each with its judge scores and "overall" added."""
    rows = []
    for name in ROUNDS:
        scores = {s["id"]: s for f in sorted((OUT / name / "scores").glob("*.jsonl")) for s in read(f)}
        for r in read(OUT / name / "testset.jsonl"):
            s = scores[r["id"]]
            rows.append({**r, "round": name, "overall": overall(s), "sense": s["sense"]})
    return rows


def taste_table(rows):
    """Pooled taste per model (+-1 standard error), per round, nonsense count, paired difference vs the first
    model (same round + head), and wins: per round and head, the best model gets 1 (ties split)."""
    out, by = [], {}
    for r in rows:
        by.setdefault((r["round"], r["head"]), {})[r["model"]] = r["overall"]
    wins = {m: 0.0 for m in MODELS}
    for scores in by.values():
        top = max(scores.values())
        best = [m for m, v in scores.items() if v == top]
        for m in best:
            wins[m] += 1 / len(best)
    for m in MODELS:
        xs = [r["overall"] for r in rows if r["model"] == m]
        per_round = {n: statistics.mean(r["overall"] for r in rows if r["model"] == m and r["round"] == n) for n in ROUNDS}
        diffs = [s[MODELS[0]] - s[m] for s in by.values()]
        out.append({"model": m, "n": len(xs), "taste": statistics.mean(xs),
                    "se": statistics.stdev(xs) / len(xs) ** 0.5, "rounds": per_round,
                    "sense": statistics.mean(r["sense"] for r in rows if r["model"] == m),
                    "nonsense": sum(r["sense"] <= 3 for r in rows if r["model"] == m), "wins": wins[m],
                    "v3_minus": statistics.mean(diffs), "v3_minus_se": statistics.stdev(diffs) / len(diffs) ** 0.5
                    if m != MODELS[0] else 0.0})
    return out


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    use_round(sys.argv[2] if len(sys.argv) > 2 else "4")
    if cmd == "taste":
        rows = load_judged()
        print("| model | A | B | C | sense | **taste (150)** | nonsense | wins (of 150 heads) | " + MODELS[0] + " minus this (paired) |")
        print("|---|---|---|---|---|---|---|---|---|")
        for t in taste_table(rows):
            print(f"| {t['model']} | " + " | ".join(f"{t['rounds'][n]:.2f}" for n in ROUNDS)
                  + f" | {t['sense']:.1f} | **{t['taste']:.2f} ± {t['se']:.2f}** | {t['nonsense']} | {t['wins']:.1f} | "
                  + ("–" if t["model"] == MODELS[0] else f"{t['v3_minus']:+.2f} ± {t['v3_minus_se']:.2f}") + " |")
        styles = sorted({r["style"] for r in rows})
        print("\n| style | " + " | ".join(MODELS) + " |\n|---|" + "---|" * len(MODELS))
        for st in styles:
            print(f"| {st} | " + " | ".join(f"{statistics.mean(r['overall'] for r in rows if r['model'] == m and r['style'] == st):.2f}" for m in MODELS) + " |")
        return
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
            write_blind_batches(blind, OUT / name)
            print(f"round {name}: {len(testset)} poems -> {OUT / name}")
        elif cmd == "code":
            print(f"round {name} (seed {base} + i)")
            for m in MODELS:
                s = summarize([r["poem"] for r in rows if r["model"] == m])
                print(f"  {m:9} shape {s['shape']:.0%}  rhyme {s['rhyme']:.0%}  tones {s['tones']:.0%}  "
                      f"tone score {s['tone_score']:.3f}  repeat≥3 {s['repeat3']:.0%}")


if __name__ == "__main__":
    main()
