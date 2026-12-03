"""Judge rounds 5 and 6, free poems. Round 6 (12-02, v4): M1/M2 (block windows) and the 4 fine-tunes.

Judge round 5, free poems (after the v3 shape runs): 150 poems per group, blind, fresh judge helpers.

Groups: the 4 new v3 runs + v3-60k + v2-60k + v2-40k + long20k (anchor) + random real poems.
Every model group comes from its BATCHED 500-poem set (checkpoints/<run>/t5_samples_batched.jsonl), so all
models are sampled the same way. Real poems: ordinary train poems (not curated), as in rounds 3–3c.

Usage (from the repo root):
    .venv/bin/python -m judge.round5         -> judge/round5/{testset.jsonl, blind.txt, blind_batch01..NN.txt}
    .venv/bin/python -m judge.round5 taste   -> taste table per group (after the judges wrote scores/)
    add 7 for round 7 (v1-60k, v5-60k, v2-60k; 100 per group); add 6 for round 6: `python -m judge.round5 6`, `python -m judge.round5 taste 6` -> judge/round6/
"""
import json
import statistics
import sys
from pathlib import Path

from judge.analyze import overall

from judge.make_testset import blind_text, build_testset

OUT = Path("judge/round5")
MODELS = ("v3-deep12", "v3-wide512", "v3-150k", "v3-win256", "v3-60k", "v2-60k", "v2-40k", "long20k")
N = 150
SEED, PREFIX = 5, "F"
JUDGE_ROUNDS = {        # round -> (folder, model groups, sampling seed, id prefix, poems per group); real poems always added
    "5": (OUT, MODELS, 5, "F", 150),
    "6": (Path("judge/round6"), ("v2-60k", "v3-win256", "v4-mix-tags", "v4-mix-shared",
                                 "ft-v2-60k", "ft-v3-win256", "ft-m1", "ft-m2"), 6, "G", 150),
    "7": (Path("judge/round7"), ("v1-60k", "v5-60k", "v2-60k"), 7, "P", 100),     # data v5 "same size", lean
}


def use_round(name):
    global OUT, MODELS, SEED, PREFIX, N
    OUT, MODELS, SEED, PREFIX, N = JUDGE_ROUNDS[name]


def split_batches(items, size=50):
    return [items[i:i + size] for i in range(0, len(items), size)]


def taste_rows(key, scores):
    """key: testset rows (id, source); scores: judge lines -> per source: n, overall +-1 SE, the 4 criteria, nonsense."""
    src = {k["id"]: k["source"] for k in key}
    by = {}
    for s in scores:
        by.setdefault(src[s["id"]], []).append(s)
    rows = []
    for source, ss in by.items():
        xs = [overall(s) for s in ss]
        rows.append({"source": source, "n": len(xs), "overall": statistics.mean(xs),
                     "se": statistics.stdev(xs) / len(xs) ** 0.5,
                     **{c: statistics.mean(s[c] for s in ss) for c in ("sense", "coherence", "imagery", "feeling")},
                     "nonsense": sum(s["sense"] <= 3 for s in ss)})
    return sorted(rows, key=lambda r: -r["overall"])


def read(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    args = sys.argv[1:]
    use_round(next((a for a in args if a in JUDGE_ROUNDS), "5"))
    if "taste" in args:
        key = read(OUT / "testset.jsonl")
        scores = [s for f in sorted((OUT / "scores").glob("*.jsonl")) for s in read(f)]
        assert len(scores) == len(key), f"{len(scores)} scores for {len(key)} poems"
        print("| group | n | **taste** | sense | coherence | imagery | feeling | nonsense (sense ≤ 3) |")
        print("|---|---|---|---|---|---|---|---|")
        for r in taste_rows(key, scores):
            print(f"| {r['source']} | {r['n']} | **{r['overall']:.2f} ± {r['se']:.2f}** | {r['sense']:.2f} | "
                  f"{r['coherence']:.2f} | {r['imagery']:.2f} | {r['feeling']:.2f} | {r['nonsense']} |")
        return
    from split import load_split
    from tokenizer import poem_to_text
    train, _, _ = load_split()
    groups = {"real": [poem_to_text(p).strip() for p in train if not p["curated"]]}
    for run in MODELS:
        lines = Path(f"checkpoints/{run}/t5_samples_batched.jsonl").read_text(encoding="utf-8").splitlines()
        groups[run] = [json.loads(l)["poem"] for l in lines if l.strip()]
    items = build_testset(groups, n=N, seed=SEED)
    items = [{**it, "id": PREFIX + it["id"][1:].zfill(4)} for it in items]    # F0001 … / G0001 … (J ids are taken)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "testset.jsonl").write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items),
                                       encoding="utf-8")
    (OUT / "blind.txt").write_text(blind_text(items), encoding="utf-8")
    for k, b in enumerate(split_batches(items), 1):
        (OUT / f"blind_batch{k:02d}.txt").write_text(blind_text(b), encoding="utf-8")
    print(f"{len(items)} poems, {len(groups)} groups -> {OUT}")


if __name__ == "__main__":
    main()
