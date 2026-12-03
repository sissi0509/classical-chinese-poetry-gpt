"""Round 6b (12-02): the round-6 藏头诗 judged BY HEAD: each judge sees one head's 8 poems together (one per model,
in shuffled order), scores each with the usual rubric and ranks the 8. Same 1,200 poems as judge/acrostic_r6/, so
the two methods can be compared. Rubric: judge/PROMPT.md + judge/PROMPT_GROUPED.md.

Usage (from the repo root):
    .venv/bin/python -m judge.acrostic_grouped build   -> judge/acrostic_r6g/{testset.jsonl, blind_batchNN.txt}
    .venv/bin/python -m judge.acrostic_grouped taste   -> average rank, wins, head-to-head, agreement, position check
    add 7 for round 7 (data v5: v1-60k, v5-60k, v2-60k; 10 heads per judge): `build 7`, `taste 7` -> judge/acrostic_r7g/
"""
import json
import random
import statistics
import sys
from pathlib import Path

from judge.analyze import overall

SRC = Path("judge/acrostic_r6")
OUT = Path("judge/acrostic_r6g")
ROUNDS = ("A", "B", "C")
PAIRS = (("v4-mix-tags", "v4-mix-shared"), ("ft-m1", "ft-m2"), ("ft-v2-60k", "v2-60k"),
         ("ft-v3-win256", "v3-win256"), ("ft-m1", "v4-mix-tags"), ("ft-m2", "v4-mix-shared"),
         ("ft-v2-60k", "ft-m2"), ("ft-v2-60k", "ft-v3-win256"), ("ft-v3-win256", "ft-m1"))
PER_FILE, ID_PREFIX, GROUP_PREFIX = 4, "H", "K"
SEPARATE = "6"            # acrostic_rounds round whose separate (scored-alone) judging is compared; None = skip
GROUPED_ROUNDS = {        # name -> (source folder, output folder, pairs, heads per judge, id prefix, group prefix, separate)
    "6b": (SRC, OUT, PAIRS, 4, "H", "K", "6"),
    "7": (Path("judge/acrostic_r7"), Path("judge/acrostic_r7g"),
          (("v5-60k", "v1-60k"), ("v2-60k", "v1-60k"), ("v2-60k", "v5-60k")), 10, "Q", "S", None),
}


def use_round(name):
    global SRC, OUT, PAIRS, PER_FILE, ID_PREFIX, GROUP_PREFIX, SEPARATE
    SRC, OUT, PAIRS, PER_FILE, ID_PREFIX, GROUP_PREFIX, SEPARATE = GROUPED_ROUNDS[name]


def read(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def make_groups(rows):
    """-> [{"round", "head", "poems": [...]}]: one group per (round, head), in first-seen order."""
    groups = {}
    for r in rows:
        groups.setdefault((r["round"], r["head"]), []).append(r)
    return [{"round": k[0], "head": k[1], "poems": v} for k, v in groups.items()]


def build(rows, seed=7, per_file=4, id_prefix="H", group_prefix="K"):
    """-> (testset, files). Groups are shuffled into files of per_file heads; inside every group the poems are
    shuffled on their own, so each model lands at each position about equally often. New ids H0001…, groups K001…"""
    rng = random.Random(seed)
    groups = make_groups(rows)
    rng.shuffle(groups)
    testset, files, n = [], [], 0
    for k, g in enumerate(groups, 1):
        poems = list(g["poems"])
        rng.shuffle(poems)
        block = []
        for pos, p in enumerate(poems, 1):
            n += 1
            block.append({"id": f"{id_prefix}{n:04d}", "group": f"{group_prefix}{k:03d}", "position": pos, "orig_id": p["id"],
                          "round": g["round"], "model": p["model"], "head": p["head"], "style": p["style"],
                          "seed": p["seed"], "poem": p["poem"]})
        testset += block
        if (k - 1) % per_file == 0:
            files.append([])
        files[-1].append(block)
    return testset, files


def blind_text(file_groups):
    """One file for one judge: a header per head, then its poems. Ids and heads only: no model, round or seed."""
    out = []
    for block in file_groups:
        out.append(f"## {block[0]['group']} · head {block[0]['head']}")
        out += [f"{p['id']} {p['poem']}" for p in block]
        out.append("")
    return "\n".join(out)


def read_scores(files):
    """-> (poem score lines, group ranking-reason lines)."""
    scores, reasons = [], []
    for f in files:
        for x in read(f):
            (reasons if "group" in x and "id" not in x else scores).append(x)
    return scores, reasons


def rank_table(key, ranks):
    """Average rank per model (1 = best) +- 1 SE over groups, and wins (best rank in a group; ties split)."""
    by_group = {}
    for k in key:
        by_group.setdefault(k["group"], []).append((k["model"], ranks[k["id"]]))
    wins = {}
    for members in by_group.values():
        best = min(r for _, r in members)
        top = [m for m, r in members if r == best]
        for m in top:
            wins[m] = wins.get(m, 0) + 1 / len(top)
    out = []
    for m in dict.fromkeys(k["model"] for k in key):
        rs = [ranks[k["id"]] for k in key if k["model"] == m]
        out.append({"model": m, "n": len(rs), "rank": statistics.mean(rs),
                    "se": statistics.stdev(rs) / len(rs) ** 0.5 if len(rs) > 1 else 0.0, "wins": wins.get(m, 0)})
    return sorted(out, key=lambda r: r["rank"])


def head_to_head(key, ranks, a, b):
    """-> (share of groups where a ranks better than b, ties count 1/2; number of groups)."""
    pair = {}
    for k in key:
        if k["model"] in (a, b):
            pair.setdefault(k["group"], {})[k["model"]] = ranks[k["id"]]
    both = [g for g in pair.values() if a in g and b in g]
    score = sum(1.0 if g[a] < g[b] else 0.5 if g[a] == g[b] else 0.0 for g in both)
    return score / len(both), len(both)


def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for t in range(i, j + 1):
            r[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return r


def position_ranks(key, ranks):
    """Average rank per position inside the group (position bias check)."""
    return {p: statistics.mean(ranks[k["id"]] for k in key if k["position"] == p)
            for p in sorted({k["position"] for k in key})}


def spearman(x, y):
    """Rank correlation (ties get average ranks)."""
    rx, ry = _ranks(x), _ranks(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return cov / (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    use_round(sys.argv[2] if len(sys.argv) > 2 else "6b")
    if cmd == "build":
        rows = [{**r, "round": name} for name in ROUNDS for r in read(SRC / name / "testset.jsonl")]
        testset, files = build(rows, per_file=PER_FILE, id_prefix=ID_PREFIX, group_prefix=GROUP_PREFIX)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "scores").mkdir(exist_ok=True)
        (OUT / "testset.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in testset),
                                           encoding="utf-8")
        for k, fg in enumerate(files, 1):
            (OUT / f"blind_batch{k:02d}.txt").write_text(blind_text(fg), encoding="utf-8")
        print(f"{len(testset)} poems, {len({r['group'] for r in testset})} heads, {len(files)} files -> {OUT}")
        return
    key = read(OUT / "testset.jsonl")
    scores, reasons = read_scores(sorted((OUT / "scores").glob("*.jsonl")))
    assert len(scores) == len(key), f"{len(scores)} scores for {len(key)} poems"
    by_id = {s["id"]: s for s in scores}
    ranks = {i: s["rank"] for i, s in by_id.items()}
    print(f"{len(scores)} poems, {len(reasons)} ranking reasons\n")
    size = len(key) // len({k["group"] for k in key})
    sep, sep_taste = None, {}
    if SEPARATE:          # separate scoring of the same poems
        from judge import acrostic_rounds as ar
        ar.use_round(SEPARATE)
        sep = {(r["round"], r["id"]): r["overall"] for r in ar.load_judged()}
        sep_taste = {m: statistics.mean(v for (rd, i), v in sep.items() if (rd, i) in
                                        {(k["round"], k["orig_id"]) for k in key if k["model"] == m}) for m in ar.MODELS}
    print(f"| model | **average rank** (1 = best of {size}) | wins (of {len(key) // size} heads) | grouped taste | "
          "nonsense | taste scored alone |\n|---|---|---|---|---|---|")
    table = rank_table(key, ranks)
    for t in table:
        ids = [k["id"] for k in key if k["model"] == t["model"]]
        g = [overall(by_id[i]) for i in ids]
        print(f"| {t['model']} | **{t['rank']:.2f} ± {t['se']:.2f}** | {t['wins']:.1f} | "
              f"{statistics.mean(g):.2f} ± {statistics.stdev(g) / len(g) ** 0.5:.2f} | "
              f"{sum(by_id[i]['sense'] <= 3 for i in ids)} | "
              + (f"{sep_taste[t['model']]:.2f} |" if sep else "– |"))
    print("\n| pair | A ranked above B (ties = 1/2) | heads |\n|---|---|---|")
    for a, b in PAIRS:
        share, n = head_to_head(key, ranks, a, b)
        print(f"| {a} vs {b} | {share:.0%} | {n} |")
    if sep:
        models = [t["model"] for t in table]
        rho = spearman([-t["rank"] for t in table], [sep_taste[m] for m in models])
        per_poem = spearman([overall(by_id[k["id"]]) for k in key], [sep[(k["round"], k["orig_id"])] for k in key])
        print(f"\nAgreement with scoring alone: model order rank correlation {rho:.2f}; "
              f"per-poem score rank correlation {per_poem:.2f}")
    pos = position_ranks(key, ranks)
    print("\n| position in group | " + " | ".join(str(p) for p in pos) + " |\n|---|" + "---|" * len(pos))
    print("| average rank | " + " | ".join(f"{v:.2f}" for v in pos.values()) + " |")

if __name__ == "__main__":
    main()
