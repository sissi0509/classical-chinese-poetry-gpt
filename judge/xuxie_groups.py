"""Final 续写 round: many models judged together in small rotating groups.

For every head and draw the models are split at random into groups of about 4 (a new split each time, so every pair
of models meets about equally often: the least-repeating of many random splits is kept). Each group shows the first half, its models' second halves and the real second
half, shuffled under letters A-E. The judge orders all of them from best to worst. The real half is a control and is
left out of the score.

Score of a model in one group = the share of the other models in that group it was ranked above (1 = above all,
0 = below all). A model's score = the mean over every group it appeared in.

Usage (from the repo root; DIR holds heads.json + continuations.jsonl from judge.xuxie):
    .venv/bin/python -m judge.xuxie_groups build DIR      -> DIR/batches/batch01.txt ... + DIR/.key.json (hidden)
    .venv/bin/python -m judge.xuxie_groups score DIR      -> checks DIR/scores/*.txt, prints the score table
"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from math import ceil, comb
from pathlib import Path

PROMPT = """You are a blind judge of classical Chinese poetry (续写 test).

Below are {n} items. Each item gives the FIRST HALF of a real classical poem (绝句: 2 lines; 律诗: 4 lines), then
4 or 5 different SECOND HALVES labelled with letters. Some may be written by small language models, one may be the
real poet's; you are not told which.

For each item, judge as an expert reader: how well does each second half CONTINUE this first half — topic and mood
kept, it makes sense line by line, a good turn (转) and close (合), images and feeling; for 律诗 also whether the 颈联
is parallel (对仗). Ignore minor tonal-rule details. Do not prefer a line because you recognise it as famous. Read
all of them carefully before deciding.

For each item, order ALL its letters from best to worst (no ties), and give one short sentence why.

Answer in exactly this format, one block per item, in the same order as the items, and nothing else:

## <item id>
order: <best letter> > <next> > ... > <worst letter>
why: <one sentence>

The items:

"""


def build_groups(models, heads, draws=3, size=4, seed=0, tries=200):
    """-> [{"gid", "head", "draw", "models"}]: every model once per (head, draw), in ceil(n / size) groups whose
    sizes differ by at most one. Pure random splits leave some pairs meeting 3 times and others 28, so for each
    (head, draw) `tries` random splits are drawn and the one adding the fewest repeat meetings is kept."""
    rng, groups, meets = random.Random(seed), [], Counter()
    n_groups = ceil(len(models) / size)
    for head in heads:
        for d in range(1, draws + 1):
            best, best_cost = None, None
            for _ in range(tries):
                order = list(models)
                rng.shuffle(order)
                split = [order[g::n_groups] for g in range(n_groups)]
                cost = sum(meets[frozenset(p)] for s in split for p in combinations(s, 2))
                if best_cost is None or cost < best_cost:
                    best, best_cost = split, cost
            for s in best:
                meets.update(frozenset(p) for p in combinations(s, 2))
                groups.append({"gid": f"G{len(groups) + 1:03d}", "head": head, "draw": d, "models": s})
    return groups


def pair_counts(groups):
    return Counter(frozenset(p) for g in groups for p in combinations(g["models"], 2))


def make_batches(groups, conts, heads, per_batch=15, seed=0):
    """conts[(model, head, draw)] = second half; heads[head] = {"form", "first", "real"}.
    -> (batch texts, key {gid: {letter: model or "real"}}). Groups are shuffled across batches."""
    rng = random.Random(seed)
    order = list(groups)
    rng.shuffle(order)
    texts, key = [], {}
    for start in range(0, len(order), per_batch):
        part, items = order[start:start + per_batch], []
        for g in part:
            h = heads[g["head"]]
            who = g["models"] + ["real"]
            rng.shuffle(who)
            key[g["gid"]] = {chr(65 + i): w for i, w in enumerate(who)}
            lines = [f"## {g['gid']} · {h['form']}", f"first half: {h['first']}"]
            for L, w in key[g["gid"]].items():
                lines.append(f"{L}: {h['real'] if w == 'real' else conts[(w, g['head'], g['draw'])]}")
            items.append("\n".join(lines))
        texts.append(PROMPT.format(n=len(part)) + "\n\n".join(items) + "\n")
    return texts, key


def parse_orders(text):
    out, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"\s*#*\s*(G\d+)\s*$", line) or re.match(r"## (G\d+)", line)
        if m:
            cur = m.group(1)
            continue
        m = re.match(r"order: ?(.*)", line)
        if cur and m:
            out[cur] = [x.strip().upper() for x in m.group(1).split(">")]
    return out


def check_orders(orders, key, expected):
    """-> problems: a missing group, an order that isn't every letter of its group once, or groups out of order."""
    problems = [f"{g}: no answer" for g in expected if g not in orders]
    for g, o in orders.items():
        if g not in key:
            problems.append(f"{g}: not in this batch")
        elif sorted(o) != sorted(key[g]):
            problems.append(f"{g}: order {' > '.join(o)} must use each of {''.join(key[g])} once")
    answered = [g for g in orders if g in expected]
    if answered != [g for g in expected if g in orders]:
        problems.append("groups answered in a different order than the batch (lines may have slipped)")
    return problems


def group_results(orders, key):
    """-> {gid: {model: share of the other models in the group it beat}}; the real half is dropped."""
    out = {}
    for g, o in orders.items():
        ms = [key[g][L] for L in o if key[g][L] != "real"]
        out[g] = {m: (len(ms) - 1 - i) / (len(ms) - 1) for i, m in enumerate(ms)}
    return out


def mean_scores(rows):
    tot, n = defaultdict(float), Counter()
    for r in rows.values():
        for m, s in r.items():
            tot[m] += s
            n[m] += 1
    return {m: tot[m] / n[m] for m in n}


def pair_wins(rows, x, y):
    """(groups where x is above y, groups where y is above x)"""
    both = [r for r in rows.values() if x in r and y in r]
    return sum(r[x] > r[y] for r in both), sum(r[y] > r[x] for r in both)


def sign_test(k, n):
    """Two-sided binomial p for k of n (p = 0.5)."""
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n)


def bootstrap_ci(rows, head_of, model, n=2000, seed=0):
    """95% interval of a model's mean score, resampling whole heads (groups of one head move together)."""
    by_head = defaultdict(list)
    for g, r in rows.items():
        if model in r:
            by_head[head_of[g]].append(r[model])
    heads, rng, means = list(by_head), random.Random(seed), []
    for _ in range(n):
        vals = [v for h in rng.choices(heads, k=len(heads)) for v in by_head[h]]
        means.append(sum(vals) / len(vals))
    means.sort()
    return means[int(0.025 * n)], means[min(n - 1, int(0.975 * n))]


def holm(pvals):
    """Holm-adjusted p values, in the input order."""
    m, order = len(pvals), sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("build", "score"))
    ap.add_argument("dir")
    ap.add_argument("--size", type=int, default=4)
    ap.add_argument("--per-batch", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pairs", help="JSON list of [model, model] pairs to test (fixed in advance)")
    a = ap.parse_args(argv)
    d = Path(a.dir)
    heads = {h["id"]: h for h in json.loads((d / "heads.json").read_text(encoding="utf-8"))}
    if a.step == "build":
        rows = [json.loads(x) for x in (d / "continuations.jsonl").read_text(encoding="utf-8").splitlines()]
        conts = {(r["model"], r["id"], r["draw"]): r["second"] for r in rows}
        models, draws = sorted({r["model"] for r in rows}), max(r["draw"] for r in rows)
        groups = build_groups(models, list(heads), draws, a.size, a.seed)
        texts, key = make_batches(groups, conts, heads, a.per_batch, a.seed)
        (d / "batches").mkdir(exist_ok=True)
        for i, t in enumerate(texts, 1):
            (d / "batches" / f"batch{i:02d}.txt").write_text(t, encoding="utf-8")
        (d / ".key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
        (d / "groups.json").write_text(json.dumps(groups, ensure_ascii=False, indent=1), encoding="utf-8")
        meets = pair_counts(groups).values()
        print(f"{len(groups)} groups, {len(texts)} batches; pairs meet {min(meets)}-{max(meets)} times")
        return 0
    key = json.loads((d / ".key.json").read_text(encoding="utf-8"))
    groups = {g["gid"]: g for g in json.loads((d / "groups.json").read_text(encoding="utf-8"))}
    orders, bad = {}, 0
    for i, f in enumerate(sorted((d / "batches").glob("batch*.txt")), 1):
        ans = d / "scores" / f"scores{i:02d}.txt"
        if not ans.exists():
            continue
        expected = re.findall(r"^## (G\d+)", f.read_text(encoding="utf-8"), re.M)
        o = parse_orders(ans.read_text(encoding="utf-8"))
        problems = check_orders(o, key, expected)
        bad += len(problems)
        for p in problems:
            print(f"BAD {ans.name}: {p}")
        orders.update({g: v for g, v in o.items() if g in key and sorted(v) == sorted(key[g])})
    rows = group_results(orders, key)
    head_of = {g: groups[g]["head"] for g in groups}
    real_first = sum(key[g][o[0]] == "real" for g, o in orders.items())
    print(f"{len(orders)} of {len(key)} groups judged; real half ranked first in {real_first}; {bad} problems\n")
    print("| model | score | 95% CI | groups |\n|---|---|---|---|")
    n = Counter(m for r in rows.values() for m in r)
    for m, s in sorted(mean_scores(rows).items(), key=lambda x: -x[1]):
        lo, hi = bootstrap_ci(rows, head_of, m)
        print(f"| {m} | {s:.3f} | {lo:.3f}–{hi:.3f} | {n[m]} |")
    if a.pairs:
        pairs = json.loads(Path(a.pairs).read_text(encoding="utf-8"))
        res = [(x, y, *pair_wins(rows, x, y)) for x, y in pairs]
        ps = [sign_test(wx, wx + wy) for _, _, wx, wy in res]
        print("\n| pair | first above | second above | p | Holm p |\n|---|---|---|---|---|")
        for (x, y, wx, wy), p, h in zip(res, ps, holm(ps)):
            print(f"| {x} vs {y} | {wx} | {wy} | {p:.2g} | {h:.2g} |")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
