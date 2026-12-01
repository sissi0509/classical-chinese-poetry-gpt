"""Judge step 1: compare the judge's scores per source (answer key: judge/testset.jsonl).

Usage (from the repo root):
    .venv/bin/python -m judge.analyze judge/scores_claude
"""
import json
import statistics
import sys
from pathlib import Path

CRITERIA = ("sense", "coherence", "imagery", "feeling")
ORDER = ("curated", "master", "random", "long20k", "docmask-20k")


def overall(s):
    """Average of the 4 criteria; sense <= 3 caps it (nonsense can't be a good poem)."""
    return s["sense"] if s["sense"] <= 3 else statistics.mean(s[c] for c in CRITERIA)


def by_source(scores, key):
    """-> {source: {"n", each criterion's mean, "overall", "recognised" share}}"""
    groups = {}
    for s in scores:
        groups.setdefault(key[s["id"]], []).append(s)
    return {src: {"n": len(g), **{c: statistics.mean(s[c] for s in g) for c in CRITERIA},
                  "overall": statistics.mean(overall(s) for s in g),
                  "recognised": sum(bool(s.get("recognised")) for s in g) / len(g)}
            for src, g in groups.items()}


def ranks(values):
    """Rank 1 = smallest; tied values share the average of their ranks."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    r = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    """Rank correlation: 1 = the two judges order the poems the same way, 0 = unrelated, -1 = reversed."""
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return round(cov / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5, 3)


def load_scores(folder):
    return [json.loads(l) for f in sorted(Path(folder).glob("*.jsonl")) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]


def agreement(a_scores, b_scores, key):
    """Spearman between two judges on the poems both scored: overall, per criterion, and real-vs-model only."""
    a, b = {s["id"]: s for s in a_scores}, {s["id"]: s for s in b_scores}
    ids = sorted(a.keys() & b.keys())
    rows = {"overall": spearman([overall(a[i]) for i in ids], [overall(b[i]) for i in ids])}
    for c in CRITERIA:
        rows[c] = spearman([a[i][c] for i in ids], [b[i][c] for i in ids])
    real = [i for i in ids if key[i] in ("master", "random")]       # inside real poems only (harder)
    rows["real poems only"] = spearman([overall(a[i]) for i in real], [overall(b[i]) for i in real])
    return len(ids), rows


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "judge/scores_claude")
    other = sys.argv[2] if len(sys.argv) > 2 else None
    key = {it["id"]: it["source"] for it in map(json.loads, Path("judge/testset.jsonl").read_text().splitlines())}
    scores = load_scores(folder)
    print(f"{len(scores)} scores from {folder}\n")
    print("| source | n | sense | coherence | imagery | feeling | **overall** | recognised |\n|---|---|---|---|---|---|---|---|")
    table = by_source(scores, key)
    for src in ORDER:
        if src in table:
            t = table[src]
            print(f"| {src} | {t['n']} | " + " | ".join(f"{t[c]:.1f}" for c in CRITERIA)
                  + f" | **{t['overall']:.2f}** | {t['recognised']:.0%} |")
    rec = [overall(s) for s in scores if s.get("recognised")]
    unrec = [overall(s) for s in scores if not s.get("recognised") and key[s["id"]] in ("curated", "master")]
    if rec and unrec:
        print(f"\nreal good poems: recognised {statistics.mean(rec):.2f} (n={len(rec)}) vs not recognised {statistics.mean(unrec):.2f} (n={len(unrec)})")

    if other:
        n, rows = agreement(scores, load_scores(other), key)
        print(f"\nagreement with {other} on {n} poems (Spearman): " + ", ".join(f"{k} {v}" for k, v in rows.items()))


if __name__ == "__main__":
    main()

