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


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "judge/scores_claude")
    key = {it["id"]: it["source"] for it in map(json.loads, Path("judge/testset.jsonl").read_text().splitlines())}
    scores = [json.loads(l) for f in sorted(folder.glob("*.jsonl")) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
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


if __name__ == "__main__":
    main()
