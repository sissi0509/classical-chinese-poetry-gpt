"""Run the whole data pipeline: raw JSON -> data/poems.jsonl.

Usage (from the repo root):
    .venv/bin/python -m preprocess.run               # writes data/poems.jsonl (THE training file) + data/report.md
    .venv/bin/python -m preprocess.run --keep-steps  # also saves each step's output to data/processed/ for debugging
"""
import sys
import random
import time
from collections import Counter
from pathlib import Path

from preprocess.clean import clean_poem
from preprocess.common import write_jsonl
from preprocess.dedup import dedup
from preprocess.simplify import simplify_poem
from preprocess.slim import load_anthologies, load_raw

RAW = Path("data/raw/chinese-poetry")
OUT = Path("data/processed")
FINAL = Path("data/poems.jsonl")
REPORT = Path("data/report.md")


def show(poem):
    return f"{poem['dynasty']} {poem['author']}《{poem['title']}》 {'，'.join(poem['lines'])[:40]}"


def main(keep_steps=False):
    def save(name, rows):
        if keep_steps:
            write_jsonl(OUT / name, rows)

    t0 = time.time()
    report = ["# Preprocessing report", ""]

    main_set = list(load_raw(RAW / "全唐诗"))
    anthology = [{**p, "_from_anthology": True} for p in load_anthologies(RAW)]   # temporary marker for the report
    slim = main_set + anthology        # merge first; the main copy comes first, so dedup keeps it
    save("01_slim.jsonl", slim)

    simplified = [simplify_poem(p) for p in slim]
    save("02_simplified.jsonl", simplified)

    regular, dropped = [], {}
    for p in simplified:
        out, reason = clean_poem(p)
        if out:
            regular.append(out)
        else:
            dropped.setdefault(reason, []).append(p)
    save("03_regular.jsonl", regular)

    kept, removed = dedup(regular)
    save("04_dedup.jsonl", kept)
    save("04_removed_duplicates.jsonl", removed)

    added = [p for p in kept if p.get("_from_anthology")]       # curated poems the main set didn't have
    final = [{k: v for k, v in p.items() if k != "_from_anthology"} for p in kept]
    write_jsonl(FINAL, final)

    # ---- report ----
    def counts(rows):
        c = Counter(p["dynasty"] for p in rows)
        return f"{len(rows):,} (tang {c['tang']:,}, song {c['song']:,})"

    report += ["## Counts per step", "",
               f"- 01 slim: {counts(slim)} = main set {len(main_set):,} + anthologies {len(anthology):,}",
               f"- 02 simplified: {counts(simplified)}",
               f"- 03 regular (cleaned + form-filtered): {counts(regular)}",
               f"- 04 deduped: {counts(kept)}  (removed {len(removed):,}: "
               f"{sum(r['similarity'] == 1.0 for r in removed):,} exact, "
               f"{sum(r['similarity'] < 1.0 for r in removed):,} near, of which "
               f"{sum(r['similarity'] < 0.8 for r in removed):,} same-author at 70–80%)",
               f"- final: {counts(final)}, curated {sum(p['curated'] for p in final):,} "
               f"(from {len(anthology)} Tang/Song anthology entries; the two books overlap, "
               f"and irregular poems like 古体 are filtered out)",
               f"- curated poems added because the main set didn't have them: {len(added)}"]
    report += [f"  - {show(p)}" for p in added]
    report.append("")
    forms = Counter(f"{len(p['lines'][0])}言{len(p['lines'])}句" for p in final)
    report += ["## Forms in the final set", ""] + [f"- {k}: {v:,}" for k, v in forms.most_common()] + [""]

    random.seed(0)
    report += ["## Dropped in step 3, by reason (5 random examples each)", ""]
    for reason, rows in sorted(dropped.items(), key=lambda kv: -len(kv[1])):
        report.append(f"### {reason}: {len(rows):,}")
        report += [f"- {show(p)}" for p in random.sample(rows, min(5, len(rows)))] + [""]

    near = [r for r in removed if r["similarity"] < 1.0]
    report += ["## Near-duplicates removed in step 4 (20 random, lowest similarity first)", ""]
    for r in sorted(random.sample(near, min(20, len(near))), key=lambda r: r["similarity"]):
        report += [f"- **{r['similarity']}**", f"  - kept:    {show(r['kept'])}", f"  - removed: {show(r['poem'])}"]

    same_author = [r for r in removed if r["similarity"] < 0.8]
    report += ["", f"## Same-author pairs removed at 70–80% similarity: {len(same_author):,} (15 random)", ""]
    for r in sorted(random.sample(same_author, min(15, len(same_author))), key=lambda r: r["similarity"]):
        report += [f"- **{r['similarity']}**", f"  - kept:    {show(r['kept'])}", f"  - removed: {show(r['poem'])}"]

    REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report[:report.index("## Forms in the final set")]))
    print(f"\nDone in {time.time() - t0:.0f}s. Training file: {FINAL}  Report: {REPORT}")


if __name__ == "__main__":
    main(keep_steps="--keep-steps" in sys.argv)
