"""Data v2: v1 (Tang/Song) + 金/元/明/清 近体诗 from Werneror/Poetry. v1 stays frozen.

Steps (her design, 12-01; see PLAN.md "Data v2"):
  1. load the new CSVs (data/raw/werneror/, see data/SOURCE.md), same simplify + clean as v1
  2. dedup the new poems against ALL of v1 (train + val + test) and each other, with the v1 rule
  3. split the new poems 80/10/10 with the same stratified split
  4. v2 part = v1 part + new part  ->  data/split_v2/{train,val,test}.jsonl (+ new_val / new_test alone)
  5. vocab: v1 characters keep their ids, new characters are appended  ->  data/vocab_v2.json
  6. data/MANIFEST.md: rows + md5 of every v1 and v2 file, so a rebuild can be checked

Usage (from the repo root, after prepare_data.py has built v1):
    .venv/bin/python -m preprocess.v2
"""
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from preprocess.clean import clean_poem
from preprocess.dedup import dedup
from preprocess.simplify import simplify_poem
from split import PARTS, load_split, save_split, stratified_split
from tokenizer import CharTokenizer, poem_to_text

RAW = Path("data/raw/werneror")
V1_SPLIT, V2_SPLIT = Path("data/split"), Path("data/split_v2")
V1_VOCAB, V2_VOCAB = Path("data/vocab.json"), Path("data/vocab_v2.json")
MANIFEST = Path("data/MANIFEST.md")
# file name (without _1, _2 ...) -> dynasty; a transition era goes to the later dynasty
ERA = {"金": "jin", "金末元初": "yuan", "宋末元初": "yuan", "元": "yuan", "元末明初": "ming", "明": "ming",
       "明末清初": "qing", "清": "qing", "清末民国初": "qing"}


def load_werneror(folder=RAW):
    """Each CSV row -> one poem in our format; all of its text is one line until clean_poem splits it."""
    csv.field_size_limit(10 ** 8)
    for path in sorted(Path(folder).glob("*.csv")):
        dynasty = ERA[path.stem.split("_")[0]]
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                yield {"title": row["题目"], "author": row["作者"], "dynasty": dynasty,
                       "lines": [row["内容"]], "curated": False}


def build_new_parts(v1, new_poems):
    """Dedup: v1 poems go in first, so any new poem that copies one (or another new poem) is removed.
    -> (kept new poems, removed rows)."""
    v1_all = [p for part in PARTS for p in v1[part]]
    kept, removed = dedup(v1_all + list(new_poems))
    assert len(kept) - len(v1_all) == len(kept[len(v1_all):]) and kept[:len(v1_all)] == v1_all, \
        "dedup removed a v1 poem: v1 must stay frozen"
    return kept[len(v1_all):], removed


def combine(v1, new, seed=0):
    """-> {part: v1 part + new part, shuffled}; the inputs are not changed."""
    rng = random.Random(seed)
    out = {}
    for part in PARTS:
        rows = list(v1[part]) + list(new[part])
        rng.shuffle(rows)
        out[part] = rows
    return out


def extend_vocab(old_chars, texts):
    """v1 characters keep their ids; characters v1 never saw are appended in sorted order."""
    seen = set(old_chars)
    return list(old_chars) + sorted({c for t in texts for c in t} - seen)


def manifest_rows(paths):
    return [{"file": str(p), "rows": sum(1 for _ in open(p, encoding="utf-8")),
             "md5": hashlib.md5(Path(p).read_bytes()).hexdigest()} for p in paths]


def main():
    v1 = dict(zip(PARTS, load_split(V1_SPLIT)))
    raw = list(load_werneror())
    regular, dropped = [], Counter()
    for p in raw:
        out, reason = clean_poem(simplify_poem(p))
        if out:
            regular.append(out)
        else:
            dropped[reason] += 1
    kept, removed = build_new_parts(v1, regular)
    new = dict(zip(PARTS, stratified_split(kept, seed=0)))
    v2 = combine(v1, new)
    save_split(v2["train"], v2["val"], v2["test"], V2_SPLIT)
    for part in ("val", "test"):
        with open(V2_SPLIT / f"new_{part}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in new[part])
    chars = extend_vocab(CharTokenizer.load(V1_VOCAB).chars, [poem_to_text(p) for part in PARTS for p in v2[part]])
    CharTokenizer(chars).save(V2_VOCAB)

    lines = ["# Data manifest", "", "Rebuild: `prepare_data.py` (v1), then `python -m preprocess.v2` (v2). "
             "Matching md5 = the same data.", "", "| file | rows | md5 |", "|---|---|---|"]
    files = [V1_SPLIT / f"{p}.jsonl" for p in PARTS] + [V1_VOCAB] + \
            [V2_SPLIT / f"{p}.jsonl" for p in PARTS] + [V2_SPLIT / "new_val.jsonl", V2_SPLIT / "new_test.jsonl", V2_VOCAB]
    lines += [f"| `{r['file']}` | {r['rows']:,} | `{r['md5']}` |" for r in manifest_rows(files)]
    era = lambda rows: " ".join(f"{d} {n:,}" for d, n in sorted(Counter(p["dynasty"] for p in rows).items()))
    lines += ["", "## v2 build", f"- new CSV rows: {len(raw):,} → 近体 after clean: {len(regular):,} "
              f"(dropped: {dict(dropped)})",
              f"- removed as duplicates of v1 or of each other: {len(removed):,} → new poems kept: {len(kept):,} ({era(kept)})",
              f"- vocab: v1 {CharTokenizer.load(V1_VOCAB).vocab_size:,} → v2 {len(chars):,} characters (v1 ids unchanged)"]
    lines += [f"- v2 {part}: {len(v2[part]):,} poems = v1 {len(v1[part]):,} + new {len(new[part]):,}" for part in PARTS]
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[-7:]))


if __name__ == "__main__":
    main()
