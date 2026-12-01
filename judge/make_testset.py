"""Judge test set (taste, step 1): 250 poems from 5 sources, shuffled, source hidden.

Sources (50 each):
  curated  - 唐诗三百首 / 千家诗 poems from the TRAIN split (known good; val curated stay held out)
  master   - train poems by master poets that are NOT curated: high quality but mostly little known
             (the fame-bias check: if curated >> master, the judge is rewarding fame, not text)
  random   - ordinary train poems (not curated)
  long20k, docmask-20k - model poems from T5 (checkpoints/<run>/t5_samples.jsonl)
The test split is never touched.

Usage (from the repo root):
    .venv/bin/python -m judge.make_testset
    -> judge/testset.jsonl (id, source, poem: the answer key) and judge/blind.txt (id + poem: what the judge sees)
"""
import json
import random
from pathlib import Path

OUT = Path("judge")
MASTERS = {"李白", "杜甫", "王维", "孟浩然", "王昌龄", "李商隐", "杜牧", "白居易", "刘禹锡", "韦应物", "柳宗元",
           "苏轼", "王安石", "黄庭坚", "杨万里", "范成大", "陆游"}


def is_master(poem):
    return poem["author"] in MASTERS and not poem["curated"]


def build_testset(groups, n=50, seed=0):
    """groups: {source: [poem text, ...]} -> n poems from each source, shuffled, ids J001, J002, ..."""
    rng = random.Random(seed)
    items = [{"source": s, "poem": p} for s in sorted(groups) for p in rng.sample(groups[s], n)]
    rng.shuffle(items)
    return [{"id": f"J{i:03d}", **it} for i, it in enumerate(items, 1)]


def masters_balanced(poems, per_author=3, seed=0):
    """Up to per_author random poems per master poet, so 陆游 (6,000 poems) doesn't fill the group."""
    rng = random.Random(seed)
    by_author = {}
    for p in poems:
        if is_master(p):
            by_author.setdefault(p["author"], []).append(p)
    from tokenizer import poem_to_text
    return [poem_to_text(p).strip() for a in sorted(by_author) for p in rng.sample(by_author[a], per_author)]


def blind_text(items):
    return "".join(f"{it['id']} {it['poem']}\n" for it in items)


def main():
    from split import load_split
    from tokenizer import poem_to_text
    train, _, _ = load_split()
    text = lambda p: poem_to_text(p).strip()
    groups = {"curated": [text(p) for p in train if p["curated"]],
              "master": masters_balanced(train, per_author=3),
              "random": [text(p) for p in train if not p["curated"]]}
    for run in ("long20k", "docmask-20k"):
        lines = Path(f"checkpoints/{run}/t5_samples.jsonl").read_text(encoding="utf-8").splitlines()
        groups[run] = [json.loads(l)["poem"] for l in lines]
    items = build_testset(groups)
    (OUT / "testset.jsonl").write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8")
    (OUT / "blind.txt").write_text(blind_text(items), encoding="utf-8")
    print(f"{len(items)} poems -> judge/testset.jsonl (answer key), judge/blind.txt (blind)")


if __name__ == "__main__":
    main()
