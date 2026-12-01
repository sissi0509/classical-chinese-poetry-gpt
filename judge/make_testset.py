"""Judge test set (taste, step 1): 200 poems from 4 sources, shuffled, source hidden.

Sources (50 each):
  curated  - 唐诗三百首 / 千家诗 poems from the TRAIN split (known good; val curated stay held out)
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


def build_testset(groups, n=50, seed=0):
    """groups: {source: [poem text, ...]} -> n poems from each source, shuffled, ids J001, J002, ..."""
    rng = random.Random(seed)
    items = [{"source": s, "poem": p} for s in sorted(groups) for p in rng.sample(groups[s], n)]
    rng.shuffle(items)
    return [{"id": f"J{i:03d}", **it} for i, it in enumerate(items, 1)]


def blind_text(items):
    return "".join(f"{it['id']} {it['poem']}\n" for it in items)


def main():
    from split import load_split
    from tokenizer import poem_to_text
    train, _, _ = load_split()
    text = lambda p: poem_to_text(p).strip()
    groups = {"curated": [text(p) for p in train if p["curated"]],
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
