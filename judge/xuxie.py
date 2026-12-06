"""续写 test (12-04): every model gets the first half of the same real poems and writes the second half.

Heads: 50 val poems in the training mix of forms (18 七绝, 15 七律, 13 五律, 4 五绝); val poems are in no model's
train set (v1 val is inside v2 val). 绝句: lines 1-2 given, 3-4 written; 律诗: lines 1-4 given, 5-8 written.
The real second half is kept as the anchor for judging.
Usage (from the repo root):
    .venv/bin/python -m judge.xuxie heads                                   -> judge/xuxie/heads.json
    .venv/bin/python -m judge.xuxie write --models a0-50k a2-50k v2-60k     -> judge/xuxie/continuations.jsonl
    (model k in --models gets seed base 5000 + 1000k: a separate seed per model)
    .venv/bin/python -m judge.xuxie write --replicate 2                     -> judge/xuxie/continuations_r2.jsonl
    (replicate r adds 10000(r-1) to every base: a new draw for every model, no seed reused)
Final round (test split):
    .venv/bin/python -m judge.xuxie heads --split test --n 40 --out DIR      -> DIR/heads.json
    .venv/bin/python -m judge.xuxie write --plan models.json --draws 3 --out DIR -> DIR/continuations.jsonl
    (models.json = {model: [checkpoint, ...]}: one checkpoint, or one per draw = one per training seed)
"""
import argparse
import json
import random
from pathlib import Path

import torch

from sample import Sampler
from split import load_split
from tokenizer import CharTokenizer, poem_to_text

OUT = Path("judge/xuxie")
FORMS = {"七绝": 18, "七律": 15, "五律": 13, "五绝": 4}        # 50 heads in the training mix (12-04)
SHAPE = {(4, 7): "七绝", (8, 7): "七律", (8, 5): "五律", (4, 5): "五绝"}
SEED_BASE = 5000
FINAL_BASE = 100000          # final round: base = 100000·draw + 1000·k, far from R1-R3 (5000-27049)


def form_of(p):
    lens = {len(line) for line in p["lines"]}
    return SHAPE.get((len(p["lines"]), lens.pop())) if len(lens) == 1 else None


def pick_heads(poems, known, counts=FORMS, seed=12):
    """counts[form] poems of each form (fixed seed), only poems written entirely in `known` characters.
    -> [{"id", "form", "n_lines", "first", "real"}]: first / real = the two halves as training text."""
    rng, heads = random.Random(seed), []
    for form, n in counts.items():
        pool = [p for p in poems if form_of(p) == form and set("".join(p["lines"])) <= known]
        for p in rng.sample(pool, n):
            text, half = poem_to_text(p).strip(), len(p["lines"]) // 2
            cut = [i for i, ch in enumerate(text) if ch in "，。"][half - 1] + 1
            heads.append({"form": form, "n_lines": half, "first": text[:cut], "real": text[cut:]})
    return [{"id": f"X{i + 1:02d}", **h} for i, h in enumerate(heads)]


def form_kept(first, second):
    """The second half has as many lines as the first, each as long as the first half's lines."""
    from checker import split_lines
    a, b = split_lines(first), split_lines(second) if second.endswith("。") else None
    return bool(a and b) and len(a) == len(b) and {len(x) for x in a + b} == {len(a[0])}


def replicate_bases(models, replicate=1):
    """Seed base per model for one replicate: 5000 + 1000k + 10000(r-1). Replicate 1 = the original draw."""
    return {m: SEED_BASE + 1000 * k + 10000 * (replicate - 1) for k, m in enumerate(models)}


def replicate_path(replicate=1):
    return OUT / ("continuations.jsonl" if replicate == 1 else f"continuations_r{replicate}.jsonl")


def scale_counts(n, counts=FORMS):
    """The training mix of forms scaled to n heads (largest remainder; ties go to the form listed first)."""
    exact = {f: c * n / sum(counts.values()) for f, c in counts.items()}
    out = {f: int(x) for f, x in exact.items()}
    for f in sorted(exact, key=lambda f: -(exact[f] - out[f]))[:n - sum(out.values())]:
        out[f] += 1
    return out


def draw_plan(models, n_draws=3):
    """models = {name: [checkpoint, ...]} -> one entry per (model, draw). Draw d uses checkpoint d when the model has
    one per draw (= one per training seed), else its single checkpoint with a new sampling seed."""
    plan = []
    for k, (name, ckpts) in enumerate(models.items()):
        if len(ckpts) not in (1, n_draws):
            raise ValueError(f"{name}: {len(ckpts)} checkpoints, need 1 or {n_draws}")
        for d in range(1, n_draws + 1):
            plan.append({"model": name, "draw": d, "ckpt": ckpts[d - 1] if len(ckpts) == n_draws else ckpts[0],
                         "seed_base": FINAL_BASE * d + 1000 * k})
    return plan


def write_plan(plan, heads, path, load=Sampler.from_checkpoint):
    """One second half per (model, draw, head); head i gets the entry's seed base + i."""
    with open(path, "w", encoding="utf-8") as f:
        for p in plan:
            sampler = load(p["ckpt"])
            for i, h in enumerate(heads):
                torch.manual_seed(p["seed_base"] + i)
                second = sampler.continue_poem(h["first"], h["n_lines"])
                f.write(json.dumps({"model": p["model"], "draw": p["draw"], "ckpt": p["ckpt"], **h,
                                    "seed": p["seed_base"] + i, "second": second,
                                    "form_kept": form_kept(h["first"], second)}, ensure_ascii=False) + "\n")
            print("done", p["model"], "draw", p["draw"])


def write_continuations(models, heads, path, load=lambda run: Sampler.from_checkpoint(f"checkpoints/{run}/ckpt.pt"),
                        seed_base=SEED_BASE, seed_bases=None):
    """One second half per (model, head). Head i gets seed base + i, base = seed_bases[model] if given, else seed_base.
    One base for all models made near-twin poems for models with the same vocab (the same random draws pick the
    same characters), so judges could tell those models apart: main() gives every model its own base."""
    with open(path, "w", encoding="utf-8") as f:
        for run in models:
            sampler, base = load(run), (seed_bases or {}).get(run, seed_base)
            for i, h in enumerate(heads):
                torch.manual_seed(base + i)
                second = sampler.continue_poem(h["first"], h["n_lines"])
                f.write(json.dumps({"model": run, **h, "seed": base + i, "second": second,
                                    "form_kept": form_kept(h["first"], second)}, ensure_ascii=False) + "\n")
            print("done", run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("heads", "write"))
    ap.add_argument("--models", nargs="+", default=["a0-50k", "a2-50k", "v2-60k"])
    ap.add_argument("--replicate", type=int, default=1, help="1 = the original draw; 2, 3, ... = new seeds")
    ap.add_argument("--split", choices=("val", "test"), default="val", help="test = only for the final round")
    ap.add_argument("--n", type=int, default=50, help="number of heads (the training mix of forms, scaled)")
    ap.add_argument("--plan", help="final round: JSON {model: [checkpoint, ...]}")
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.step == "heads":
        known = set.intersection(*(set(CharTokenizer.load(v).chars)
                                   for v in ("data/vocab.json", "data/vocab_v2.json", "data/vocab_v3.json")))
        poems = load_split()[("val", "test").index(args.split) + 1]
        heads = pick_heads(poems, known, counts=scale_counts(args.n))
        (out / "heads.json").write_text(json.dumps(heads, ensure_ascii=False, indent=1), encoding="utf-8")
        print(len(heads), args.split, "heads:", {f: sum(h["form"] == f for h in heads) for f in FORMS})
        return
    heads = json.loads((out / "heads.json").read_text(encoding="utf-8"))
    if args.plan:
        plan = draw_plan(json.loads(Path(args.plan).read_text(encoding="utf-8")), args.draws)
        write_plan(plan, heads, out / "continuations.jsonl")
        return
    bases = replicate_bases(args.models, args.replicate)                     # r1: a0-50k 5000, a2-50k 6000, v2-60k 7000
    write_continuations(args.models, heads, replicate_path(args.replicate), seed_bases=bases)
    print("seed bases:", bases)


if __name__ == "__main__":
    main()
