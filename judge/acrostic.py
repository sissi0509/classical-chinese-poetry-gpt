"""藏头诗 test (12-01): every model writes a 七言绝句 for the same 50 heads, then blind judging.

Heads: 15 idioms, 15 wishes, 10 modern words, 10 nature/feelings. A head is only used if no real poem
(data v2: train + val + test) starts four consecutive lines with its characters, so no model can recall one.
Usage (from the repo root):  .venv/bin/python -m judge.acrostic   -> judge/acrostic/{heads.json, poems.jsonl}
Later models, same heads + seeds:  .venv/bin/python -m judge.acrostic --models v2-40k   -> judge/acrostic/poems_v2-40k.jsonl
"""
import argparse
import json
from pathlib import Path

import torch

from sample import Sampler
from split import load_split

OUT = Path("judge/acrostic")
MODELS = ("long20k", "v2-60k", "v2-deep12", "v2-wide512")
HEADS = {
    "idiom": ["海阔天空", "山高水长", "光风霁月", "春华秋实", "高山流水", "云淡风轻", "鸟语花香", "风花雪月",
              "春暖花开", "水落石出", "金石为开", "柳暗花明", "画龙点睛", "厚德载物", "上善若水"],
    "wish": ["万事如意", "前程似锦", "岁岁平安", "心想事成", "福寿安康", "金榜题名", "花好月圆", "年年有余",
             "吉祥如意", "平安喜乐", "一帆风顺", "鹏程万里", "国泰民安", "身体健康", "学业有成"],
    "modern": ["人工智能", "机器学习", "万里长城", "星辰大海", "地球家园", "宇宙飞船", "数据时代", "网络世界",
               "未来已来", "科技强国"],
    "nature_feeling": ["春江花月", "秋山明月", "风雨归舟", "寒江独钓", "落日孤城", "相思无尽", "故园何处",
                       "独坐清宵", "离愁别绪", "旧梦难寻"],
}


def head_in_poems(head, poems):
    """True if some poem has four consecutive lines starting with the head's characters."""
    for p in poems:
        firsts = "".join(line[0] for line in p["lines"] if line)
        if head in firsts:
            return True
    return False


def write_poems(models, heads, path, load=lambda run: Sampler.from_checkpoint(f"checkpoints/{run}/ckpt.pt"),
                seed_base=2000):
    """One 七言绝句 per (model, head). Head i always gets seed seed_base + i, so a model added later is still paired.
    Judge rounds use new seed bases for new poems: A = 2000 (the first test), B = 3000, C = 4000."""
    with open(path, "w", encoding="utf-8") as f:
        for run in models:
            sampler = load(run)
            for i, h in enumerate(heads):
                torch.manual_seed(seed_base + i)            # the same seed for every model on the same head
                poem = sampler.acrostic(h["head"], line_len=7)
                f.write(json.dumps({"model": run, **h, "seed": seed_base, "poem": poem}, ensure_ascii=False) + "\n")
            print("done", run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", help="only these runs, written to poems_<run>.jsonl (heads.json reused); "
                                                 "default: build heads.json and poems.jsonl for the 4 original models")
    ap.add_argument("--seed-base", type=int, default=2000, help="head i gets seed base + i (rounds: A 2000, B 3000, C 4000)")
    args = ap.parse_args()
    if args.models:                                 # later models: same 50 heads, same seeds, own file
        heads = json.loads((OUT / "heads.json").read_text(encoding="utf-8"))
        tag = "" if args.seed_base == 2000 else f"_s{args.seed_base}"
        write_poems(args.models, heads, OUT / f"poems_{'+'.join(args.models)}{tag}.jsonl", seed_base=args.seed_base)
        return
    poems = [p for part in load_split("data/split_v2") for p in part]
    heads = []
    for style, hs in HEADS.items():
        for h in hs:
            if head_in_poems(h, poems):
                print(f"skip {h}: a real poem already starts its lines with it")
            else:
                heads.append({"style": style, "head": h})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "heads.json").write_text(json.dumps(heads, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(heads), "heads:", {s: sum(h["style"] == s for h in heads) for s in HEADS})
    write_poems(MODELS, heads, OUT / "poems.jsonl")


if __name__ == "__main__":
    main()
