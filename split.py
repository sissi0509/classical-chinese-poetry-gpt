"""Stratified train / val / test split, by whole poems.

Every group of (dynasty, characters per line, number of lines, curated) is split 80/10/10
on its own, so all three sets have the same mix of Tang/Song, 五言/七言, 绝句/律诗 and curated poems.
The test set is only used once, for the final evaluation.

Usage (normally via prepare_data.py):
    .venv/bin/python split.py     # data/poems.jsonl -> data/split/{train,val,test}.jsonl
"""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SPLIT_DIR = Path("data/split")
PARTS = ("train", "val", "test")
# data versions (see data/MANIFEST.md): v1 = Tang/Song; v2 = v1 + 金/元/明/清 (preprocess/v2.py);
# v3 = v2 poems + classical prose with <POEM>/<PROSE> tags (preprocess/v3.py);
# v5 = v1 poems + a prose sample as big as what v2 added (preprocess/v5.py);
# v6 = v1 poems + all the v3 prose, for the scarce-poems runs (train.py --data v6 --poems N)
DATA = {"v1": ("data/split", "data/vocab.json"), "v2": ("data/split_v2", "data/vocab_v2.json"),
        "v3": ("data/split_v2", "data/vocab_v3.json"),     # v3 "Beyond Poems": the v2 poem split + classical prose
        "v5": ("data/split", "data/vocab_v3.json"),        # v5 "same size": v1 poems + a v2-sized share of the prose
        "v6": ("data/split", "data/vocab_v3.json")}        # v6 "scarce poems": v1 poems (or a --poems subset) + ALL the prose


def data_paths(version):
    """-> (split folder, vocab file) of a data version."""
    return DATA[version]


def checkpoint_data(ckpt):
    """Which data a checkpoint was trained on; runs from before data v2 have no "data" setting = v1."""
    return ckpt.get("args", {}).get("data", "v1")


def stratum(poem):
    return (poem["dynasty"], len(poem["lines"][0]), len(poem["lines"]), poem["curated"])


def stratified_split(poems, seed=0, val=0.1, test=0.1):
    groups = defaultdict(list)
    for p in poems:
        groups[stratum(p)].append(p)
    rng = random.Random(seed)
    train_set, val_set, test_set = [], [], []
    for key in sorted(groups):                     # sorted so the split never depends on dict order
        group = groups[key]
        rng.shuffle(group)
        n_val, n_test = round(len(group) * val), round(len(group) * test)
        val_set += group[:n_val]
        test_set += group[n_val:n_val + n_test]
        train_set += group[n_val + n_test:]
    for part in (train_set, val_set, test_set):    # mix the groups again so batches aren't sorted by form
        rng.shuffle(part)
    return train_set, val_set, test_set


def save_split(train_set, val_set, test_set, out_dir=SPLIT_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in zip(PARTS, (train_set, val_set, test_set)):
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in part)


def load_split(split_dir=SPLIT_DIR):
    """-> (train, val, test) lists of poems, in the saved order."""
    split_dir = Path(split_dir)
    if not (split_dir / "train.jsonl").exists():
        raise FileNotFoundError(f"no split files in {split_dir}/ - run: .venv/bin/python prepare_data.py")
    # .jsonl = one whole poem (as JSON) per row of the file; a poem's verses are in poem["lines"]
    return tuple([json.loads(row) for row in open(split_dir / f"{name}.jsonl", encoding="utf-8")]
                 for name in PARTS)


def main():
    poems = [json.loads(row) for row in open("data/poems.jsonl", encoding="utf-8")]
    parts = stratified_split(poems, seed=0)
    save_split(*parts)
    for name, part in zip(PARTS, parts):
        n7 = sum(len(p["lines"][0]) == 7 for p in part)
        n_cur = sum(p["curated"] for p in part)
        songs = Counter(p["dynasty"] for p in part)["song"]
        print(f"{name:5}: {len(part):7,} poems   song {songs / len(part):.1%}   七言 {n7 / len(part):.1%}"
              f"   curated {n_cur}")
    print(f"saved {SPLIT_DIR}/{{train,val,test}}.jsonl")


if __name__ == "__main__":
    main()
