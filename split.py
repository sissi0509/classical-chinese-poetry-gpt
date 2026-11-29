"""Stratified train / val / test split, by whole poems.

Every group of (dynasty, characters per line, number of lines, curated) is split 80/10/10
on its own, so all three sets have the same mix of Tang/Song, 五言/七言, 绝句/律诗 and curated poems.
The test set is only used once, for the final evaluation.
"""
import random
from collections import defaultdict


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
