from collections import Counter

import pytest

from split import load_split, save_split, stratified_split, stratum


def make_poems():
    poems = []
    for dynasty, n in (("tang", 200), ("song", 800)):
        for i in range(n):
            length, count = (5, 4) if i % 2 else (7, 8)
            poems.append({"title": f"{dynasty}{i}", "author": "a", "dynasty": dynasty,
                          "lines": ["字" * length] * count, "curated": i % 50 == 0})
    return poems


def test_stratum_is_dynasty_form_curated():
    p = {"dynasty": "tang", "lines": ["床前明月光"] * 4, "curated": True}
    assert stratum(p) == ("tang", 5, 4, True)


def test_80_10_10_inside_every_stratum():
    train, val, test = stratified_split(make_poems(), seed=0)
    for group, size in Counter(stratum(p) for p in make_poems()).items():
        if size < 50:          # a 4-poem group can't be split 80/10/10; real groups are large
            continue
        n = [sum(stratum(p) == group for p in part) for part in (train, val, test)]
        total = sum(n)
        assert abs(n[0] / total - 0.8) < 0.05 and abs(n[1] / total - 0.1) < 0.05


def test_parts_are_disjoint_and_complete():
    poems = make_poems()
    train, val, test = stratified_split(poems, seed=0)
    titles = [p["title"] for p in train + val + test]
    assert len(titles) == len(set(titles)) == len(poems)


def test_same_seed_same_split():
    a = stratified_split(make_poems(), seed=0)
    b = stratified_split(make_poems(), seed=0)
    assert [p["title"] for p in a[1]] == [p["title"] for p in b[1]]


def test_save_then_load_gives_the_same_poems_in_the_same_order(tmp_path):
    train, val, test = stratified_split(make_poems(), seed=0)
    save_split(train, val, test, tmp_path)
    assert sorted(f.name for f in tmp_path.iterdir()) == ["test.jsonl", "train.jsonl", "val.jsonl"]
    assert load_split(tmp_path) == (train, val, test)


def test_load_without_split_files_says_run_prepare_data(tmp_path):
    with pytest.raises(FileNotFoundError, match="prepare_data.py"):
        load_split(tmp_path / "missing")
