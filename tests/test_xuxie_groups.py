"""Final 续写 round: rotating groups of models + the real half, blind batches, full orders, scores."""
import json
import random
from collections import Counter

import pytest

from judge import xuxie_groups as G

MODELS = [f"m{k:02d}" for k in range(25)]


def test_groups_hold_every_model_once_per_head_and_draw():
    groups = G.build_groups(MODELS, ["X01", "X02"], draws=3, size=4, seed=0)
    assert len(groups) == 2 * 3 * 7                                  # 25 models -> 7 groups (4,4,4,4,3,3,3)
    for head in ("X01", "X02"):
        for d in (1, 2, 3):
            ms = [m for g in groups if g["head"] == head and g["draw"] == d for m in g["models"]]
            assert sorted(ms) == MODELS
    assert {len(g["models"]) for g in groups} == {3, 4}
    assert len({g["gid"] for g in groups}) == len(groups)


def test_pairs_meet_about_equally_often():
    groups = G.build_groups(MODELS, [f"X{i:02d}" for i in range(40)], draws=3, size=4, seed=0)
    meets = G.pair_counts(groups)
    assert len(meets) == 25 * 24 // 2                                # every pair meets at least once
    expected = sum(len(g["models"]) * (len(g["models"]) - 1) / 2 for g in groups) / len(meets)
    assert min(meets.values()) >= expected - 3 and max(meets.values()) <= expected + 3


def test_groups_are_fixed_by_the_seed():
    a = G.build_groups(MODELS, ["X01"], draws=1, size=4, seed=3)
    assert a == G.build_groups(MODELS, ["X01"], draws=1, size=4, seed=3)
    assert a != G.build_groups(MODELS, ["X01"], draws=1, size=4, seed=4)


HEADS = {"X01": {"id": "X01", "form": "七绝", "first": "春春春春春春春，夏夏夏夏夏夏夏。", "real": "REAL1。"}}


def conts_for(models):
    return {(m, "X01", 1): f"{m}-text。" for m in models}


def test_batches_are_blind_and_the_key_maps_letters_back():
    models = MODELS[:8]
    groups = G.build_groups(models, ["X01"], draws=1, size=4, seed=0)
    texts, key = G.make_batches(groups, conts_for(models), HEADS, per_batch=15, seed=0)
    assert len(texts) == 1
    for m in models:
        assert m + "\n" not in texts[0] and f"· {m}" not in texts[0]
    for g in groups:
        letters = key[g["gid"]]
        assert sorted(letters.values()) == sorted(g["models"] + ["real"])
        assert list(letters) == list("ABCDE"[:len(letters)])
        for L, who in letters.items():
            text = HEADS["X01"]["real"] if who == "real" else conts_for(models)[(who, "X01", 1)]
            assert f"{L}: {text}" in texts[0]


def test_the_real_half_moves_around():
    groups = G.build_groups(MODELS, ["X01"], draws=3, size=4, seed=0)
    conts = {(m, "X01", d): f"{m}{d}。" for m in MODELS for d in (1, 2, 3)}
    _, key = G.make_batches(groups, conts, HEADS, per_batch=15, seed=0)
    spots = Counter(next(L for L, w in k.items() if w == "real") for k in key.values())
    assert len(spots) >= 3


def test_batches_split_at_per_batch():
    groups = G.build_groups(MODELS, ["X01"], draws=3, size=4, seed=0)
    conts = {(m, "X01", d): "x。" for m in MODELS for d in (1, 2, 3)}
    texts, _ = G.make_batches(groups, conts, HEADS, per_batch=15, seed=0)
    assert [t.count("\n## G") for t in texts] == [15, 6]


ANSWER = """## G001
order: B > A > C > D
why: B is best

## G002
order: A > C > B
why: fine
"""
KEY = {"G001": {"A": "m1", "B": "real", "C": "m2", "D": "m3"}, "G002": {"A": "m2", "B": "real", "C": "m3"}}


def test_parse_and_check_a_good_answer():
    orders = G.parse_orders(ANSWER)
    assert orders == {"G001": ["B", "A", "C", "D"], "G002": ["A", "C", "B"]}
    assert G.check_orders(orders, KEY, expected=["G001", "G002"]) == []


@pytest.mark.parametrize("bad, word", [
    ("order: B > A > C", "G001"),                    # a letter missing
    ("order: B > A > C > C", "G001"),                # a letter twice
    ("order: B > A > C > E", "G001"),                # a letter not in the group
])
def test_bad_orders_are_flagged(bad, word):
    orders = G.parse_orders(ANSWER.replace("order: B > A > C > D", bad))
    assert any(word in p for p in G.check_orders(orders, KEY, expected=["G001", "G002"]))


def test_missing_or_shuffled_groups_are_flagged():
    orders = G.parse_orders(ANSWER)
    assert any("G003" in p for p in G.check_orders(orders, KEY | {"G003": {}}, expected=["G001", "G002", "G003"]))
    assert any("order" in p for p in G.check_orders(orders, KEY, expected=["G002", "G001"]))


def test_model_scores_ignore_the_real_half():
    """score = share of the other models in the group it beat (1 = beat all, 0 = beat none)"""
    rows = G.group_results(G.parse_orders(ANSWER), KEY)
    assert rows["G001"] == {"m1": 1.0, "m2": 0.5, "m3": 0.0}        # real (B) dropped: m1 > m2 > m3
    assert rows["G002"] == {"m2": 1.0, "m3": 0.0}


def test_mean_score_and_pair_wins():
    rows = {"G1": {"a": 1.0, "b": 0.0}, "G2": {"a": 1.0, "b": 0.5, "c": 0.0}, "G3": {"b": 1.0, "a": 0.0}}
    s = G.mean_scores(rows)
    assert s["a"] == pytest.approx(2 / 3) and s["c"] == 0.0
    assert G.pair_wins(rows, "a", "b") == (2, 1)
    assert G.pair_wins(rows, "a", "c") == (1, 0)


def test_bootstrap_resamples_whole_heads():
    rows = {f"G{i}": {"a": 1.0, "b": 0.0} for i in range(10)}
    head_of = {f"G{i}": f"X{i % 5}" for i in range(10)}
    lo, hi = G.bootstrap_ci(rows, head_of, "a", n=200, seed=0)
    assert lo == hi == 1.0


def test_holm_keeps_order_and_is_never_below_raw():
    raw = [0.01, 0.04, 0.03, 0.5]
    adj = G.holm(raw)
    assert adj[0] == pytest.approx(0.04) and all(a >= r for a, r in zip(adj, raw))
    assert adj[2] == pytest.approx(0.09) and adj[1] == pytest.approx(0.09)    # monotone: 0.04*2=0.08 -> max(0.09)
    assert adj[3] == pytest.approx(0.5)
