"""Scarce-poems experiment (12-03): data v6, --poems N subsets, prose-only batches, --patience early stop."""
import sys

import torch


def poem(chars, lines, i):
    return {"title": str(i), "dynasty": "tang", "lines": ["春" * chars] * lines, "curated": False}


# 60 五绝, 30 七绝, 10 七律: a 60/30/10 mix of forms
POEMS = [poem(5, 4, i) for i in range(60)] + [poem(7, 4, i) for i in range(60, 90)] + [poem(7, 8, i) for i in range(90, 100)]


def forms(poems):
    from collections import Counter
    return Counter((len(p["lines"][0]), len(p["lines"])) for p in poems)


# --- 1. data v6 = v1 poem split + the FULL v3 prose, v3 vocab + tags

def test_data_v6_uses_the_v1_poem_split_with_the_v3_vocab():
    from split import data_paths
    assert data_paths("v6") == ("data/split", "data/vocab_v3.json")


def test_train_accepts_data_v6_and_the_new_options(monkeypatch):
    from train import parse_args
    monkeypatch.setattr(sys, "argv", ["train.py", "--data", "v6", "--poems", "10000", "--poem-frac", "0.0",
                                      "--patience", "20"])
    a = parse_args()
    assert a.data == "v6" and a.poems == 10000 and a.poem_frac == 0.0 and a.patience == 20


def test_new_options_are_off_by_default(monkeypatch):
    from train import parse_args
    monkeypatch.setattr(sys, "argv", ["train.py"])
    a = parse_args()
    assert a.poems is None and a.patience is None


def test_v6_reads_the_full_prose_and_v5_only_its_sample():
    from preprocess.v3 import prose_pieces
    from preprocess.v5 import prose_pieces_v5
    from train import prose_source
    assert prose_source("v3") is prose_pieces and prose_source("v6") is prose_pieces
    assert prose_source("v5") is prose_pieces_v5


# --- 2. --poems N: stratified by form, nested, repeatable

def test_a_subset_has_n_poems_and_keeps_the_mix_of_forms():
    from train import poem_subset
    sub = poem_subset(POEMS, 20)
    assert len(sub) == 20 and forms(sub) == {(5, 4): 12, (7, 4): 6, (7, 8): 2}


def test_smaller_subsets_are_inside_bigger_ones_for_every_size():
    from train import poem_subset
    titles = [{p["title"] for p in poem_subset(POEMS, n)} for n in range(1, 101)]
    assert all(small <= big for small, big in zip(titles, titles[1:]))


def test_every_size_stays_within_one_poem_of_the_exact_share():
    from train import poem_subset
    for n in range(1, 101):
        got = forms(poem_subset(POEMS, n))
        for form, total in forms(POEMS).items():
            assert abs(got[form] - n * total / 100) <= 1, (n, form)


def test_the_subset_is_repeatable_and_depends_on_the_seed():
    from train import poem_subset
    assert poem_subset(POEMS, 20, seed=0) == poem_subset(POEMS, 20, seed=0)
    assert poem_subset(POEMS, 20, seed=0) != poem_subset(POEMS, 20, seed=1)


def test_the_subset_does_not_depend_on_the_order_of_the_input():
    from train import poem_subset
    assert poem_subset(POEMS, 20) == poem_subset(POEMS[::-1], 20)


def test_asking_for_more_poems_than_exist_is_an_error():
    import pytest
    from train import poem_subset
    with pytest.raises(ValueError):
        poem_subset(POEMS, 101)


def test_the_subset_fingerprint_changes_with_the_poems():
    from train import poem_subset, poems_md5
    assert poems_md5(poem_subset(POEMS, 20)) == poems_md5(poem_subset(POEMS, 20))
    assert poems_md5(poem_subset(POEMS, 20)) != poems_md5(poem_subset(POEMS, 21))


# --- 3. --poem-frac 0.0: prose-only batches

def test_a_poem_share_of_zero_gives_prose_windows_only():
    from preprocess.v3 import mixed_batch, tagged_stream
    from tokenizer import CharTokenizer
    tok = CharTokenizer(list("春江花月夜风雨山水人。\n"))
    poem_id, prose_id = tok.vocab_size, tok.vocab_size + 1
    x, y = mixed_batch(tagged_stream(["春江花月夜。\n"] * 20, poem_id, tok),
                       tagged_stream(["风雨山水人。"] * 20, prose_id, tok),
                       batch_size=8, poem_frac=0.0, block_size=6, device="cpu")
    assert x.shape == (8, 6) and y.shape == (8, 6)
    assert (x[:, 0] == prose_id).all()


# --- 4. --patience K: stop after K evals without a better poem val

def test_patience_stops_after_k_evals_without_improvement():
    from train import Patience
    p = Patience(2)
    assert [p.should_stop(v) for v in (3.0, 2.5, 2.6, 2.4, 2.4, 2.5)] == [False, False, False, False, False, True]


def test_no_patience_never_stops():
    from train import Patience
    p = Patience(None)
    assert not any(p.should_stop(v) for v in [1.0] + [2.0] * 100)
