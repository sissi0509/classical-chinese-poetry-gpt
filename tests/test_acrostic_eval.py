import json

import torch

from judge.acrostic import head_in_poems, write_poems
from model import GPT, GPTConfig
from sample import Sampler
from tokenizer import CharTokenizer


def test_a_head_counts_as_seen_when_a_real_poem_starts_its_lines_with_it():
    poems = [{"lines": ["春眠不觉晓", "江上数峰青", "花落知多少", "月明人倚楼"]}]
    assert head_in_poems("春江花月", poems)
    assert not head_in_poems("秋山明月", poems)


def test_any_four_consecutive_lines_of_a_regulated_poem_count():
    poems = [{"lines": ["白日依山尽", "黄河入海流", "春风不度玉", "江水向东流", "花开满园中", "月照小楼台", "人归何处去", "夜深独倚栏"]}]
    assert head_in_poems("春江花月", poems)        # lines 3-6


def tiny_sampler(_run):
    torch.manual_seed(0)                            # the same weights for every "model"
    tok = CharTokenizer(list("\n，。春夏秋冬山水月风花云雨"))
    return Sampler(GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=64, n_layer=1, n_head=1, n_embd=8)), tok)


def test_write_poems_uses_the_same_seed_per_head_for_every_model(tmp_path):
    # a new model added later must get the seed the old models got on the same head (2000 + head index)
    heads = [{"style": "x", "head": "春夏秋冬"}, {"style": "x", "head": "山水月花"}]
    path = tmp_path / "poems.jsonl"
    write_poems(["a", "b"], heads, path, load=tiny_sampler)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [(r["model"], r["head"]) for r in rows] == [("a", "春夏秋冬"), ("a", "山水月花"), ("b", "春夏秋冬"), ("b", "山水月花")]
    assert rows[0]["poem"] == rows[2]["poem"] and rows[1]["poem"] == rows[3]["poem"]   # same weights + same seed
    assert rows[0]["poem"] != rows[1]["poem"]


def test_seed_base_gives_new_poems_and_default_keeps_the_old_ones(tmp_path):
    heads = [{"style": "x", "head": "春夏秋冬"}]
    old, same, new = tmp_path / "old.jsonl", tmp_path / "same.jsonl", tmp_path / "new.jsonl"
    write_poems(["a"], heads, old, load=tiny_sampler)                      # default = round A (2000 + i)
    write_poems(["a"], heads, same, load=tiny_sampler, seed_base=2000)
    write_poems(["a"], heads, new, load=tiny_sampler, seed_base=3000)
    poem = lambda p: json.loads(p.read_text(encoding="utf-8"))["poem"]
    assert poem(old) == poem(same) and poem(old) != poem(new)
    assert json.loads(new.read_text(encoding="utf-8"))["seed"] == 3000


def test_round_testset_is_shuffled_blind_and_complete():
    from judge.acrostic_rounds import build_round
    rows = [{"model": m, "style": "x", "head": h, "poem": f"诗{i}{h}", "seed": 2000}
            for i, (m, h) in enumerate((m, h) for m in ("modelA", "modelB") for h in ("春夏秋冬", "山水月花"))]
    testset, blind = build_round(rows, prefix="A", seed=0)
    assert sorted(r["poem"] for r in testset) == sorted(r["poem"] for r in rows)
    assert [r["id"] for r in testset] == ["A001", "A002", "A003", "A004"]
    assert [r["model"] for r in testset] != ["modelA", "modelA", "modelB", "modelB"]   # shuffled
    assert "model" not in blind and blind.count("\n") == 4                            # sources hidden
    assert "春夏秋冬" in blind


def test_taste_table_pairs_by_round_and_head_and_splits_tied_wins(monkeypatch):
    import judge.acrostic_rounds as ar
    monkeypatch.setattr(ar, "MODELS", ("m1", "m2"))
    monkeypatch.setattr(ar, "ROUNDS", {"A": 2000})
    rows = [{"model": m, "round": "A", "head": h, "overall": v, "sense": v}
            for m, h, v in (("m1", "h1", 5), ("m2", "h1", 3), ("m1", "h2", 4), ("m2", "h2", 4))]
    t = {r["model"]: r for r in ar.taste_table(rows)}
    assert t["m1"]["wins"] == 1.5 and t["m2"]["wins"] == 0.5          # h1: m1 wins; h2: a tie, split
    assert t["m2"]["v3_minus"] == 1.0                                 # paired: (5-3 + 4-4) / 2
    assert t["m1"]["taste"] == 4.5 and t["m2"]["nonsense"] == 1


def test_use_round_switches_models_and_output_folder(monkeypatch):
    import judge.acrostic_rounds as ar
    monkeypatch.setattr(ar, "MODELS", ar.MODELS)
    monkeypatch.setattr(ar, "OUT", ar.OUT)
    ar.use_round("5")
    assert ar.OUT.name == "acrostic_r5"
    assert ar.MODELS[0] == "v3-60k" and "v2-60k" in ar.MODELS                     # anchors from round 4
    assert {"v3-deep12", "v3-wide512", "v3-150k", "v3-win256"} <= set(ar.MODELS)
    ar.use_round("4")
    assert ar.OUT.name == "acrostic_r4" and ar.MODELS == ("v3-60k", "v2-60k", "v2-40k", "long20k")


def test_round_6_has_the_8_models_with_v2_60k_as_the_paired_reference():
    from judge import acrostic_rounds as ar
    ar.use_round("6")
    assert ar.OUT.name == "acrostic_r6" and ar.MODELS[0] == "v2-60k" and len(ar.MODELS) == 8
    ar.use_round("4")


def test_blind_batches_are_the_blind_text_in_files_of_50(tmp_path):
    from judge.acrostic_rounds import write_blind_batches
    blind = "".join(f"A{i:03d} [head 春夏秋冬] 诗\n" for i in range(1, 121))
    write_blind_batches(blind, tmp_path)
    files = sorted(tmp_path.glob("blind_batch*.txt"))
    assert [f.name for f in files] == ["blind_batch1.txt", "blind_batch2.txt", "blind_batch3.txt"]
    assert "".join(f.read_text(encoding="utf-8") for f in files) == blind
    assert len(files[0].read_text(encoding="utf-8").splitlines()) == 50


def test_round_7_has_v1_60k_as_the_paired_reference_plus_v5_and_v2():
    from judge import acrostic_rounds as ar
    ar.use_round("7")
    assert ar.OUT.name == "acrostic_r7" and ar.MODELS == ("v1-60k", "v5-60k", "v2-60k")
    ar.use_round("4")
