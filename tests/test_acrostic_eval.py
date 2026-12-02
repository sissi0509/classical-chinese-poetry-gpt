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
