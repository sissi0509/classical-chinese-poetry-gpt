import re

import pytest
import torch

from model import GPT, GPTConfig
from sample import Sampler
from tokenizer import CharTokenizer


def make_sampler():
    torch.manual_seed(0)
    tok = CharTokenizer(list("\n，。春夏秋冬山水月风花云雨"))
    model = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=64, n_layer=1, n_head=1, n_embd=8))
    return Sampler(model, tok, device="cpu")


def test_acrostic_lines_start_with_the_head_characters():
    poem = make_sampler().acrostic("春夏秋冬", line_len=7)
    lines = re.split("[，。]", poem)[:-1]
    assert [line[0] for line in lines] == list("春夏秋冬")


def test_acrostic_has_exact_form():
    poem = make_sampler().acrostic("春夏秋冬", line_len=5)
    assert re.fullmatch(r"([^，。\n]{5}，[^，。\n]{5}。){2}", poem)   # 5 chars per line, ，。，。


def test_acrostic_odd_number_of_lines_still_ends_with_a_period():
    poem = make_sampler().acrostic("山水月", line_len=5)
    assert poem.endswith("。") and poem.count("，") + poem.count("。") == 3


def test_acrostic_rejects_characters_not_in_the_vocabulary():
    with pytest.raises(ValueError):
        make_sampler().acrostic("春🙂")


def test_poem_is_text_without_the_newlines():
    poem = make_sampler().poem(max_new_tokens=20)
    assert isinstance(poem, str) and "\n" not in poem


def test_write_samples_writes_one_poem_per_line(tmp_path):
    path = tmp_path / "samples.txt"
    samples = make_sampler().write_samples(path, n=3, max_new_tokens=10)
    assert len(samples) == 3
    assert path.read_text(encoding="utf-8") == "\n".join(samples) + "\n"


def test_padded_model_starts_from_bos_and_never_writes_specials():
    torch.manual_seed(0)
    tok = CharTokenizer(list("\n，。春夏秋冬山水月风花云雨"))
    special = {"bos": tok.vocab_size, "pad": tok.vocab_size + 1}
    model = GPT(GPTConfig(vocab_size=tok.vocab_size + 2, block_size=64, n_layer=1, n_head=1, n_embd=8))
    s = Sampler(model, tok, device="cpu", special=special)
    assert s.start == special["bos"]
    poem = s.acrostic("春夏秋冬", line_len=5)
    assert re.fullmatch(r"([^，。\n]{5}，[^，。\n]{5}。){2}", poem)   # specials decode to nothing, so form is exact
