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


class TagLovingModel(torch.nn.Module):
    """Fake model that almost always wants to write a special tag (logit 50 vs 0)."""
    def __init__(self, vocab_size, tag_ids):
        super().__init__()
        self.cfg = GPTConfig(vocab_size=vocab_size, block_size=64, n_layer=1, n_head=1, n_embd=8)
        self.vocab_size, self.tag_ids = vocab_size, list(tag_ids)

    def forward(self, x):
        logits = torch.zeros(x.shape[0], x.shape[1], self.vocab_size)
        logits[..., self.tag_ids] = 50.0
        return logits, None


def test_free_poem_never_writes_the_tags():
    # v3 (Beyond Poems): <POEM>/<PROSE> decode to "", so a tag written mid-poem would be invisible in the text.
    torch.manual_seed(0)
    tok = CharTokenizer(list("\n，。春夏秋冬山水月风花云雨"))
    special = {"bos": tok.vocab_size, "pad": tok.vocab_size + 1, "poem": tok.vocab_size, "prose": tok.vocab_size + 1}
    s = Sampler(TagLovingModel(tok.vocab_size + 2, [special["bos"], special["pad"]]), tok, device="cpu", special=special)
    ids = s.poem_ids(max_new_tokens=30)
    assert ids and not set(ids) & {special["bos"], special["pad"]}


def test_poems_batch_writes_n_poems_without_newlines():
    s = make_sampler()
    poems = s.poems_batch(n=7, max_new_tokens=20)
    assert len(poems) == 7 and all(isinstance(p, str) and "\n" not in p for p in poems)


def test_poems_batch_never_writes_the_tags():
    torch.manual_seed(0)
    tok = CharTokenizer(list("\n，。春夏秋冬山水月风花云雨"))
    special = {"bos": tok.vocab_size, "pad": tok.vocab_size + 1, "poem": tok.vocab_size, "prose": tok.vocab_size + 1}
    s = Sampler(TagLovingModel(tok.vocab_size + 2, [special["bos"], special["pad"]]), tok, device="cpu", special=special)
    rows = s.poem_ids_batch(n=5, max_new_tokens=30)
    assert len(rows) == 5 and all(r and not set(r) & {special["bos"], special["pad"]} for r in rows)


class NewlineAtModel(torch.nn.Module):
    """Fake model: always writes 春, except it writes "\\n" once the sequence is k long (k differs per row)."""
    def __init__(self, vocab_size, newline, chun, ks):
        super().__init__()
        self.cfg = GPTConfig(vocab_size=vocab_size, block_size=64, n_layer=1, n_head=1, n_embd=8)
        self.vocab_size, self.newline, self.chun, self.ks = vocab_size, newline, chun, ks

    def forward(self, x):
        logits = torch.full((x.shape[0], x.shape[1], self.vocab_size), -50.0)
        for i, k in enumerate(self.ks):
            logits[i, -1, self.newline if x.shape[1] >= k else self.chun] = 50.0
        return logits, None


def test_poems_batch_stops_each_row_at_its_own_newline():
    tok = CharTokenizer(list("\n，。春夏秋冬山水月风花云雨"))
    s = Sampler(NewlineAtModel(tok.vocab_size, tok.stoi["\n"], tok.stoi["春"], ks=[3, 6]), tok, device="cpu")
    assert s.poems_batch(n=2, max_new_tokens=20) == ["春春", "春春春春春"]
