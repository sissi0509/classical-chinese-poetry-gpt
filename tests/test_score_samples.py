import torch

from model import GPT, GPTConfig
from sample import Sampler
from score_samples import form_of, summarize, write_batches
from tokenizer import CharTokenizer

CHUN_WANG = "国破山河在，城春草木深。感时花溅泪，恨别鸟惊心。烽火连三月，家书抵万金。白头搔更短，浑欲不胜簪。"   # 五律, passes all
GUAN_QUE = "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。"                                             # 五绝, passes all
JING_YE_SI = "床前明月光，疑是地上霜。举头望明月，低头思故乡。"                                           # 五绝, fails tones
BROKEN = "国破山河，城春草木深。"                                                                       # bad shape


def test_form_of_names_the_form():
    assert form_of(CHUN_WANG) == "五律" and form_of(GUAN_QUE) == "五绝"
    assert form_of("春眠不觉晓处处，闻啼鸟夜来风雨。声花落知多少春，眠不觉晓处处闻。") == "七绝"
    assert form_of(BROKEN) is None


def test_summarize_counts_every_poem_and_bad_shape_fails_every_rule():
    s = summarize([CHUN_WANG, GUAN_QUE, JING_YE_SI, BROKEN])
    assert s["poems"] == 4
    assert s["shape"] == 0.75                       # 3 of 4
    assert s["rhyme"] == 0.75                       # all 3 shaped poems rhyme; BROKEN counts as a fail
    assert s["tones"] == 0.5                        # 春望 + 登鹳雀楼
    assert 0 < s["tone_score"] < 1                  # mean over the 3 shaped poems
    assert s["forms"] == {"五律": 1, "五绝": 2}


def test_repeat3_is_the_share_of_poems_with_a_character_used_3_times_or_more():
    s = summarize([JING_YE_SI, "明明明月光，疑是地上霜。举头望明月，低头思故乡。"])
    assert s["repeat3"] == 0.5


def make_sampler():
    torch.manual_seed(0)
    tok = CharTokenizer(list("\n，。春夏秋冬山水月风花云雨"))
    model = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=64, n_layer=1, n_head=1, n_embd=8))
    return Sampler(model, tok, device="cpu")


def test_same_seeds_give_the_same_batches_and_different_seeds_differ():
    sampler = make_sampler()
    a = write_batches(sampler, seeds=[1, 2], n=3, max_new_tokens=20)
    b = write_batches(sampler, seeds=[1, 2], n=3, max_new_tokens=20)
    assert a == b and len(a) == 2 and all(len(batch) == 3 for batch in a)
    assert a[0] != a[1]


def test_batched_batches_are_repeatable_and_complete():
    sampler = make_sampler()
    a = write_batches(sampler, seeds=[1, 2], n=4, max_new_tokens=20, batched=True)
    b = write_batches(sampler, seeds=[1, 2], n=4, max_new_tokens=20, batched=True)
    assert a == b and [len(x) for x in a] == [4, 4] and a[0] != a[1]


def test_write_sample_set_saves_every_poem_with_its_seed_and_returns_a_table_row(tmp_path):
    import json
    from score_samples import write_sample_set
    out = tmp_path / "run" / "t5_samples_batched.jsonl"
    out.parent.mkdir()
    line = write_sample_set(make_sampler(), out, seeds=(1, 2), n=3, max_new_tokens=20)
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert [r["seed"] for r in rows] == [1, 1, 1, 2, 2, 2] and all("poem" in r for r in rows)
    assert line.startswith("| run | 6 |")                          # the run folder's name, then the poem count


def test_train_writes_the_500_poem_set_by_default(monkeypatch):
    import sys
    from train import parse_args
    monkeypatch.setattr(sys, "argv", ["train.py"])
    assert parse_args().sample_set == 100                          # 5 seeds x 100 = 500 poems; 0 = skip
