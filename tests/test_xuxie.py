"""续写 test: the model gets a real poem's first half and writes the second half."""
import json

import torch

from judge.xuxie import FORMS, form_kept, pick_heads, write_continuations
from model import GPT, GPTConfig
from sample import Sampler
from tokenizer import CharTokenizer

CHARS = list("\n，。春夏秋冬山水月风花云雨日天人")


def tiny_sampler(_run=None, special=None):
    torch.manual_seed(0)                            # the same weights for every "model"
    tok = CharTokenizer(CHARS)
    vocab = tok.vocab_size + (2 if special else 0)
    return Sampler(GPT(GPTConfig(vocab_size=vocab, block_size=64, n_layer=1, n_head=1, n_embd=8)), tok,
                   special=special)


def poem(n_lines, n_chars, c):
    return {"lines": [c * n_chars] * n_lines}


# --- continue_poem

def test_continuation_has_as_many_lines_as_asked_and_not_the_first_half():
    s = tiny_sampler()
    for seed in range(20):
        torch.manual_seed(seed)
        out = s.continue_poem("春夏秋冬山，水月风花云。", n_lines=2)
        assert "春夏秋冬山" not in out
        assert out.count("，") + out.count("。") <= 2 and "\n" not in out


def test_continuation_stops_at_the_line_count():
    s = tiny_sampler()
    torch.manual_seed(1)
    out = s.continue_poem("春夏秋冬山，水月风花云。", n_lines=4, max_new_tokens=400)
    assert out.count("，") + out.count("。") <= 4


def test_continuation_never_writes_tags():
    s = tiny_sampler(special={"bos": len(CHARS), "pad": len(CHARS) + 1})
    for seed in range(10):
        torch.manual_seed(seed)
        ids = s.continue_ids("春夏秋冬山，水月风花云。", n_lines=2)
        assert len(CHARS) not in ids and len(CHARS) + 1 not in ids


# --- heads

def test_heads_follow_the_training_mix_and_split_in_half():
    poems = ([poem(4, 7, "春")] * 30 + [poem(8, 7, "夏")] * 30 + [poem(8, 5, "秋")] * 30 + [poem(4, 5, "冬")] * 30
             + [{"lines": ["春春春春春", "夏夏夏夏夏夏夏", "秋秋秋秋秋", "冬冬冬冬冬"]}])        # mixed lengths: never
    heads = pick_heads(poems, known=set(CHARS))
    assert sum(FORMS.values()) == 50 and len(heads) == 50
    for form, n in FORMS.items():
        assert sum(h["form"] == form for h in heads) == n
    jue = next(h for h in heads if h["form"] == "七绝")
    assert jue["first"] == "春春春春春春春，春春春春春春春。" and jue["real"] == jue["first"] and jue["n_lines"] == 2
    lv = next(h for h in heads if h["form"] == "五律")
    assert lv["first"].count("，") + lv["first"].count("。") == 4 and lv["n_lines"] == 4


def test_heads_are_fixed_by_the_seed_and_skip_unknown_characters():
    poems = [{"lines": [c * 7, c * 7, c * 7, c * 7], "i": i} for i, c in enumerate("春夏秋冬山水月风花云雨日天人")]
    poems += [{"lines": ["龍" * 7] * 4}]
    counts = {"七绝": 5}
    a = pick_heads(poems, known=set(CHARS), counts=counts)
    assert a == pick_heads(poems, known=set(CHARS), counts=counts)
    assert all("龍" not in h["first"] + h["real"] for h in a)
    assert [h["id"] for h in a] == ["X01", "X02", "X03", "X04", "X05"]


# --- writing

def test_same_seed_per_head_for_every_model(tmp_path):
    heads = [{"id": "X01", "form": "七绝", "n_lines": 2, "first": "春夏秋冬山水月，风花云雨日天人。", "real": "x"},
             {"id": "X02", "form": "七绝", "n_lines": 2, "first": "山水月风花云雨，日天人春夏秋冬。", "real": "y"}]
    path = tmp_path / "out.jsonl"
    write_continuations(["a", "b"], heads, path, load=tiny_sampler)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [(r["model"], r["id"]) for r in rows] == [("a", "X01"), ("a", "X02"), ("b", "X01"), ("b", "X02")]
    assert rows[0]["second"] == rows[2]["second"] and rows[0]["seed"] == 5000 and rows[1]["seed"] == 5001
    assert {"form_kept"} <= set(rows[0])


def test_form_kept_needs_same_line_length_and_count():
    assert form_kept("春春春春春，夏夏夏夏夏。", "秋秋秋秋秋，冬冬冬冬冬。")
    assert not form_kept("春春春春春春春，夏夏夏夏夏夏夏。", "秋秋秋秋秋，冬冬冬冬冬。")    # 7 -> 5
    assert not form_kept("春春春春春，夏夏夏夏夏。", "秋秋秋秋秋，冬冬冬冬")                # cut short


def test_the_poem_cannot_end_before_the_second_half_is_done():
    """a 律诗's first half is a whole 绝句, so models often ended there: "\\n" is banned until n_lines are written"""
    s = tiny_sampler()
    for seed in range(20):
        torch.manual_seed(seed)
        out = s.continue_poem("春夏秋冬山，水月风花云。", n_lines=4, max_new_tokens=400)
        assert out.count("，") + out.count("。") == 4


def test_each_model_can_get_its_own_seed_base(tmp_path):
    """the same seed for models with the same vocab made near-twin poems (12-04): one seed base per model"""
    heads = [{"id": "X01", "form": "七绝", "n_lines": 2, "first": "春夏秋冬山水月，风花云雨日天人。", "real": "x"}]
    path = tmp_path / "out.jsonl"
    write_continuations(["a", "b"], heads, path, load=tiny_sampler, seed_bases={"a": 5000, "b": 6000})
    a, b = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert (a["seed"], b["seed"]) == (5000, 6000)
    assert a["second"] != b["second"]                   # same weights, other seed -> another poem


def test_replicate_1_keeps_the_original_seed_bases():
    from judge.xuxie import replicate_bases, replicate_path
    assert replicate_bases(["a0-50k", "a2-50k", "v2-60k"], 1) == {"a0-50k": 5000, "a2-50k": 6000, "v2-60k": 7000}
    assert replicate_path(1).name == "continuations.jsonl"          # the file already judged and ranked by people


def test_new_replicates_never_reuse_a_seed():
    from judge.xuxie import replicate_bases, replicate_path
    models, n_heads = ["a0-50k", "a2-50k", "v2-60k"], 50
    seeds = [b + i for r in (1, 2, 3) for b in replicate_bases(models, r).values() for i in range(n_heads)]
    assert len(seeds) == len(set(seeds))                            # no model shares a draw with another model or replicate
    assert replicate_bases(models, 2) == {"a0-50k": 15000, "a2-50k": 16000, "v2-60k": 17000}
    assert replicate_path(2).name == "continuations_r2.jsonl"


# --- final test round (12-05): test heads, a model plan with checkpoints per draw

def test_counts_scale_to_any_number_of_heads_in_the_training_mix():
    from judge.xuxie import scale_counts
    c = scale_counts(40)
    assert sum(c.values()) == 40 and set(c) == set(FORMS)
    assert all(abs(c[f] - FORMS[f] * 40 / 50) < 1 for f in FORMS)
    assert scale_counts(50) == FORMS


def test_draw_k_uses_seed_ks_checkpoint_when_there_are_enough():
    from judge.xuxie import draw_plan
    plan = draw_plan({"a": ["a/1.pt", "a/2.pt", "a/3.pt"], "b": ["b/1.pt"]}, n_draws=3)
    a = [p for p in plan if p["model"] == "a"]
    b = [p for p in plan if p["model"] == "b"]
    assert [p["ckpt"] for p in a] == ["a/1.pt", "a/2.pt", "a/3.pt"]
    assert [p["ckpt"] for p in b] == ["b/1.pt"] * 3                  # one checkpoint: 3 sampling draws
    assert [p["draw"] for p in a] == [1, 2, 3]


def test_draw_plan_refuses_a_wrong_number_of_checkpoints():
    import pytest
    from judge.xuxie import draw_plan
    with pytest.raises(ValueError):
        draw_plan({"a": ["1.pt", "2.pt"]}, n_draws=3)


def test_final_seeds_are_unique_and_away_from_the_earlier_rounds():
    from judge.xuxie import draw_plan
    plan = draw_plan({f"m{k}": ["x.pt"] for k in range(28)}, n_draws=3)
    seeds = [p["seed_base"] + i for p in plan for i in range(40)]
    assert len(seeds) == len(set(seeds))
    assert min(seeds) >= 100000                                      # R1-R3 used 5000-27049


def test_write_plan_writes_one_row_per_model_draw_head(tmp_path):
    from judge.xuxie import draw_plan, write_plan
    heads = [{"id": "X01", "form": "七绝", "n_lines": 2, "first": "春夏秋冬山水月，风花云雨日天人。", "real": "x"},
             {"id": "X02", "form": "七绝", "n_lines": 2, "first": "山水月风花云雨，日天人春夏秋冬。", "real": "y"}]
    plan = draw_plan({"a": ["a.pt"], "b": ["b1.pt", "b2.pt"]}, n_draws=2)
    path = tmp_path / "c.jsonl"
    write_plan(plan, heads, path, load=tiny_sampler)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 * 2 * 2
    assert {(r["model"], r["draw"], r["id"]) for r in rows} == {(m, d, h) for m in "ab" for d in (1, 2)
                                                               for h in ("X01", "X02")}
    assert {r["ckpt"] for r in rows if r["model"] == "b"} == {"b1.pt", "b2.pt"}
    assert len({r["seed"] for r in rows}) == len(rows)
