import math

import torch

from evaluate import poem_rows, poem_loss
from model import GPT, GPTConfig
from tokenizer import CharTokenizer

TOK = CharTokenizer(list("\n，。春眠不觉晓处闻啼鸟床前明月光"))
NL = TOK.stoi["\n"]
POEMS = [{"lines": ["春眠不觉晓", "处处闻啼鸟"]}, {"lines": ["床前明月光", "春眠不觉晓", "处处闻啼鸟", "床前明月光"]}]


def test_row_starts_with_the_start_token_and_targets_are_the_whole_poem():
    x, y = poem_rows(POEMS[:1], TOK, start_id=NL, fill_id=NL, row_len=20)
    text_ids = TOK.encode("春眠不觉晓，处处闻啼鸟。\n")                  # 13 targets: every character + the end "\n"
    assert x[0, 0].item() == NL                                     # the model sees only the start token first
    assert y[0, :13].tolist() == text_ids                           # it must predict the poem from its 1st character
    assert (y[0, 13:] == -100).all()                                # the rest of the row is ignored
    assert x.shape == y.shape == (1, 19)


def test_padded_models_start_from_bos():
    x, _ = poem_rows(POEMS, TOK, start_id=99, fill_id=100, row_len=40)
    assert x[:, 0].tolist() == [99, 99]


def test_untrained_uniform_model_scores_ln_vocab():
    class Uniform(torch.nn.Module):                                 # equal logits -> every character has p = 1/V
        def forward(self, x):
            return torch.zeros(*x.shape, TOK.vocab_size), None
    x, y = poem_rows(POEMS, TOK, start_id=NL, fill_id=NL, row_len=40)
    loss, n = poem_loss(Uniform(), x, y, batch_size=1)
    assert n == 13 + 25                                             # 2 poems: 13 + 25 target characters
    assert math.isclose(loss, math.log(TOK.vocab_size), rel_tol=1e-6)


def tiny_gpt():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=TOK.vocab_size, block_size=40, n_layer=1, n_head=2, n_embd=8)).eval()


def test_fill_after_the_poem_does_not_change_the_loss():
    model = tiny_gpt()                                              # causal: positions after the poem can't leak back
    a = poem_loss(model, *poem_rows(POEMS, TOK, start_id=NL, fill_id=NL, row_len=40), batch_size=2)
    b = poem_loss(model, *poem_rows(POEMS, TOK, start_id=NL, fill_id=TOK.stoi["春"], row_len=40), batch_size=2)
    assert math.isclose(a[0], b[0], rel_tol=1e-5) and a[1] == b[1]


def test_batch_size_does_not_change_the_loss():
    model = tiny_gpt()                                              # exact average over characters, not over batches
    x, y = poem_rows(POEMS, TOK, start_id=NL, fill_id=NL, row_len=40)
    assert math.isclose(poem_loss(model, x, y, batch_size=1)[0], poem_loss(model, x, y, batch_size=2)[0], rel_tol=1e-5)


# ---- v4 step 0: tag checks (swap the start tag; put prose before each poem) ----

def test_a_prose_prefix_comes_before_the_start_tag_and_is_never_scored():
    from evaluate import prefixed_rows
    prefix = TOK.encode("床前明月光。")
    x, y = prefixed_rows(POEMS[:1], TOK, start_id=99, fill_id=NL, prefixes=[prefix], row_len=20)
    plain_x, plain_y = poem_rows(POEMS[:1], TOK, start_id=99, fill_id=NL, row_len=20)
    k = len(prefix)
    assert x[0, :k].tolist() == prefix and x[0, k].item() == 99      # prose, then the poem's start tag
    assert (y[0, :k] == -100).all()                                  # the prose is context only
    assert y[0, k:k + 13].tolist() == plain_y[0, :13].tolist()       # the same 13 poem targets as without prose
    assert x.shape == (1, k + 19)


def test_an_empty_prefix_gives_the_plain_rows():
    from evaluate import prefixed_rows
    a = prefixed_rows(POEMS, TOK, start_id=99, fill_id=NL, prefixes=[[], []], row_len=40)
    b = poem_rows(POEMS, TOK, start_id=99, fill_id=NL, row_len=40)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_prose_prefixes_end_at_a_piece_end_and_are_the_same_for_every_model():
    from evaluate import prose_prefixes
    from preprocess.v3 import tagged_stream
    prose = tagged_stream(["春眠不觉晓。", "处处闻啼鸟。", "床前明月光。\n"] * 5, 50, TOK)
    a = prose_prefixes(prose, n=6, length=7, seed=3)
    b = prose_prefixes(prose, n=6, length=7, seed=3)
    assert a == b and all(len(p) == 7 for p in a)                     # fixed seed: every model gets the same prose
    ends = set(prose[1].tolist()[1:]) | {len(prose[0])}
    stream = prose[0].tolist()
    assert all(any(stream[e - 7:e] == p for e in ends if e >= 7) for p in a)
