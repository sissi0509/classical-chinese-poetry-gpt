import torch

from preprocess.v3 import chunk_paragraph, extend_vocab_v3, get_aligned_batch, mixed_batch, tagged_stream
from tokenizer import CharTokenizer

TOK = CharTokenizer(list("\n，。！？；：、春江花月夜风雨山水人"))
POEM, PROSE = TOK.vocab_size, TOK.vocab_size + 1


def test_short_paragraphs_stay_whole():
    assert chunk_paragraph("春江花月夜。", max_len=10) == ["春江花月夜。"]


def test_long_paragraphs_are_cut_at_sentence_ends_into_pieces_up_to_max_len():
    p = "春江花月。夜风雨山水。人山水。"
    assert chunk_paragraph(p, max_len=10) == ["春江花月。", "夜风雨山水。人山水。"]   # 5 + 6 = 11 > 10, so cut after the first sentence


def test_a_single_sentence_longer_than_max_len_is_cut_at_commas_then_hard():
    assert chunk_paragraph("春江花月夜，风雨山水人。", max_len=8) == ["春江花月夜，", "风雨山水人。"]
    assert chunk_paragraph("春江花月夜风雨山水人。", max_len=4) == ["春江花月", "夜风雨山", "水人。"]


def test_tagged_stream_puts_a_tag_before_every_text_and_records_where():
    stream, offsets = tagged_stream(["春江\n", "花月\n"], POEM, TOK)
    assert stream.tolist() == [POEM] + TOK.encode("春江\n") + [POEM] + TOK.encode("花月\n")
    assert offsets.tolist() == [0, 4]


def test_every_aligned_window_starts_with_the_tag_and_y_is_x_shifted():
    stream, offsets = tagged_stream(["春江花月夜。\n"] * 20, POEM, TOK)
    torch.manual_seed(0)
    x, y = get_aligned_batch(stream, offsets, 8, 10, "cpu")
    assert x.shape == (8, 10) and (x[:, 0] == POEM).all()
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_mixed_batch_takes_the_poem_share_first_then_prose():
    poems = tagged_stream(["春江花月夜。\n"] * 20, POEM, TOK)
    prose = tagged_stream(["风雨山水人。"] * 20, PROSE, TOK)
    x, y = mixed_batch(poems, prose, batch_size=8, poem_frac=0.25, block_size=6, device="cpu")
    assert x[:2, 0].tolist() == [POEM, POEM] and (x[2:, 0] == PROSE).all()


def test_vocab_v3_is_v2_plus_prose_punctuation_plus_one_unknown_token():
    chars = extend_vocab_v3(["\n", "春", "月", "，", "。"])
    assert chars[:5] == ["\n", "春", "月", "，", "。"]               # every v2 id kept
    assert chars[5:] == ["、", "：", "；", "？", "！", "□"]            # prose punctuation + the unknown token


def test_rare_characters_become_the_unknown_token():
    from preprocess.v3 import replace_rare
    assert replace_rare("您春月，啦。", {"春", "月", "，", "。"}) == "□春月，□。"


def test_data_v3_reuses_the_v2_poem_split_with_the_v3_vocab():
    from split import data_paths
    assert data_paths("v3") == ("data/split_v2", "data/vocab_v3.json")


def test_train_accepts_v3_and_a_poem_fraction(monkeypatch):
    import sys
    from train import parse_args
    monkeypatch.setattr(sys, "argv", ["train.py", "--data", "v3", "--poem-frac", "0.5"])
    args = parse_args()
    assert args.data == "v3" and args.poem_frac == 0.5


def test_only_the_real_end_of_a_paragraph_gets_a_newline(tmp_path):
    import json
    from preprocess.v3 import prose_pieces
    f = tmp_path / "prose.jsonl"
    f.write_text(json.dumps({"paragraphs": ["春江花月。夜风雨山水。人山水。", "风雨。"]}, ensure_ascii=False) + "\n",
                 encoding="utf-8")
    assert list(prose_pieces(f, max_len=10)) == ["春江花月。", "夜风雨山水。人山水。\n", "风雨。\n"]


# ---- v4: block windows (M1) and one shared marker (M2) ----
# Each window = ONE prose block + ONE block of whole poems (about half each). Even rows: prose -> poems
# (prose ends at a piece end, the window ends with a whole poem). Odd rows: poems -> prose (prose starts at a piece).

NL = TOK.stoi["\n"]
POEM_TEXTS = ["春江花月夜。\n", "风雨山水人。\n", "江花夜雨人。\n", "山水春风月。\n", "月夜江山雨。\n", "花风人水春。\n"]


def block_rows(seed=0, n=8, block_size=32):
    from preprocess.v3 import block_batch
    poems = tagged_stream(POEM_TEXTS, POEM, TOK)                    # each poem = 8 ids (tag + 6 + newline)
    prose = tagged_stream(["风雨山水。", "人江花月。", "夜春风雨。\n"] * 10, PROSE, TOK)
    torch.manual_seed(seed)
    x, y = block_batch(poems, prose, n, block_size, "cpu")
    rows = [xr.tolist() + [yr[-1].item()] for xr, yr in zip(x, y)]    # the full 257-style row: x plus its last target
    return x, y, rows, poems, prose


def split_row(row):
    """-> (poem ids, prose ids) of a row, cut where the poem block starts/ends."""
    first = row.index(POEM)
    if first == 0:                                                   # poems first
        end = max(i for i, t in enumerate(row) if t == NL and PROSE not in row[:i]) + 1
        return row[:end], row[end:]
    return row[first:], row[:first]


def poem_list(ids):
    out, cur = [], []
    for t in ids:
        cur.append(t)
        if t == NL:
            out.append(cur)
            cur = []
    assert not cur, "the poem block ends inside a poem"
    return out


def test_block_windows_have_the_right_shape_and_y_is_x_shifted():
    x, y, _, _, _ = block_rows()
    assert x.shape == (8, 32) and torch.equal(x[:, 1:], y[:, :-1])


def test_rows_take_turns_prose_first_then_poems_first():
    _, _, rows, _, _ = block_rows()
    assert all(r[0] != POEM for r in rows[0::2])                     # even rows start with prose
    assert all(r[0] == POEM for r in rows[1::2])                     # odd rows start with a poem


def test_the_poem_block_holds_only_whole_different_poems_about_half_the_window():
    _, _, rows, _, _ = block_rows()
    whole = {tuple([POEM] + TOK.encode(t)) for t in POEM_TEXTS}
    for r in rows:
        poems, _ = split_row(r)
        ps = [tuple(p) for p in poem_list(poems)]
        assert all(p in whole for p in ps) and len(set(ps)) == len(ps)
        assert len(poems) == 16                                      # 33 ids, half = 16.5 -> two 8-id poems


def test_prose_first_rows_end_with_a_whole_poem_and_their_prose_ends_at_a_piece_end():
    _, _, rows, _, prose = block_rows()
    stream, offsets = prose[0].tolist(), set(prose[1].tolist()) | {len(prose[0])}
    for r in rows[0::2]:
        assert r[-1] == NL
        _, p = split_row(r)
        ends = [e for e in offsets if e >= len(p) and stream[e - len(p):e] == p]
        assert ends, "prose block is not a slice of the prose stream ending at a piece end"


def test_poems_first_rows_continue_with_prose_that_starts_at_a_piece():
    _, _, rows, _, prose = block_rows()
    stream, offsets = prose[0].tolist(), prose[1].tolist()
    for r in rows[1::2]:
        _, p = split_row(r)
        assert p[0] == PROSE and any(stream[o:o + len(p)] == p for o in offsets)


def test_train_accepts_mixed_windows_and_a_shared_marker(monkeypatch):
    import sys
    from train import parse_args
    monkeypatch.setattr(sys, "argv", ["train.py", "--data", "v3", "--mix", "--shared-tag"])
    args = parse_args()
    assert args.mix and args.shared_tag
    monkeypatch.setattr(sys, "argv", ["train.py", "--data", "v3"])
    args = parse_args()
    assert not args.mix and not args.shared_tag                                  # v3 runs stay unchanged
