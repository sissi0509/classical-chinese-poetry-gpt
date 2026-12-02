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
