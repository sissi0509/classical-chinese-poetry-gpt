import pytest

from tokenizer import CharTokenizer, poem_to_text

JINGYESI = {"title": "静夜思", "author": "李白", "dynasty": "tang", "curated": True,
            "lines": ["床前明月光", "疑是地上霜", "举头望明月", "低头思故乡"]}


def test_poem_to_text_adds_punctuation_and_newline():
    # ， after odd lines, 。 after even lines, \n ends the poem (= "end of poem" for generation)
    assert poem_to_text(JINGYESI) == "床前明月光，疑是地上霜。举头望明月，低头思故乡。\n"


def test_one_character_is_one_token():
    tok = CharTokenizer.from_texts([poem_to_text(JINGYESI)])
    ids = tok.encode("床前明月光")
    assert len(ids) == 5


def test_round_trip():
    text = poem_to_text(JINGYESI)
    tok = CharTokenizer.from_texts([text])
    assert tok.decode(tok.encode(text)) == text


def test_vocab_is_sorted_and_includes_punctuation_and_newline():
    tok = CharTokenizer.from_texts([poem_to_text(JINGYESI)])
    assert tok.chars == sorted(tok.chars)
    assert {"，", "。", "\n"} <= set(tok.chars)
    assert tok.vocab_size == len(set(poem_to_text(JINGYESI)))


def test_unknown_character_raises_clear_error():
    tok = CharTokenizer.from_texts([poem_to_text(JINGYESI)])
    with pytest.raises(ValueError, match="猫"):
        tok.encode("床前猫")


def test_save_and_load_give_same_ids(tmp_path):
    tok = CharTokenizer.from_texts([poem_to_text(JINGYESI)])
    tok.save(tmp_path / "vocab.json")
    again = CharTokenizer.load(tmp_path / "vocab.json")
    assert again.encode("明月光") == tok.encode("明月光")
