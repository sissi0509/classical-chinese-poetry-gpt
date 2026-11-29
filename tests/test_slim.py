import json

from preprocess.slim import load_raw


def test_keeps_only_title_author_dynasty_lines(tmp_path):
    raw = [{"author": "李白", "title": "靜夜思", "id": "x", "tags": ["a"],
            "paragraphs": ["牀前明月光，疑是地上霜。", "舉頭望明月，低頭思故鄉。"]}]
    (tmp_path / "poet.tang.0.json").write_text(json.dumps(raw, ensure_ascii=False))
    (tmp_path / "poet.song.0.json").write_text("[]")

    poems = list(load_raw(tmp_path))

    assert poems == [{"title": "靜夜思", "author": "李白", "dynasty": "tang",
                      "lines": ["牀前明月光，疑是地上霜。", "舉頭望明月，低頭思故鄉。"]}]


def test_reads_both_dynasties_tang_first(tmp_path):
    (tmp_path / "poet.song.0.json").write_text(json.dumps([{"author": "s", "title": "t", "paragraphs": ["x"]}]))
    (tmp_path / "poet.tang.0.json").write_text(json.dumps([{"author": "t", "title": "t", "paragraphs": ["y"]}]))

    assert [p["dynasty"] for p in load_raw(tmp_path)] == ["tang", "song"]
