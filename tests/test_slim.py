import json

from preprocess.slim import load_anthologies, load_raw


def test_keeps_only_title_author_dynasty_lines(tmp_path):
    raw = [{"author": "李白", "title": "靜夜思", "id": "x", "tags": ["a"],
            "paragraphs": ["牀前明月光，疑是地上霜。", "舉頭望明月，低頭思故鄉。"]}]
    (tmp_path / "poet.tang.0.json").write_text(json.dumps(raw, ensure_ascii=False))
    (tmp_path / "poet.song.0.json").write_text("[]")

    poems = list(load_raw(tmp_path))

    assert poems == [{"title": "靜夜思", "author": "李白", "dynasty": "tang",
                      "lines": ["牀前明月光，疑是地上霜。", "舉頭望明月，低頭思故鄉。"], "curated": False}]


def test_reads_both_dynasties_tang_first(tmp_path):
    (tmp_path / "poet.song.0.json").write_text(json.dumps([{"author": "s", "title": "t", "paragraphs": ["x"]}]))
    (tmp_path / "poet.tang.0.json").write_text(json.dumps([{"author": "t", "title": "t", "paragraphs": ["y"]}]))

    assert [p["dynasty"] for p in load_raw(tmp_path)] == ["tang", "song"]


def test_anthologies_are_curated_tang_song_only(tmp_path):
    (tmp_path / "全唐诗").mkdir()
    (tmp_path / "蒙学").mkdir()
    sanbai = [{"author": "王之渙", "title": "登鸛雀樓", "paragraphs": ["白日依山盡，黃河入海流。"]}]
    (tmp_path / "全唐诗/唐诗三百首.json").write_text(json.dumps(sanbai, ensure_ascii=False))
    qjs = {"content": [{"type": "七言絕句", "content": [
        {"chapter": "清明", "author": "（唐）杜牧", "paragraphs": ["清明時節雨紛紛，路上行人慾斷魂。"]},
        {"chapter": "某詩", "author": "（明）某人", "paragraphs": ["甲乙丙丁戊己庚，"]},
        {"chapter": "二首", "author": "（宋）蘇軾", "paragraphs": [
            {"subchapter": "其一", "paragraphs": ["一"]}, {"subchapter": "其二", "paragraphs": ["二"]}]},
    ]}]}
    (tmp_path / "蒙学/qianjiashi.json").write_text(json.dumps(qjs, ensure_ascii=False))

    poems = list(load_anthologies(tmp_path))

    assert [(p["title"], p["author"], p["dynasty"]) for p in poems] == [
        ("登鸛雀樓", "王之渙", "tang"), ("清明", "杜牧", "tang"),
        ("二首 其一", "蘇軾", "song"), ("二首 其二", "蘇軾", "song")]   # Ming poem skipped
    assert all(p["curated"] for p in poems)
