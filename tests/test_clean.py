from preprocess.clean import clean_poem

JINGYESI = ["床前明月光，疑是地上霜。", "举头望明月，低头思故乡。"]


def poem(lines):
    return {"title": "t", "author": "a", "dynasty": "tang", "lines": lines}


def test_regular_poem_passes_unchanged():
    out, reason = clean_poem(poem(JINGYESI))
    assert reason is None
    assert out["lines"] == ["床前明月光", "疑是地上霜", "举头望明月", "低头思故乡"]


def test_removes_variant_reading_note_keeps_main_text():
    out, _ = clean_poem(poem(["床前（一作「看」）明月光，疑是地上霜。", "举头望明月，低头思故乡。"]))
    assert out["lines"][0] == "床前明月光"


def test_keeps_editor_filled_character():
    out, _ = clean_poem(poem(["[床]前明月光，疑是地上霜。", "举头望明月，低头思故乡。"]))
    assert out["lines"][0] == "床前明月光"


def test_drops_missing_character():
    out, reason = clean_poem(poem(["床前□月光，疑是地上霜。", "举头望明月，低头思故乡。"]))
    assert out is None and reason == "missing_char"


def test_drops_component_built_character():
    out, reason = clean_poem(poem(["床前{𥫗/戢}月光，疑是地上霜。", "举头望明月，低头思故乡。"]))
    assert out is None and reason == "missing_char"


def test_drops_wrong_line_count():
    out, reason = clean_poem(poem(["床前明月光，疑是地上霜。"]))
    assert out is None and reason == "line_count"


def test_drops_mixed_line_lengths():
    out, reason = clean_poem(poem(["床前明月光，疑是地上霜。", "举头望明月，低头思故乡啊。"]))
    assert out is None and reason == "line_length"


def test_drops_six_char_lines():
    out, reason = clean_poem(poem(["床前明月光光，疑是地上霜霜。", "举头望明月月，低头思故乡乡。"]))
    assert out is None and reason == "line_length"


def test_keeps_rare_extension_a_character():
    out, reason = clean_poem(poem(["床前明月䍦，疑是地上霜。", "举头望明月，低头思故乡。"]))
    assert reason is None


def test_removes_trailing_source_note_with_nested_unclosed_brackets():
    # real case (王驾《永和县上巳》): source note at the end, nested （ and only one ）
    lines = ["记得兰亭祓禊辰，今朝兼是永和春。", "一觞一咏无诗侣，病倚山窗忆故人。",
             "（桑世昌《兰亭考》十二（陆心源《宋诗纪事补遗》卷八八收此诗于事迹无考作者内。", "）。"]
    out, reason = clean_poem(poem(lines))
    assert reason is None
    assert out["lines"] == ["记得兰亭祓禊辰", "今朝兼是永和春", "一觞一咏无诗侣", "病倚山窗忆故人"]


def test_removes_music_key_annotation():
    out, _ = clean_poem(poem(["〔圜钟为宫〕床前明月光，疑是地上霜。", "举头望明月，低头思故乡。"]))
    assert out["lines"][0] == "床前明月光"
