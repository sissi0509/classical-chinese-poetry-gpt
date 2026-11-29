from preprocess.simplify import simplify_poem


def test_converts_title_author_and_lines():
    poem = {"title": "靜夜思", "author": "李白", "dynasty": "tang", "lines": ["牀前明月光，疑是地上霜。"]}
    out = simplify_poem(poem)
    assert out["title"] == "静夜思"
    assert out["lines"] == ["床前明月光，疑是地上霜。"]   # 牀 is a variant of 床
    assert out["dynasty"] == "tang"


def test_keeps_phrase_meaning():
    # 乾坤 (heaven and earth) must not become 干坤
    out = simplify_poem({"title": "", "author": "", "dynasty": "tang", "lines": ["乾坤日夜浮"]})
    assert out["lines"] == ["乾坤日夜浮"]
