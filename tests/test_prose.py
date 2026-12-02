import json

from preprocess.prose import (EXCLUDED_BOOKS, clean_paragraph, dedup_prose, join_wrapped, leaked,
                              load_niutrans, sentences)


def doc(source, *paragraphs, book="书"):
    return {"source": source, "book": book, "title": "t", "paragraphs": list(paragraphs)}


def test_join_wrapped_rejoins_lines_cut_in_the_middle_of_a_sentence():
    lines = ["　　《彖》曰：大哉乾元，首出庶", "　　物，万国威宁。", "　　《象》曰：天行健。"]
    assert join_wrapped(lines) == ["《彖》曰：大哉乾元，首出庶物，万国威宁。", "《象》曰：天行健。"]


def test_clean_paragraph_simplifies_and_drops_quotes_spaces_and_notes():
    assert clean_paragraph("子曰： 學而時習之，不亦說乎？ ") == "子曰：学而时习之，不亦说乎？"
    assert clean_paragraph("“臣亮言：先帝創業未半。”（一作崩殂）") == "臣亮言：先帝创业未半。"


def test_clean_paragraph_rejects_missing_characters_and_fragments():
    assert clean_paragraph("先帝□业未半，而中道崩殂。") is None        # □ = a lost character
    assert clean_paragraph("卷一") is None                          # too short to be prose


def test_sentences_split_at_sentence_ends_and_ignore_punctuation():
    assert sentences("臣亮言：先帝创业未半，而中道崩殂。今天下三分！") == ["臣亮言先帝创业未半而中道崩殂", "今天下三分"]


def test_dedup_keeps_the_first_source_and_drops_a_paragraph_whose_sentences_were_seen():
    first = doc("古文观止", "先帝创业未半，而中道崩殂。今天下三分，益州疲弊。此诚危急存亡之秋也。")
    copy = doc("niutrans", "先帝创业未半，而中道崩殂。今天下三分，益州疲弊。此诚危急存亡之秋也。然侍卫之臣不懈于内。")
    fresh = doc("niutrans", "学而时习之，不亦说乎。有朋自远方来，不亦乐乎。")
    kept, removed = dedup_prose([first, copy, fresh])
    assert [d["paragraphs"] for d in kept] == [first["paragraphs"], fresh["paragraphs"]]
    assert removed == 1                                            # 3 of 4 sentences already seen


def test_leaked_finds_prose_quoting_two_lines_of_a_held_out_poem():
    held_out = [{"lines": ["国破山河在", "城春草木深", "感时花溅泪", "恨别鸟惊心"]}]
    assert leaked("杜甫诗云：国破山河在，城春草木深。时人传之。", held_out)
    assert not leaked("国破山河在，人不知也。", held_out)             # one line is just a phrase


def test_load_niutrans_skips_excluded_books(tmp_path):
    for book in ("论语", "红楼梦"):
        d = tmp_path / book / "第一"
        d.mkdir(parents=True)
        (d / "text.txt").write_text("子曰：学而时习之，不亦说乎？\n", encoding="utf-8")
    books = {d["book"] for d in load_niutrans(tmp_path)}
    assert books == {"论语"} and "红楼梦" in EXCLUDED_BOOKS


WENXUAN_PAGE = """<div class=prose>{{Textquality|50%}}
{{novel|昭明文選|卷三十七|卷36|卷38|卷}}

;文選卷第三十七

= 表上 =
　　{{*|表者，明也，標也。}}

== 薦禰衡表 ==
{{Main|薦禰衡表}}

　　[[作者:孔融|孔文舉]]{{*|范曄後漢書曰：孔融，字文舉。}}

　　臣聞洪水橫流，帝思俾乂，{{*|孟子曰：當堯之時。{{!}}尚書曰：湯湯洪水。}}旁求四方，以招賢俊。{{*|尚書曰：旁求天下。}}

== 出師表 ==
　　臣亮言：先帝創業未半，而中道崩殂。
"""


def test_wenxuan_pieces_keep_the_text_and_drop_the_commentary():
    from preprocess.prose import parse_wenxuan
    pieces = parse_wenxuan(WENXUAN_PAGE)
    assert [p["title"] for p in pieces] == ["薦禰衡表", "出師表"]
    assert pieces[0]["paragraphs"] == ["孔文舉", "臣聞洪水橫流，帝思俾乂，旁求四方，以招賢俊。"]
    assert pieces[1]["paragraphs"] == ["臣亮言：先帝創業未半，而中道崩殂。"]
