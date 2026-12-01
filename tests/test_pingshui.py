from preprocess.pingshui import parse_wikitext, load_table

SNIPPET = """{{Header|title=平水韻}}
==上平聲部==
上平聲一{{++|東}}

東同中

【詞】瘋

==去聲部==
去聲一{{++|送}}

送中夢

==入聲部==
入聲一{{++|屋}}

屋竹髮發
"""


def test_each_heading_becomes_a_group_with_its_tone():
    groups = parse_wikitext(SNIPPET)
    assert list(groups) == ["上平一东", "去一送", "入一屋"]        # names in simplified, "聲" dropped
    assert groups["上平一东"]["tone"] == "平"
    assert groups["去一送"]["tone"] == "仄" and groups["入一屋"]["tone"] == "仄"


def test_characters_are_simplified_and_extra_lists_are_kept():
    groups = parse_wikitext(SNIPPET)
    assert groups["上平一东"]["chars"] == "东東同中疯瘋"            # 【詞】 extra characters belong to the group too
    assert groups["去一送"]["chars"] == "送中梦夢"


def test_traditional_originals_are_kept_next_to_the_simplified_form():
    # 髮 and 發 both become 发 (kept once); the originals stay too, since poems sometimes keep them (乾, 簷)
    assert parse_wikitext(SNIPPET)["入一屋"]["chars"] == "屋竹发髮發"


def test_lookup_lists_every_group_of_a_character():
    table = load_table(groups=parse_wikitext(SNIPPET))
    assert table["东"] == [("上平一东", "平")]
    assert table["中"] == [("上平一东", "平"), ("去一送", "仄")]    # 多音字: both readings


def test_real_table_has_106_groups_and_known_characters():
    table = load_table()                                            # data/pingshui.json
    groups = {g for readings in table.values() for g, _ in readings}
    assert len(groups) == 106
    assert ("上平一东", "平") in table["东"]
    assert ("下平十二侵", "平") in table["心"]                       # 春望's rhyme: 深 心 金 簪
    assert all(tone == "仄" for _, tone in table["月"])             # 入声 -> 仄
    assert {tone for _, tone in table["看"]} == {"平", "仄"}         # 看 has a 平 and a 仄 reading


def test_variants_point_to_a_character_in_the_table():
    from preprocess.pingshui import EXTRA
    import json
    extra = json.loads(EXTRA.read_text(encoding="utf-8"))
    base = load_table(extra=None)
    groups = {g for readings in base.values() for g, _ in readings}
    for variant, target in extra["variants"].items():
        assert target in base, f"{variant} -> {target}: {target} is not in the table"
        assert variant not in base, f"{variant} is already in the table"
    for ch, names in extra["added"].items():
        assert ch not in base and all(n in groups for n in names), ch


def test_variants_and_added_characters_are_looked_up():
    table = load_table()
    assert table["沉"] == table["沈"]                               # variant: same readings as 沈
    assert table["啼"] == [("上平八齐", "平")]                       # via 蹄 (same rhyme group)
    assert table["迹"] == [("入十一陌", "仄")]                       # added by hand: no form of it on the page
