from checker import check

CHUN_WANG = "国破山河在，城春草木深。感时花溅泪，恨别鸟惊心。烽火连三月，家书抵万金。白头搔更短，浑欲不胜簪。"   # 杜甫《春望》五律
GUAN_QUE = "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。"                                             # 王之涣《登鹳雀楼》五绝
JING_YE_SI = "床前明月光，疑是地上霜。举头望明月，低头思故乡。"                                           # 李白《静夜思》古绝


def test_real_regulated_poems_pass_every_rule():
    for poem in (CHUN_WANG, GUAN_QUE):
        r = check(poem)
        assert r["shape"] and r["rhyme"] and r["tones"], (poem, r["reasons"])
        assert r["tone_score"] == 1.0 and r["unknown"] == 0


def test_a_non_regulated_poem_has_shape_and_rhyme_but_fails_tones():
    r = check(JING_YE_SI)
    assert r["shape"] and r["rhyme"]                            # 霜 / 乡 rhyme (下平七阳)
    assert r["tones"] is False and r["tone_score"] < 1.0       # e.g. 是 and 上 are both 仄 (2nd, 4th characters)


def test_wrong_rhyme_character_fails_rhyme_only():
    r = check(CHUN_WANG.replace("惊心", "惊人"))                 # 人 is 真韵, the others 侵韵
    assert r["shape"] and r["tones"] and r["rhyme"] is False


def test_wrong_tone_on_a_2nd_character_breaks_dui_and_nian():
    r = check(CHUN_WANG.replace("城春", "城外"))                 # 外 is 仄, like 破 above it -> 对 fails
    assert r["shape"] and r["rhyme"] and r["tones"] is False
    assert any("对" in reason for reason in r["reasons"]) and any("粘" in reason for reason in r["reasons"])


def test_broken_shape_skips_the_other_rules():
    r = check(CHUN_WANG.replace("国破山河在", "国破山河"))       # a 4-character line
    assert r["shape"] is False and r["rhyme"] is None and r["tones"] is None


def test_unknown_characters_are_skipped_not_failed():
    r = check(GUAN_QUE.replace("千里", "千做"))                  # a character the table doesn't have
    assert r["unknown"] == 1 and r["tones"] is True


def test_repeats_reports_the_most_used_character():
    assert check(JING_YE_SI)["repeat"][1] == 2                 # 明, 月, 头 each appear twice
    assert check(GUAN_QUE)["repeat"][1] == 1
