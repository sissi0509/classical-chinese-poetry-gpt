from preprocess.tag import tag_curated


def p(lines):
    return {"title": "t", "author": "a", "dynasty": "tang", "lines": lines}


A = ["床前明月光", "疑是地上霜", "举头望明月", "低头思故乡"]
B = ["白日依山尽", "黄河入海流", "欲穷千里目", "更上一层楼"]


def test_marks_exact_and_near_matches():
    poems = [p(A), p(B), p(["江流天地外", "山色有无中", "郡邑浮前浦", "波澜动远空"])]
    anthology = [["牀前明月光，疑是地上霜。", "舉頭望明月，低頭思故鄉。"],   # traditional + variant 牀
                 ["白日依山盡，黃河入海流。", "欲窮千里目，更上一層樓。"]]

    tagged, found = tag_curated(poems, anthology)

    assert [t["curated"] for t in tagged] == [True, True, False]
    assert found == 2
