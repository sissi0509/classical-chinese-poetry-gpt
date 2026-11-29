from preprocess.dedup import dedup, similarity


def p(lines, author="a"):
    return {"title": "t", "author": author, "dynasty": "tang", "lines": lines}


A = ["床前明月光", "疑是地上霜", "举头望明月", "低头思故乡"]


def test_exact_duplicate_removed_first_kept():
    kept, removed = dedup([p(A, "李白"), p(A, "某人")])
    assert [k["author"] for k in kept] == ["李白"]
    assert len(removed) == 1


def test_near_duplicate_removed():
    variant = ["床前看月光", "疑是地上霜", "举头望山月", "低头思故乡"]  # 2 of 20 chars differ
    kept, removed = dedup([p(A), p(variant)])
    assert len(kept) == 1 and removed[0]["similarity"] >= 0.8


def test_different_poems_sharing_one_line_both_kept():
    other = ["床前明月光", "江流天地外", "山色有无中", "落日照大旗"]
    kept, _ = dedup([p(A), p(other)])
    assert len(kept) == 2


def test_similarity_identical_is_one():
    assert similarity("abc", "abc") == 1.0


def test_curated_duplicate_marks_the_kept_copy_curated():
    main = {**p(A), "curated": False}
    from_anthology = {**p(["床前看月光", "疑是地上霜", "举头望明月", "低头思故乡"]), "curated": True}
    kept, _ = dedup([main, from_anthology])
    assert len(kept) == 1 and kept[0]["curated"] is True


def test_curated_poem_missing_from_main_set_is_kept():
    qingming = {**p(["清明时节雨纷纷", "路上行人欲断魂", "借问酒家何处有", "牧童遥指杏花村"]), "curated": True}
    kept, _ = dedup([{**p(A), "curated": False}, qingming])
    assert [k["curated"] for k in kept] == [False, True]


# 蔡襄 real case: 12 of 56 characters differ, similarity 0.786
CAI_A = ["高列千峰宝炬森", "端门方喜翠华临", "宸游不为三元夜", "乐事还同万众心",
         "天上清光留此夕", "人间和气阁春阴", "要知尽庆华封祝", "四十余年惠爱深"]
CAI_B = ["叠耸青峰宝炬森", "端门初晚翠华临", "宸游不为三元夜", "乐事全归万众心",
         "天上清光开夜色", "人间和气阁春阴", "要知尽作华封祝", "四十年来惠爱深"]


def test_same_author_uses_lower_threshold():
    kept, removed = dedup([p(CAI_A, "蔡襄"), p(CAI_B, "蔡襄")])
    assert len(kept) == 1 and 0.7 <= removed[0]["similarity"] < 0.8


def test_different_authors_keep_80_percent_threshold():
    kept, _ = dedup([p(CAI_A, "蔡襄"), p(CAI_B, "某人")])
    assert len(kept) == 2
