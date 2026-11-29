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
