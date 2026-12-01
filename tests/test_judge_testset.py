import json

from judge.make_testset import build_testset, blind_text


def groups():
    return {
        "curated": [f"好诗{i}，好诗{i}。" for i in range(10)],
        "random": [f"常诗{i}，常诗{i}。" for i in range(10)],
        "long20k": [f"模型{i}，模型{i}。" for i in range(10)],
    }


def test_takes_n_from_each_source_and_shuffles_them():
    items = build_testset(groups(), n=4, seed=0)
    assert len(items) == 12
    assert sorted({it["source"] for it in items}) == ["curated", "long20k", "random"]
    assert all(sum(it["source"] == s for it in items) == 4 for s in groups())
    assert [it["source"] for it in items[:4]] != ["curated"] * 4          # mixed, not grouped by source


def test_ids_are_numbered_and_the_set_is_repeatable():
    a, b = build_testset(groups(), n=4, seed=0), build_testset(groups(), n=4, seed=0)
    assert a == b
    assert [it["id"] for it in a] == [f"J{i:03d}" for i in range(1, 13)]


def test_blind_text_hides_the_source():
    items = build_testset(groups(), n=2, seed=0)
    text = blind_text(items)
    assert "curated" not in text and "long20k" not in text and "random" not in text
    assert all(f"{it['id']} {it['poem']}" in text for it in items)


def test_master_poems_are_by_a_master_and_not_curated():
    from judge.make_testset import is_master
    assert is_master({"author": "杜甫", "curated": False})
    assert not is_master({"author": "杜甫", "curated": True})        # famous: already in the curated group
    assert not is_master({"author": "无名氏", "curated": False})
