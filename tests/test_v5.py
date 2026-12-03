"""Data v5 ("same size"): v1 poems + a fixed sample of the v3 prose, as big as what v2 added (new poems)."""
RECORDS = [{"book": f"b{i}", "paragraphs": [f"{'春江花月夜' * (i + 1)}。", "风雨。"]} for i in range(20)]


def total(records):
    return sum(len(p) for r in records for p in r["paragraphs"])


def test_the_prose_sample_reaches_the_target_size_in_whole_paragraphs():
    from preprocess.v5 import sample_records
    picked = sample_records(RECORDS, target_chars=100, seed=5)
    assert 100 <= total(picked) < 100 + max(len(p) for r in RECORDS for p in r["paragraphs"])
    originals = {p for r in RECORDS for p in r["paragraphs"]}
    assert all(p in originals for r in picked for p in r["paragraphs"])        # paragraphs are never cut


def test_the_sample_is_repeatable_and_depends_on_the_seed():
    from preprocess.v5 import sample_records
    assert sample_records(RECORDS, 100, seed=5) == sample_records(RECORDS, 100, seed=5)
    assert sample_records(RECORDS, 100, seed=5) != sample_records(RECORDS, 100, seed=6)


def test_texts_keep_their_paragraphs_together_and_in_order():
    from preprocess.v5 import sample_records
    picked = sample_records(RECORDS, 10_000, seed=5)                          # big target: every text, whole
    assert sorted(r["book"] for r in picked) == sorted(r["book"] for r in RECORDS)
    assert all(r["paragraphs"] == next(o for o in RECORDS if o["book"] == r["book"])["paragraphs"] for r in picked)


def test_v5_prose_pieces_are_cut_like_v3(tmp_path):
    import json
    from preprocess.v5 import prose_pieces_v5
    f = tmp_path / "prose.jsonl"
    f.write_text(json.dumps({"book": "x", "paragraphs": ["春江花月。夜风雨山水。人山水。", "风雨。"]}, ensure_ascii=False) + "\n",
                 encoding="utf-8")
    assert list(prose_pieces_v5(f, target_chars=1000, seed=5, max_len=10)) == ["春江花月。", "夜风雨山水。人山水。\n", "风雨。\n"]


def test_data_v5_uses_the_v1_poem_split_with_the_v3_vocab():
    from split import data_paths
    assert data_paths("v5") == ("data/split", "data/vocab_v3.json")


def test_train_accepts_data_v5(monkeypatch):
    import sys
    from train import parse_args
    monkeypatch.setattr(sys, "argv", ["train.py", "--data", "v5", "--poem-frac", "0.44"])
    a = parse_args()
    assert a.data == "v5" and a.poem_frac == 0.44
