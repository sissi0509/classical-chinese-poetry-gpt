from judge.round5 import split_batches


def test_split_batches_keeps_every_poem_in_order_in_files_of_50():
    items = [{"id": f"F{i:04d}", "poem": "x"} for i in range(1, 121)]
    batches = split_batches(items, size=50)
    assert [len(b) for b in batches] == [50, 50, 20]
    assert [it["id"] for b in batches for it in b] == [it["id"] for it in items]


def test_taste_rows_give_mean_se_and_nonsense_per_group():
    from judge.round5 import taste_rows
    key = [{"id": "F1", "source": "a"}, {"id": "F2", "source": "a"}, {"id": "F3", "source": "b"}, {"id": "F4", "source": "b"}]
    sc = lambda i, v: {"id": i, "sense": v, "coherence": v, "imagery": v, "feeling": v}
    scores = [sc("F1", 6), sc("F2", 4), sc("F3", 2), sc("F4", 8)]
    t = {r["source"]: r for r in taste_rows(key, scores)}
    assert t["a"]["overall"] == 5 and t["a"]["se"] == 1.0          # stdev(6, 4) = 1.414.. / sqrt 2
    assert t["b"]["nonsense"] == 1 and t["a"]["nonsense"] == 0
    assert t["a"]["sense"] == 5


def test_use_round_6_switches_folder_models_seed_and_id_prefix():
    import judge.round5 as r
    r.use_round("6")
    assert r.OUT.name == "round6" and r.SEED == 6 and r.PREFIX == "G"
    assert set(r.MODELS) == {"v2-60k", "v3-win256", "v4-mix-tags", "v4-mix-shared",
                             "ft-v2-60k", "ft-v3-win256", "ft-m1", "ft-m2"}
    r.use_round("5")
    assert r.OUT.name == "round5" and r.SEED == 5 and r.PREFIX == "F"


def test_use_round_7_is_the_same_size_question_with_100_poems_per_group():
    import judge.round5 as r
    r.use_round("7")
    assert r.OUT.name == "round7" and r.SEED == 7 and r.PREFIX == "P" and r.N == 100
    assert r.MODELS == ("v1-60k", "v5-60k", "v2-60k")
    r.use_round("5")
    assert r.N == 150 and r.PREFIX == "F"
