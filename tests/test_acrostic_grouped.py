"""Round 6b: 藏头诗 judged by head (each head's 8 poems together, scored and ranked)."""
from collections import Counter

MODELS = [f"m{i}" for i in range(8)]


def rows(n_heads=10, rounds="AB"):
    """Fake round testsets: every head in every round has one poem per model."""
    out = []
    for r in rounds:
        for h in range(n_heads):
            for m in MODELS:
                out.append({"id": f"{r}{h}{m}", "model": m, "head": f"头{h:02d}", "style": "idiom",
                            "seed": 2000, "poem": f"诗{r}{h:02d}{m[1:]}", "round": r})
    return out


def test_groups_are_one_head_in_one_round_with_one_poem_per_model():
    from judge.acrostic_grouped import make_groups
    groups = make_groups(rows())
    assert len(groups) == 20
    assert all(sorted(p["model"] for p in g["poems"]) == MODELS for g in groups)
    assert all(len({(p["head"], p["round"]) for p in g["poems"]}) == 1 for g in groups)


def test_build_uses_every_poem_once_in_files_of_4_heads_and_is_repeatable():
    from judge.acrostic_grouped import build
    a_testset, a_files = build(rows(), seed=7, per_file=4)
    b_testset, b_files = build(rows(), seed=7, per_file=4)
    assert a_testset == b_testset and a_files == b_files
    assert sorted(r["poem"] for r in a_testset) == sorted(r["poem"] for r in rows())
    assert [len(f) for f in a_files] == [4, 4, 4, 4, 4]                  # 20 groups -> 5 files of 4 heads
    assert len({r["id"] for r in a_testset}) == 160                      # new ids, all different


def test_positions_inside_groups_are_shuffled_evenly_across_models():
    from judge.acrostic_grouped import build
    testset, _ = build(rows(n_heads=75), seed=7, per_file=4)             # 150 groups, like round 6
    counts = Counter((r["model"], r["position"]) for r in testset)
    assert len(counts) == 64                                             # every model at every position
    assert all(5 <= c <= 35 for c in counts.values())                    # expected 150 / 8 = 18.75 each


def test_blind_text_shows_heads_and_ids_but_never_models_rounds_or_seeds():
    from judge.acrostic_grouped import blind_text, build
    testset, files = build(rows(), seed=7, per_file=4)
    text = blind_text(files[0])
    assert "头" in text and "H0" in text
    assert not any(m in text for m in MODELS) and "2000" not in text and "round" not in text


def test_average_rank_and_wins_split_ties():
    from judge.acrostic_grouped import rank_table
    key = [{"id": i, "group": g, "model": m} for i, g, m in
           [("H1", "K1", "a"), ("H2", "K1", "b"), ("H3", "K1", "c"),
            ("H4", "K2", "a"), ("H5", "K2", "b"), ("H6", "K2", "c")]]
    ranks = {"H1": 1, "H2": 2, "H3": 3, "H4": 1, "H5": 1, "H6": 3}       # K2: a and b tie for first
    t = {r["model"]: r for r in rank_table(key, ranks)}
    assert t["a"]["rank"] == 1.0 and t["b"]["rank"] == 1.5 and t["c"]["rank"] == 3.0
    assert t["a"]["wins"] == 1.5 and t["b"]["wins"] == 0.5 and t["c"]["wins"] == 0


def test_head_to_head_counts_a_tie_as_half():
    from judge.acrostic_grouped import head_to_head
    key = [{"id": i, "group": g, "model": m} for i, g, m in
           [("H1", "K1", "a"), ("H2", "K1", "b"), ("H3", "K2", "a"), ("H4", "K2", "b"),
            ("H5", "K3", "a"), ("H6", "K3", "b")]]
    ranks = {"H1": 1, "H2": 2, "H3": 3, "H4": 2, "H5": 2, "H6": 2}
    assert head_to_head(key, ranks, "a", "b") == (1.5 / 3, 3)            # win, loss, tie


def test_rank_correlation_of_two_orderings():
    from judge.acrostic_grouped import spearman
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0


def test_score_lines_and_group_ranking_lines_are_read_apart(tmp_path):
    import json
    from judge.acrostic_grouped import read_scores
    f = tmp_path / "batch01.jsonl"
    f.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in [
        {"id": "H0001", "reason": "r", "recognised": False, "sense": 5, "coherence": 5, "imagery": 5, "feeling": 5, "rank": 1},
        {"group": "K001", "head": "春江花月", "ranking_reason": "why"}]) + "\n", encoding="utf-8")
    scores, ranking_reasons = read_scores([f])
    assert [s["id"] for s in scores] == ["H0001"] and ranking_reasons[0]["group"] == "K001"


def test_build_takes_new_id_and_group_prefixes():
    from judge.acrostic_grouped import build
    testset, _ = build(rows(), seed=7, per_file=4, id_prefix="Q", group_prefix="S")
    assert all(r["id"].startswith("Q") and r["group"].startswith("S") for r in testset)


def test_use_round_7_reads_acrostic_r7_writes_r7g_with_10_heads_per_file():
    import judge.acrostic_grouped as g
    g.use_round("7")
    assert g.SRC.name == "acrostic_r7" and g.OUT.name == "acrostic_r7g"
    assert g.PER_FILE == 10 and (g.ID_PREFIX, g.GROUP_PREFIX) == ("Q", "S") and g.SEPARATE is None
    assert ("v5-60k", "v1-60k") in g.PAIRS and ("v2-60k", "v1-60k") in g.PAIRS
    g.use_round("6b")
    assert g.OUT.name == "acrostic_r6g" and g.PER_FILE == 4 and g.SEPARATE == "6"


def test_position_table_works_for_groups_of_3():
    from judge.acrostic_grouped import position_ranks
    key = [{"id": f"x{i}", "position": i % 3 + 1} for i in range(6)]
    ranks = {f"x{i}": i % 3 + 1 for i in range(6)}
    assert position_ranks(key, ranks) == {1: 1.0, 2: 2.0, 3: 3.0}
