from judge.analyze import overall, by_source


def test_overall_is_the_average_unless_sense_is_3_or_lower():
    assert overall({"sense": 8, "coherence": 6, "imagery": 6, "feeling": 4}) == 6.0
    assert overall({"sense": 3, "coherence": 9, "imagery": 9, "feeling": 9}) == 3     # the hard gate


def test_by_source_averages_each_criterion_per_source():
    key = {"J1": "curated", "J2": "curated", "J3": "long20k"}
    scores = [{"id": "J1", "sense": 9, "coherence": 9, "imagery": 9, "feeling": 9, "recognised": True},
              {"id": "J2", "sense": 7, "coherence": 7, "imagery": 7, "feeling": 7, "recognised": False},
              {"id": "J3", "sense": 2, "coherence": 5, "imagery": 5, "feeling": 5, "recognised": False}]
    table = by_source(scores, key)
    assert table["curated"]["overall"] == 8.0 and table["curated"]["recognised"] == 0.5
    assert table["long20k"]["overall"] == 2 and table["long20k"]["n"] == 1
