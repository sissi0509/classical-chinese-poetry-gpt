"""judge/schema.py: every judge answer is checked against a Pydantic model before any analysis."""
import json

import pytest

from judge import schema as S

GOOD = {"id": "J001", "reason": "reads well", "recognised": False, "sense": 7, "coherence": 6, "imagery": 5,
        "feeling": 6}


def test_a_good_score_line_passes():
    assert S.check_line(json.dumps(GOOD)) is None


@pytest.mark.parametrize("change, word", [
    ({"sense": 11}, "sense"),                      # out of 1-10
    ({"feeling": 0}, "feeling"),
    ({"imagery": 6.5}, "imagery"),                 # scores are whole numbers
    ({"recognised": "yes"}, "recognised"),         # a real true/false, not a string
    ({"reason": ""}, "reason"),
    ({"extra": 1}, "extra"),                       # unknown fields are refused
])
def test_bad_score_lines_are_flagged(change, word):
    assert word in S.check_line(json.dumps({**GOOD, **change}))


def test_a_missing_field_is_flagged():
    line = {k: v for k, v in GOOD.items() if k != "coherence"}
    assert "coherence" in S.check_line(json.dumps(line))


def test_broken_json_is_flagged():
    assert "JSON" in S.check_line('{"id": "J001", "sense": 7')


def test_grouped_answers_need_a_rank():
    assert S.check_line(json.dumps({**GOOD, "rank": 2})) is None
    assert "rank" in S.check_line(json.dumps({**GOOD, "rank": 0}))


def test_group_reason_lines_pass():
    assert S.check_line(json.dumps({"group": "X026", "head": "风花雪月", "ranking_reason": "W0305 wins"})) is None


def test_ranks_in_a_group_must_be_1_to_n_once_each():
    rows = [{**GOOD, "id": f"T{i}", "rank": r} for i, r in enumerate([1, 2, 2])]
    group_of = {"T0": "U1", "T1": "U1", "T2": "U1"}
    assert any("U1" in p for p in S.check_ranks(rows, group_of))
    rows[2]["rank"] = 3
    assert S.check_ranks(rows, group_of) == []


def test_an_id_scored_twice_is_flagged():
    assert any("J001" in p for p in S.check_ids([GOOD, GOOD]))


XUXIE = """## X05
best: D
worst: C
middle better: A
why: D closes well

## X23
best: A
worst: A
middle better: tie
why: same letter twice
"""


def test_xuxie_picks_need_different_best_and_worst_letters():
    problems = S.check_xuxie(XUXIE)
    assert len(problems) == 1 and "X23" in problems[0]


def test_xuxie_middle_must_be_one_of_the_other_two_or_tie():
    assert any("X05" in p for p in S.check_xuxie(XUXIE.replace("middle better: A", "middle better: D")))


def test_equal_ranks_are_allowed_only_for_identical_text():
    rows = [{**GOOD, "id": f"T{i}", "rank": r} for i, r in enumerate([1, 1, 3])]
    group_of = {"T0": "U1", "T1": "U1", "T2": "U1"}
    assert S.check_ranks(rows, group_of, text_of={"T0": "same", "T1": "same", "T2": "other"}) == []
    assert any("U1" in p for p in S.check_ranks(rows, group_of, text_of={"T0": "a", "T1": "b", "T2": "c"}))
