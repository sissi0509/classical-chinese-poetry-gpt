from judge.analyze import spearman
from judge.run_qwen import messages_for, parse_answer

GOOD = '{"id": "J001", "reason": "清楚", "recognised": false, "sense": 4, "coherence": 3, "imagery": 3, "feeling": 3}'


def test_parse_answer_reads_a_clean_json_line():
    a = parse_answer(GOOD, "J001")
    assert a["sense"] == 4 and a["recognised"] is False and a["id"] == "J001"


def test_parse_answer_finds_the_json_inside_extra_text_and_fixes_the_id():
    text = "Here is my score:\n```json\n" + GOOD.replace("J001", "J999") + "\n```"
    assert parse_answer(text, "J001")["id"] == "J001"          # the id we asked about wins


def test_parse_answer_rejects_missing_or_out_of_range_scores():
    assert parse_answer('{"id": "J001", "sense": 4}', "J001") is None
    assert parse_answer(GOOD.replace('"sense": 4', '"sense": 11'), "J001") is None
    assert parse_answer("I think this poem is lovely.", "J001") is None


def test_messages_put_the_rubric_first_and_one_poem_after():
    m = messages_for("RUBRIC", "J007", "春眠不觉晓，处处闻啼鸟。")
    assert m[0] == {"role": "system", "content": "RUBRIC"}
    assert m[1]["role"] == "user" and "J007 春眠不觉晓，处处闻啼鸟。" in m[1]["content"]


def test_spearman_is_1_for_the_same_order_and_minus_1_for_reversed():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert abs(spearman([1, 1, 2], [1, 2, 3]) - 0.866) < 0.001   # ties get the average rank
