"""Copied-lines check: how much of a model's output is memorised text from the training poems."""


def test_verse_lines_split_at_commas_and_full_stops():
    from judge.copies import verse_lines
    assert verse_lines("床前明月光，疑是地上霜。举头望明月，低头思故乡。") == ["床前明月光", "疑是地上霜", "举头望明月", "低头思故乡"]


def test_grams_are_spans_inside_one_line_only():
    from judge.copies import grams
    assert grams(["床前明月光", "疑是地"], n=4) == ["床前明月", "前明月光"]      # no span across the comma


def test_stats_count_copied_lines_and_seen_phrases():
    from judge.copies import reference, copy_stats
    ref = reference(["床前明月光，疑是地上霜。举头望明月，低头思故乡。"], n=4)
    out = copy_stats(["床前明月光，疑是天上霜。"], ref, n=4)
    assert out["lines"] == 2 and out["copied"] == 1                       # line 1 copied, line 2 changed
    # 4-grams: 床前明月 前明月光 (seen) · 疑是天上 是天上霜 (unseen) -> 2 of 4
    assert out["seen_pct"] == 50.0 and out["copied_pct"] == 50.0
