from judge.acrostic import head_in_poems


def test_a_head_counts_as_seen_when_a_real_poem_starts_its_lines_with_it():
    poems = [{"lines": ["春眠不觉晓", "江上数峰青", "花落知多少", "月明人倚楼"]}]
    assert head_in_poems("春江花月", poems)
    assert not head_in_poems("秋山明月", poems)


def test_any_four_consecutive_lines_of_a_regulated_poem_count():
    poems = [{"lines": ["白日依山尽", "黄河入海流", "春风不度玉", "江水向东流", "花开满园中", "月照小楼台", "人归何处去", "夜深独倚栏"]}]
    assert head_in_poems("春江花月", poems)        # lines 3-6
