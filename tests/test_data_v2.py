import json

from preprocess.v2 import ERA, build_new_parts, combine, extend_vocab, load_werneror, manifest_rows

V1_VAL_POEM = {"title": "春望", "author": "杜甫", "dynasty": "tang", "curated": False,
               "lines": ["国破山河在", "城春草木深", "感时花溅泪", "恨别鸟惊心"]}


def poem(lines, author="某", dynasty="ming"):
    return {"title": "t", "author": author, "dynasty": dynasty, "lines": lines, "curated": False}


def test_load_werneror_maps_the_file_era_to_a_dynasty(tmp_path):
    (tmp_path / "明_1.csv").write_text('"题目","朝代","作者","内容"\n"春日","明","高启","春风吹柳绿，细雨润花红。"\n', encoding="utf-8")
    (tmp_path / "元末明初.csv").write_text('"题目","朝代","作者","内容"\n"秋","元末明初","刘基","秋水长天碧，寒山落日黄。"\n', encoding="utf-8")
    rows = sorted(load_werneror(tmp_path), key=lambda p: p["author"])
    assert rows[0] == {"title": "秋", "author": "刘基", "dynasty": "ming", "lines": ["秋水长天碧，寒山落日黄。"], "curated": False}
    assert rows[1]["dynasty"] == "ming" and ERA["清末民国初"] == "qing" and ERA["金"] == "jin"


def test_new_poems_that_copy_any_v1_poem_are_dropped_even_from_val():
    v1 = {"train": [], "val": [V1_VAL_POEM], "test": []}
    copy = poem(V1_VAL_POEM["lines"], author="杜甫", dynasty="yuan")                      # exact copy of a v1 val poem
    near = poem(["国破山河在", "城春草木深", "感时花溅泪", "恨别鸟惊人"], dynasty="yuan")   # 95% similar
    fresh = poem(["春风吹柳绿", "细雨润花红", "燕子归来早", "人家处处同"])
    kept, removed = build_new_parts(v1, [copy, near, fresh])
    assert kept == [fresh] and len(removed) == 2


def test_combine_adds_each_new_part_to_the_same_v1_part_and_keeps_v1_unchanged():
    v1 = {"train": [poem(["一"])], "val": [poem(["二"])], "test": [poem(["三"])]}
    new = {"train": [poem(["四"]), poem(["五"])], "val": [poem(["六"])], "test": [poem(["七"])]}
    v2 = combine(v1, new, seed=0)
    assert {k: len(v) for k, v in v2.items()} == {"train": 3, "val": 2, "test": 2}
    assert all(p in v2["val"] for p in v1["val"] + new["val"])
    assert v1["train"] == [poem(["一"])]                                                  # not changed in place


def test_extend_vocab_keeps_every_old_id_and_appends_new_characters():
    chars = extend_vocab(["\n", "，", "春", "月"], ["春山月\n", "秋水，"])
    assert chars[:4] == ["\n", "，", "春", "月"]
    assert chars[4:] == sorted(["山", "秋", "水"])


def test_manifest_lists_rows_and_md5(tmp_path):
    f = tmp_path / "a.jsonl"
    f.write_text('{"x": 1}\n{"x": 2}\n', encoding="utf-8")
    (row,) = manifest_rows([f])
    assert row["file"] == str(f) and row["rows"] == 2 and len(row["md5"]) == 32


def test_data_paths_name_each_version():
    from split import data_paths
    assert data_paths("v1") == ("data/split", "data/vocab.json")
    assert data_paths("v2") == ("data/split_v2", "data/vocab_v2.json")


def test_old_checkpoints_without_a_data_field_are_v1():
    from split import checkpoint_data
    assert checkpoint_data({"args": {"name": "long20k"}}) == "v1"
    assert checkpoint_data({"args": {"data": "v2"}}) == "v2"


def test_combined_loss_weights_each_part_by_its_characters():
    from evaluate import combined
    assert combined([(4.0, 100), (2.0, 300)]) == (2.5, 400)


def test_poems_with_characters_outside_the_vocab_are_left_out():
    from evaluate import encodable
    from tokenizer import CharTokenizer
    tok = CharTokenizer(list("\n，。春风月"))
    ok, skipped = encodable([poem(["春风"]), poem(["春雪"])], tok)
    assert ok == [poem(["春风"])] and skipped == 1
