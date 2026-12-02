import pytest
import torch

from train import get_batch, log_line


def test_get_batch_shapes_are_batch_by_block():
    data = torch.arange(1000)
    x, y = get_batch(data, batch_size=4, block_size=8, device="cpu")
    assert x.shape == (4, 8) and y.shape == (4, 8)


def test_targets_are_inputs_shifted_by_one():
    data = torch.arange(1000)                     # each id = its own position, so shifts are easy to see
    x, y = get_batch(data, batch_size=16, block_size=8, device="cpu")
    assert torch.equal(y, x + 1)                  # the answer for every position is the next id


def test_windows_stay_inside_the_data():
    data = torch.arange(50)
    torch.manual_seed(0)
    for _ in range(100):
        x, y = get_batch(data, batch_size=8, block_size=10, device="cpu")
        assert int(y.max()) <= 49                  # never reads past the end


def test_log_line_prints_and_appends_to_the_file(tmp_path, capsys):
    path = tmp_path / "train.log"
    log_line(path, "step 0  val 9.27")
    log_line(path, "done")
    assert capsys.readouterr().out == "step 0  val 9.27\ndone\n"           # still shows in the terminal
    assert path.read_text(encoding="utf-8") == "step 0  val 9.27\ndone\n"   # and is saved, in order


# ---- padded mode: one poem per row ----
from model import GPT, GPTConfig
from tokenizer import CharTokenizer
from train import build_padded, get_padded_batch, doc_mask_and_positions

TOK = CharTokenizer(list("\n，。春眠不觉晓处闻啼鸟床前明月光"))
BOS, PAD = TOK.vocab_size, TOK.vocab_size + 1
POEMS = [{"lines": ["春眠不觉晓", "处处闻啼鸟"]}, {"lines": ["床前明月光", "床前明月光", "春眠不觉晓", "处处闻啼鸟"]}]


def test_build_padded_rows_start_with_bos_and_end_with_pads():
    rows = build_padded(POEMS, TOK, BOS, PAD, row_len=30)
    assert rows.shape == (2, 30)
    assert rows[:, 0].tolist() == [BOS, BOS]
    first = TOK.encode("春眠不觉晓，处处闻啼鸟。\n")
    assert rows[0, 1:1 + len(first)].tolist() == first
    assert set(rows[0, 1 + len(first):].tolist()) == {PAD}


def test_build_padded_rejects_a_poem_longer_than_the_row():
    with pytest.raises(ValueError):
        build_padded(POEMS, TOK, BOS, PAD, row_len=10)


def test_padded_batch_shifts_by_one_and_hides_pads_from_the_loss():
    rows = build_padded(POEMS, TOK, BOS, PAD, row_len=30)
    x, y = get_padded_batch(rows, batch_size=8, pad_id=PAD, device="cpu")
    assert x.shape == (8, 29) and y.shape == (8, 29)
    assert (x[:, 0] == BOS).all()                        # every example starts at a poem's beginning
    assert not (y == PAD).any() and (y == -100).any()    # pad targets become -100 (ignored by cross_entropy)


def test_loss_does_not_depend_on_tokens_in_the_pad_area():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=TOK.vocab_size + 2, block_size=29, n_layer=1, n_head=1, n_embd=8, dropout=0.0))
    rows = build_padded(POEMS[:1], TOK, BOS, PAD, row_len=30)
    x, y = get_padded_batch(rows, batch_size=2, pad_id=PAD, device="cpu")
    end = 1 + len("春眠不觉晓，处处闻啼鸟。\n")
    x2 = x.clone(); x2[:, end:] = 3                     # change only what sits in the pad area
    assert torch.allclose(model(x, y)[1], model(x2, y)[1])


# ---- docmask mode: packed windows, attention blocked across poems ----
def test_doc_positions_restart_at_each_newline():
    x = torch.tensor([TOK.encode("觉晓。\n床前月。\n春")])
    _, pos = doc_mask_and_positions(x, TOK.stoi["\n"])
    assert pos.tolist() == [[0, 1, 2, 0, 1, 2, 3, 4, 0, 1]]   # "\n" opens a poem, like <BOS>


def test_doc_mask_is_causal_and_stays_inside_one_poem():
    x = torch.tensor([TOK.encode("晓。\n床前")])
    mask, _ = doc_mask_and_positions(x, TOK.stoi["\n"])
    m = mask[0, 0]
    assert m.shape == (5, 5) and m.dtype == torch.bool
    assert m[4].tolist() == [False, False, True, True, True]   # 前 sees "\n床前", not the old poem
    assert not m[0, 1]                                          # never the future


def test_save_at_takes_several_steps_and_names_each_snapshot(monkeypatch):
    import sys
    from pathlib import Path
    from train import parse_args, snapshot_path
    monkeypatch.setattr(sys, "argv", ["train.py", "--data", "v2", "--save-at", "20000", "30000"])
    args = parse_args()
    assert args.save_at == [20000, 30000] and args.data == "v2"
    assert snapshot_path(Path("checkpoints/run"), 20000) == Path("checkpoints/run/ckpt_step20000.pt")
