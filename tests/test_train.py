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


# ---- v4 step 2: fine-tune (start from a checkpoint, falling learning rate, poems only) ----

def test_lr_warms_up_then_falls_to_zero_with_a_cosine():
    from train import lr_at
    lrs = [lr_at(s, max_iters=100, base=1e-4, warmup=10, decay=True) for s in range(101)]
    assert lrs[0] == pytest.approx(1e-5) and lrs[9] == pytest.approx(1e-4)       # linear warm-up over 10 steps
    assert all(a >= b for a, b in zip(lrs[10:], lrs[11:]))                       # then never rises
    assert lrs[55] == pytest.approx(5e-5) and lrs[100] == pytest.approx(0.0)    # half-way = half, end = 0


def test_lr_stays_constant_without_decay_or_warmup():
    from train import lr_at
    assert {lr_at(s, max_iters=100, base=3e-4, warmup=0, decay=False) for s in range(101)} == {3e-4}


def test_init_from_loads_the_weights_of_a_checkpoint(tmp_path):
    from model import GPT, GPTConfig
    from train import load_init
    cfg = GPTConfig(vocab_size=20, block_size=8, n_layer=1, n_head=2, n_embd=8)
    torch.manual_seed(0)
    trained = GPT(cfg)
    torch.save({"model": trained.state_dict(), "config": cfg.__dict__, "special": {"bos": 18, "pad": 19}},
               tmp_path / "ckpt.pt")
    torch.manual_seed(1)
    fresh = GPT(cfg)
    load_init(fresh, cfg, {"bos": 18, "pad": 19}, tmp_path / "ckpt.pt")
    assert all(torch.equal(a, b) for a, b in zip(fresh.state_dict().values(), trained.state_dict().values()))


def test_init_from_refuses_a_checkpoint_of_another_shape_or_other_tags(tmp_path):
    from model import GPT, GPTConfig
    from train import load_init
    cfg = GPTConfig(vocab_size=20, block_size=8, n_layer=1, n_head=2, n_embd=8)
    torch.save({"model": GPT(cfg).state_dict(), "config": cfg.__dict__, "special": {"bos": 18, "pad": 19}},
               tmp_path / "ckpt.pt")
    wider = GPTConfig(vocab_size=20, block_size=8, n_layer=1, n_head=2, n_embd=16)
    with pytest.raises(ValueError):
        load_init(GPT(wider), wider, {"bos": 18, "pad": 19}, tmp_path / "ckpt.pt")
    with pytest.raises(ValueError):
        load_init(GPT(cfg), cfg, None, tmp_path / "ckpt.pt")


def test_a_poem_share_of_one_gives_poem_windows_only():
    from preprocess.v3 import mixed_batch, tagged_stream
    from tokenizer import CharTokenizer
    tok = CharTokenizer(list("\n，。春江花月夜风雨山水人"))
    poem, prose = tok.vocab_size, tok.vocab_size + 1
    x, _ = mixed_batch(tagged_stream(["春江花月夜。\n"] * 20, poem, tok), tagged_stream(["风雨山水人。"] * 20, prose, tok),
                       batch_size=8, poem_frac=1.0, block_size=6, device="cpu")
    assert x.shape == (8, 6) and (x[:, 0] == poem).all()


def test_train_accepts_the_fine_tune_options(monkeypatch):
    import sys
    from train import parse_args
    monkeypatch.setattr(sys, "argv", ["train.py", "--data", "v3", "--init-from", "checkpoints/x/ckpt.pt",
                                      "--lr", "1e-4", "--lr-decay", "--warmup", "200", "--poem-frac", "1.0"])
    a = parse_args()
    assert a.init_from == "checkpoints/x/ckpt.pt" and a.lr_decay and a.warmup == 200 and a.poem_frac == 1.0


# ---- size ladder: --amp (fp16 autocast + loss scaling on an NVIDIA GPU) ----

def test_amp_is_off_by_default_and_on_with_the_flag(monkeypatch):
    import sys
    from train import parse_args
    monkeypatch.setattr(sys, "argv", ["train.py"])
    assert parse_args().amp is False                       # old runs keep plain fp32
    monkeypatch.setattr(sys, "argv", ["train.py", "--amp"])
    assert parse_args().amp is True


def test_amp_only_turns_on_for_cuda():
    from train import Precision
    assert Precision("cpu", amp=True).on is False          # Mac / CPU: falls back to fp32
    assert Precision("mps", amp=True).on is False
    assert Precision("cpu", amp=False).on is False


def test_autocast_off_cuda_keeps_fp32():
    from train import Precision
    layer = torch.nn.Linear(4, 4)
    with Precision("cpu", amp=True).autocast():
        out = layer(torch.randn(2, 4))
    assert out.dtype == torch.float32


def test_precision_step_matches_a_plain_fp32_step():
    from train import Precision
    torch.manual_seed(0)
    a = torch.nn.Linear(4, 1)
    b = torch.nn.Linear(4, 1)
    b.load_state_dict(a.state_dict())
    x = torch.randn(8, 4)
    opt_a, opt_b = torch.optim.AdamW(a.parameters(), lr=0.1), torch.optim.AdamW(b.parameters(), lr=0.1)
    loss = a(x).pow(2).mean()                               # the plain loop train.py had before
    opt_a.zero_grad(set_to_none=True)
    loss.backward()
    opt_a.step()
    Precision("cpu", amp=False).step(b(x).pow(2).mean(), opt_b)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)
