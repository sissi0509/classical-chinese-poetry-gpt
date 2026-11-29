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
