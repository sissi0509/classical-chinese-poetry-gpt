import torch

from train import get_batch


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
