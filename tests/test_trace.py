import pytest
import torch
from torch import nn

from deep_learning_lab.trace import STRIDES, alignment_error, cnn_trace, margin_change
from deep_learning_lab.vision import cnn, translate


def test_trace_matches_forward_and_sampling_geometry():
    net = cnn().eval()
    x = torch.rand(3, 1, 8, 8)
    trace = cnn_trace(net, x)
    torch.testing.assert_close(trace["logits"], net(x))
    for name, stride in STRIDES.items():
        assert trace[name].shape[-2:] == (8 // stride, 8 // stride)
    torch.testing.assert_close(trace["relu2"], net[:5](x))


@pytest.mark.parametrize("dy,dx", [(-2, 0), (0, 2), (0, -2), (2, 0)])
def test_alignment_compares_integer_cells_and_separates_unmatched_edges(dy, dx):
    a = torch.arange(16.0).reshape(1, 4, 4)
    b = translate(a, dy // 2, dx // 2)
    assert alignment_error(a, b, dy, dx, 2) == (0.0, 0.0)
    assert alignment_error(a, b, dy, dx, 4) is None
    assert alignment_error(a, b, dy // 2, dx // 2, 2) is None
    b[translate(torch.ones_like(a), dy // 2, dx // 2) == 0] = 1
    assert alignment_error(a, b, dy, dx, 2) == (0.25, 0.0)


def test_margin_change_for_a_moving_peak():
    head = nn.Linear(4, 2)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[2, 0, 0, 0], [0, 1, 0, 0]]))
    before = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]])
    after = translate(before, 0, 1)
    assert margin_change(head, before, after, 0, 1) == (0, -3)
    assert margin_change(head, before, after * 0, 0, 1) == (-0.25, -1.75)
