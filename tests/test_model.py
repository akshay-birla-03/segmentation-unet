import torch

from segunet.model import UNet


def test_forward_output_shape_matches_input():
    model = UNet(in_channels=1, out_channels=1, base_channels=8, depth=2)
    x = torch.randn(2, 1, 64, 64)
    y = model(x)
    assert y.shape == (2, 1, 64, 64)


def test_single_logit_channel():
    model = UNet(base_channels=8, depth=2)
    y = model(torch.randn(1, 1, 64, 64))
    assert y.shape[1] == 1


def test_forward_differentiable():
    model = UNet(base_channels=8, depth=2)
    x = torch.randn(1, 1, 64, 64, requires_grad=True)
    y = model(x)
    y.sum().backward()
    # Some parameter must have received a gradient.
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert any(g.abs().sum().item() > 0 for g in grads)


def test_various_depths():
    for depth in (1, 2, 3):
        model = UNet(base_channels=8, depth=depth)
        y = model(torch.randn(1, 1, 64, 64))
        assert y.shape == (1, 1, 64, 64)


def test_invalid_depth_raises():
    try:
        UNet(depth=0)
    except ValueError:
        return
    raise AssertionError("expected ValueError for depth=0")
