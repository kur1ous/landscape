import copy

import numpy as np
import pytest
import torch
from torch import nn

from landscape import along_direction, plane_slice


class BufferedLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([4.0, 5.0]))
        self.bias = nn.Parameter(torch.tensor(6.0))
        self.register_buffer("offset", torch.tensor(3.0))

    def forward(self, x):
        return x @ self.weight + self.bias + self.offset


def slice_at(kind, model, loader, center):
    dx = [torch.tensor([2.0, 0.0]), torch.tensor(0.0)]
    kwargs = dict(center=center, steps=5, metric_fn=nn.MSELoss())
    if kind == "curve":
        return along_direction(model, nn.MSELoss(), loader, dx, **kwargs)
    dy = [torch.tensor([0.0, 3.0]), torch.tensor(0.0)]
    return plane_slice(model, nn.MSELoss(), loader, dx, dy, chunk=4,
                       vectorize=kind == "plane-vmap", **kwargs)


@pytest.mark.parametrize("kind", ["curve", "plane-vmap", "plane-loop"])
def test_center_moves_quadratic_minimum_without_changing_state(kind):
    model = BufferedLinear()
    before = copy.deepcopy(model.state_dict())
    # Reverse key order and use different buffer values to check parameter selection.
    center = {"offset": torch.tensor(-100.0), "bias": torch.tensor(-2.0),
              "weight": torch.tensor([1.0, 2.0], requires_grad=True)}
    saved_center = copy.deepcopy(center)
    loader = [(torch.eye(2), torch.tensor([2.0, 3.0]))]
    result = slice_at(kind, model, loader, center)
    expected = 2 * result.alphas**2
    if kind != "curve":
        expected = expected[None, :] + 4.5 * result.betas[:, None]**2
        assert np.unravel_index(result.losses.argmin(), result.losses.shape) == (2, 2)
        assert result.betas[2] == 0
    else:
        assert result.losses.argmin() == 2
    assert result.alphas[2] == 0
    np.testing.assert_allclose(result.losses, expected, atol=1e-6)
    np.testing.assert_allclose(result.metric, expected, atol=1e-6)
    assert all(m.training for m in model.modules())
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name]), name
    for name, value in center.items():
        assert torch.equal(value, saved_center[name]), name
    assert center["weight"].requires_grad and center["weight"].grad is None


@pytest.mark.parametrize("kind", ["curve", "plane-vmap", "plane-loop"])
@pytest.mark.parametrize("invalid", ["missing", "shape"])
def test_invalid_center_is_rejected_before_reading_loader(kind, invalid):
    model = BufferedLinear()
    center = copy.deepcopy(model.state_dict())
    if invalid == "missing":
        del center["weight"]
    else:
        center["weight"] = torch.zeros(1, 2)

    def unread_loader():
        raise AssertionError("invalid center consumed the loader")
        yield

    with pytest.raises(ValueError, match="center checkpoint.*'weight'"):
        slice_at(kind, model, unread_loader(), center)
