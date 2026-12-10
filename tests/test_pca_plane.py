import numpy as np
import pytest
import torch
from torch import nn

from landscape import Trajectory, pca_directions, pca_plane, project


class BufferedTiedLinear(nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2, dtype=dtype))
        self.tied = self.weight
        self.bias = nn.Parameter(torch.tensor(2., dtype=dtype), requires_grad=False)
        self.register_buffer("offset", torch.tensor(3., dtype=dtype))
        self.dropout = nn.Dropout()
        self.dropout.eval()

    def forward(self, x):
        return self.dropout(x @ ((self.weight + self.tied) / 2) + self.bias + self.offset)


def record_path(model, rows):
    trajectory = Trajectory()
    for row in rows:
        with torch.no_grad():
            model.weight.copy_(torch.tensor(row))
        trajectory.record(model)
    return trajectory


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("margin", [0., 0.15])
def test_pca_plane_bounds_and_final_center_preserve_model(dtype, margin):
    model = BufferedTiedLinear(dtype)
    trajectory = record_path(model, [[7., -2.], [-5., -2.], [1., 1.], [1., -5.], [1., -2.]])
    with torch.no_grad():
        model.weight.add_(10)
        model.bias.add_(10)
    saved = {name: value.clone() for name, value in model.state_dict().items()}
    snapshots = trajectory.array()
    loader = [(torch.eye(2, dtype=dtype), torch.tensor([6., 3.], dtype=dtype))]
    surface = pca_plane(model, nn.MSELoss(), iter(loader), trajectory, margin=margin, steps=5)
    basis, _, _ = pca_directions(trajectory)
    coords = project(trajectory, basis).numpy()
    for axis, points in zip((surface.alphas, surface.betas), coords.T):
        assert np.all(points >= axis[0]) and np.all(points <= axis[-1])
        width = np.ptp(points)
        np.testing.assert_allclose(axis[[0, -1]], [points.min() - margin * width,
                                                 points.max() + margin * width])
    # Unit PCA directions preserve the isotropic quadratic bowl around final weights.
    expected = (surface.alphas[None, :]**2 + surface.betas[:, None]**2) / 2
    np.testing.assert_allclose(surface.losses, expected, rtol=1e-6, atol=1e-6)
    assert surface.losses[2, 2] == 0
    assert model.training and not model.dropout.training
    assert model.weight is model.tied and not model.bias.requires_grad
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, saved[name], rtol=0, atol=0)
    np.testing.assert_array_equal(trajectory.array(), snapshots)


@pytest.mark.parametrize("rows", [[[1., 2.], [1., 2.]], [[3., 2.], [1., 2.]]])
def test_pca_plane_degenerate_path_has_nonzero_axis_width(rows):
    model = BufferedTiedLinear(torch.float32)
    trajectory = record_path(model, rows)
    loader = [(torch.eye(2), torch.tensor([6., 7.]))]
    surface = pca_plane(model, nn.MSELoss(), loader, trajectory, steps=3)
    np.testing.assert_allclose(surface.betas, [-0.65, 0., 0.65])
    assert np.all(np.diff(surface.alphas) > 0)
    assert np.isfinite(surface.losses).all()


@pytest.mark.parametrize("kwargs, message", [
    ({"margin": -0.1}, "margin"), ({"margin": float("nan")}, "margin"),
    ({"margin": float("inf")}, "margin"), ({"margin": True}, "margin"),
    ({"margin": 1e308}, "axis bounds"),
    ({"steps": 1}, "steps"), ({"steps": 2.5}, "steps"), ({"steps": True}, "steps"),
])
def test_pca_plane_rejects_invalid_options_before_reading_loader(kwargs, message):
    model = BufferedTiedLinear(torch.float32)
    trajectory = record_path(model, [[3., 2.], [1., 2.]])
    with pytest.raises(ValueError, match=message):
        pca_plane(model, nn.MSELoss(), None, trajectory, **kwargs)


@pytest.mark.parametrize("invalid", ["count", "single", "empty", "nonfinite", "complex"])
def test_pca_plane_rejects_incompatible_trajectory_before_reading_loader(invalid):
    model = BufferedTiedLinear(torch.float32)
    trajectory = record_path(model, [[3., 2.], [1., 2.]])
    message = "parameter count"
    if invalid == "count":
        model = nn.Linear(4, 1)
    elif invalid == "single":
        trajectory = record_path(model, [[1., 2.]])
        message = "snapshot and parameter counts"
    elif invalid == "empty":
        trajectory, message = Trajectory(), "snapshot with parameters"
    elif invalid == "nonfinite":
        trajectory = record_path(model, [[float("nan"), 2.], [1., 2.]])
        message = "finite"
    elif invalid == "complex":
        model.weight = nn.Parameter(model.weight.to(torch.complex64))
        model.tied = model.weight
        message = "real model parameters"
    with pytest.raises(ValueError, match=message):
        pca_plane(model, nn.MSELoss(), None, trajectory)
