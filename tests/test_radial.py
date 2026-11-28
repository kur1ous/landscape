import copy

import numpy as np
import pytest
import torch
from torch import nn

from landscape import Evaluator, RadialProfile, radial_profile, random_direction


@pytest.mark.parametrize("offset", [0.0, 0.3])
def test_quadratic_profile_and_one_vectorized_call_per_radius(monkeypatch, offset):
    model = nn.Linear(2, 1, bias=False).double()
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, 2.0]]))
    x = torch.tensor([[2.0, 1.0], [0.0, 3.0], [1.0, -1.0]], dtype=torch.float64)
    target = model(x).detach() + offset
    radii, seed, n = np.array([0.0, 0.1, 0.4]), 11, 5
    directions = torch.stack([random_direction(model, seed=seed + i)[0].flatten() for i in range(n)])
    hessian = x.T @ x / len(x)
    curvature = torch.einsum("ni,ij,nj->n", directions, hessian, directions).numpy()
    gradient = -offset * x.mean(dim=0)
    slope = (directions @ gradient).numpy()
    expected = radii[:, None] * slope + 0.5 * radii[:, None] ** 2 * curvature
    calls = []
    original = Evaluator._evaluate_vmapped

    def record(self, thetas):
        calls.append(len(thetas))
        return original(self, thetas)

    monkeypatch.setattr(Evaluator, "_evaluate_vmapped", record)
    loss = lambda output, y: 0.5 * (output - y).square().mean() + 7.0
    result = radial_profile(model, loss, [(x[:1], target[:1]), (x[1:], target[1:])], radii, n, seed)
    assert isinstance(result, RadialProfile)
    np.testing.assert_array_equal(result.radii, radii)
    np.testing.assert_allclose(result.mean, expected.mean(axis=1), atol=1e-12)
    np.testing.assert_allclose(result.std, expected.std(axis=1), atol=1e-12)
    assert calls == [1] + [n] * len(radii)


def test_single_direction_reproducible_with_one_shot_loader_and_preserves_state():
    model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2), nn.Dropout(0.5))
    model[2].eval()
    model[0].weight.grad = torch.ones_like(model[0].weight)
    state, grad = copy.deepcopy(model.state_dict()), model[0].weight.grad.clone()
    modes = [m.training for m in model.modules()]
    batches = [(torch.ones(2, 2), torch.zeros(2, 2))]
    rng = torch.random.get_rng_state().clone()
    radii = [0.2, 0, 0.2]
    first = radial_profile(model, nn.MSELoss(), iter(batches), radii, 1, seed=7)
    second = radial_profile(model, nn.MSELoss(), batches, radii, 1, seed=7)
    np.testing.assert_array_equal(first.mean, second.mean)
    np.testing.assert_array_equal(first.std, np.zeros(3))
    assert first.mean[0] == first.mean[2] and first.mean[1] == 0
    assert [m.training for m in model.modules()] == modes
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert torch.equal(model[0].weight.grad, grad)
    for name, value in model.state_dict().items():
        assert torch.equal(value, state[name]), name


@pytest.mark.parametrize("radii", [[], 1.0, [[0.1]], [-0.1], [np.nan], [np.inf]])
def test_invalid_radii_before_reading_loader(radii):
    with pytest.raises(ValueError, match="radii"):
        radial_profile(nn.Linear(2, 1), nn.MSELoss(), None, radii, 2)


@pytest.mark.parametrize("n", [0, -1, True, 1.5])
def test_invalid_direction_count_before_reading_loader(n):
    with pytest.raises(ValueError, match="n_directions"):
        radial_profile(nn.Linear(2, 1), nn.MSELoss(), None, [0.1], n)
