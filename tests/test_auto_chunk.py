import numpy as np
import pytest
import torch
from torch import nn

from landscape import accuracy, auto_chunk, plane_slice, random_direction


def batches():
    x = torch.arange(18, dtype=torch.float32).reshape(6, 3) / 18
    return [(x[:2], torch.zeros(2, dtype=torch.long)),
            (x[2:], torch.ones(4, dtype=torch.long))]


def test_smaller_budget_gives_smaller_chunk():
    model = nn.Linear(3, 2)
    assert 1 < auto_chunk(model, batches(), 0.01) < auto_chunk(model, batches(), 0.1)
    assert auto_chunk(model, batches(), 1e-9) == 1


def test_probe_accounts_for_activations_and_largest_batch():
    class Expand(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(()))
            self.width = width

        def forward(self, x):
            return (x * self.weight).repeat(1, self.width)

    small, large = Expand(1), Expand(100)
    assert auto_chunk(large, batches(), 1) < auto_chunk(small, batches(), 1)
    assert auto_chunk(small, batches(), 1) == auto_chunk(small, batches()[::-1], 1)
    assert auto_chunk(small, batches(), 1) < auto_chunk(small, batches()[:1], 1)


@pytest.mark.parametrize("budget", [0, -1, float("inf"), float("nan"), True])
def test_invalid_budget(budget):
    with pytest.raises(ValueError, match="budget_mb"):
        auto_chunk(nn.Linear(3, 2), batches(), budget)


@pytest.mark.parametrize("data, message", [([], "at least one example"),
    ([(torch.empty(0, 3), torch.empty(0))], "at least one example"),
    ([(torch.ones(2, 3), torch.ones(1))], "same batch length")])
def test_invalid_batches(data, message):
    with pytest.raises(ValueError, match=message):
        auto_chunk(nn.Linear(3, 2), data, 1)


@pytest.mark.parametrize("fail", [False, True])
def test_probe_restores_state_and_removes_hooks(fail):
    class Mutating(nn.Linear):
        def __init__(self):
            super().__init__(3, 2)
            self.register_buffer("count", torch.zeros(()))

        def forward(self, x):
            assert not self.training
            self.count.add_(1)
            self.weight.add_(1)
            if fail:
                raise RuntimeError("probe failed")
            return super().forward(x)

    model = nn.Sequential(Mutating(), nn.Dropout())
    model[1].eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    if fail:
        with pytest.raises(RuntimeError, match="probe failed"):
            auto_chunk(model, batches(), 1)
    else:
        auto_chunk(model, batches(), 1)
    assert [m.training for m in model.modules()] == [True, True, False]
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert all(not m._forward_hooks for m in model.modules())


@pytest.mark.parametrize("vectorize", [False, True])
@pytest.mark.parametrize("budget", [1e-9, 1])
def test_auto_grid_matches_explicit_chunks(vectorize, budget):
    model = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4), nn.ReLU(), nn.Linear(4, 2))
    directions = [random_direction(model, seed=i) for i in range(2)]
    kwargs = dict(steps=(3, 4), metric_fn=accuracy, vectorize=vectorize)
    expected = plane_slice(model, nn.CrossEntropyLoss(), batches(), *directions, chunk=2, **kwargs)
    actual = plane_slice(model, nn.CrossEntropyLoss(), iter(batches()), *directions,
                         chunk="auto", budget_mb=budget, **kwargs)
    np.testing.assert_allclose(actual.losses, expected.losses, rtol=1e-5)
    np.testing.assert_allclose(actual.metric, expected.metric)
    np.testing.assert_array_equal(actual.alphas, expected.alphas)
    np.testing.assert_array_equal(actual.betas, expected.betas)
