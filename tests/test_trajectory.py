import numpy as np
import pytest
import torch
from torch import nn

from landscape import Trajectory


def test_snapshots_copy_parameters_and_preserve_order():
    model = nn.Module()
    model.weight = nn.Parameter(torch.tensor([[1., 2.], [3., 4.]], dtype=torch.float64))
    model.tied = model.weight
    model.frozen = nn.Parameter(torch.tensor([5.]), requires_grad=False)
    model.register_buffer("buffer", torch.tensor([99.]))
    trajectory = Trajectory()
    trajectory.record(model, loss=torch.tensor(2., requires_grad=True).detach())
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(10)
    trajectory.record(model)

    expected = [[1, 2, 3, 4, 5], [11, 12, 13, 14, 15]]
    assert trajectory.array().dtype == np.float32
    np.testing.assert_array_equal(trajectory.array(), expected)
    np.testing.assert_equal(trajectory.losses, [2., np.nan])
    trajectory.array()[:] = 0
    trajectory.losses[:] = 0
    np.testing.assert_array_equal(trajectory.array(), expected)
    np.testing.assert_equal(trajectory.losses, [2., np.nan])
    assert model.weight.grad is None and model.training


@pytest.mark.parametrize("steps", [0, 2])
@pytest.mark.parametrize("parameterless", [False, True])
def test_save_load_and_resume(tmp_path, steps, parameterless):
    model = nn.Identity() if parameterless else nn.Linear(2, 1)
    trajectory = Trajectory()
    for step in range(steps):
        trajectory.record(model, loss=None if step == 0 else .25)
    path = tmp_path / "checkpoint"
    trajectory.save(path)
    restored = Trajectory.load(path)
    np.testing.assert_array_equal(restored.array(), trajectory.array())
    np.testing.assert_equal(restored.losses, trajectory.losses)
    assert restored.array().dtype == np.float32
    assert trajectory.array().shape == (steps, 0 if parameterless or not steps else 3)
    restored.record(model, loss=.125)
    assert restored.array().shape == (steps + 1, 0 if parameterless else 3)
    assert restored.losses[-1] == .125
    assert len(trajectory.losses) == steps


def test_record_rejects_changed_count_without_appending():
    trajectory = Trajectory()
    trajectory.record(nn.Linear(2, 1))
    before = trajectory.array()
    with pytest.raises(ValueError, match="parameter count changed"):
        trajectory.record(nn.Linear(3, 1), loss=1.)
    np.testing.assert_array_equal(trajectory.array(), before)
    assert len(trajectory.losses) == 1


@pytest.mark.parametrize("weights, losses, message", [
    (np.zeros(3), np.zeros(1), "2D"),
    (np.zeros((1, 2), dtype=int), np.zeros(1), "floating-point"),
    (np.zeros((2, 3)), np.zeros(1), "one entry per step"),
    (np.zeros((0, 3)), np.zeros(0), "empty trajectory"),
])
def test_load_rejects_invalid_arrays(tmp_path, weights, losses, message):
    path = tmp_path / "invalid.npz"
    np.savez(path, weights=weights, losses=losses)
    with pytest.raises(ValueError, match=message):
        Trajectory.load(path)


def test_load_rejects_missing_arrays_and_pickle(tmp_path):
    path = tmp_path / "invalid.npz"
    np.savez(path, weights=np.zeros((1, 2)))
    with pytest.raises(ValueError, match="weights and losses"):
        Trajectory.load(path)
    np.savez(path, weights=np.array([[object()]], dtype=object), losses=np.zeros(1))
    with pytest.raises(ValueError, match="allow_pickle=False"):
        Trajectory.load(path)
