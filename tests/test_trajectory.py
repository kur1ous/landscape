import numpy as np
import pytest
import torch
from torch import nn

from landscape import Trajectory, pca_directions, project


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


def trajectory_from_rows(rows):
    model = nn.Module()
    trajectory = Trajectory()
    for row in rows:
        model.weight = nn.Parameter(torch.as_tensor(row, dtype=torch.float32).clone())
        trajectory.record(model)
    return trajectory


def test_pca_recovers_known_plane_with_unit_directions_and_fixed_signs():
    basis = torch.tensor([[1., 2., 2.], [2., 1., -2.]], dtype=torch.float64) / 3
    coordinates = torch.tensor([[6., 0.], [-6., 0.], [0., 3.], [0., -3.], [0., 0.]],
                               dtype=torch.float64)
    rows = coordinates @ basis + torch.tensor([3., -5., 7.])
    trajectory = trajectory_from_rows(rows)
    before = trajectory.array()
    directions, singular, ratios = pca_directions(trajectory)

    assert directions.shape == (2, 3)
    assert directions.dtype == torch.float64
    torch.testing.assert_close(directions @ directions.T, torch.eye(2, dtype=torch.float64))
    torch.testing.assert_close(directions.T @ directions, basis.T @ basis)
    torch.testing.assert_close(singular, torch.tensor([72., 18.], dtype=torch.float64).sqrt())
    torch.testing.assert_close(ratios, torch.tensor([.8, .2], dtype=torch.float64))
    pivots = directions.abs().argmax(dim=1, keepdim=True)
    assert (directions.gather(1, pivots) > 0).all()
    np.testing.assert_array_equal(trajectory.array(), before)
    torch.testing.assert_close(pca_directions(trajectory)[0], directions, rtol=0, atol=0)


def test_pca_centres_on_final_point_and_retains_total_energy_denominator():
    trajectory = trajectory_from_rows([[13., 20.], [10., 22.], [10., 20.]])
    directions, singular, ratios = pca_directions(trajectory, k=1)
    torch.testing.assert_close(directions, torch.tensor([[1., 0.]], dtype=torch.float64))
    torch.testing.assert_close(singular, torch.tensor([3.], dtype=torch.float64))
    torch.testing.assert_close(ratios, torch.tensor([9 / 13], dtype=torch.float64))


@pytest.mark.parametrize("rows, k", [([[2., 3.]], 1), ([[2., 3.]] * 3, 2)])
def test_pca_stationary_path_has_zero_energy_and_unit_directions(rows, k):
    directions, singular, ratios = pca_directions(trajectory_from_rows(rows), k=k)
    torch.testing.assert_close(directions @ directions.T, torch.eye(k, dtype=torch.float64))
    assert torch.count_nonzero(singular) == 0
    assert torch.count_nonzero(ratios) == 0


def test_pca_handles_rank_deficient_path_and_large_finite_weights():
    trajectory = trajectory_from_rows([[-3e38, 0.], [0., 0.], [3e38, 0.]])
    directions, singular, ratios = pca_directions(trajectory)
    assert torch.isfinite(singular).all()
    assert singular[0] > torch.finfo(torch.float32).max
    torch.testing.assert_close(directions @ directions.T, torch.eye(2, dtype=torch.float64))
    torch.testing.assert_close(ratios, torch.tensor([1., 0.], dtype=torch.float64))


@pytest.mark.parametrize("k", [0, -1, True, 1.5, "2", None])
def test_pca_rejects_invalid_k(k):
    with pytest.raises(ValueError, match="positive integer"):
        pca_directions(trajectory_from_rows([[1., 2.], [2., 3.]]), k=k)


@pytest.mark.parametrize("rows", [[], [[]]])
def test_pca_rejects_empty_or_parameterless_trajectory(rows):
    with pytest.raises(ValueError, match="snapshot with parameters"):
        pca_directions(trajectory_from_rows(rows))


@pytest.mark.parametrize("rows, k", [([[1., 2.]], 2), ([[1.], [2.], [3.]], 2)])
def test_pca_rejects_too_many_components(rows, k):
    with pytest.raises(ValueError, match="snapshot and parameter counts"):
        pca_directions(trajectory_from_rows(rows), k=k)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_pca_rejects_nonfinite_parameters(value):
    with pytest.raises(ValueError, match="parameters must be finite"):
        pca_directions(trajectory_from_rows([[value], [1.]]), k=1)


def test_project_reconstructs_in_plane_deltas_and_centres_final_point():
    trajectory = trajectory_from_rows([
        [13., 20., 30.], [10., 22., 30.], [10., 20., 31.], [10., 20., 30.],
    ])
    before = trajectory.array()
    directions, _, _ = pca_directions(trajectory)
    basis_before = directions.clone()
    coords = project(trajectory, directions)

    assert coords.shape == (4, 2)
    assert coords.dtype == torch.float64 and coords.device.type == "cpu"
    torch.testing.assert_close(coords[-1], torch.zeros(2, dtype=torch.float64))
    reconstructed = coords @ directions
    torch.testing.assert_close(reconstructed, torch.tensor([
        [3., 0., 0.], [0., 2., 0.], [0., 0., 0.], [0., 0., 0.],
    ], dtype=torch.float64))
    weights = torch.as_tensor(before, dtype=torch.float64)
    residual = weights - weights[-1] - reconstructed
    torch.testing.assert_close(residual @ directions.T, torch.zeros_like(coords))
    np.testing.assert_array_equal(trajectory.array(), before)
    torch.testing.assert_close(directions, basis_before)


def test_project_rotated_basis_preserves_coordinate_units():
    basis = torch.tensor([[1., 2., 2.], [2., 1., -2.]], dtype=torch.float64) / 3
    expected = torch.tensor([[6., -3.], [-3., 6.], [0., 0.]], dtype=torch.float64)
    trajectory = trajectory_from_rows(expected @ basis + torch.tensor([10., 20., 30.]))
    torch.testing.assert_close(project(trajectory, basis), expected)
    torch.testing.assert_close(project(trajectory, basis[:1].float()), expected[:, :1])


def test_project_stationary_trajectory():
    trajectory = trajectory_from_rows([[2., 3.]])
    basis, _, _ = pca_directions(trajectory, k=1)
    torch.testing.assert_close(project(trajectory, basis), torch.zeros((1, 1), dtype=torch.float64))


@pytest.mark.parametrize("rows", [[], [[]]])
def test_project_rejects_empty_or_parameterless_trajectory(rows):
    with pytest.raises(ValueError, match="snapshot with parameters"):
        project(trajectory_from_rows(rows), torch.eye(2))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_project_rejects_nonfinite_parameters(value):
    with pytest.raises(ValueError, match="parameters must be finite"):
        project(trajectory_from_rows([[value, 1.]]), torch.eye(2))


@pytest.mark.parametrize("basis, message", [
    (torch.ones(2), "shape"),
    (torch.ones(1, 3), "shape"),
    (torch.empty(0, 2), "shape"),
    (torch.ones(3, 2), "shape"),
    (torch.eye(2, dtype=torch.complex64), "real"),
    (torch.tensor([[float("nan"), 0.]]), "finite"),
    (torch.tensor([[float("inf"), 0.]]), "finite"),
    (torch.tensor([[2., 0.]]), "orthonormal"),
    (torch.zeros(1, 2), "orthonormal"),
    (torch.tensor([[1., 0.], [1., 0.]]), "orthonormal"),
])
def test_project_rejects_invalid_directions(basis, message):
    with pytest.raises(ValueError, match=message):
        project(trajectory_from_rows([[1., 2.]]), basis)
