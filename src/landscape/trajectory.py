"""Parameter snapshots along a training run."""

import numpy as np
import torch
from torch import nn

from .evaluate import flatten


class Trajectory:
    """Record parameters in model.parameters() order, including frozen weights.

    Tied parameters occur once; buffers are excluded. Missing losses are NaN.
    An empty recorder has shape (0, 0); recording a parameterless model adds
    a row with zero columns. Returned arrays are independent copies.
    """

    def __init__(self):
        self._snapshots: list[np.ndarray] = []
        self._losses: list[float] = []

    def record(self, model: nn.Module, loss: float | None = None) -> None:
        params = list(model.parameters())
        if any(p.is_complex() for p in params):
            raise ValueError("trajectory parameters must be real")
        weights = (
            flatten([p.to(device="cpu", dtype=torch.float32) for p in params]).numpy()
            if params else np.empty(0, dtype=np.float32)
        )
        if self._snapshots and weights.size != self._snapshots[0].size:
            raise ValueError("parameter count changed during the trajectory")
        value = np.nan if loss is None else float(loss)
        self._snapshots.append(weights)
        self._losses.append(value)

    def array(self) -> np.ndarray:
        if not self._snapshots:
            return np.empty((0, 0), dtype=np.float32)
        return np.stack(self._snapshots)

    @property
    def losses(self) -> np.ndarray:
        return np.array(self._losses, dtype=float)

    def save(self, path) -> None:
        # Opening explicitly preserves the requested path, even without .npz.
        with open(path, "wb") as archive:
            np.savez_compressed(archive, weights=self.array(), losses=self.losses)

    @classmethod
    def load(cls, path) -> "Trajectory":
        with np.load(path, allow_pickle=False) as archive:
            if not {"weights", "losses"}.issubset(archive.files):
                raise ValueError("trajectory archive must contain weights and losses")
            weights, losses = archive["weights"], archive["losses"]
        if weights.ndim != 2 or weights.dtype.kind != "f":
            raise ValueError("trajectory weights must be a 2D floating-point array")
        if losses.shape != (len(weights),) or losses.dtype.kind != "f":
            raise ValueError("trajectory losses must be a floating-point array with one entry per step")
        if len(weights) == 0 and weights.shape[1] != 0:
            raise ValueError("an empty trajectory must have shape (0, 0)")
        trajectory = cls()
        trajectory._snapshots = [row.astype(np.float32, copy=True) for row in weights]
        trajectory._losses = losses.tolist()
        return trajectory


def pca_directions(
    trajectory: Trajectory, k: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (directions, singular_values, explained_ratios) around the final point.

    CPU float64 directions have shape (k, n_weights) and unit flat norm;
    singular values and ratios have shape (k,). Ratios divide squared singular
    values by the total squared singular values of all components: this measures
    final-centred energy, not variance about the mean. A stationary path has zero
    ratios. Zero singular values have arbitrary orthonormal directions; repeated
    singular values determine a subspace rather than unique directions.
    Each direction's largest-magnitude entry is positive.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    weights = torch.as_tensor(trajectory.array(), dtype=torch.float64)
    if weights.shape[0] == 0 or weights.shape[1] == 0:
        raise ValueError("PCA requires at least one snapshot with parameters")
    if not torch.isfinite(weights).all():
        raise ValueError("trajectory parameters must be finite")
    if k > min(weights.shape):
        raise ValueError("k cannot exceed the smaller of snapshot and parameter counts")

    _, singular_values, directions = torch.linalg.svd(
        weights - weights[-1], full_matrices=False,
    )
    energy = singular_values.square()
    total = energy.sum()
    ratios = energy / total if total > 0 else torch.zeros_like(energy)
    directions = directions[:k].clone()
    pivots = directions.abs().argmax(dim=1, keepdim=True)
    directions *= directions.gather(1, pivots).sign()
    return directions, singular_values[:k], ratios[:k]


def project(trajectory: Trajectory, directions: torch.Tensor) -> torch.Tensor:
    """Return CPU float64 coordinates (steps, k), centred on the final snapshot.

    Directions are orthonormal rows (k, n_weights), as returned by
    pca_directions. Each has unit flat norm, so coordinates are weight-space
    distances in the same units as plane_slice's alpha and beta when using
    these directions unchanged. Coordinates @ directions reconstructs the
    in-plane part of each delta from the final snapshot.
    """
    weights = torch.as_tensor(trajectory.array(), dtype=torch.float64)
    if weights.shape[0] == 0 or weights.shape[1] == 0:
        raise ValueError("projection requires at least one snapshot with parameters")
    if not torch.isfinite(weights).all():
        raise ValueError("trajectory parameters must be finite")
    basis = torch.as_tensor(directions)
    if basis.is_complex():
        raise ValueError("directions must be real")
    if (basis.ndim != 2 or not 1 <= basis.shape[0] <= weights.shape[1]
            or basis.shape[1] != weights.shape[1]):
        raise ValueError("directions must have shape (k, n_weights), with 1 <= k <= n_weights")
    basis = basis.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(basis).all():
        raise ValueError("directions must be finite")
    if not torch.allclose(basis @ basis.T, torch.eye(len(basis), dtype=torch.float64),
                          rtol=1e-6, atol=1e-6):
        raise ValueError("directions must be orthonormal with unit flat norm")
    return (weights - weights[-1]) @ basis.T
