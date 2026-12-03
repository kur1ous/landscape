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
