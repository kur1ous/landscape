"""Loss increases over random filter-normalized directions."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from ._progress import Progress, progress_callback
from .directions import random_direction
from .evaluate import Evaluator, LossFn, flatten


@dataclass
class RadialProfile:
    radii: np.ndarray
    mean: np.ndarray
    std: np.ndarray


def radial_profile(
    model: nn.Module,
    loss_fn: LossFn,
    loader,
    radii,
    n_directions: int,
    seed: int = 0,
    *,
    progress: Progress = False,
) -> RadialProfile:
    """Mean and population std of L(theta + r*d) - L(theta) at each radius.

    Reuse directions seeded from seed to seed+n_directions-1 at every radius.
    Radii are nonnegative relative filter scales, not Euclidean distances;
    biases and BatchNorm parameters receive no perturbation. The population
    std is zero with one direction. Cache the loader once and evaluate all
    directions together per radius through Evaluator's vmap/fallback path.

    `progress(done, total)` receives completed radii after each radius; the
    baseline evaluation is excluded. Set `progress=True` for a rewriting
    stderr counter, silent outside a TTY.
    """
    if isinstance(n_directions, bool) or not isinstance(n_directions, int) or n_directions <= 0:
        raise ValueError("n_directions must be a positive integer")
    radii = np.array(radii, dtype=float, copy=True)
    if radii.ndim != 1 or not radii.size or not np.isfinite(radii).all() or (radii < 0).any():
        raise ValueError("radii must be a nonempty 1D sequence of finite nonnegative values")
    report = progress_callback(progress)
    ev = Evaluator(model, loss_fn, loader)
    directions = torch.stack([
        flatten(random_direction(model, seed=seed + i)) for i in range(n_directions)
    ])
    baseline = ev.loss(ev.theta0)
    mean, std = np.empty(len(radii)), np.empty(len(radii))
    for i, radius in enumerate(radii):
        increases = ev.losses(ev.theta0[None, :] + float(radius) * directions).numpy() - baseline
        mean[i], std[i] = increases.mean(), increases.std()
        if report is not None:
            report(i + 1, len(radii))
    return RadialProfile(radii, mean, std)
