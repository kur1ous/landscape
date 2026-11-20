"""One-dimensional slices: along a direction, or between two checkpoints."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .directions import check_direction, random_direction
from .evaluate import Evaluator, LossFn, flatten


@dataclass
class Curve:
    alphas: np.ndarray
    losses: np.ndarray
    marks: tuple[float, ...] = (0.0,)  # alphas that correspond to real weights
    mark_labels: tuple[str, ...] = ()
    xlabel: str = "α"
    metric: np.ndarray | None = None


def _alphas(span: tuple[float, float], steps: int) -> np.ndarray:
    if steps < 2:
        raise ValueError("steps must be at least 2")
    return np.linspace(span[0], span[1], steps)


def _checkpoint_weights(model: nn.Module, state: Mapping[str, torch.Tensor], label: str) -> torch.Tensor:
    params = list(model.named_parameters())
    for name, param in params:
        if name not in state:
            raise ValueError(f"{label} checkpoint is missing parameter {name!r}")
        if state[name].shape != param.shape:
            raise ValueError(
                f"{label} checkpoint parameter {name!r} has shape "
                f"{tuple(state[name].shape)}; expected {tuple(param.shape)}"
            )
    return flatten([state[name] for name, _ in params])


def along_direction(
    model: nn.Module,
    loss_fn: LossFn,
    loader,
    direction,
    span: tuple[float, float] = (-1.0, 1.0),
    steps: int = 51,
    *,
    metric_fn: LossFn | None = None,
    center: Mapping[str, torch.Tensor] | None = None,
) -> Curve:
    """Loss of theta + alpha * direction.

    theta is taken from the `center` state dict, or the model's current weights
    when omitted. Only parameters are centered; buffers stay as in `model`.
    Neither the model nor the center state dict is modified.
    """
    check_direction(model, direction)
    theta = None if center is None else _checkpoint_weights(model, center, "center")
    ev = Evaluator(model, loss_fn, loader, metric_fn=metric_fn)
    theta = ev.theta0 if theta is None else theta.to(ev.theta0)
    alphas = _alphas(span, steps)
    d = flatten(direction).to(ev.device)
    thetas = theta[None, :] + torch.as_tensor(alphas, dtype=d.dtype, device=ev.device)[:, None] * d[None, :]
    losses, metric = ev.evaluate(thetas)
    return Curve(alphas, losses.numpy(), metric=None if metric is None else metric.numpy())


def along_random_directions(
    model: nn.Module,
    loss_fn: LossFn,
    loader,
    n: int,
    seed: int = 0,
    span: tuple[float, float] = (-1.0, 1.0),
    steps: int = 51,
    *,
    metric_fn: LossFn | None = None,
    center: Mapping[str, torch.Tensor] | None = None,
) -> list[Curve]:
    """Slices along filter-normalized directions seeded from seed to seed+n-1.

    Read the loader once so every direction sees the same batches.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")
    batches = list(loader)
    return [
        along_direction(
            model, loss_fn, batches, random_direction(model, seed=seed + i),
            span=span, steps=steps, metric_fn=metric_fn, center=center,
        )
        for i in range(n)
    ]


def between_checkpoints(
    model: nn.Module,
    loss_fn: LossFn,
    loader,
    start: Mapping[str, torch.Tensor],
    end: Mapping[str, torch.Tensor],
    span: tuple[float, float] = (0.0, 1.0),
    steps: int = 51,
    *,
    metric_fn: LossFn | None = None,
) -> Curve:
    """Loss of (1 - alpha) * start + alpha * end for two state dicts.

    Only parameters are interpolated. Buffers (BatchNorm running statistics)
    stay as they are in `model`, so load the checkpoint you want them from
    before calling.
    """
    a = _checkpoint_weights(model, start, "start")
    b = _checkpoint_weights(model, end, "end")
    ev = Evaluator(model, loss_fn, loader, metric_fn=metric_fn)
    a, b = a.to(ev.device), b.to(ev.device)
    alphas = torch.as_tensor(_alphas(span, steps), dtype=a.dtype)[:, None]
    thetas = (1 - alphas) * a[None, :] + alphas * b[None, :]
    losses, metric = ev.evaluate(thetas)
    return Curve(
        alphas.squeeze(1).numpy(),
        losses.numpy(),
        marks=(0.0, 1.0),
        mark_labels=("start", "end"),
        xlabel="interpolation coefficient α",
        metric=None if metric is None else metric.numpy(),
    )
