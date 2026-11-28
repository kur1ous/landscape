"""Two-dimensional slices of the loss surface."""

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
import torch
from torch import nn

from ._progress import Progress, progress_callback
from .directions import check_direction
from .evaluate import Evaluator, LossFn, flatten
from .interpolate import _checkpoint_weights


def auto_chunk(model: nn.Module, batches, budget_mb: float = 256) -> int:
    """Estimate a vmap chunk for an additional working-memory budget in MiB.

    Probe the batch with the largest input in eval mode, counting module output
    bytes. Allow four copies of the parameters and twice the input/output bytes
    per point for temporaries. This is a heuristic, not an allocation limit:
    functional intermediates and backend workspaces cannot all be observed.
    Existing model/data memory is excluded; return at least one even if it
    exceeds the budget. The probe preserves parameters, buffers and mode flags.
    """
    if isinstance(budget_mb, bool) or not math.isfinite(budget_mb) or budget_mb <= 0:
        raise ValueError("budget_mb must be positive and finite")
    batches = list(batches)
    if any(len(x) != len(y) for x, y in batches):
        raise ValueError("inputs and targets must have the same batch length")
    batches = [(x, y) for x, y in batches if len(y)]
    if not batches:
        raise ValueError("batches must contain at least one example")

    def nbytes(value):
        if isinstance(value, torch.Tensor):
            return value.numel() * value.element_size()
        if isinstance(value, Mapping):
            return sum(nbytes(v) for v in value.values())
        if isinstance(value, (tuple, list)):
            return sum(nbytes(v) for v in value)
        return 0

    params = {name: p.detach().clone() for name, p in model.named_parameters()}
    buffers = {name: b.detach().clone() for name, b in model.named_buffers()}
    device = next(iter(params.values())).device if params else torch.device("cpu")
    x, y = max(batches, key=lambda batch: nbytes(batch[0]))
    activation_bytes = 0

    def count_output(module, args, output):
        nonlocal activation_bytes
        activation_bytes += nbytes(output)

    modes = [(module, module.training) for module in model.modules()]
    hooks = []
    try:
        for module, _ in modes:
            hooks.append(module.register_forward_hook(count_output))
        model.eval()
        with torch.no_grad():
            torch.func.functional_call(model, (params, buffers), (x.to(device),))
    finally:
        for hook in hooks:
            hook.remove()
        for module, training in modes:
            module.training = training
    per_point = 4 * nbytes(params) + 2 * (nbytes(x) + nbytes(y) + activation_bytes)
    return max(1, int(budget_mb * 1024**2 / max(1, per_point)))


@dataclass
class Surface:
    alphas: np.ndarray  # x axis, length nx
    betas: np.ndarray  # y axis, length ny
    losses: np.ndarray  # shape (ny, nx), losses[j, i] at (alphas[i], betas[j])
    metric: np.ndarray | None = None  # same shape as losses


def plane_slice(
    model: nn.Module,
    loss_fn: LossFn,
    loader,
    dx,
    dy,
    xspan: tuple[float, float] = (-1.0, 1.0),
    yspan: tuple[float, float] = (-1.0, 1.0),
    steps: int | tuple[int, int] = 41,
    chunk: int | Literal["auto"] = 64,
    vectorize: bool = True,
    *,
    metric_fn: LossFn | None = None,
    center: Mapping[str, torch.Tensor] | None = None,
    progress: Progress = False,
    budget_mb: float = 256,
) -> Surface:
    """Loss of theta + alpha * dx + beta * dy on a regular grid.

    theta is taken from the `center` state dict, or the model's current weights
    when omitted. Only parameters are centered; buffers stay as in `model`.
    Neither the model nor the center state dict is modified. Points are
    evaluated `chunk` at a time so the (points x n_weights) matrix never has
    to exist in full. `chunk` must be at least 1, or "auto" to estimate it
    with `auto_chunk` and `budget_mb` (MiB, default 256).

    `progress(done, total)` receives completed grid points after each chunk.
    Set `progress=True` for a rewriting stderr counter, silent outside a TTY.
    """
    nx, ny = (steps, steps) if isinstance(steps, int) else steps
    if min(nx, ny) < 2:
        raise ValueError("steps must be at least 2")
    if chunk != "auto" and (isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1):
        raise ValueError("chunk must be at least 1")
    report = progress_callback(progress)
    check_direction(model, dx)
    check_direction(model, dy)
    theta = None if center is None else _checkpoint_weights(model, center, "center")
    ev = Evaluator(model, loss_fn, loader, metric_fn=metric_fn)
    if chunk == "auto":
        chunk = min(nx * ny, auto_chunk(model, ev.batches, budget_mb))
    theta = ev.theta0 if theta is None else theta.to(ev.theta0)
    alphas = np.linspace(*xspan, nx)
    betas = np.linspace(*yspan, ny)
    a, b = np.meshgrid(alphas, betas)  # (ny, nx)
    a, b = a.ravel(), b.ravel()
    vx = flatten(dx).to(ev.device)
    vy = flatten(dy).to(ev.device)

    flat = np.empty(a.size)
    metric = None if metric_fn is None else np.empty(a.size)
    for start in range(0, a.size, chunk):
        sl = slice(start, start + chunk)
        ca = torch.as_tensor(a[sl], dtype=vx.dtype, device=ev.device)
        cb = torch.as_tensor(b[sl], dtype=vx.dtype, device=ev.device)
        thetas = theta[None, :] + ca[:, None] * vx[None, :] + cb[:, None] * vy[None, :]
        losses, values = ev.evaluate(thetas, vectorize=vectorize)
        flat[sl] = losses.numpy()
        if metric is not None:
            metric[sl] = values.numpy()
        if report is not None:
            report(min(start + chunk, a.size), a.size)
    return Surface(alphas, betas, flat.reshape(ny, nx),
                   None if metric is None else metric.reshape(ny, nx))
