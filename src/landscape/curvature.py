"""Curvature of the dataset mean loss in flat parameter space."""

import torch
from torch import nn
from torch.func import functional_call

from .evaluate import Evaluator, LossFn


def hvp(model: nn.Module, loss_fn: LossFn, batches, vector: torch.Tensor) -> torch.Tensor:
    """Return H @ vector by double backprop, without forming the Hessian.

    The flat vector follows model.parameters(), including frozen parameters
    and counting tied weights once. Loss functions must return a scalar batch
    mean; batches are weighted by example count, as in Evaluator. The result
    is detached, on the model's device and with its parameter dtype.

    Evaluation uses cloned parameters and buffers in eval mode; original
    weights, buffers, gradients, requires_grad flags and module modes survive
    both successful calls and exceptions.
    """
    if not list(model.parameters()):
        raise ValueError("hvp needs a model with parameters")
    ev = Evaluator(model, loss_fn, batches)
    if vector.ndim != 1 or vector.numel() != ev.theta0.numel():
        raise ValueError(f"vector must be flat with {ev.theta0.numel()} weights")
    if vector.dtype != ev.theta0.dtype or not torch.isfinite(vector).all():
        raise ValueError("vector must have the parameter dtype and finite values")
    vector = vector.detach().to(ev.device)
    params = {name: p.detach().clone().requires_grad_(True)
              for name, p in model.named_parameters()}
    values = tuple(params.values())
    parts = vector.split([p.numel() for p in values])
    result = torch.zeros_like(vector)
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.enable_grad():
            for x, y in ev.batches:
                buffers = {name: b.detach().clone() for name, b in model.named_buffers()}
                output = functional_call(model, (params, buffers), (x,))
                loss = loss_fn(output, y)
                if loss.ndim != 0:
                    raise ValueError("loss_fn must return a scalar batch mean")
                if not loss.requires_grad:
                    continue
                grads = torch.autograd.grad(loss, values, create_graph=True, allow_unused=True)
                terms = [(g.reshape(-1) * v).sum() for g, v in zip(grads, parts)
                         if g is not None and g.requires_grad]
                if not terms:
                    continue
                products = torch.autograd.grad(sum(terms), values, allow_unused=True)
                flat = torch.cat([(torch.zeros_like(p) if h is None else h).reshape(-1)
                                  for p, h in zip(values, products)])
                result += flat.detach() * (len(y) / ev.n)
    finally:
        for module, training in modes:
            module.training = training
    return result
