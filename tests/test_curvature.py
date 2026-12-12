import pytest
import torch
from torch import nn
from torch.func import functional_call

from landscape import hvp
from landscape.evaluate import flatten


def test_hvp_matches_dense_hessian_for_three_layer_model():
    torch.manual_seed(21)
    model = nn.Sequential(nn.Linear(2, 2), nn.Tanh(), nn.Linear(2, 2),
                          nn.Tanh(), nn.Linear(2, 1)).double()
    model[0].weight.requires_grad_(False)
    x, y = torch.randn(5, 2, dtype=torch.double), torch.randn(5, 1, dtype=torch.double)
    named = list(model.named_parameters())
    theta = flatten(list(model.parameters()))
    vector = torch.randn_like(theta)

    def loss_at(weights):
        pieces = weights.split([p.numel() for _, p in named])
        params = {name: piece.view_as(p) for (name, p), piece in zip(named, pieces)}
        return nn.functional.mse_loss(functional_call(model, params, (x,)), y)

    dense = torch.autograd.functional.hessian(loss_at, theta)
    with torch.no_grad():
        actual = hvp(model, nn.MSELoss(), [(x[:2], y[:2]), (x[2:], y[2:])], vector)
    torch.testing.assert_close(actual, dense @ vector)
    assert not actual.requires_grad
    assert not model[0].weight.requires_grad


def test_least_squares_hessian_and_batch_weighting():
    model = nn.Linear(2, 1, bias=False).double()
    x = torch.tensor([[1., 2.], [-1., 3.], [2., 0.]], dtype=torch.double)
    y = torch.zeros(3, 1, dtype=torch.double)
    vector = torch.tensor([2., -3.], dtype=torch.double)
    # Normalize the design so mean squared error has Hessian 2 X.T X.
    inputs = x * len(x) ** 0.5
    expected = 2 * x.T @ x @ vector
    for size in (1, 2, 3):
        batches = ((inputs[i:i + size], y[i:i + size]) for i in range(0, 3, size))
        torch.testing.assert_close(hvp(model, nn.MSELoss(), batches, vector), expected)


@pytest.mark.parametrize("fail", [False, True])
def test_hvp_preserves_state_and_uses_eval_mode(fail):
    model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2), nn.Dropout(), nn.Linear(2, 1))
    model[0].eval()
    params = list(model.parameters())
    for p in params:
        p.grad = torch.ones_like(p)
    modes = [m.training for m in model.modules()]
    state = {name: t.clone() for name, t in model.state_dict().items()}
    grads = [p.grad for p in params]
    def update_buffer(module, args):
        module.running_mean.add_(1)

    model[1].register_forward_pre_hook(update_buffer)

    def loss_fn(output, target):
        assert not any(m.training for m in model.modules())
        if fail:
            raise RuntimeError("loss failed")
        return (output - target).square().mean()

    x, y = torch.ones(3, 2), torch.zeros(3, 1)
    if fail:
        with pytest.raises(RuntimeError, match="loss failed"):
            hvp(model, loss_fn, [(x, y)], torch.ones_like(flatten(params)))
    else:
        hvp(model, loss_fn, [(x, y)], torch.ones_like(flatten(params)))
    assert [m.training for m in model.modules()] == modes
    for name, t in model.state_dict().items():
        torch.testing.assert_close(t, state[name], rtol=0, atol=0)
    for p, original, grad in zip(model.parameters(), params, grads):
        assert p is original and p.grad is grad
        torch.testing.assert_close(p.grad, torch.ones_like(p))


@pytest.mark.parametrize("constant", [False, True])
def test_zero_curvature_and_unused_parameters(constant):
    model = nn.Linear(2, 1, bias=False)
    model.register_parameter("unused", nn.Parameter(torch.ones(1)))
    x = torch.ones(2, 2)
    loss_fn = (lambda output, target: output.new_tensor(3.)) if constant else (
        lambda output, target: output.mean())
    vector = torch.ones_like(flatten(list(model.parameters())))
    torch.testing.assert_close(hvp(model, loss_fn, [(x, x)], vector), torch.zeros_like(vector))


@pytest.mark.parametrize("vector", [torch.ones(1), torch.ones(1, 2),
                                    torch.ones(2, dtype=torch.double),
                                    torch.tensor([float("nan"), 1.])])
def test_invalid_vectors(vector):
    with pytest.raises(ValueError, match="vector"):
        hvp(nn.Linear(2, 1, bias=False), nn.MSELoss(), [(torch.ones(1, 2), torch.ones(1, 1))],
            vector)
