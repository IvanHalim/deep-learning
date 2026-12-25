import numpy as np
import torch
from torch.nn import functional as F

from deep_learning_lab.scratch import finite_differences, initialize, loss_and_grad


def test_every_derivative_matches_autograd_and_finite_differences():
    params = initialize(3, 4, 3)
    backup = {k: v.copy() for k, v in params.items()}
    x = np.random.default_rng(7).normal(size=(7, 3))
    y = np.array([2, 1, 1, 0, 1, 0, 2])
    loss, grad = loss_and_grad(params, x, y)
    approximate = finite_differences(params, x, y)
    p = {k: torch.tensor(v, requires_grad=True) for k, v in params.items()}
    h = torch.tanh(torch.tensor(x) @ p["W1"] + p["b1"])
    objective = F.cross_entropy(h @ p["W2"] + p["b2"], torch.tensor(y, dtype=torch.long))
    objective.backward()
    np.testing.assert_allclose(loss, objective.item(), atol=1e-12)
    for key in params:
        np.testing.assert_array_equal(params[key], backup[key])
        np.testing.assert_allclose(grad[key], approximate[key], atol=1e-8)
        np.testing.assert_allclose(grad[key], p[key].grad.numpy(), atol=1e-12)


def test_cross_entropy_is_stable_for_extreme_logits():
    params = initialize(1, 1, 2)
    params["b2"][:] = [10000, -10000]
    loss, grads = loss_and_grad(params, np.zeros((2, 1)), np.array([0, 1]))
    assert np.isfinite(loss)
    np.testing.assert_allclose(grads["b2"], [0.5, -0.5])
