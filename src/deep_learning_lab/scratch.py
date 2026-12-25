"""A two-layer network in float64 NumPy. No autograd in this module."""

import numpy as np


def initialize(inputs: int, hidden: int, classes: int, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(size=(inputs, hidden)) / np.sqrt(inputs),
        "b1": np.zeros(hidden),
        "W2": rng.normal(size=(hidden, classes)) / np.sqrt(hidden),
        "b2": np.zeros(classes),
    }


def logits(params, x):
    h = np.tanh(x @ params["W1"] + params["b1"])
    return h, h @ params["W2"] + params["b2"]


def loss_and_grad(params, x, y):
    """Stable softmax cross-entropy and exact gradients for all four arrays."""
    h, z = logits(params, x)
    shifted = z - z.max(axis=1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    rows = np.arange(len(x))
    loss = -logp[rows, y].mean()
    dz = np.exp(logp)
    dz[rows, y] -= 1
    dz /= len(x)
    dh = (dz @ params["W2"].T) * (1 - h**2)
    grads = {
        "W1": x.T @ dh,
        "b1": dh.sum(axis=0),
        "W2": h.T @ dz,
        "b2": dz.sum(axis=0),
    }
    return float(loss), grads


def finite_differences(params, x, y, epsilon=1e-5):
    """Slow central differences for tiny models. Always leave input arrays intact."""
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    working = {key: value.copy() for key, value in params.items()}
    result = {}
    for name, array in working.items():
        grad = np.empty_like(array)
        for index in np.ndindex(array.shape):
            original = array[index]
            array[index] = original + epsilon
            plus = loss_and_grad(working, x, y)[0]
            array[index] = original - epsilon
            minus = loss_and_grad(working, x, y)[0]
            array[index] = original
            grad[index] = (plus - minus) / (2 * epsilon)
        result[name] = grad
    return result
