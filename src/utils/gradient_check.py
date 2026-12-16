"""Check analytical gradients against centered finite differences."""

import numpy as np

from src.layers.linear import Linear
from src.training.backpropagation import loss_and_grads
from src.training.loss import cross_entropy


def _loss(net, X, y, reg):
    weights = [l.W for l in net.layers if isinstance(l, Linear)]
    return cross_entropy(net.forward(X), y, weights, reg)[0]


def grad_check(net, X, y, reg=0.01, eps=1e-5):
    """Return the max relative error over all W and b parameters."""
    loss_and_grads(net, X, y, reg)
    max_rel = 0.0
    for layer in net.layers:
        if not isinstance(layer, Linear):
            continue
        for p, dp in ((layer.W, layer.dW), (layer.b, layer.db)):
            num = np.zeros_like(p)
            for i in np.ndindex(p.shape):
                old = p[i]
                p[i] = old + eps
                lp = _loss(net, X, y, reg)
                p[i] = old - eps
                lm = _loss(net, X, y, reg)
                p[i] = old
                num[i] = (lp - lm) / (2 * eps)
            denom = np.maximum(np.abs(num) + np.abs(dp), 1e-8)
            max_rel = max(max_rel, float(np.max(np.abs(num - dp) / denom)))
    return max_rel


if __name__ == "__main__":
    from src.models.neural_network import NeuralNetwork

    rng = np.random.default_rng(0)
    X, y = rng.standard_normal((4, 10)), rng.integers(0, 3, 4)
    for act in ("relu", "sigmoid", "tanh"):
        net = NeuralNetwork((10, 8, 3), activation=act, seed=1)
        err = grad_check(net, X, y, reg=0.01)
        print(f"{act:8s} max relative error: {err:.2e}")
