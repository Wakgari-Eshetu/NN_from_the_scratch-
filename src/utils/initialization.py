"""Weight initialization methods: zero, small Gaussian, Xavier, He."""

import numpy as np

from src.layers.linear import Linear


def init_weights(net, method="he", seed=0):
    """Set W and b of every Linear layer in net. Return net."""
    rng = np.random.default_rng(seed)
    for layer in net.layers:
        if not isinstance(layer, Linear):
            continue
        n_in, n_out = layer.W.shape
        if method == "zero":
            layer.W[:] = 0.0
        elif method == "small":
            layer.W[:] = 0.01 * rng.standard_normal((n_in, n_out))
        elif method == "xavier":
            std = np.sqrt(2.0 / (n_in + n_out))
            layer.W[:] = rng.standard_normal((n_in, n_out)) * std
        elif method == "he":
            layer.W[:] = rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in)
        else:
            raise ValueError("unknown method: " + method)
        layer.b[:] = 0.0
    return net


if __name__ == "__main__":
    from src.models.neural_network import NeuralNetwork

    X = np.random.default_rng(1).standard_normal((256, 784))
    for method in ("zero", "small", "xavier", "he"):
        net = init_weights(NeuralNetwork((784, 128, 64, 10)), method)
        h1 = net.layers[1].forward(net.layers[0].forward(X))
        out = net.forward(X)
        print(f"{method:7s} W1 std {net.layers[0].W.std():.4f}"
              f"  h1 std {h1.std():.4f}  logits std {out.std():.4f}")
