"""Multi-layer network built from Linear layers and activations."""

import numpy as np

from src.layers.activations import ReLU, Sigmoid, Tanh
from src.layers.linear import Linear

ACTS = {"relu": ReLU, "sigmoid": Sigmoid, "tanh": Tanh}


class NeuralNetwork:
    def __init__(self, sizes=(784, 128, 64, 10), activation="relu", seed=0):
        self.layers = []
        for i in range(len(sizes) - 1):
            self.layers.append(Linear(sizes[i], sizes[i + 1], seed=seed + i))
            if i < len(sizes) - 2:
                self.layers.append(ACTS[activation]())

    def forward(self, X):
        """Return logits (scores for each class)."""
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def predict(self, X):
        return self.forward(X).argmax(axis=1)

    def count_params(self):
        return sum(l.W.size + l.b.size for l in self.layers if isinstance(l, Linear))


if __name__ == "__main__":
    from src.data.preprocessing import load_processed

    X_tr, y_tr, X_val, y_val, _, _ = load_processed()
    net = NeuralNetwork((784, 128, 64, 10))
    neurons = sum(s for s in (784, 128, 64, 10))
    print("layers:", [type(l).__name__ for l in net.layers])
    print("neurons:", neurons, "parameters:", net.count_params())
    logits = net.forward(X_val[:5])
    print("logits shape:", logits.shape)
