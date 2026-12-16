"""Activation functions with forward and backward passes."""

import numpy as np


class ReLU:
    def forward(self, X):
        self.mask = X > 0
        return X * self.mask

    def backward(self, dout):
        return dout * self.mask


class Sigmoid:
    def forward(self, X):
        self.out = 1.0 / (1.0 + np.exp(-np.clip(X, -500, 500)))
        return self.out

    def backward(self, dout):
        return dout * self.out * (1.0 - self.out)


class Tanh:
    def forward(self, X):
        self.out = np.tanh(X)
        return self.out

    def backward(self, dout):
        return dout * (1.0 - self.out ** 2)


if __name__ == "__main__":
    X = np.array([[-1.0, 0.0, 2.0]])
    for A in (ReLU(), Sigmoid(), Tanh()):
        y = A.forward(X)
        print(type(A).__name__, "out:", y.round(3), "grad:", A.backward(np.ones_like(y)).round(3))
