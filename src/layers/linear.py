import numpy as np


class Linear:
    def __init__(self, n_in, n_out, seed=0):
        rng = np.random.default_rng(seed)
        self.W = rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in)
        self.b = np.zeros(n_out)

    def forward(self, X):
        self.X = X
        return X @ self.W + self.b

    def backward(self, dout):
        """Return dX for the previous layer, and store dW, db."""
        self.dW = self.X.T @ dout
        self.db = dout.sum(axis=0)
        return dout @ self.W.T

    def params(self):
        return [("W", self.W, "dW"), ("b", self.b, "db")]


if __name__ == "__main__":
    layer = Linear(784, 128)
    X = np.random.randn(4, 784)
    out = layer.forward(X)
    dX = layer.backward(np.ones_like(out))
    print("out:", out.shape, "dX:", dX.shape,
          "dW:", layer.dW.shape, "db:", layer.db.shape)
