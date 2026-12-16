"""Single-layer linear classifier: f(X) = XW + b with softmax cross-entropy."""

import numpy as np


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(probs, y):
    return -np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12))


class LinearClassifier:
    def __init__(self, n_in=784, n_out=10, seed=42):
        rng = np.random.default_rng(seed)
        self.W = 0.01 * rng.standard_normal((n_in, n_out))
        self.b = np.zeros(n_out)

    def forward(self, X, y=None):
        """Return loss and grads if y is given, else probs."""
        probs = softmax(X @ self.W + self.b)
        if y is None:
            return probs
        loss = cross_entropy(probs, y) + 0.5 * 0.001 * np.sum(self.W ** 2)
        d = probs.copy()
        d[np.arange(len(y)), y] -= 1
        d /= len(y)
        return loss, {"dW": X.T @ d + 0.001 * self.W, "db": d.sum(axis=0)}

    def train(self, X, y, X_val, y_val, epochs=3, lr=0.1, batch=128, seed=42):
        rng = np.random.default_rng(seed)
        hist = []
        for ep in range(epochs):
            idx = rng.permutation(len(X))
            for i in range(0, len(X), batch):
                b = idx[i:i + batch]
                _, g = self.forward(X[b], y[b])
                self.W -= lr * g["dW"]
                self.b -= lr * g["db"]
            acc = (self.forward(X_val).argmax(1) == y_val).mean()
            loss = cross_entropy(self.forward(X_val), y_val)
            hist.append((ep + 1, loss, acc))
            print(f"epoch {ep + 1}: val loss {loss:.4f} acc {acc:.4f}")
        return hist


if __name__ == "__main__":
    from src.data.preprocessing import load_processed

    X_tr, y_tr, X_val, y_val, X_te, y_te = load_processed()
    model = LinearClassifier()
    model.train(X_tr, y_tr, X_val, y_val)
    print("test acc:", round(float((model.forward(X_te).argmax(1) == y_te).mean()), 4))
