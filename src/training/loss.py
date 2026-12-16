"""Softmax, cross-entropy loss and L2 regularization."""

import numpy as np


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(logits, y, weights=None, reg=0.0):
    """Return (loss, dlogits). weights is a list of W matrices for L2."""
    probs = softmax(logits)
    n = len(y)
    loss = -np.mean(np.log(probs[np.arange(n), y] + 1e-12))
    dlogits = probs.copy()
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    if weights and reg > 0:
        loss += 0.5 * reg * sum(np.sum(W ** 2) for W in weights)
    return float(loss), dlogits


if __name__ == "__main__":
    logits = np.array([[2.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    y = np.array([0, 2])
    loss, dlogits = cross_entropy(logits, y, weights=[np.ones((2, 2))], reg=0.1)
    print("loss:", round(loss, 4))
    print("dlogits:\n", dlogits.round(4))
