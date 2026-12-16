"""Training loop: mini-batches, optimizer steps, history of loss and accuracy."""

import time

import numpy as np

from src.layers.linear import Linear
from src.training.backpropagation import loss_and_grads
from src.training.loss import cross_entropy


def evaluate(net, X, y, reg=0.0, batch=1024):
    """Return (data loss, accuracy) over a whole split."""
    losses, correct = [], 0
    weights = [l.W for l in net.layers if isinstance(l, Linear)]
    for i in range(0, len(X), batch):
        logits = net.forward(X[i:i + batch])
        losses.append(cross_entropy(logits, y[i:i + batch], weights, reg)[0])
        correct += (logits.argmax(1) == y[i:i + batch]).sum()
    return float(np.mean(losses)), correct / len(X)


def train(net, X_tr, y_tr, X_val, y_val, opt, epochs=5, batch=128, reg=0.0, seed=0):
    """Train net in place. Return a history dict with one value per epoch."""
    rng = np.random.default_rng(seed)
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    t0 = time.time()
    for ep in range(epochs):
        idx = rng.permutation(len(X_tr))
        for i in range(0, len(X_tr), batch):
            b = idx[i:i + batch]
            loss_and_grads(net, X_tr[b], y_tr[b], reg)
            opt.step()
        tr_loss, tr_acc = evaluate(net, X_tr, y_tr, reg)
        va_loss, va_acc = evaluate(net, X_val, y_val, reg)
        hist["train_loss"].append(tr_loss)
        hist["val_loss"].append(va_loss)
        hist["train_acc"].append(tr_acc)
        hist["val_acc"].append(va_acc)
        print(f"epoch {ep + 1}/{epochs}  train loss {tr_loss:.4f} acc {tr_acc:.4f}"
              f"  val loss {va_loss:.4f} acc {va_acc:.4f}")
    hist["time"] = time.time() - t0
    print(f"time: {hist['time']:.1f}s")
    return hist


if __name__ == "__main__":
    from src.data.preprocessing import load_processed
    from src.models.neural_network import NeuralNetwork
    from src.training.optimizers import SGD

    X_tr, y_tr, X_val, y_val, X_te, y_te = load_processed()
    net = NeuralNetwork((784, 128, 64, 10), activation="relu", seed=0)
    hist = train(net, X_tr, y_tr, X_val, y_val, SGD(net, lr=0.01),
                 epochs=1, batch=128, reg=1e-4)
    print("test acc:", round(evaluate(net, X_te, y_te)[1], 4))
