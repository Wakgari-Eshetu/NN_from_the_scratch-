"""Full evaluation report: loss, accuracy, timing, confusion matrix plot."""

import os
import time

import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.metrics import accuracy, confusion_matrix
from src.layers.linear import Linear
from src.training.loss import cross_entropy


def evaluate_model(net, X, y, reg=0.0, batch=1024):
    """Return a dict with loss, accuracy, seconds, predictions, confusion matrix."""
    t0 = time.time()
    logits = np.vstack([net.forward(X[i:i + batch]) for i in range(0, len(X), batch)])
    secs = time.time() - t0
    weights = [l.W for l in net.layers if isinstance(l, Linear)]
    loss = cross_entropy(logits, y, weights, reg)[0]
    y_pred = logits.argmax(axis=1)
    return {"loss": loss, "acc": accuracy(y, y_pred), "time": secs,
            "y_pred": y_pred, "cm": confusion_matrix(y, y_pred)}


def plot_confusion_matrix(cm, path):
    """Save a 10x10 confusion matrix image to path."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    from src.data.preprocessing import load_processed
    from src.models.neural_network import NeuralNetwork

    _, _, _, _, X_te, y_te = load_processed()
    net = NeuralNetwork((784, 128, 64, 10), seed=0)
    res = evaluate_model(net, X_te[:1000], y_te[:1000])
    print("untrained net -> loss:", round(res["loss"], 3),
          "acc:", round(res["acc"], 3), "time:", round(res["time"], 3), "s")
    plot_confusion_matrix(res["cm"], "visualizations/confusion_matrices/test_cm.png")
    print("saved visualizations/confusion_matrices/test_cm.png")
