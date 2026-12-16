"""Train the final model on all training data and evaluate on val + test."""

import csv
import json
import os

import matplotlib.pyplot as plt

from src.data.preprocessing import load_processed
from src.evaluation.evaluate import evaluate_model, plot_confusion_matrix
from src.models.neural_network import NeuralNetwork
from src.training.optimizers import Adam
from src.training.trainer import train
from src.utils.initialization import init_weights

SIZES = (784, 128, 64, 10)
EPOCHS = 8
BATCH = 128
LR = 0.001
REG = 1e-3


def main():
    X_tr, y_tr, X_val, y_val, X_te, y_te = load_processed()
    net = init_weights(NeuralNetwork(SIZES, activation="relu", seed=0), "xavier", seed=0)
    hist = train(net, X_tr, y_tr, X_val, y_val, Adam(net, lr=LR),
                 epochs=EPOCHS, batch=BATCH, reg=REG)

    os.makedirs("experiments/results", exist_ok=True)
    with open("experiments/results/final_history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc"])
        for i in range(EPOCHS):
            w.writerow([i + 1, hist["train_loss"][i], hist["val_loss"][i],
                        hist["train_acc"][i], hist["val_acc"][i]])

    ep = range(1, EPOCHS + 1)
    for kind, tr, va, ylabel, out in (
        ("loss", hist["train_loss"], hist["val_loss"], "Loss", "visualizations/loss_curves/final_loss.png"),
        ("accuracy", hist["train_acc"], hist["val_acc"], "Accuracy", "visualizations/accuracy_curves/final_accuracy.png"),
    ):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig, ax = plt.subplots()
        ax.plot(ep, tr, marker="o", label="train")
        ax.plot(ep, va, marker="o", label="validation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title("Final model " + kind)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out, dpi=120)
        plt.close(fig)

    res = evaluate_model(net, X_te, y_te, reg=0.0)
    plot_confusion_matrix(res["cm"], "visualizations/confusion_matrices/final_test_cm.png")
    metrics = {
        "sizes": list(SIZES), "epochs": EPOCHS, "batch": BATCH, "lr": LR, "reg": REG,
        "final_val_loss": hist["val_loss"][-1], "final_val_acc": hist["val_acc"][-1],
        "test_loss": res["loss"], "test_acc": res["acc"],
        "train_time_s": hist["time"], "eval_time_s": res["time"],
    }
    with open("experiments/results/final_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nfinal metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
