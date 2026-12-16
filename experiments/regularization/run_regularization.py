"""Compare L2 regularization strengths and check the train/val gap."""

import csv
import os

import matplotlib.pyplot as plt

from src.data.preprocessing import load_processed
from src.models.neural_network import NeuralNetwork
from src.training.optimizers import Adam
from src.training.trainer import train
from src.utils.initialization import init_weights

N_TRAIN = 10000
EPOCHS = 5
REGS = (0.0, 1e-4, 1e-3, 1e-2)


def main():
    X_tr, y_tr, X_val, y_val, _, _ = load_processed()
    rows, curves = [], {}
    for reg in REGS:
        print("\n--- L2 lambda:", reg)
        net = init_weights(NeuralNetwork((784, 128, 64, 10), activation="relu", seed=0), "xavier", seed=0)
        hist = train(net, X_tr[:N_TRAIN], y_tr[:N_TRAIN], X_val, y_val,
                     Adam(net, lr=0.001), epochs=EPOCHS, batch=128, reg=reg)
        curves[str(reg)] = hist["val_loss"]
        gap = hist["train_acc"][-1] - hist["val_acc"][-1]
        rows.append([reg, round(hist["train_loss"][-1], 4), round(hist["val_acc"][-1], 4),
                     round(hist["val_loss"][-1], 4), round(gap, 4), round(hist["time"], 1)])

    os.makedirs("experiments/results", exist_ok=True)
    with open("experiments/results/regularization_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reg", "train_loss", "val_acc", "val_loss", "gap", "time_s"])
        w.writerows(rows)

    print("\nreg      train_loss  val_acc  val_loss  gap    time_s")
    for r in rows:
        print(r)

    fig, ax = plt.subplots()
    for name, loss in curves.items():
        ax.plot(range(1, EPOCHS + 1), loss, marker="o", label="lambda=" + name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation loss")
    ax.set_title("L2 regularization comparison")
    ax.legend()
    os.makedirs("visualizations/experiment_comparisons", exist_ok=True)
    fig.savefig("visualizations/experiment_comparisons/regularization_comparison.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
