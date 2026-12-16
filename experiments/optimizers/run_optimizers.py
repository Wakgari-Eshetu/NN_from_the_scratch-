"""Compare optimizers under the same network, init, activation and data."""

import csv
import os

import matplotlib.pyplot as plt

from src.data.preprocessing import load_processed
from src.models.neural_network import NeuralNetwork
from src.training.optimizers import SGD, Adam, Momentum, Nesterov
from src.training.trainer import train
from src.utils.initialization import init_weights

N_TRAIN = 10000
EPOCHS = 3
SETTINGS = [
    ("sgd", SGD, 0.05),
    ("momentum", Momentum, 0.05),
    ("nesterov", Nesterov, 0.05),
    ("adam", Adam, 0.001),
]


def main():
    X_tr, y_tr, X_val, y_val, _, _ = load_processed()
    rows, curves = [], {}
    for name, cls, lr in SETTINGS:
        print("\n--- optimizer:", name, "lr:", lr)
        net = init_weights(NeuralNetwork((784, 128, 64, 10), activation="relu", seed=0), "xavier", seed=0)
        hist = train(net, X_tr[:N_TRAIN], y_tr[:N_TRAIN], X_val, y_val,
                     cls(net, lr=lr), epochs=EPOCHS, batch=128, reg=1e-4)
        curves[name] = hist["val_loss"]
        rows.append([name, lr, round(hist["train_loss"][-1], 4), round(hist["val_loss"][-1], 4),
                     round(hist["val_acc"][-1], 4), round(hist["time"], 1)])

    os.makedirs("experiments/results", exist_ok=True)
    with open("experiments/results/optimizer_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["optimizer", "lr", "train_loss", "val_loss", "val_acc", "time_s"])
        w.writerows(rows)

    print("\noptimizer  lr     train_loss  val_loss  val_acc  time_s")
    for r in rows:
        print(r)

    fig, ax = plt.subplots()
    for name, loss in curves.items():
        ax.plot(range(1, EPOCHS + 1), loss, marker="o", label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation loss")
    ax.set_title("Optimizer comparison")
    ax.legend()
    os.makedirs("visualizations/experiment_comparisons", exist_ok=True)
    fig.savefig("visualizations/experiment_comparisons/optimizer_comparison.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
