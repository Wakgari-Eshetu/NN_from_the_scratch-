"""Small sweep over learning rate, batch size and network size."""

import csv
import os

from src.data.preprocessing import load_processed
from src.models.neural_network import NeuralNetwork
from src.training.optimizers import Adam
from src.training.trainer import train
from src.utils.initialization import init_weights

N_TRAIN = 10000
EPOCHS = 2
REG = 1e-3
BASE = {"lr": 0.001, "batch": 128, "sizes": (784, 128, 64, 10)}


def run_one(X_tr, y_tr, X_val, y_val, lr, batch, sizes):
    net = init_weights(NeuralNetwork(sizes, activation="relu", seed=0), "xavier", seed=0)
    hist = train(net, X_tr[:N_TRAIN], y_tr[:N_TRAIN], X_val, y_val,
                 Adam(net, lr=lr), epochs=EPOCHS, batch=batch, reg=REG)
    return hist["val_loss"][-1], hist["val_acc"][-1], hist["time"]


def main():
    X_tr, y_tr, X_val, y_val, _, _ = load_processed()
    sweeps = [
        ("lr", 0.0001, "lr=0.0001"), ("lr", 0.001, "lr=0.001"), ("lr", 0.01, "lr=0.01"),
        ("batch", 32, "batch=32"), ("batch", 128, "batch=128"), ("batch", 512, "batch=512"),
        ("sizes", (784, 64, 10), "784-64-10"),
        ("sizes", (784, 128, 64, 10), "784-128-64-10"),
        ("sizes", (784, 256, 128, 10), "784-256-128-10"),
    ]
    rows = []
    for group, value, label in sweeps:
        cfg = dict(BASE)
        cfg[group] = value
        print(f"\n--- {label}")
        loss, acc, secs = run_one(X_tr, y_tr, X_val, y_val, cfg["lr"], cfg["batch"], cfg["sizes"])
        rows.append([group, label, round(loss, 4), round(acc, 4), round(secs, 1)])

    os.makedirs("experiments/results", exist_ok=True)
    with open("experiments/results/hyperparameter_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "setting", "val_loss", "val_acc", "time_s"])
        w.writerows(rows)

    print("\ngroup   setting           val_loss  val_acc  time_s")
    for r in rows:
        print(f"{r[0]:7s} {r[1]:17s} {r[2]:8.4f} {r[3]:8.4f} {r[4]:7.1f}")


if __name__ == "__main__":
    main()
