"""Center and normalize MNIST using statistics from the training set only."""

import os

import numpy as np

from src.data.data_split import train_val_split
from src.data.load_data import load_mnist

OUT_DIR = os.path.join("data", "processed")


def fit_stats(X_train):
    """Compute mean and std per pixel on X_train (values scaled to 0..1)."""
    X = X_train.astype(np.float32) / 255.0
    return X.mean(axis=0), X.std(axis=0) + 1e-8


def transform(X, mean, std):
    """Apply the same scaling, centering and normalization to any split."""
    return ((X / 255.0 - mean) / std).astype(np.float32)


def save_processed():
    """Create the 6 processed .npy files in data/processed/."""
    os.makedirs(OUT_DIR, exist_ok=True)
    X, y, X_test, y_test = load_mnist()
    X_tr, y_tr, X_val, y_val = train_val_split(X, y)
    mean, std = fit_stats(X_tr)
    parts = {
        "X_train": transform(X_tr, mean, std), "y_train": y_tr,
        "X_val": transform(X_val, mean, std), "y_val": y_val,
        "X_test": transform(X_test, mean, std), "y_test": y_test,
    }
    for name, arr in parts.items():
        np.save(os.path.join(OUT_DIR, name + ".npy"), arr)


def load_processed():
    """Read the 6 processed .npy files back into memory."""
    get = lambda name: np.load(os.path.join(OUT_DIR, name + ".npy"))
    return (get("X_train"), get("y_train"), get("X_val"), get("y_val"),
            get("X_test"), get("y_test"))


if __name__ == "__main__":
    save_processed()
    X_tr, y_tr, X_val, y_val, X_test, y_test = load_processed()
    print("train mean ~0:", round(float(X_tr.mean()), 3))
    print("train std  ~1:", round(float(X_tr.std()), 3))
    print("shapes:", X_tr.shape, X_val.shape, X_test.shape)
