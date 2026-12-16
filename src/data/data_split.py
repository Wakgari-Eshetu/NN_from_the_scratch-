"""Split the MNIST training set into train and validation sets."""

import numpy as np


def train_val_split(X, y, val_size=10000, seed=42):
    """Shuffle and split X, y into train and validation parts."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    cut = len(X) - val_size
    return X[:cut], y[:cut], X[cut:], y[cut:]


if __name__ == "__main__":
    from src.data.load_data import load_mnist

    X, y, X_test, y_test = load_mnist()
    X_tr, y_tr, X_val, y_val = train_val_split(X, y)
    print("train:", X_tr.shape, "val:", X_val.shape, "test:", X_test.shape)
