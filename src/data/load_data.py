"""Download MNIST and parse the IDX files into NumPy arrays."""

import gzip
import os
import urllib.request

import numpy as np

RAW_DIR = os.path.join("data", "raw", "mnist")
URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]


def download():
    """Download the 4 MNIST files if they are not on disk."""
    os.makedirs(RAW_DIR, exist_ok=True)
    for name in FILES:
        path = os.path.join(RAW_DIR, name)
        if not os.path.exists(path):
            print("Downloading", name)
            urllib.request.urlretrieve(URL + name, path)


def _read_images(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    n = int.from_bytes(data[4:8], "big")
    rows = int.from_bytes(data[8:12], "big")
    cols = int.from_bytes(data[12:16], "big")
    return np.frombuffer(data, np.uint8, offset=16).reshape(n, rows * cols)


def _read_labels(path):
    with gzip.open(path, "rb") as f:
        data = f.read()
    return np.frombuffer(data, np.uint8, offset=8).astype(np.int64)


def load_mnist():
    """Return (X_train, y_train, X_test, y_test) as uint8 and int64 arrays."""
    download()
    p = lambda name: os.path.join(RAW_DIR, name)
    X_train = _read_images(p(FILES[0]))
    y_train = _read_labels(p(FILES[1]))
    X_test = _read_images(p(FILES[2]))
    y_test = _read_labels(p(FILES[3]))
    return X_train, y_train, X_test, y_test


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist()
    print("train:", X_train.shape, y_train.shape)
    print("test: ", X_test.shape, y_test.shape)
