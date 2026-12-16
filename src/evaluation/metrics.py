"""Classification metrics: accuracy, confusion matrix, precision and recall."""

import numpy as np


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion_matrix(y_true, y_pred, n_classes=10):
    """Rows = true class, columns = predicted class."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def per_class_precision_recall(cm):
    """Return (precision, recall) arrays from a confusion matrix."""
    tp = np.diag(cm)
    precision = tp / np.maximum(cm.sum(axis=0), 1)
    recall = tp / np.maximum(cm.sum(axis=1), 1)
    return precision, recall


if __name__ == "__main__":
    y_true = np.array([0, 1, 1, 2, 2, 2])
    y_pred = np.array([0, 1, 2, 2, 2, 1])
    print("accuracy:", round(accuracy(y_true, y_pred), 4))
    cm = confusion_matrix(y_true, y_pred, n_classes=3)
    print("confusion matrix:\n", cm)
    p, r = per_class_precision_recall(cm)
    print("precision:", p.round(3))
    print("recall:   ", r.round(3))
