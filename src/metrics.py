"""Lightweight metric helpers."""
from typing import Sequence


def _macro_f1(y_true, y_pred) -> float:
    """Compute macro-F1 for 3-class labels {0,1,2} without external deps."""
    # Confusion-based per-class precision/recall
    classes = [0, 1, 2]
    f1s = []
    for c in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp == c)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != c and yp == c)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == c and yp != c)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return float(sum(f1s) / len(f1s))


def _accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Compute accuracy."""
    if not y_true:
        return 0.0
    correct = sum(1 for yt, yp in zip(y_true, y_pred) if int(yt) == int(yp))
    return float(correct / len(y_true))


def _confusion_3(y_true: Sequence[int], y_pred: Sequence[int]):
    """3x3 confusion matrix for labels {0,1,2}."""
    m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    for yt, yp in zip(y_true, y_pred):
        yt_i = int(yt)
        yp_i = int(yp)
        if 0 <= yt_i <= 2 and 0 <= yp_i <= 2:
            m[yt_i][yp_i] += 1
    return m
