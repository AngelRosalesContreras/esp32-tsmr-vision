"""Métricas de clasificación en NumPy puro (sin scikit-learn, para no engordar el contenedor).

Verificadas contra scikit-learn en ``tests/test_metrics.py``. Convención de la matriz de
confusión: filas = clase real, columnas = clase predicha.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true y y_pred deben tener la misma longitud.")
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def classification_report(cm: np.ndarray, classes: Sequence[str]) -> dict:
    """Precisión, exhaustividad, F1 y soporte por clase, más exactitud y promedios."""
    cm = np.asarray(cm)
    total = int(cm.sum())
    per_class = {}
    for i, name in enumerate(classes):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
    accuracy = float(np.trace(cm) / total) if total else 0.0
    supports = np.array([per_class[c]["support"] for c in classes], dtype=float)
    weights = supports / supports.sum() if supports.sum() else supports
    macro = {k: float(np.mean([per_class[c][k] for c in classes])) for k in ("precision", "recall", "f1")}
    weighted = {k: float(np.sum([per_class[c][k] * w for c, w in zip(classes, weights)]))
                for k in ("precision", "recall", "f1")}
    return {"accuracy": accuracy, "per_class": per_class, "macro_avg": macro,
            "weighted_avg": weighted, "n": total}


def roc_curve(y_true: Sequence[int], scores: Sequence[float]):
    """Curva ROC binaria (clase positiva = 1). Devuelve fpr, tpr, umbrales."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("La curva ROC necesita ejemplos de las dos clases.")
    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    tps = np.cumsum(y)
    fps = np.cumsum(1 - y)
    last_of_group = np.r_[np.where(np.diff(s))[0], len(s) - 1]  # empates: un solo punto
    tpr = np.r_[0.0, tps[last_of_group] / n_pos]
    fpr = np.r_[0.0, fps[last_of_group] / n_neg]
    thresholds = np.r_[np.inf, s[last_of_group]]
    return fpr, tpr, thresholds


def auc(x: Sequence[float], y: Sequence[float]) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2.0))


def roc_auc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    return auc(fpr, tpr)


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de Wilson (95 % por omisión) para una proporción k/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def summarize(y_true: Sequence[int], probs: np.ndarray, classes: Sequence[str],
              positive_class: str) -> dict:
    """Resumen completo a partir de índices reales y probabilidades [N, C]."""
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = probs.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred, len(classes))
    report = classification_report(cm, classes)
    pos = list(classes).index(positive_class)
    y_bin = (y_true == pos).astype(int)
    try:
        roc = roc_auc(y_bin, probs[:, pos])
    except ValueError:
        roc = None
    correct = int(np.trace(cm))
    lo, hi = wilson_interval(correct, int(cm.sum()))
    return {
        "classes": list(classes),
        "positive_class": positive_class,
        "confusion_matrix": cm.tolist(),
        "accuracy": report["accuracy"],
        "accuracy_ci95_wilson": [lo, hi],
        "per_class": report["per_class"],
        "macro_avg": report["macro_avg"],
        "weighted_avg": report["weighted_avg"],
        "auc": roc,
        "n": int(cm.sum()),
        "errors": int(cm.sum() - correct),
    }
