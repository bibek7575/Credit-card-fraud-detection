"""Threshold selection and holdout metrics."""
import numpy as np
from sklearn.metrics import (average_precision_score, precision_recall_curve,
    roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix)

def choose_threshold(y_true, probabilities, metric="f1"):
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    if metric == "f1":
        scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    elif metric == "recall":
        scores = recall[:-1]
    elif metric == "precision":
        scores = precision[:-1]
    else:
        raise ValueError("metric must be f1, recall, or precision")
    return float(thresholds[int(np.nanargmax(scores))])

def evaluate_predictions(y_true, probabilities, threshold=0.5):
    pred = (np.asarray(probabilities) >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "average_precision": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
    }
