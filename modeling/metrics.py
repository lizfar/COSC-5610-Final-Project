"""Scores for censored survival and for the 2-year yes-or-no label."""

import numpy as np
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score


def concordance(time, event, risk):
    """Fraction of patient pairs ordered correctly. Higher risk should have shorter survival."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event).astype(bool)
    risk = np.asarray(risk, dtype=float)
    concordant = 0.0
    comparable = 0.0
    order = np.argsort(time, kind="mergesort")
    time = time[order]
    event = event[order]
    risk = risk[order]
    for index in range(time.size):
        if not event[index]:
            continue
        later = time > time[index]
        comparable += float(later.sum())
        concordant += float((later & (risk[index] > risk)).sum())
        concordant += 0.5 * float((later & (risk[index] == risk)).sum())
    if comparable == 0:
        return np.nan
    return concordant / comparable


def binary_scores(truth, probability, threshold=0.5):
    truth = np.asarray(truth).astype(int)
    probability = np.asarray(probability, dtype=float)
    predicted = (probability >= threshold).astype(int)
    matrix = confusion_matrix(truth, predicted, labels=[0, 1])
    return {
        "roc_auc": float(roc_auc_score(truth, probability)) if len(np.unique(truth)) > 1 else np.nan,
        "precision": float(precision_score(truth, predicted, zero_division=0)),
        "recall": float(recall_score(truth, predicted, zero_division=0)),
        "confusion_matrix": matrix.tolist(),
    }
