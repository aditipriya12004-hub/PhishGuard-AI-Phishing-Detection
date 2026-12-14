"""Evaluation metrics for URL-only phishing classifiers."""

from __future__ import annotations

from typing import Any

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score


def evaluate_url_only_predictions(y_true: Any, predicted: Any, scores: Any) -> dict[str, Any]:
    """Return classification metrics; ROC-AUC is omitted as null if undefined."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, predicted, labels=[1], average="binary", zero_division=0
    )
    result: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix_labels": ["legitimate", "phishing"],
        "confusion_matrix": confusion_matrix(y_true, predicted, labels=[0, 1]).tolist(),
    }
    try:
        result["roc_auc"] = float(roc_auc_score(y_true, scores))
    except (ValueError, TypeError):
        result["roc_auc"] = None
    return result


__all__ = ["evaluate_url_only_predictions"]
