"""Model evaluation metrics, confusion matrix, and classification report helpers."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(y_true: Any, y_pred: Any, labels: list[int] | None = None) -> dict[str, Any]:
    """Compute accuracy, weighted metrics, confusion matrix, and per-class report."""
    report_dict = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report_rows = []
    for key, val in report_dict.items():
        if isinstance(val, dict):
            report_rows.append(
                {
                    "Class / Avg": str(key),
                    "Precision": float(val.get("precision", 0.0)),
                    "Recall": float(val.get("recall", 0.0)),
                    "F1-Score": float(val.get("f1-score", 0.0)),
                    "Support": int(val.get("support", 0)),
                }
            )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": cm,
        "report_df": pd.DataFrame(report_rows),
    }
