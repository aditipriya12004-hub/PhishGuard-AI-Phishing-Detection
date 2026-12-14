"""Train and evaluate the project's Random Forest and SVM models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from app.ml.dataset import DatasetBundle, load_csv_dataset, load_dataset_directory
from app.ml.feature_pipeline import FEATURE_SCHEMA, build_preprocessor, make_feature_frame


def _metrics(y_true: Any, y_pred: Any) -> dict[str, Any]:
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[1], average="binary", zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "phishing_precision": float(precision),
        "phishing_recall": float(recall),
        "phishing_f1": float(f1),
        "confusion_matrix_labels": ["legitimate", "phishing"],
        "confusion_matrix": matrix.tolist(),
    }


def _training_pipelines() -> dict[str, Pipeline]:
    return {
        "random_forest": Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("classifier", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)),
            ]
        ),
        "svm": Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                # Keep probability calibration disabled; SVC still provides class labels.
                ("classifier", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")),
            ]
        ),
    }


def _load_dataset(dataset: str | Path, target_column: str | None, positive_label: Any) -> DatasetBundle:
    path = Path(dataset)
    if path.is_dir():
        return load_dataset_directory(path, target_column=target_column, positive_label=positive_label)
    return load_csv_dataset(path, target_column=target_column, positive_label=positive_label)


def _grouped_holdout_indices(bundle: DatasetBundle, test_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Find a group-isolated holdout split with both labels on each side."""
    groups = bundle.groups
    if groups is None:
        groups = bundle.labels.reset_index(drop=True).astype(str) + ":" + bundle.labels.index.astype(str)
    groups = groups.reset_index(drop=True)
    labels = bundle.labels.reset_index(drop=True)
    splitter = GroupShuffleSplit(n_splits=128, test_size=test_size, random_state=42)
    overall_phishing_rate = float(labels.mean())
    candidates: list[tuple[float, np.ndarray, np.ndarray]] = []
    for train_indices, test_indices in splitter.split(bundle.features, labels, groups):
        train_labels = labels.iloc[train_indices]
        test_labels = labels.iloc[test_indices]
        if train_labels.nunique() != 2 or test_labels.nunique() != 2:
            continue
        size_error = abs(len(test_indices) / len(labels) - test_size)
        balance_error = abs(float(test_labels.mean()) - overall_phishing_rate)
        candidates.append((size_error + balance_error, train_indices, test_indices))
    if not candidates:
        raise ValueError(
            "Could not make a domain-isolated holdout containing both labels in train and test. "
            "Add more independent domains or review the dataset label distribution."
        )
    _, train_indices, test_indices = min(candidates, key=lambda item: item[0])
    return train_indices, test_indices


def train_models(
    dataset: str | Path = "data/raw",
    models_dir: str | Path = "models",
    target_column: str | None = None,
    positive_label: Any = None,
    test_size: float = 0.2,
) -> dict[str, Any]:
    """Train both classifiers from a labeled real CSV dataset and persist them.

    Evaluation scores use a registrable-domain-grouped holdout when URLs are
    available, otherwise row groups. The report states when domain isolation
    was unavailable. The function never generates substitute training examples.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1")
    bundle = _load_dataset(dataset, target_column, positive_label)
    counts = bundle.labels.value_counts()
    if len(counts) != 2 or counts.min() < 2:
        raise ValueError("At least two labeled examples from each class are required for a holdout split.")
    train_indices, test_indices = _grouped_holdout_indices(bundle, test_size)
    X_train = bundle.features.iloc[train_indices]
    X_test = bundle.features.iloc[test_indices]
    y_train = bundle.labels.iloc[train_indices]
    y_test = bundle.labels.iloc[test_indices]
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    evaluation: dict[str, Any] = {}
    pipelines = _training_pipelines()
    for name, pipeline in pipelines.items():
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        metrics = _metrics(y_test, predictions)
        metadata = {
            "model_name": name,
            "feature_schema": list(FEATURE_SCHEMA),
            "label_mapping": "1=phishing, 0=legitimate",
            "dataset_source": bundle.report.get("source", bundle.report.get("sources")),
            "training_rows": int(len(X_train)),
            "evaluation_rows": int(len(X_test)),
            "random_state": 42,
            "metrics": metrics,
        }
        joblib.dump({"pipeline": pipeline, "metadata": metadata}, models_dir / f"{name}.joblib")
        evaluation[name] = metrics
    report = {
        "dataset": bundle.report,
        "split": {
            "strategy": (
                "registrable-domain-grouped holdout"
                if bundle.report.get("grouping_strategy") == "registrable_domain_approximation"
                else "grouped holdout; domain separation unavailable because URL data is missing"
            ),
            "test_rows": int(len(X_test)),
            "train_rows": int(len(X_train)),
            "domain_separation_available": bundle.report.get("grouping_strategy") == "registrable_domain_approximation",
            "domain_groups_in_test": (
                int(bundle.groups.iloc[test_indices].nunique())
                if bundle.groups is not None and bundle.report.get("grouping_strategy") == "registrable_domain_approximation"
                else None
            ),
            "requested_test_size": float(test_size),
            "random_state": 42,
        },
        "models": evaluation,
    }
    (models_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


__all__ = ["train_models"]
