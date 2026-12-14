"""Train, evaluate, and save classifiers using URL-only features."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

import pandas as pd

from app.ml.dataset import DatasetBundle, load_csv_dataset, normalize_column_name
from app.ml.url_only_evaluation import evaluate_url_only_predictions
from app.ml.training import _grouped_holdout_indices
from app.ml.url_only_feature_pipeline import (
    URL_ONLY_FEATURE_SCHEMA,
    build_url_only_preprocessor,
    make_url_feature_frame,
    url_only_features,
)


def _url_only_pipelines() -> dict[str, Pipeline]:
    return {
        "random_forest": Pipeline([
            ("preprocessor", build_url_only_preprocessor()),
            ("classifier", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=-1)),
        ]),
        "svm": Pipeline([
            ("preprocessor", build_url_only_preprocessor()),
            ("classifier", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")),
        ]),
    }


def _load_url_dataset(dataset: str | Path, target_column: str | None, positive_label: Any) -> DatasetBundle:
    path = Path(dataset)
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"No CSV datasets found in {path}.")
    parts: list[pd.DataFrame] = []
    source_reports: list[dict[str, Any]] = []
    for csv_path in files:
        # Reuse the canonical loader for labels, duplicate handling, and groups,
        # but derive model inputs exclusively from the raw URL column below.
        bundle = load_csv_dataset(csv_path, target_column=target_column, positive_label=positive_label, require_both_classes=False)
        raw = pd.read_csv(csv_path)
        raw.columns = [str(column).strip() for column in raw.columns]
        normalized_to_source = {normalize_column_name(column): column for column in raw.columns}
        url_column = next((normalized_to_source[name] for name in ("url", "website", "web_address", "uri") if name in normalized_to_source), None)
        if url_column is None:
            raise ValueError(f"URL-only training requires a raw URL column in {csv_path}; precomputed features are not used.")
        deduped = raw.drop_duplicates().reset_index(drop=True)
        target_column_name = bundle.report["target_column"]
        labeled_rows = deduped.loc[deduped[target_column_name].notna()].reset_index(drop=True)
        if len(labeled_rows) != len(bundle.labels):
            raise ValueError(f"Could not align raw URLs with labels in {csv_path}.")
        urls = labeled_rows[url_column].tolist()
        features = make_url_feature_frame([url_only_features(value) if isinstance(value, str) else url_only_features("") for value in urls])
        valid = ~features.isna().all(axis=1)
        source_groups = bundle.groups.reset_index(drop=True) if bundle.groups is not None else pd.Series([f"row:{i}" for i in range(len(features))])
        rows = features.loc[valid].reset_index(drop=True)
        rows["_url"] = pd.Series(urls, dtype="object").loc[valid].reset_index(drop=True)
        rows["_label"] = bundle.labels.loc[valid].reset_index(drop=True)
        rows["_group_id"] = source_groups.loc[valid].reset_index(drop=True)
        parts.append(rows)
        source_reports.append({
            **bundle.report,
            "url_column": url_column,
            "raw_url_features_used": True,
            "invalid_urls_excluded": int((~valid).sum()),
        })
    combined = pd.concat(parts, ignore_index=True)
    # De-duplicate repeated URL/label pairs across source files while keeping
    # conflicting labels visible for later source review.
    combined = combined.drop_duplicates(subset=["_url", "_label"]).reset_index(drop=True)
    labels = combined.pop("_label").astype("int64")
    groups = combined.pop("_group_id")
    combined.pop("_url")
    features = make_url_feature_frame(combined)
    present = [name for name in URL_ONLY_FEATURE_SCHEMA if features[name].notna().any()]
    if not present:
        raise ValueError("No URL-only features found. Supply a URL column or compatible URL feature columns.")
    if labels.nunique() < 2:
        raise ValueError("URL-only training requires both legitimate and phishing labels after invalid URL filtering.")
    report: dict[str, Any] = {
        "source": str(path) if not path.is_dir() else None,
        "sources": source_reports if path.is_dir() else None,
        "rows_used": int(len(labels)),
        "phishing_rows": int((labels == 1).sum()),
        "legitimate_rows": int((labels == 0).sum()),
        "invalid_urls_excluded": int(sum(item["invalid_urls_excluded"] for item in source_reports)),
        "raw_url_features_used": True,
        "precomputed_feature_columns_used": [],
        "domain_groups": int(groups.nunique()),
        "grouping_strategy": "registrable_domain_approximation",
    }
    report["url_only_features_present"] = present
    report["url_only_features_all_missing"] = [name for name in URL_ONLY_FEATURE_SCHEMA if features[name].isna().all()]
    return DatasetBundle(features, labels, report, groups=groups)


def train_url_only_models(
    dataset: str | Path = "data/raw",
    models_dir: str | Path = "models",
    target_column: str | None = None,
    positive_label: Any = None,
    test_size: float = 0.2,
) -> dict[str, Any]:
    """Train both URL-only estimators and save grouped holdout metrics/artifacts."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1")
    bundle = _load_url_dataset(dataset, target_column, positive_label)
    counts = bundle.labels.value_counts()
    if len(counts) != 2 or counts.min() < 2:
        raise ValueError("At least two labeled examples from each class are required for a holdout split.")
    train_indices, test_indices = _grouped_holdout_indices(bundle, test_size)
    X_train, X_test = bundle.features.iloc[train_indices], bundle.features.iloc[test_indices]
    y_train, y_test = bundle.labels.iloc[train_indices], bundle.labels.iloc[test_indices]
    output_dir = Path(models_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_metrics: dict[str, Any] = {}
    for name, pipeline in _url_only_pipelines().items():
        # Preprocessing is inside the estimator pipeline, fitted only on X_train.
        pipeline.fit(X_train, y_train)
        predicted = pipeline.predict(X_test)
        classifier = pipeline.named_steps["classifier"]
        scores = pipeline.predict_proba(X_test)[:, list(classifier.classes_).index(1)] if hasattr(pipeline, "predict_proba") else pipeline.decision_function(X_test)
        metrics = evaluate_url_only_predictions(y_test, predicted, scores)
        metadata = {
            "model_family": "url_only",
            "model_name": name,
            "feature_schema": list(URL_ONLY_FEATURE_SCHEMA),
            "label_mapping": "1=phishing, 0=legitimate",
            "dataset_source": bundle.report.get("source", bundle.report.get("sources")),
            "training_rows": int(len(X_train)),
            "evaluation_rows": int(len(X_test)),
            "random_state": 42,
            "metrics": metrics,
        }
        joblib.dump({"pipeline": pipeline, "metadata": metadata}, output_dir / f"url_only_{name}.joblib")
        model_metrics[name] = metrics

    grouped = bundle.report.get("grouping_strategy") == "registrable_domain_approximation"
    report = {
        "model_family": "url_only",
        "feature_schema": list(URL_ONLY_FEATURE_SCHEMA),
        "dataset": bundle.report,
        "split": {
            "strategy": "registrable-domain-grouped holdout" if grouped else "grouped holdout; domain separation unavailable because URL data is missing",
            "domain_separation_available": grouped,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "domain_groups_in_test": int(bundle.groups.iloc[test_indices].nunique()) if grouped and bundle.groups is not None else None,
            "requested_test_size": float(test_size),
            "random_state": 42,
        },
        "models": model_metrics,
    }
    (output_dir / "url_only_training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


__all__ = ["train_url_only_models"]
