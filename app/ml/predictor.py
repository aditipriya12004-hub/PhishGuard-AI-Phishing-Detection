"""Load trained models and run inference on analyzer or URL features."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import joblib

from app.analyzers.url_domain.url_analyzer import analyze_url
from app.ml.feature_pipeline import FEATURE_SCHEMA, analyzer_result_to_features, make_feature_frame
from app.ml.url_only_predictor import (
    load_url_only_model,
    predict_url_only_analyzer_result,
    predict_url_only_features,
)

MODEL_ALIASES = {"rf": "random_forest", "random_forest": "random_forest", "svm": "svm", "svc": "svm"}


def load_model(
    model_name: str = "random_forest",
    models_dir: str | Path = "models",
    model_family: str = "certificate_aware",
) -> dict[str, Any]:
    """Load a locally trained model artifact by its supported name."""
    if model_family in {"url_only", "url-only"}:
        return load_url_only_model(model_name, models_dir)
    if model_family not in {"certificate_aware", "certificate-aware", ""}:
        raise ValueError("model_family must be 'certificate_aware' or 'url_only'.")
    name = MODEL_ALIASES.get(model_name.strip().lower())
    if name is None:
        raise ValueError("model_name must be 'random_forest'/'rf' or 'svm'/'svc'.")
    path = Path(models_dir) / f"{name}.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"Trained model not found at {path}. Add a labeled dataset and run scripts/train_model.py first.")
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError(f"Invalid model artifact: {path}")
    artifact_schema = artifact.get("metadata", {}).get("feature_schema")
    if artifact_schema is not None and list(artifact_schema) != list(FEATURE_SCHEMA):
        raise ValueError(f"Model feature schema does not match the current inference schema: {path}")
    artifact.setdefault("metadata", {}).setdefault("model_family", "certificate_aware")
    return artifact


def predict_features(
    features: Mapping[str, Any],
    model_name: str = "random_forest",
    models_dir: str | Path = "models",
    model_family: str = "certificate_aware",
) -> dict[str, Any]:
    """Classify one canonical feature record and return a JSON-compatible result."""
    if model_family in {"url_only", "url-only"}:
        return predict_url_only_features(features, model_name, models_dir)
    artifact = load_model(model_name, models_dir, model_family)
    frame = make_feature_frame(features)
    pipeline = artifact["pipeline"]
    predicted = int(pipeline.predict(frame)[0])
    probability = None
    if hasattr(pipeline, "predict_proba"):
        classes = list(pipeline.named_steps["classifier"].classes_)
        if 1 in classes:
            probability = float(pipeline.predict_proba(frame)[0][classes.index(1)])
    return {
        "model": artifact.get("metadata", {}).get("model_name", model_name),
        "model_family": "certificate_aware",
        "prediction": "phishing" if predicted == 1 else "legitimate",
        "is_phishing": predicted == 1,
        "phishing_probability": probability,
        "metadata": artifact.get("metadata", {}),
    }


def predict_analyzer_result(
    analysis: Mapping[str, Any],
    model_name: str = "random_forest",
    models_dir: str | Path = "models",
    model_family: str = "certificate_aware",
) -> dict[str, Any]:
    """Flatten existing URL/TLS analyzer output and classify it."""
    if model_family in {"url_only", "url-only"}:
        return predict_url_only_analyzer_result(analysis, model_name, models_dir)
    return predict_features(analyzer_result_to_features(analysis), model_name, models_dir, model_family)


def predict_url(
    url: str,
    model_name: str = "random_forest",
    models_dir: str | Path = "models",
    timeout: float = 3.0,
    include_tls: bool = True,
    model_family: str = "certificate_aware",
) -> dict[str, Any]:
    """Analyze a URL with existing analyzers and classify its extracted signals.

    The URL/domain analyzer blocks private/reserved destinations before making
    network-backed lookups. Missing network features are left for the trained
    pipeline's imputers instead of being treated as phishing signals.
    """
    analysis = analyze_url(url, timeout=timeout, include_tls=include_tls)
    if not analysis.get("valid_url"):
        error = analysis.get("error") or {}
        raise ValueError(error.get("message", "Invalid URL."))
    prediction = predict_analyzer_result(analysis, model_name, models_dir, model_family)
    prediction["url"] = url
    prediction["analysis_error"] = analysis.get("error")
    return prediction


__all__ = ["load_model", "predict_features", "predict_analyzer_result", "predict_url"]
