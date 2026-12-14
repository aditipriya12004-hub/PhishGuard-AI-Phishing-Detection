"""Load and run URL-only model artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import joblib

from app.ml.url_only_feature_pipeline import (
    URL_ONLY_FEATURE_SCHEMA,
    analyzer_result_to_url_features,
    make_url_feature_frame,
    url_only_features,
)


def load_url_only_model(model_name: str = "random_forest", models_dir: str | Path = "models") -> dict[str, Any]:
    name = model_name.strip().lower()
    aliases = {"rf": "random_forest", "random_forest": "random_forest", "svm": "svm", "svc": "svm"}
    if name.startswith("url_only_"):
        name = name[len("url_only_"):]
    name = aliases.get(name)
    if name is None:
        raise ValueError("URL-only model must be 'random_forest'/'rf' or 'svm'/'svc'.")
    path = Path(models_dir) / f"url_only_{name}.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"URL-only model not found at {path}. Train it with scripts/train_url_only_model.py first.")
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "pipeline" not in artifact:
        raise ValueError(f"Invalid URL-only model artifact: {path}")
    metadata = artifact.get("metadata") or {}
    if metadata.get("model_family") != "url_only" or list(metadata.get("feature_schema", [])) != list(URL_ONLY_FEATURE_SCHEMA):
        raise ValueError(f"URL-only model feature schema does not match the current inference schema: {path}")
    return artifact


def predict_url_only_features(
    features: Mapping[str, Any], model_name: str = "random_forest", models_dir: str | Path = "models"
) -> dict[str, Any]:
    artifact = load_url_only_model(model_name, models_dir)
    frame = make_url_feature_frame(features)
    pipeline = artifact["pipeline"]
    predicted = int(pipeline.predict(frame)[0])
    probability = None
    classifier = pipeline.named_steps.get("classifier")
    if hasattr(pipeline, "predict_proba"):
        classes = list(classifier.classes_)
        if 1 in classes:
            probability = float(pipeline.predict_proba(frame)[0][classes.index(1)])
    return {
        "model": artifact["metadata"]["model_name"],
        "model_family": "url_only",
        "prediction": "phishing" if predicted == 1 else "legitimate",
        "is_phishing": predicted == 1,
        "phishing_probability": probability,
        "metadata": artifact["metadata"],
    }


def predict_url_only_analyzer_result(
    analysis: Mapping[str, Any], model_name: str = "random_forest", models_dir: str | Path = "models"
) -> dict[str, Any]:
    return predict_url_only_features(analyzer_result_to_url_features(analysis), model_name, models_dir)


def predict_url_only_url(url: str, model_name: str = "random_forest", models_dir: str | Path = "models") -> dict[str, Any]:
    result = predict_url_only_features(url_only_features(url), model_name, models_dir)
    result["url"] = url
    return result


__all__ = ["load_url_only_model", "predict_url_only_features", "predict_url_only_analyzer_result", "predict_url_only_url"]
