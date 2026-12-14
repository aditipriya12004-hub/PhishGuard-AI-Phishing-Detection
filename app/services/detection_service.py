"""Coordinates URL/TLS analysis, model prediction, and scan persistence."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from app.analyzers.url_domain.url_analyzer import analyze_url, extract_static_url_features
from app.ml.predictor import load_model, predict_analyzer_result
from app.services.scan_history import record_scan


class ScanInputError(ValueError):
    def __init__(self, code: str, message: str, status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def validate_submitted_url(value: Any, max_length: int = 2048) -> str:
    """Validate URL syntax before any analyzer can perform network lookups."""
    if not isinstance(value, str) or not value.strip():
        raise ScanInputError("invalid_url", "The 'url' field must be a non-empty string.")
    url = value.strip()
    if len(url) > max_length:
        raise ScanInputError("url_too_long", f"URL must be no longer than {max_length} characters.")
    if "://" not in url:
        raise ScanInputError("invalid_url", "Enter a complete URL beginning with http:// or https://.")
    try:
        parsed = urlsplit(url)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            raise ValueError("invalid scheme or hostname")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("embedded credentials are not accepted")
        _ = parsed.port
    except ValueError as exc:
        raise ScanInputError("invalid_url", "Provide a valid HTTP or HTTPS URL without embedded credentials.") from exc
    static = extract_static_url_features(url)
    if not static.get("valid_url"):
        raise ScanInputError("invalid_url", "Provide a valid HTTP or HTTPS URL without embedded credentials.")
    return url


def _https_status(analysis: dict[str, Any]) -> str:
    tls = analysis.get("tls_analysis")
    if not isinstance(tls, dict):
        return "unknown"
    if tls.get("https_supported") is True:
        return "available"
    error = tls.get("error") or {}
    if error.get("code") == "https_unavailable":
        return "unavailable"
    return "unknown"


def _risk_and_confidence(prediction: dict[str, Any]) -> tuple[float | None, float | None]:
    probability = prediction.get("phishing_probability")
    if not isinstance(probability, (int, float)) or not math.isfinite(float(probability)) or not 0 <= probability <= 1:
        return None, None
    risk = round(float(probability) * 100, 1)
    confidence = round(max(float(probability), 1 - float(probability)) * 100, 1)
    return risk, confidence


def _model_feature_importance(
    model_name: str, models_dir: str | Path, limit: int = 5, model_family: str = "certificate_aware"
) -> tuple[list[dict[str, Any]], str]:
    """Return global model importance when the estimator exposes it."""
    try:
        artifact = load_model(model_name, models_dir, model_family)
        pipeline = artifact["pipeline"]
        classifier = pipeline.named_steps.get("classifier")
        if classifier is None or not hasattr(classifier, "feature_importances_"):
            return [], "unavailable_for_model"
        preprocessor = pipeline.named_steps.get("preprocessor")
        try:
            names = list(preprocessor.get_feature_names_out())
        except (AttributeError, ValueError):
            names = [f"feature_{index}" for index in range(len(classifier.feature_importances_))]
        ranked = sorted(enumerate(classifier.feature_importances_), key=lambda item: float(item[1]), reverse=True)
        important = [
            {"feature": names[index] if index < len(names) else f"feature_{index}", "importance": round(float(value), 6)}
            for index, value in ranked[:limit]
        ]
        return important, "global_model_importance"
    except Exception:
        return [], "unavailable"


def analyze_scan(url_value: Any, config: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Run one scan and return an API payload plus HTTP status."""
    url = validate_submitted_url(url_value, int(config.get("MAX_URL_LENGTH", 2048)))
    timeout = float(config.get("ANALYSIS_TIMEOUT", 2.5))
    model_name = str(config.get("MODEL_NAME", "random_forest"))
    model_family = str(config.get("MODEL_FAMILY", "certificate_aware"))
    models_dir = config.get("MODELS_DIR", "models")
    analysis = analyze_url(url, timeout=timeout, include_tls=True)

    if not analysis.get("valid_url"):
        error = analysis.get("error") or {}
        raise ScanInputError(error.get("code", "invalid_url"), error.get("message", "Invalid URL."))
    if (analysis.get("error") or {}).get("code") == "ssrf_blocked":
        raise ScanInputError("ssrf_blocked", "This hostname or address is private, internal, or otherwise blocked.", 403)

    https_status = _https_status(analysis)
    base = {
        "url": url,
        "classification": None,
        "risk_score": None,
        "confidence": None,
        "model_name": model_name,
        "model_family": model_family,
        "https_status": https_status,
        "https_available": True if https_status == "available" else False if https_status == "unavailable" else None,
        "certificate_details": (analysis.get("tls_analysis") or {}).get("certificate"),
        "tls_analysis": analysis.get("tls_analysis"),
        "url_features": analysis.get("url_features"),
        "domain_information": analysis.get("domain"),
        "important_contributing_features": [],
        "feature_importance_scope": "unavailable",
        "analysis_error": analysis.get("error"),
    }
    try:
        prediction = predict_analyzer_result(
            analysis, model_name=model_name, models_dir=models_dir, model_family=model_family
        )
    except FileNotFoundError:
        record_scan(config["DATABASE_PATH"], url, None, None, https_status)
        return {
            **base,
            "status": "model_not_trained",
            "message": "No trained model is available. Add a labeled dataset and train a model before requesting predictions.",
        }, 503
    except Exception:
        record_scan(config["DATABASE_PATH"], url, None, None, https_status)
        return {
            **base,
            "status": "model_unavailable",
            "message": "The configured model could not be loaded. Check the model artifact and model configuration.",
        }, 503

    risk_score, confidence = _risk_and_confidence(prediction)
    is_phishing = bool(prediction["is_phishing"])
    stored_prediction = "potentially_phishing" if is_phishing else "legitimate"
    importance, importance_scope = _model_feature_importance(model_name, models_dir, model_family=model_family)
    record_scan(config["DATABASE_PATH"], url, stored_prediction, risk_score, https_status)
    return {
        **base,
        "status": "complete",
        "classification": "Potentially Phishing" if is_phishing else "Legitimate",
        "risk_score": risk_score,
        "confidence": confidence,
        "important_contributing_features": importance,
        "feature_importance_scope": importance_scope,
        "score_status": "available" if risk_score is not None else "unavailable_for_model",
    }, 200


def model_health(model_name: str, models_dir: str | Path, model_family: str = "certificate_aware") -> dict[str, Any]:
    try:
        artifact = load_model(model_name, models_dir, model_family)
        return {
            "available": True,
            "status": "trained",
            "name": artifact.get("metadata", {}).get("model_name", model_name),
            "family": artifact.get("metadata", {}).get("model_family", model_family),
        }
    except FileNotFoundError:
        return {"available": False, "status": "model_not_trained", "name": model_name, "family": model_family}
    except Exception:
        return {"available": False, "status": "model_unavailable", "name": model_name, "family": model_family}


__all__ = ["ScanInputError", "validate_submitted_url", "analyze_scan", "model_health"]
