"""Feature schema and preprocessing for URL-only classification.

Every feature here comes from the submitted URL string; this module performs
no DNS, WHOIS, TLS, or other network access.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.analyzers.url_domain.url_analyzer import extract_static_url_features

URL_ONLY_FEATURE_SCHEMA = (
    "total_url_length",
    "domain_length",
    "number_of_dots",
    "number_of_hyphens",
    "number_of_subdomains",
    "has_subdomains",
    "uses_ip_address",
    "suspicious_keyword_count",
    "has_at_symbol",
    "uses_url_shortener",
    "special_character_count",
    "uses_https",
)
URL_ONLY_NUMERIC_FEATURES = URL_ONLY_FEATURE_SCHEMA


def url_only_features(url: str) -> dict[str, Any]:
    """Extract canonical URL-only signals locally; invalid URLs yield missing values."""
    result = extract_static_url_features(url)
    if not result.get("valid_url"):
        return {name: np.nan for name in URL_ONLY_FEATURE_SCHEMA}
    source = result["url_features"]
    subdomains = source.get("number_of_subdomains")
    return {
        "total_url_length": source.get("total_url_length"),
        "domain_length": source.get("domain_length"),
        "number_of_dots": source.get("number_of_dots"),
        "number_of_hyphens": source.get("number_of_hyphens"),
        "number_of_subdomains": subdomains,
        "has_subdomains": int(subdomains > 0) if subdomains is not None else np.nan,
        "uses_ip_address": int(bool(source.get("uses_ip_address"))),
        "suspicious_keyword_count": len(source.get("suspicious_keywords") or []),
        "has_at_symbol": int(bool(source.get("has_at_symbol"))),
        "uses_url_shortener": int(bool(source.get("uses_url_shortener"))),
        "special_character_count": source.get("special_character_count"),
        "uses_https": int(bool(source.get("uses_https"))),
    }


def analyzer_result_to_url_features(analysis: Mapping[str, Any]) -> dict[str, Any]:
    """Map the existing analyzer output using only its static URL section."""
    source = analysis.get("url_features") or {}
    subdomains = source.get("number_of_subdomains")
    if subdomains is None:
        subdomains = (analysis.get("domain") or {}).get("number_of_subdomains")
    return {
        "total_url_length": source.get("total_url_length"),
        "domain_length": source.get("domain_length"),
        "number_of_dots": source.get("number_of_dots"),
        "number_of_hyphens": source.get("number_of_hyphens"),
        "number_of_subdomains": subdomains,
        "has_subdomains": int(subdomains > 0) if subdomains is not None else np.nan,
        "uses_ip_address": _bool_or_nan(source.get("uses_ip_address")),
        "suspicious_keyword_count": len(source.get("suspicious_keywords") or []),
        "has_at_symbol": _bool_or_nan(source.get("has_at_symbol")),
        "uses_url_shortener": _bool_or_nan(source.get("uses_url_shortener")),
        "special_character_count": source.get("special_character_count"),
        "uses_https": _bool_or_nan(source.get("uses_https")),
    }


def make_url_feature_frame(records: Any) -> pd.DataFrame:
    """Select and coerce URL-only columns, representing absent inputs as NaN."""
    if isinstance(records, pd.DataFrame):
        source = records.copy()
    elif isinstance(records, Mapping):
        source = pd.DataFrame([records])
    else:
        source = pd.DataFrame(records)
    for name in URL_ONLY_FEATURE_SCHEMA:
        if name not in source:
            source[name] = np.nan
    frame = source.loc[:, URL_ONLY_FEATURE_SCHEMA].copy()
    for name in URL_ONLY_NUMERIC_FEATURES:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    return frame


def build_url_only_preprocessor() -> ColumnTransformer:
    """Build training-fitted numeric imputation and scaling."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("url_numeric", numeric, list(URL_ONLY_NUMERIC_FEATURES))],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _bool_or_nan(value: Any) -> float:
    if value is None or pd.isna(value):
        return np.nan
    return float(bool(value))


__all__ = [
    "URL_ONLY_FEATURE_SCHEMA",
    "URL_ONLY_NUMERIC_FEATURES",
    "url_only_features",
    "analyzer_result_to_url_features",
    "make_url_feature_frame",
    "build_url_only_preprocessor",
]
