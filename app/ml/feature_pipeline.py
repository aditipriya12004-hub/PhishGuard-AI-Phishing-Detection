"""Shared model feature schema and sklearn preprocessing pipeline."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# This exact schema is used for CSV preprocessing and live analyzer inference.
NUMERIC_FEATURES = (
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
    "https_available",
    "certificate_validity",
    "certificate_is_expired",
    "certificate_days_to_expiration",
    "public_key_size_bits",
    "dns_resolved",
    "dns_record_count",
    "dns_a_record_count",
    "dns_mx_record_count",
    "domain_age_days",
)
CATEGORICAL_FEATURES = (
    "certificate_issuer",
    "certificate_signature_algorithm",
    "public_key_type",
    "dns_status",
)
FEATURE_SCHEMA = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def make_feature_frame(records: Any) -> pd.DataFrame:
    """Select and type the canonical columns, filling absent fields as missing."""
    if isinstance(records, pd.DataFrame):
        source = records.copy()
    elif isinstance(records, Mapping):
        source = pd.DataFrame([records])
    else:
        source = pd.DataFrame(records)
    for name in FEATURE_SCHEMA:
        if name not in source:
            source[name] = np.nan
    frame = source.loc[:, FEATURE_SCHEMA].copy()
    for name in NUMERIC_FEATURES:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    for name in CATEGORICAL_FEATURES:
        frame[name] = frame[name].map(lambda value: np.nan if pd.isna(value) else str(value))
    return frame


def build_preprocessor() -> ColumnTransformer:
    """Impute absent dataset signals, scale numbers, and encode categories."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown", keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, list(NUMERIC_FEATURES)),
            ("categorical", categorical, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def analyzer_result_to_features(analysis: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten URL/domain/TLS analyzer output into the canonical model schema."""
    url_features = analysis.get("url_features") or {}
    domain = analysis.get("domain") or {}
    dns = domain.get("dns_resolution") or {}
    records = dns.get("records") or {}
    tls = analysis.get("tls_analysis") or {}
    certificate = tls.get("certificate") or {}
    verification = tls.get("verification") or {}
    issuer = certificate.get("issuer") or {}
    issuer_values = [str(value) for values in issuer.values() for value in (values if isinstance(values, list) else [values])]

    expiration_days = None
    expiration = certificate.get("expires_at")
    if expiration:
        try:
            from datetime import datetime, timezone

            expires = datetime.fromisoformat(str(expiration).replace("Z", "+00:00"))
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
            expiration_days = (expires - datetime.now(timezone.utc)).total_seconds() / 86400
        except (TypeError, ValueError):
            expiration_days = None

    cert_validity = certificate.get("is_currently_valid")
    if cert_validity is not None:
        cert_validity = bool(cert_validity and verification.get("verified", False))
    dns_status = dns.get("status")
    dns_count = sum(len(values or []) for values in records.values())
    return {
        "total_url_length": url_features.get("total_url_length"),
        "domain_length": url_features.get("domain_length"),
        "number_of_dots": url_features.get("number_of_dots"),
        "number_of_hyphens": url_features.get("number_of_hyphens"),
        "number_of_subdomains": domain.get("number_of_subdomains", url_features.get("number_of_subdomains")),
        "has_subdomains": _as_number((domain.get("number_of_subdomains", url_features.get("number_of_subdomains", 0)) or 0) > 0),
        "uses_ip_address": _as_number(url_features.get("uses_ip_address")),
        "suspicious_keyword_count": len(url_features.get("suspicious_keywords") or []),
        "has_at_symbol": _as_number(url_features.get("has_at_symbol")),
        "uses_url_shortener": _as_number(url_features.get("uses_url_shortener")),
        "special_character_count": url_features.get("special_character_count"),
        "uses_https": _as_number(url_features.get("uses_https")),
        "https_available": _as_number(tls.get("https_supported")),
        "certificate_validity": _as_number(cert_validity),
        "certificate_is_expired": _as_number(certificate.get("is_expired")),
        "certificate_days_to_expiration": expiration_days,
        "certificate_issuer": ", ".join(issuer_values) if issuer_values else None,
        "certificate_signature_algorithm": certificate.get("signature_algorithm"),
        "public_key_type": (certificate.get("public_key") or {}).get("type"),
        "public_key_size_bits": (certificate.get("public_key") or {}).get("size_bits"),
        "dns_resolved": _as_number(dns_status == "resolved" if dns_status is not None else None),
        "dns_record_count": dns_count if dns_status is not None else None,
        "dns_a_record_count": len(records.get("A") or []) if dns_status is not None else None,
        "dns_mx_record_count": len(records.get("MX") or []) if dns_status is not None else None,
        "dns_status": dns_status,
        "domain_age_days": domain.get("age_days"),
    }


def _as_number(value: Any) -> float | None:
    if value is None:
        return None
    return float(bool(value)) if isinstance(value, (bool, np.bool_)) else value
