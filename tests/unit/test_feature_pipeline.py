import numpy as np
import pandas as pd

from app.ml.feature_pipeline import (
    CATEGORICAL_FEATURES,
    FEATURE_SCHEMA,
    NUMERIC_FEATURES,
    analyzer_result_to_features,
    build_preprocessor,
    make_feature_frame,
)


def test_schema_has_numeric_and_categorical_features_without_duplicates():
    assert len(FEATURE_SCHEMA) == len(set(FEATURE_SCHEMA))
    assert set(NUMERIC_FEATURES).isdisjoint(CATEGORICAL_FEATURES)
    assert set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES) == set(FEATURE_SCHEMA)


def test_make_feature_frame_types_values_and_missing_features():
    frame = make_feature_frame({
        "total_url_length": "123",
        "uses_https": True,
        "certificate_issuer": "Example CA",
        "unexpected_column": "ignored",
    })
    assert list(frame.columns) == list(FEATURE_SCHEMA)
    assert frame.loc[0, "total_url_length"] == 123
    assert frame.loc[0, "uses_https"] == 1
    assert frame.loc[0, "certificate_issuer"] == "Example CA"
    assert pd.isna(frame.loc[0, "domain_age_days"])
    assert "unexpected_column" not in frame


def test_analyzer_conversion_preserves_missing_certificate_as_missing():
    result = analyzer_result_to_features({
        "url_features": {
            "total_url_length": 47,
            "domain_length": 15,
            "number_of_subdomains": 0,
            "uses_ip_address": False,
            "suspicious_keywords": [],
            "has_at_symbol": False,
            "uses_url_shortener": False,
            "special_character_count": 5,
            "uses_https": True,
        },
        "domain": {"name": "example.com", "age_days": None, "number_of_subdomains": 0, "dns_resolution": {"status": "timeout", "records": {}}},
        "tls_analysis": {"https_supported": True, "verification": {"verified": False}, "certificate": None},
    })
    assert result["https_available"] == 1
    assert result["certificate_validity"] is None
    assert result["certificate_is_expired"] is None
    assert result["certificate_days_to_expiration"] is None
    assert result["domain_age_days"] is None


def test_preprocessor_handles_missing_values_and_categorical_columns():
    frame = pd.DataFrame([
        {"total_url_length": 40, "certificate_issuer": "CA A", "dns_status": "resolved"},
        {"total_url_length": 100, "certificate_issuer": None, "dns_status": "timeout"},
        {"total_url_length": None, "certificate_issuer": "CA B", "dns_status": None},
    ])
    canonical = make_feature_frame(frame)
    transformer = build_preprocessor()
    transformed = transformer.fit_transform(canonical)
    assert transformed.shape[0] == 3
    assert np.isfinite(transformed).all()
    # One-hot encoding creates more output columns than the numerical inputs.
    assert transformed.shape[1] > len(NUMERIC_FEATURES)
    # Unknown category values are ignored by the fitted encoder.
    changed = canonical.iloc[[0]].copy()
    changed.loc[:, "certificate_issuer"] = "Unseen CA"
    assert transformer.transform(changed).shape[0] == 1
