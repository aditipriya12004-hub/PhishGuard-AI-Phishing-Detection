"""Development smoke tests use an explicitly synthetic fixture, never real data."""

import json

import joblib
import pandas as pd
import pytest
from app.ml.dataset import load_csv_dataset
from app.ml.feature_pipeline import FEATURE_SCHEMA, NUMERIC_FEATURES
from app.ml.predictor import load_model, predict_analyzer_result, predict_features
from app.ml.training import _grouped_holdout_indices, _training_pipelines, train_models


def synthetic_rows(count_per_class=18):
    rows = []
    for index in range(count_per_class):
        rows.append({
            "url": f"https://store-{index}.example-{index}.org/catalog/item-{index}",
            "label": "legitimate",
            "domain_age_days": 1200 + index * 13,
            "certificate_issuer": "Campus Trust CA",
            "certificate_signature_algorithm": "sha256",
            "public_key_type": "RSA",
            "public_key_size_bits": 2048,
            "dns_status": "resolved",
        })
        rows.append({
            "url": f"http://secure-login-{index}.phish-{index}.net/account/verify-{index}",
            "label": "phishing",
            "domain_age_days": 4 + index,
            "certificate_issuer": "Unknown CA",
            "certificate_signature_algorithm": "sha1",
            "public_key_type": "RSA",
            "public_key_size_bits": 512,
            "dns_status": "dns_error",
        })
    return rows


@pytest.fixture
def trained_artifacts(tmp_path):
    """Train-only synthetic data under pytest tmp_path; never committed as real data."""
    csv_path = tmp_path / "synthetic_development_only.csv"
    pd.DataFrame(synthetic_rows()).to_csv(csv_path, index=False)
    models_dir = tmp_path / "models"
    report = train_models(csv_path, models_dir=models_dir)
    return csv_path, models_dir, report


def test_synthetic_csv_trains_random_forest_and_svm_and_saves_artifacts(trained_artifacts):
    _, models_dir, report = trained_artifacts
    assert (models_dir / "random_forest.joblib").is_file()
    assert (models_dir / "svm.joblib").is_file()
    assert (models_dir / "training_report.json").is_file()
    assert set(report["models"]) == {"random_forest", "svm"}
    saved_report = json.loads((models_dir / "training_report.json").read_text())
    assert saved_report["dataset"]["source"].endswith("synthetic_development_only.csv")
    assert saved_report["dataset"]["rows_used"] == len(synthetic_rows())
    assert report["split"]["strategy"] == "registrable-domain-grouped holdout"
    assert report["split"]["domain_separation_available"] is True
    # These metrics are smoke-test outputs from synthetic data, not real accuracy claims.
    assert set(report["models"]["random_forest"]) >= {"accuracy", "phishing_precision", "phishing_recall", "phishing_f1"}


@pytest.mark.parametrize("model_name", ["random_forest", "svm"])
def test_model_artifact_load_and_inference_handles_missing_features(trained_artifacts, model_name):
    _, models_dir, _ = trained_artifacts
    artifact = load_model(model_name, models_dir)
    assert artifact["metadata"]["feature_schema"] == list(FEATURE_SCHEMA)
    result = predict_features({"total_url_length": 100, "certificate_issuer": "Unknown CA"}, model_name, models_dir)
    assert result["model"] == model_name
    assert result["prediction"] in {"phishing", "legitimate"}
    assert isinstance(result["is_phishing"], bool)
    assert result["phishing_probability"] is None or 0 <= result["phishing_probability"] <= 1


def test_live_analyzer_features_map_to_exact_training_schema(trained_artifacts):
    _, models_dir, _ = trained_artifacts
    dataset = load_csv_dataset(trained_artifacts[0])
    assert list(dataset.features.columns) == list(FEATURE_SCHEMA)
    analyzer_result = {
        "url_features": {
            "total_url_length": 93,
            "domain_length": 25,
            "number_of_dots": 2,
            "number_of_hyphens": 2,
            "number_of_subdomains": 0,
            "uses_ip_address": False,
            "suspicious_keywords": ["login", "verify"],
            "has_at_symbol": False,
            "uses_url_shortener": False,
            "special_character_count": 12,
            "uses_https": False,
        },
        "domain": {
            "name": "secure-login.example.net",
            "number_of_subdomains": 0,
            "age_days": None,
            "dns_resolution": {"status": "timeout", "records": {"A": [], "MX": []}},
        },
        "tls_analysis": {
            "https_supported": False,
            "verification": {"verified": False},
            "certificate": None,
        },
    }
    result = predict_analyzer_result(analyzer_result, "random_forest", models_dir)
    assert result["prediction"] in {"phishing", "legitimate"}
    assert result["metadata"]["feature_schema"] == list(FEATURE_SCHEMA)


def test_preprocessing_is_fitted_only_after_train_test_split(trained_artifacts):
    csv_path, models_dir, _ = trained_artifacts
    dataset = load_csv_dataset(csv_path)
    train_indices, test_indices = _grouped_holdout_indices(dataset, 0.2)
    X_train = dataset.features.iloc[train_indices]
    train_groups = set(dataset.groups.iloc[train_indices])
    test_groups = set(dataset.groups.iloc[test_indices])
    assert train_groups.isdisjoint(test_groups)
    artifact = load_model("random_forest", models_dir)
    numeric_pipeline = artifact["pipeline"].named_steps["preprocessor"].named_transformers_["numeric"]
    actual = numeric_pipeline.named_steps["imputer"].statistics_[NUMERIC_FEATURES.index("domain_age_days")]
    expected = X_train["domain_age_days"].median()
    assert actual == expected


def test_prediction_missing_certificate_is_not_encoded_as_invalid_or_expired(trained_artifacts):
    _, models_dir, _ = trained_artifacts
    analyzer_result = {
        "url_features": {"total_url_length": 60, "uses_https": True, "suspicious_keywords": []},
        "domain": {"name": "site.example.org", "age_days": None, "dns_resolution": {"status": "timeout", "records": {}}},
        "tls_analysis": {"https_supported": True, "verification": {"verified": False}, "certificate": None},
    }
    result = predict_analyzer_result(analyzer_result, "svm", models_dir)
    assert result["prediction"] in {"phishing", "legitimate"}
    # The model may classify the other signals, but certificate absence remains unknown.
    artifact = load_model("svm", models_dir)
    from app.ml.feature_pipeline import analyzer_result_to_features

    features = analyzer_result_to_features(analyzer_result)
    assert features["certificate_validity"] is None
    assert features["certificate_is_expired"] is None
    assert features["domain_age_days"] is None


def test_training_rejects_invalid_test_fraction_and_single_class_data(tmp_path):
    csv_path = tmp_path / "single_class.csv"
    pd.DataFrame({"url": ["https://a.example.com", "https://b.example.org"], "label": ["legitimate", "legitimate"]}).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="both legitimate and phishing"):
        train_models(csv_path, models_dir=tmp_path / "models")
    with pytest.raises(ValueError, match="test_size"):
        train_models(csv_path, models_dir=tmp_path / "models", test_size=1.0)


def test_both_estimators_apply_balanced_class_weights():
    pipelines = _training_pipelines()
    for pipeline in pipelines.values():
        assert pipeline.named_steps["classifier"].class_weight == "balanced"


def test_predictor_rejects_saved_model_with_incompatible_feature_schema(trained_artifacts):
    _, models_dir, _ = trained_artifacts
    model_path = models_dir / "random_forest.joblib"
    artifact = joblib.load(model_path)
    artifact["metadata"]["feature_schema"] = ["total_url_length", "label"]
    joblib.dump(artifact, model_path)
    with pytest.raises(ValueError, match="feature schema"):
        predict_features({"total_url_length": 50}, "random_forest", models_dir)


def test_feature_only_training_does_not_claim_domain_separation(tmp_path):
    path = tmp_path / "feature_only.csv"
    rows = synthetic_rows()
    for row in rows:
        row.pop("url")
    pd.DataFrame(rows).to_csv(path, index=False)
    report = train_models(path, models_dir=tmp_path / "models")
    assert report["split"]["strategy"] == "grouped holdout; domain separation unavailable because URL data is missing"
    assert report["split"]["domain_separation_available"] is False
    assert report["split"]["domain_groups_in_test"] is None
