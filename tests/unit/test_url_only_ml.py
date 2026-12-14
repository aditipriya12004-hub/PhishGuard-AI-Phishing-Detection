"""URL-only model tests use explicitly synthetic temporary fixtures only."""

import json

import pandas as pd
import pytest

from app.ml.predictor import load_model, predict_analyzer_result
from app.ml.url_only_feature_pipeline import (
    URL_ONLY_FEATURE_SCHEMA,
    make_url_feature_frame,
    url_only_features,
)
from app.ml.url_only_predictor import load_url_only_model, predict_url_only_features
from app.ml.url_only_training import _load_url_dataset, train_url_only_models


def url_rows(each=14):
    rows = []
    for index in range(each):
        rows.append({"url": f"https://shop{index}.legit{index}.org/products", "label": "legitimate"})
        rows.append({"url": f"http://secure-login{index}.phish{index}.net/account/verify", "label": "phishing"})
    return rows


def test_url_features_are_local_and_match_declared_schema(monkeypatch):
    from app.analyzers.url_domain import url_analyzer

    monkeypatch.setattr(url_analyzer, "_resolve_dns", lambda *args: pytest.fail("URL-only extraction must not resolve DNS"))
    result = url_only_features("https://secure-login.example.net/account/verify")
    assert tuple(result) == URL_ONLY_FEATURE_SCHEMA
    assert result["uses_https"] == 1
    assert result["has_subdomains"] == 1
    assert result["suspicious_keyword_count"] == 2
    assert tuple(url_only_features("not a valid url")) == URL_ONLY_FEATURE_SCHEMA
    assert pd.isna(url_only_features("not a valid url")["total_url_length"])


def test_url_only_training_saves_both_models_and_supported_metrics(tmp_path):
    csv_path = tmp_path / "labeled_urls.csv"
    pd.DataFrame(url_rows()).to_csv(csv_path, index=False)
    models_dir = tmp_path / "models"
    report = train_url_only_models(csv_path, models_dir=models_dir)
    assert (models_dir / "url_only_random_forest.joblib").is_file()
    assert (models_dir / "url_only_svm.joblib").is_file()
    assert (models_dir / "url_only_training_report.json").is_file()
    assert report["feature_schema"] == list(URL_ONLY_FEATURE_SCHEMA)
    assert report["split"]["domain_separation_available"] is True
    for model_metrics in report["models"].values():
        assert set(model_metrics) >= {"accuracy", "precision", "recall", "f1_score", "confusion_matrix", "roc_auc"}
        assert model_metrics["roc_auc"] is None or 0 <= model_metrics["roc_auc"] <= 1
    saved = json.loads((models_dir / "url_only_training_report.json").read_text())
    assert saved["model_family"] == "url_only"


@pytest.mark.parametrize("name", ["random_forest", "svm"])
def test_url_only_model_load_prediction_and_schema_consistency(tmp_path, name):
    csv_path = tmp_path / "urls.csv"
    pd.DataFrame(url_rows()).to_csv(csv_path, index=False)
    train_url_only_models(csv_path, models_dir=tmp_path / "models")
    artifact = load_url_only_model(name, tmp_path / "models")
    assert artifact["metadata"]["feature_schema"] == list(URL_ONLY_FEATURE_SCHEMA)
    result = predict_url_only_features(url_only_features("https://safe.example.org/"), name, tmp_path / "models")
    assert result["model_family"] == "url_only"
    assert result["prediction"] in {"phishing", "legitimate"}
    assert list(make_url_feature_frame({}).columns) == list(URL_ONLY_FEATURE_SCHEMA)


def test_missing_url_features_are_imputed_and_domain_split_isolated(tmp_path):
    rows = url_rows()
    rows[0]["url"] = None
    path = tmp_path / "urls_missing.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    bundle = _load_url_dataset(path, None, None)
    assert bundle.report["invalid_urls_excluded"] == 1
    assert bundle.features.notna().all().all()
    report = train_url_only_models(path, models_dir=tmp_path / "models")
    assert report["split"]["domain_separation_available"] is True
    # Every URL domain is unique in this fixture, while the training splitter
    # still enforces disjoint group ids for all parseable URLs.
    from app.ml.training import _grouped_holdout_indices

    train_ids, test_ids = _grouped_holdout_indices(bundle, 0.2)
    assert set(bundle.groups.iloc[train_ids]).isdisjoint(set(bundle.groups.iloc[test_ids]))


def test_training_ignores_precomputed_feature_columns(tmp_path):
    rows = [
        {"url": f"https://good{index}.example.org/shop", "url_len": -999, "is_https": 0, "label": 0}
        for index in range(4)
    ] + [
        {"url": f"http://bad{index}.example.net/verify", "url_len": 999999, "is_https": 1, "label": 1}
        for index in range(4)
    ]
    path = tmp_path / "precomputed.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    bundle = _load_url_dataset(path, None, None)
    actual_good = bundle.features.iloc[0]
    assert actual_good["total_url_length"] == len("https://good0.example.org/shop")
    assert actual_good["total_url_length"] != -999
    assert actual_good["uses_https"] == 1
    assert bundle.report["precomputed_feature_columns_used"] == []


def test_main_predictor_selects_url_only_and_preserves_original_artifacts(tmp_path):
    csv_path = tmp_path / "urls.csv"
    pd.DataFrame(url_rows()).to_csv(csv_path, index=False)
    models_dir = tmp_path / "models"
    train_url_only_models(csv_path, models_dir=models_dir)
    result = predict_analyzer_result(
        {"url_features": {"total_url_length": 45, "uses_https": True, "suspicious_keywords": []}},
        model_name="random_forest",
        models_dir=models_dir,
        model_family="url_only",
    )
    assert result["model_family"] == "url_only"
    with pytest.raises(FileNotFoundError):
        load_model("random_forest", models_dir)
