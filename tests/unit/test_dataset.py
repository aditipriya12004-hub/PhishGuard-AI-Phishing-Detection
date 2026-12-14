import pandas as pd
import pytest

from app.ml.dataset import DatasetError, load_csv_dataset, load_dataset_directory
from app.ml.feature_pipeline import FEATURE_SCHEMA


def test_loads_normalizes_deduplicates_and_derives_static_url_features(tmp_path):
    path = tmp_path / "labeled.csv"
    pd.DataFrame([
        {"URL": "https://shop.example.com/account", "Label": "legitimate"},
        {"URL": "http://verify-login.example.net/verify", "Label": "phishing"},
        {"URL": "http://verify-login.example.net/verify", "Label": "phishing"},
        {"URL": "https://ignored.example.org", "Label": None},
    ]).to_csv(path, index=False)

    dataset = load_csv_dataset(path)
    assert list(dataset.features.columns) == list(FEATURE_SCHEMA)
    assert dataset.labels.tolist() == [0, 1]
    assert dataset.report["rows_read"] == 4
    assert dataset.report["rows_after_deduplication"] == 3
    assert dataset.report["unlabeled_rows_dropped"] == 1
    assert dataset.report["url_features_derived_locally"] is True
    assert dataset.features.loc[1, "suspicious_keyword_count"] >= 1
    assert dataset.report["grouping_strategy"] == "registrable_domain_approximation"
    assert "certificate_issuer" in dataset.report["features_all_missing"]


def test_unmapped_csv_columns_are_reported_instead_of_silently_dropped(tmp_path):
    path = tmp_path / "phish-feed.csv"
    pd.DataFrame({
        "phish_id": ["p-1", "l-1"],
        "url": ["https://brand-one.example.com/login", "https://shop-two.example.net/"],
        "label": ["phishing", "legitimate"],
    }).to_csv(path, index=False)
    loaded = load_csv_dataset(path)
    assert loaded.report["column_mapping"]["url"] == "local URL feature extraction"
    assert loaded.report["ignored_columns"] == ["phish_id"]


def test_invalid_url_values_do_not_crash_feature_derivation(tmp_path):
    path = tmp_path / "bad-urls.csv"
    pd.DataFrame({
        "url": ["not a URL", "also not a URL"],
        "domain_age_days": [7, 900],
        "label": ["phishing", "legitimate"],
    }).to_csv(path, index=False)
    loaded = load_csv_dataset(path)
    assert loaded.features["total_url_length"].isna().all()
    assert loaded.report["url_features_derived_locally"] is True


def test_maps_uci_result_labels_and_skips_binned_url_length(tmp_path):
    path = tmp_path / "uci.csv"
    pd.DataFrame({
        "URL_Length": [-1, 1, -1, 1],
        "having_IP_Address": [-1, 1, -1, 1],
        "having_At_Symbol": [-1, 1, -1, 1],
        "SSLfinal_State": [1, -1, 1, -1],
        "domain_age_days": [21, 22, 23, 24],
        "Result": [1, -1, 1, -1],
    }).to_csv(path, index=False)
    dataset = load_csv_dataset(path)
    assert dataset.labels.tolist() == [0, 1, 0, 1]
    assert dataset.features["uses_ip_address"].tolist() == [0, 1, 0, 1]
    assert dataset.features["has_at_symbol"].tolist() == [0, 1, 0, 1]
    assert dataset.features["certificate_validity"].tolist() == [1, 0, 1, 0]
    assert dataset.features["total_url_length"].isna().all()
    assert dataset.report["skipped_columns"]["URL_Length"].startswith("encoded short/medium/long")
    assert dataset.report["column_mapping"]["having_IP_Address"] == "uses_ip_address"


@pytest.mark.parametrize(("values", "expected"), [
    (["phishing", "legitimate"], [1, 0]),
    (["PHISH", "Legit"], [1, 0]),
    (["malicious", "benign"], [1, 0]),
    (["malware", "good"], [1, 0]),
    (["fraud", "safe"], [1, 0]),
    (["bad", "clean"], [1, 0]),
    ([1, 0], [1, 0]),
    ([-1, 1], [1, 0]),
])
def test_supported_label_formats_are_normalized(values, expected, tmp_path):
    path = tmp_path / "labels.csv"
    pd.DataFrame({
        "url": ["https://alpha-one.example.com", "https://beta-two.example.net"],
        "Result": values,
    }).to_csv(path, index=False)
    loaded = load_csv_dataset(path)
    assert loaded.labels.tolist() == expected


def test_explicit_positive_label_maps_other_label_to_legitimate(tmp_path):
    path = tmp_path / "custom-labels.csv"
    pd.DataFrame({
        "url": ["https://alpha.example.com", "https://beta.example.net"],
        "target": ["dangerous", "approved"],
    }).to_csv(path, index=False)
    loaded = load_csv_dataset(path, positive_label="DANGEROUS")
    assert loaded.labels.tolist() == [1, 0]


def test_feature_only_dataset_reports_domain_separation_unavailable(tmp_path):
    path = tmp_path / "feature-only.csv"
    pd.DataFrame({
        "total_url_length": [42, 53],
        "domain_age_days": [3, 900],
        "label": ["phishing", "legitimate"],
    }).to_csv(path, index=False)
    loaded = load_csv_dataset(path)
    assert loaded.report["grouping_strategy"] == "unique_rows_url_missing"


def test_numeric_and_categorical_features_keep_distinct_types(tmp_path):
    path = tmp_path / "features.csv"
    pd.DataFrame({
        "total_url_length": [45, 140, 55, 160],
        "certificate_issuer": ["Trusted CA", "Unknown CA", "Trusted CA", "Unknown CA"],
        "dns_status": ["resolved", "timeout", "resolved", "timeout"],
        "domain_age_days": [100, 5, 110, 10],
        "target": ["legitimate", "phishing", "legitimate", "phishing"],
    }).to_csv(path, index=False)
    dataset = load_csv_dataset(path)
    assert pd.api.types.is_numeric_dtype(dataset.features["total_url_length"])
    assert pd.api.types.is_string_dtype(dataset.features["certificate_issuer"])
    assert dataset.features["certificate_issuer"].tolist()[0] == "Trusted CA"


@pytest.mark.parametrize("frame", [
    pd.DataFrame({"url": ["https://a.example", "https://b.example"]}),
    pd.DataFrame({"url": ["https://a.example", "https://b.example"], "label": ["phishing", "unknown"]}),
    pd.DataFrame({"unrelated": [1, 2], "label": ["legitimate", "phishing"]}),
    pd.DataFrame({"url": ["https://a.example", "https://b.example"], "label": ["phishing", "phishing"]}),
])
def test_rejects_invalid_or_incompatible_datasets(tmp_path, frame):
    path = tmp_path / "invalid.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(DatasetError):
        load_csv_dataset(path)


def test_rejects_empty_file_and_unknown_target_column(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(DatasetError):
        load_csv_dataset(empty)

    no_target = tmp_path / "no-target.csv"
    pd.DataFrame({"url_length": [20, 80]}).to_csv(no_target, index=False)
    with pytest.raises(DatasetError, match="target column"):
        load_csv_dataset(no_target)


def test_combines_separate_one_class_csvs_in_a_directory(tmp_path):
    pd.DataFrame({"url": ["https://shop.example.com"], "label": ["legitimate"]}).to_csv(tmp_path / "legit.csv", index=False)
    pd.DataFrame({"url": ["http://login-verify.example.net"], "label": ["phishing"]}).to_csv(tmp_path / "phish.csv", index=False)
    combined = load_dataset_directory(tmp_path)
    assert combined.labels.tolist() == [0, 1]
    assert combined.report["rows_used"] == 2


def test_empty_dataset_directory_reports_missing_data(tmp_path):
    with pytest.raises(DatasetError, match="No CSV datasets"):
        load_dataset_directory(tmp_path)
