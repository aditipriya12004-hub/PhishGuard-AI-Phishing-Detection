"""CSV loading, label normalization, and dataset-to-model feature mapping."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.analyzers.url_domain.url_analyzer import extract_static_url_features
from app.ml.feature_pipeline import FEATURE_SCHEMA, analyzer_result_to_features, make_feature_frame


class DatasetError(ValueError):
    """Raised when a CSV cannot be safely interpreted as a labeled dataset."""


@dataclass
class DatasetBundle:
    features: pd.DataFrame
    labels: pd.Series
    report: dict[str, Any]
    groups: pd.Series | None = None


TARGET_NAMES = ("label", "class", "result", "target", "is_phishing", "phishing", "category", "type", "status")
FEATURE_ALIASES = {
    "total_url_length": {"total_url_length", "url_length", "urllength", "length_of_url", "url_len"},
    "domain_length": {"domain_length", "domain_len", "hostname_length"},
    "number_of_dots": {"number_of_dots", "dot_count", "num_dots", "dots_in_domain"},
    "number_of_hyphens": {"number_of_hyphens", "hyphen_count", "num_hyphens"},
    "number_of_subdomains": {"number_of_subdomains", "num_subdomains", "subdomain_count"},
    "has_subdomains": {"has_subdomains", "having_sub_domain", "having_subdomain", "subdomain_present"},
    "uses_ip_address": {"uses_ip_address", "having_ip_address", "has_ip_address", "ip_address"},
    "suspicious_keyword_count": {"suspicious_keyword_count", "keyword_count", "suspicious_keywords_count"},
    "has_at_symbol": {"has_at_symbol", "having_at_symbol", "at_symbol"},
    "uses_url_shortener": {"uses_url_shortener", "shortening_service", "url_shortening_service"},
    "special_character_count": {"special_character_count", "num_special_chars", "special_chars"},
    "uses_https": {"uses_https", "is_https", "https_usage"},
    "https_available": {"https_available", "https_supported", "ssl_enabled"},
    "certificate_validity": {"certificate_validity", "cert_validity", "certificate_valid", "ssl_final_state", "sslfinal_state"},
    "certificate_is_expired": {"certificate_is_expired", "cert_expired", "expired_certificate"},
    "certificate_days_to_expiration": {"certificate_days_to_expiration", "cert_expiration_days", "days_to_expiry"},
    "certificate_issuer": {"certificate_issuer", "cert_issuer", "issuer"},
    "certificate_signature_algorithm": {"certificate_signature_algorithm", "signature_algorithm", "signature_algo"},
    "public_key_type": {"public_key_type", "key_type"},
    "public_key_size_bits": {"public_key_size_bits", "public_key_size", "key_size", "key_length"},
    "dns_resolved": {"dns_resolved", "dns_resolution_success", "dnsrecord"},
    "dns_record_count": {"dns_record_count", "number_of_dns_records"},
    "dns_a_record_count": {"dns_a_record_count", "a_record_count"},
    "dns_mx_record_count": {"dns_mx_record_count", "mx_record_count"},
    "dns_status": {"dns_status", "dns_resolution_status"},
    "domain_age_days": {"domain_age_days", "domain_age"},
}
ALIAS_TO_FEATURE = {alias: feature for feature, aliases in FEATURE_ALIASES.items() for alias in aliases}
BOOLEAN_FEATURES = {"uses_ip_address", "has_at_symbol", "uses_url_shortener", "uses_https", "https_available", "certificate_is_expired", "dns_resolved", "has_subdomains"}
POSITIVE_LABELS = {"phishing", "phish", "malicious", "malware", "fraud", "bad", "unsafe", "1"}
NEGATIVE_LABELS = {"legitimate", "legit", "benign", "safe", "good", "clean", "0"}


def normalize_column_name(name: Any) -> str:
    """Normalize header spelling to lowercase snake case."""
    value = re.sub(r"[^a-zA-Z0-9]+", "_", str(name).strip().lower()).strip("_")
    return re.sub(r"_+", "_", value)


def _find_target(columns: list[str], requested: str | None) -> str:
    normalized = {normalize_column_name(column): column for column in columns}
    if requested is not None:
        key = normalize_column_name(requested)
        if key not in normalized:
            raise DatasetError(f"Requested target column {requested!r} was not found.")
        return normalized[key]
    for candidate in TARGET_NAMES:
        if candidate in normalized:
            return normalized[candidate]
    raise DatasetError("Could not identify a target column; pass target_column explicitly (for example: label or Result).")


def _normalize_labels(values: pd.Series, positive_label: Any = None) -> tuple[pd.Series, dict[str, Any]]:
    present = values.dropna()
    if present.empty:
        raise DatasetError("The target column has no labeled rows.")
    mapped = pd.Series(index=values.index, dtype="float64")
    if positive_label is not None:
        positive_key = str(positive_label).strip().casefold()
        positive_numeric = pd.to_numeric(positive_label, errors="coerce")
        for index, value in values.items():
            if pd.isna(value):
                continue
            value_numeric = pd.to_numeric(value, errors="coerce")
            matches = str(value).strip().casefold() == positive_key
            if not pd.isna(positive_numeric) and not pd.isna(value_numeric):
                matches = float(value_numeric) == float(positive_numeric)
            mapped.at[index] = 1.0 if matches else 0.0
        return mapped, {"positive_label": positive_label, "negative_label": "all other non-missing labels"}

    text = present.astype(str).str.strip().str.casefold()
    unique = set(text.unique())
    if unique <= POSITIVE_LABELS | NEGATIVE_LABELS:
        for index, value in values.items():
            if pd.isna(value):
                continue
            mapped.at[index] = 1.0 if str(value).strip().casefold() in POSITIVE_LABELS else 0.0
        return mapped, {"positive_label": "phishing/malicious class", "negative_label": "legitimate/benign class"}

    numeric = pd.to_numeric(present, errors="coerce")
    if numeric.notna().all():
        classes = set(numeric.unique().tolist())
        if classes == {0, 1}:
            for index, value in values.items():
                if not pd.isna(value):
                    mapped.at[index] = float(value)
            return mapped, {"positive_label": 1, "negative_label": 0}
        if classes == {-1, 1}:
            # UCI phishing URL datasets encode phishing as -1 and legitimate as 1.
            for index, value in values.items():
                if not pd.isna(value):
                    mapped.at[index] = 1.0 if float(value) == -1 else 0.0
            return mapped, {"positive_label": -1, "negative_label": 1, "source_convention": "UCI phishing Result"}

    raise DatasetError(f"Unrecognized or ambiguous target labels: {sorted(unique)!r}. Supply positive_label explicitly.")


def _canonical_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    normalized = frame.copy()
    normalized.columns = [normalize_column_name(column) for column in frame.columns]
    if normalized.columns.duplicated().any():
        normalized = normalized.T.groupby(level=0, sort=False).first().T
    features: dict[str, Any] = {}
    for canonical in FEATURE_SCHEMA:
        aliases = FEATURE_ALIASES.get(canonical, {canonical}) | {canonical}
        matches = [name for name in aliases if name in normalized.columns]
        if matches:
            # If more than one equivalent column is present, use the first nonmissing value.
            values = normalized[matches].bfill(axis=1).iloc[:, 0]
            # UCI's URL_Length is commonly a short/medium/long category (-1/0/1),
            # not a character count. Do not silently treat those codes as lengths.
            if canonical == "total_url_length" and set(pd.to_numeric(values, errors="coerce").dropna().unique()) <= {-1, 0, 1}:
                continue
            # UCI's SSLfinal_State uses -1/0/1 security classes; map the two
            # non-valid states to the same false value used at live inference.
            if canonical == "certificate_validity" and "sslfinal_state" in matches:
                values = pd.to_numeric(values, errors="coerce").map(lambda value: 1 if value == 1 else 0 if value in {-1, 0} else np.nan)
            if canonical in BOOLEAN_FEATURES:
                values = _boolean_values(values)
            features[canonical] = values
    derived_url = False
    url_column = next((name for name in ("url", "website", "web_address", "uri") if name in normalized.columns), None)
    if url_column:
        extracted_rows = []
        for value in normalized[url_column]:
            if not isinstance(value, str) or not value.strip():
                extracted_rows.append({})
                continue
            static = extract_static_url_features(value)
            if not static["valid_url"]:
                extracted_rows.append({})
                continue
            derived_rows = analyzer_result_to_features({"url_features": static["url_features"], "domain": {"name": static["domain_name"], "number_of_subdomains": static["url_features"]["number_of_subdomains"]}})
            extracted_rows.append(derived_rows)
        derived = pd.DataFrame(extracted_rows, index=normalized.index)
        for name in FEATURE_SCHEMA:
            if name not in features:
                features[name] = derived[name] if name in derived.columns else pd.Series(np.nan, index=normalized.index)
                derived_url = True
            elif name in derived:
                features[name] = pd.Series(features[name], index=normalized.index).where(pd.Series(features[name], index=normalized.index).notna(), derived[name])
                derived_url = True
    return make_feature_frame(pd.DataFrame(features, index=normalized.index)), derived_url


def _audit_source_columns(frame: pd.DataFrame) -> dict[str, Any]:
    """Make normalized, mapped, skipped, and ignored CSV columns explicit."""
    url_columns = {"url", "website", "web_address", "uri"}
    mapped: dict[str, str] = {}
    ignored: list[str] = []
    skipped: dict[str, str] = {}
    for position, source_name in enumerate(frame.columns):
        normalized = normalize_column_name(source_name)
        if normalized in url_columns:
            mapped[str(source_name)] = "local URL feature extraction"
            continue
        canonical = normalized if normalized in FEATURE_SCHEMA else ALIAS_TO_FEATURE.get(normalized)
        if canonical is None:
            ignored.append(str(source_name))
            continue
        if canonical == "total_url_length":
            codes = set(pd.to_numeric(frame.iloc[:, position], errors="coerce").dropna().unique())
            if codes and codes <= {-1, 0, 1}:
                skipped[str(source_name)] = "encoded short/medium/long category; not a raw URL character count"
                continue
        mapped[str(source_name)] = canonical
    return {"column_mapping": mapped, "ignored_columns": ignored, "skipped_columns": skipped}


def _boolean_values(values: pd.Series) -> pd.Series:
    true_values = {"true", "yes", "y", "present", "phishing", "resolved"}
    false_values = {"false", "no", "n", "absent", "legitimate", "not_resolved"}

    def convert(value: Any) -> Any:
        if pd.isna(value):
            return np.nan
        if isinstance(value, (bool, np.bool_)):
            return int(value)
        if isinstance(value, (int, float, np.number)):
            if value in {-1, 0}:
                return 0
            if value == 1:
                return 1
            return np.nan
        text = str(value).strip().casefold()
        if text in true_values:
            return 1
        if text in false_values:
            return 0
        return pd.to_numeric(text, errors="coerce")

    return values.map(convert)


def load_csv_dataset(
    path: str | Path,
    target_column: str | None = None,
    positive_label: Any = None,
    require_both_classes: bool = True,
) -> DatasetBundle:
    """Load one labeled CSV, deduplicate rows, and map it into the fixed schema."""
    path = Path(path)
    if not path.is_file():
        raise DatasetError(f"Dataset CSV was not found: {path}")
    try:
        raw = pd.read_csv(path)
    except Exception as exc:
        raise DatasetError(f"Could not read CSV {path}: {exc}") from exc
    if raw.empty:
        raise DatasetError(f"Dataset CSV is empty: {path}")
    raw.columns = [str(column).strip() for column in raw.columns]
    target = _find_target(list(raw.columns), target_column)
    rows_read = len(raw)
    raw = raw.drop_duplicates().reset_index(drop=True)
    labels, label_mapping = _normalize_labels(raw[target], positive_label)
    keep = labels.notna()
    dropped_unlabeled = int((~keep).sum())
    labels = labels[keep].astype("int64").reset_index(drop=True)
    feature_rows = raw.loc[keep].drop(columns=[target]).reset_index(drop=True)
    features, derived_url = _canonical_features(feature_rows)
    column_audit = _audit_source_columns(feature_rows)
    if features.empty:
        raise DatasetError("No feature rows were produced from the dataset.")
    if require_both_classes and labels.nunique() < 2:
        raise DatasetError("Training requires both legitimate and phishing labels; only one class was found.")
    present_features = [name for name in FEATURE_SCHEMA if features[name].notna().any()]
    if not present_features:
        raise DatasetError("No compatible model features were found. Include analyzer feature columns or a URL column.")
    report = {
        "source": str(path),
        "rows_read": rows_read,
        "rows_after_deduplication": len(raw),
        "rows_used": len(labels),
        "unlabeled_rows_dropped": dropped_unlabeled,
        "target_column": target,
        "label_mapping": label_mapping,
        "phishing_rows": int((labels == 1).sum()),
        "legitimate_rows": int((labels == 0).sum()),
        "features_present": present_features,
        "features_all_missing": [name for name in FEATURE_SCHEMA if features[name].isna().all()],
        "url_features_derived_locally": derived_url,
        **column_audit,
    }
    normalized_columns = {normalize_column_name(column): column for column in feature_rows.columns}
    url_column = next((normalized_columns[name] for name in ("url", "website", "web_address", "uri") if name in normalized_columns), None)
    groups = []
    if url_column:
        for row_index, value in enumerate(feature_rows[url_column]):
            static = extract_static_url_features(value) if isinstance(value, str) else {"valid_url": False}
            if static.get("valid_url"):
                host = static["domain_name"]
                parts = host.split(".")
                # Group by a simple registrable-domain approximation, matching
                # the analyzer's documented last-two-label subdomain heuristic.
                group = host if static["url_features"]["uses_ip_address"] or len(parts) < 2 else ".".join(parts[-2:])
                groups.append(f"domain:{group}")
            else:
                groups.append(f"{path.name}:row:{row_index}")
    else:
        groups = [f"{path.name}:row:{row_index}" for row_index in range(len(feature_rows))]
    report["domain_groups"] = len(set(groups))
    report["grouping_strategy"] = "registrable_domain_approximation" if url_column else "unique_rows_url_missing"
    return DatasetBundle(features=features.reset_index(drop=True), labels=labels, report=report, groups=pd.Series(groups))


def load_dataset_directory(directory: str | Path, target_column: str | None = None, positive_label: Any = None) -> DatasetBundle:
    """Load and combine all CSVs in a directory, preserving source label rules."""
    directory = Path(directory)
    files = sorted(path for path in directory.glob("*.csv") if path.is_file())
    if not files:
        raise DatasetError(f"No CSV datasets found in {directory}. Add a labeled CSV with both classes.")
    bundles = [load_csv_dataset(path, target_column=target_column, positive_label=positive_label, require_both_classes=False) for path in files]
    features = pd.concat([bundle.features for bundle in bundles], ignore_index=True)
    labels = pd.concat([bundle.labels for bundle in bundles], ignore_index=True)
    groups = pd.concat([bundle.groups for bundle in bundles if bundle.groups is not None], ignore_index=True)
    combined = pd.concat([features, labels.rename("label"), groups.rename("_group_id")], axis=1).drop_duplicates().reset_index(drop=True)
    groups = combined.pop("_group_id")
    labels = combined.pop("label").astype("int64")
    features = make_feature_frame(combined)
    if labels.nunique() < 2:
        raise DatasetError("Combined datasets must contain both legitimate and phishing labels.")
    grouping_strategies = {bundle.report.get("grouping_strategy", "unknown") for bundle in bundles}
    grouping_strategy = grouping_strategies.pop() if len(grouping_strategies) == 1 else "mixed_sources"
    return DatasetBundle(
        features,
        labels,
        {
            "sources": [bundle.report for bundle in bundles],
            "rows_used": len(labels),
            "phishing_rows": int((labels == 1).sum()),
            "legitimate_rows": int((labels == 0).sum()),
            "features_present": [name for name in FEATURE_SCHEMA if features[name].notna().any()],
            "features_all_missing": [name for name in FEATURE_SCHEMA if features[name].isna().all()],
            "grouping_strategy": grouping_strategy,
        },
        groups=groups,
    )
