# Preparing a real phishing dataset

## Current data status

There is no real dataset in `data/raw/` or `data/processed/` at present. The development-only synthetic fixture lives in pytest's temporary directory; it is not project training data and its smoke-test metrics are not real-world performance results.

Before training, record the data source, download or collection date, license, label meaning, class counts, and any filtering in a provenance note. Keep restricted or sensitive datasets out of version control; `data/raw/` is git-ignored.

## Accepted CSV shape

The loader reads comma-separated CSV files with a header row using `pandas.read_csv`. It expects one sample per row and a target column. A recommended URL-list format is:

```csv
url,label
https://shop.example.org/products,legitimate
http://account-check.example.net/login,phishing
```

The URL column is optional when the CSV already contains one or more compatible feature columns. Supported URL column names are `url`, `website`, `web_address`, and `uri` (headers are normalized, so case and spaces do not matter). URL-only input is analyzed locally during loading: it does not perform DNS, WHOIS, HTTPS, or certificate connections.

### Target column names

If `--target` is omitted, the loader checks these normalized names in order: `label`, `class`, `result`, `target`, `is_phishing`, `phishing`, `category`, `type`, `status`. Otherwise, use `--target COLUMN` to select the exact source column after header normalization.

### Accepted target values

Automatic mapping accepts these case-insensitive text values:

| Phishing (`1`) | Legitimate (`0`) |
|---|---|
| `phishing`, `phish`, `malicious`, `malware`, `fraud`, `bad`, `unsafe`, `1` | `legitimate`, `legit`, `benign`, `safe`, `good`, `clean`, `0` |

Numeric `{0, 1}` labels map `1` to phishing. The UCI `Result` convention `{-1, 1}` maps `-1` to phishing and `1` to legitimate. For other two-class values, pass `--positive-label VALUE`; that exact value is mapped to phishing and every other non-missing value to legitimate. Do not use this option on a multi-class target without first making the label semantics explicit. Rows with missing labels are dropped. A single CSV used directly for training must contain both classes; a directory can combine one-class CSVs if each has a recognized target column and labels.

## Canonical model feature schema

Training, saved model metadata, and inference use this exact ordered schema from `app/ml/feature_pipeline.py`:

**Numeric (22):** `total_url_length`, `domain_length`, `number_of_dots`, `number_of_hyphens`, `number_of_subdomains`, `has_subdomains`, `uses_ip_address`, `suspicious_keyword_count`, `has_at_symbol`, `uses_url_shortener`, `special_character_count`, `uses_https`, `https_available`, `certificate_validity`, `certificate_is_expired`, `certificate_days_to_expiration`, `public_key_size_bits`, `dns_resolved`, `dns_record_count`, `dns_a_record_count`, `dns_mx_record_count`, `domain_age_days`.

**Categorical (4):** `certificate_issuer`, `certificate_signature_algorithm`, `public_key_type`, `dns_status`.

The CSV may use those canonical names or these known aliases (header normalization is applied):

| Canonical feature | Accepted source column names |
|---|---|
| `total_url_length` | `total_url_length`, `url_length`, `urllength`, `length_of_url`, `url_len` |
| `domain_length` | `domain_length`, `domain_len`, `hostname_length` |
| `number_of_dots` | `number_of_dots`, `dot_count`, `num_dots`, `dots_in_domain` |
| `number_of_hyphens` | `number_of_hyphens`, `hyphen_count`, `num_hyphens` |
| `number_of_subdomains` | `number_of_subdomains`, `num_subdomains`, `subdomain_count` |
| `has_subdomains` | `has_subdomains`, `having_sub_domain`, `having_subdomain`, `subdomain_present` |
| `uses_ip_address` | `uses_ip_address`, `having_ip_address`, `has_ip_address`, `ip_address` |
| `suspicious_keyword_count` | `suspicious_keyword_count`, `keyword_count`, `suspicious_keywords_count` |
| `has_at_symbol` | `has_at_symbol`, `having_at_symbol`, `at_symbol` |
| `uses_url_shortener` | `uses_url_shortener`, `shortening_service`, `url_shortening_service` |
| `special_character_count` | `special_character_count`, `num_special_chars`, `special_chars` |
| `uses_https` | `uses_https`, `is_https`, `https_usage` |
| `https_available` | `https_available`, `https_supported`, `ssl_enabled` |
| `certificate_validity` | `certificate_validity`, `cert_validity`, `certificate_valid`, `ssl_final_state`, `sslfinal_state` |
| `certificate_is_expired` | `certificate_is_expired`, `cert_expired`, `expired_certificate` |
| `certificate_days_to_expiration` | `certificate_days_to_expiration`, `cert_expiration_days`, `days_to_expiry` |
| `certificate_issuer` | `certificate_issuer`, `cert_issuer`, `issuer` |
| `certificate_signature_algorithm` | `certificate_signature_algorithm`, `signature_algorithm`, `signature_algo` |
| `public_key_type` | `public_key_type`, `key_type` |
| `public_key_size_bits` | `public_key_size_bits`, `public_key_size`, `key_size`, `key_length` |
| `dns_resolved` | `dns_resolved`, `dns_resolution_success`, `dnsrecord` |
| `dns_record_count` | `dns_record_count`, `number_of_dns_records` |
| `dns_a_record_count` | `dns_a_record_count`, `a_record_count` |
| `dns_mx_record_count` | `dns_mx_record_count`, `mx_record_count` |
| `dns_status` | `dns_status`, `dns_resolution_status` |
| `domain_age_days` | `domain_age_days`, `domain_age` |

The URL analyzer supplies the corresponding URL, DNS, WHOIS, HTTPS, and certificate values for inference. `analyzer_result_to_features()` maps them into the schema. A URL-only CSV supplies only local URL signals; its HTTPS availability, certificate, DNS, and WHOIS features stay missing. For a model intended to learn certificate signals, provide labeled rows with compatible certificate and domain features or generate a documented feature dataset using the analyzers. Do not fill absent certificate data with a “phishing” label or a fabricated certificate value.

## Compatibility and columns not used

The loader maps recognized aliases only; it does not pass arbitrary extra CSV columns into the model. It now reports `column_mapping`, `ignored_columns`, `skipped_columns`, `features_present`, and `features_all_missing` in the dataset report, so fields that do not enter training are visible. Review those fields before accepting a training run. If an ignored source column is important, transform it deliberately into a documented canonical feature first; do not assume it was used.

Compatible UCI-style columns include `Result`, `having_IP_Address`, `having_At_Symbol`, `having_Sub_Domain`, `SSLfinal_State`, and `DNSRecord`. The UCI `URL_Length` values `-1/0/1` are commonly length categories, not character counts; the loader skips that mapping and reports why. For `SSLfinal_State`, `1` maps to valid and `-1`/`0` map to not valid. Boolean-style `-1/1` aliases map to `0/1`. Many other UCI features (such as traffic, page rank, page links, and domain-registration-length codes) are not in this model schema and are reported as ignored. `age_of_domain` is not accepted as `domain_age_days` because it is commonly an encoded class rather than an age measurement. Check the source's schema and encoding before using any alias.

PhishTank or OpenPhish exports often provide a list of phishing URLs without a compatible label column or legitimate examples. Add an explicit label column and combine with labeled legitimate URLs before training. Their URL metadata columns are not automatically treated as model features; the report lists them as ignored.

## Cleaning and preprocessing behavior

- Exact duplicate CSV rows are removed before training; rows with missing target labels are dropped.
- Numeric and categorical feature columns are normalized into the canonical schema. Extra columns are visible in the report and are not silently used.
- Missing numerical values are median-imputed and scaled. Missing categories are filled as `unknown` and one-hot encoded. All-missing features are listed in `features_all_missing`; they contain no training signal even though the transformer preserves the schema.
- Both classifiers use `class_weight="balanced"` to account for class imbalance. This does not replace checking the source class counts or choosing a valid evaluation split.
- When a URL column is present, all rows with the same approximate registrable domain (the hostname's last two labels) are assigned to one holdout side. This is a simple approximation and can be wrong for public suffixes such as `co.uk`.
- Without a URL column, the loader cannot identify domain groups. Evaluation is row-grouped and the report explicitly says domain separation is unavailable; it must not be interpreted as domain-independent evaluation.
- The train/test split is made before pipeline fitting. Each scikit-learn pipeline fits its imputer, scaler, encoder, and classifier on training rows only, then scores the untouched holdout rows.

## Add data, train, and evaluate

Put the real, labeled CSV in the ignored `data/raw/` directory. Ensure it has both classes, inspect its schema and provenance, then run both models with a grouped holdout evaluation:

```bash
.venv/bin/python scripts/train_model.py --dataset data/raw/labeled_urls.csv --target label --positive-label 1 --models-dir models --test-size 0.2
```

That single command trains and evaluates both Random Forest and SVM. It saves `models/random_forest.joblib`, `models/svm.joblib`, and the measured holdout report `models/training_report.json`. Review the loader's column audit and data counts in the printed report before treating the metrics as meaningful:

```bash
.venv/bin/python -m json.tool models/training_report.json
```

Use actual source data only. The test suite creates small explicitly synthetic fixtures in temporary directories for development checks; those artifacts and their metrics are not project model results.

## Dedicated URL-only model

For URL list datasets without analyzer-collected TLS/DNS/WHOIS data, use the separate URL-only pipeline. It reads the existing dataset loader output but selects only URL-derived columns and never fills certificate or DNS values. Its ordered feature schema is:

`total_url_length`, `domain_length`, `number_of_dots`, `number_of_hyphens`, `number_of_subdomains`, `has_subdomains`, `uses_ip_address`, `suspicious_keyword_count`, `has_at_symbol`, `uses_url_shortener`, `special_character_count`, `uses_https`.

URL extraction reuses `extract_static_url_features()` and does not make network requests. URL-only training derives all model values from the raw URL column; precomputed CSV feature columns are ignored. Rows rejected by the static parser are excluded and counted in the report instead of being repaired permissively. Training and evaluation use the same grouped holdout routine; preprocessing is fitted only within each estimator on the training rows. Evaluation reports accuracy, phishing precision, phishing recall, phishing F1, a labeled confusion matrix, and ROC-AUC. ROC-AUC uses probabilities for Random Forest and decision scores for SVM. The current SVM does not expose calibrated probabilities for API risk/confidence display.

Train and evaluate both URL-only algorithms from a real labeled CSV with:

```bash
.venv/bin/python scripts/train_url_only_model.py --dataset data/raw/labeled_urls.csv --target label --positive-label 1 --models-dir models --test-size 0.2
.venv/bin/python -m json.tool models/url_only_training_report.json
```

This saves `models/url_only_random_forest.joblib`, `models/url_only_svm.joblib`, and `models/url_only_training_report.json`. The existing certificate-aware artifacts (`random_forest.joblib`, `svm.joblib`) and 26-feature schema are unchanged. The certificate-aware pipeline is separate; its trained artifacts are not currently available in this workspace. To make Flask use a URL-only artifact, set `PHISHING_MODEL_FAMILY=url_only` and optionally `PHISHING_MODEL_NAME=svm`; the scan response identifies `model_family` and `model_name`.

The trained URL-only models were evaluated on a grouped holdout from the URL-Phish v2 dataset. The results are:

| Model | Accuracy | Phishing precision | Phishing recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest | 89.35% | 59.36% | 81.10% | 68.55% | 94.76% |
| SVM | 89.37% | 58.10% | 92.21% | 71.29% | 94.68% |

These are results on this dataset's approximate domain-grouped holdout, not a guarantee of real-world detection performance. Domain grouping uses the hostname's final two labels and is not public-suffix-aware or time-based. Do not compare these URL-only metrics with certificate-aware metrics as if they used the same inputs. The test suite's synthetic fixtures are development checks, not model performance results.

Launch the dashboard with `scripts/run_dashboard.sh` to select the URL-only SVM by default. The launcher sets `PHISHING_MODEL_FAMILY=url_only` and `PHISHING_MODEL_NAME=svm`; caller-provided values can select another available family and model.
