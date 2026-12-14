# AI-Based Phishing Website Detection

A Flask dashboard project for assessing suspicious URLs using URL/domain signals and HTTPS/TLS certificate features, then combining those features with a scikit-learn classifier.

## Project structure

```text
app/
  __init__.py                 Flask application factory
  routes/pages.py             Serves the dashboard page
  routes/detection.py         JSON analyze, health, and statistics endpoints
  services/detection_service.py Coordinates feature extraction and prediction
  services/scan_history.py   Persists minimal scan history in SQLite
  analyzers/
    tls/certificate_analyzer.py HTTPS, certificate, and TLS feature extraction
    url_domain/url_analyzer.py URL parsing and domain-based feature extraction
  ml/
    dataset.py                CSV loading, label mapping, and dataset reports
    feature_pipeline.py       Shared feature schema and preprocessing
    training.py               Random Forest and SVM training/evaluation
    predictor.py              Model loading and URL inference interface
frontend/
  templates/index.html        Dashboard page
  static/css/styles.css       Dashboard styling
  static/js/dashboard.js      Form submission and result rendering
 data/
  raw/                        Original datasets (keep provenance/licensing notes)
  processed/                  Cleaned and feature-ready datasets
models/                       Trained model artifacts (not source code)
scripts/train_model.py        Offline dataset-to-model training entry point
tests/
  unit/                       Isolated analyzer and ML component tests
  integration/                Flask route and service integration tests
docs/                         Design notes and dataset documentation
```

## Component responsibilities

- **Flask backend (`app/`)**: exposes the dashboard and detection endpoint. The service layer coordinates analyzers and the model, keeping route code focused on request/response handling.
- **HTTPS/TLS analysis**: gathers certificate and connection properties for HTTPS URLs, such as certificate validity, issuer/subject details, expiry, and TLS availability. Network failures and non-HTTPS URLs should be represented explicitly rather than treated as proof of phishing.
- **URL/domain analysis**: parses the URL and derives URL and hostname characteristics. It should validate inputs and handle IP addresses, malformed URLs, and unavailable domain data safely.
- **Machine learning (`app/ml/`, `scripts/`)**: defines a stable feature schema and preprocessing path, trains a scikit-learn model from documented data, and provides a prediction interface. Training and inference must use the same feature order and transformations.
- **Dataset (`data/`)**: separates untouched source data from cleaned datasets. Record source, collection date, labels, and license before using data; avoid committing sensitive or restricted datasets.
- **Models (`models/`)**: stores generated model files separately from code. Model artifacts should be reproducible from the training script and dataset documentation.
- **Frontend (`frontend/`)**: presents a URL input, loading/error states, and a readable result with supporting signals. JavaScript calls the Flask endpoint; it does not make the classification itself.
- **Tests (`tests/`)**: unit tests cover analyzers and feature handling; integration tests cover the Flask request-to-result flow, using controlled fixtures rather than depending on live websites.

## Planned request flow

`Dashboard → Flask detection route → detection service → URL/domain + TLS analyzers → feature pipeline → scikit-learn predictor → JSON result → dashboard`

## Machine learning workflow

Place one or more labeled CSV files in `data/raw/`, or pass a CSV path directly. The CSV needs a target column (commonly `label`, `class`, `Result`, or `target`) and either a `url` column or feature columns compatible with the canonical feature schema. The loader normalizes header names, removes duplicate rows, drops missing labels, maps recognized phishing/legitimate labels to `1`/`0`, and imputes missing feature values during training. Unknown or ambiguous labels require an explicit `--positive-label`.

```bash
python -m pip install -r requirements.txt
python scripts/train_model.py --dataset data/raw
```

Training creates `models/random_forest.joblib`, `models/svm.joblib`, and `models/training_report.json`. Scores in that report are computed from the supplied CSV using a domain-grouped holdout split when URL values are available; no scores are claimed until training is run on actual data. The `data/raw/` and `models/` contents are git-ignored.

For a URL-only CSV, the loader derives URL-string features locally without making network requests. DNS, WHOIS, and certificate fields remain missing and are imputed. Live inference through `app.ml.predictor.predict_url()` uses the existing URL/domain and TLS analyzers, with their network safety behavior. SVM and Random Forest share the same feature names, imputers, and categorical encoding.

The schema accepts common aliases such as `URL_Length`, `having_IP_Address`, `having_At_Symbol`, `SSLfinal_State`, `domain_age_days`, and `Result` where their values and meanings are compatible. It does not reinterpret arbitrary dataset-specific encodings or claim compatibility for incompatible schemas. Do not use single-class feeds alone as training data; combine them with labeled legitimate samples.

## Flask application

Install dependencies and launch the dashboard with the URL-only SVM selected by default:

```bash
python -m pip install -r requirements.txt
scripts/run_dashboard.sh
```

The dashboard is served at `/`, with JSON endpoints at `POST /api/analyze`, `GET /api/health`, and `GET /api/statistics`. The provided launcher defaults to `PHISHING_MODEL_FAMILY=url_only` and `PHISHING_MODEL_NAME=svm`; these values appear in health and scan results. Switch to the certificate-aware Random Forest with `PHISHING_MODEL_FAMILY=certificate_aware PHISHING_MODEL_NAME=random_forest scripts/run_dashboard.sh`. Set `PHISHING_MODELS_DIR`, `PHISHING_DATABASE_PATH`, or `PHISHING_ANALYSIS_TIMEOUT` to override other defaults. The app persists only URL, scan time, prediction, risk score, and HTTPS status in `instance/phishing_scans.sqlite3`. If a model artifact is absent, analysis returns `model_not_trained` with no fabricated classification or score. SVM does not provide calibrated probabilities, so its scan results have no risk score or confidence.
