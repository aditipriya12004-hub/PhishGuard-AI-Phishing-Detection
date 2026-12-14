"""Flask integration coverage; network and training data are isolated/mocked."""

import sqlite3
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from app import create_app
from app.analyzers.url_domain import url_analyzer
from app.ml.feature_pipeline import FEATURE_SCHEMA, build_preprocessor, make_feature_frame
from app.ml.url_only_feature_pipeline import URL_ONLY_FEATURE_SCHEMA, analyzer_result_to_url_features
from app.ml.url_only_predictor import load_url_only_model
from app.ml.url_only_training import train_url_only_models
from app.services import detection_service


def example_analysis(url="https://example.com"):
    return {
        "url": url,
        "valid_url": True,
        "url_features": {
            "total_url_length": len(url),
            "domain_length": 11,
            "number_of_dots": 1,
            "number_of_hyphens": 0,
            "number_of_subdomains": 0,
            "uses_ip_address": False,
            "suspicious_keywords": [],
            "has_at_symbol": False,
            "uses_url_shortener": False,
            "special_character_count": 8,
            "uses_https": url.startswith("https://"),
            "suspicious_patterns": [],
        },
        "domain": {
            "name": "example.com",
            "age_days": 1800,
            "registration_info": {"registrar": "Example Registrar"},
            "registration_status": "available",
            "number_of_subdomains": 0,
            "dns_resolution": {
                "status": "resolved",
                "addresses": ["93.184.216.34"],
                "records": {"A": ["93.184.216.34"], "AAAA": [], "MX": ["mail.example.com"], "NS": [], "TXT": []},
                "error": None,
            },
        },
        "tls_analysis": {
            "url": url,
            "https_supported": True,
            "tls_established": True,
            "certificate": {
                "issuer": {"organizationName": ["Example CA"]},
                "subject": {"commonName": ["example.com"]},
                "valid_from": "2025-01-01T00:00:00+00:00",
                "expires_at": "2027-01-01T00:00:00+00:00",
                "is_expired": False,
                "is_currently_valid": True,
                "is_self_signed": False,
                "subject_alternative_names": [{"type": "DNS", "value": "example.com"}],
                "signature_algorithm": "sha256",
                "public_key": {"type": "RSA", "size_bits": 2048},
            },
            "verification": {"verified": True, "status": "verified", "message": "verified"},
            "error": None,
        },
        "error": None,
    }


def install_test_model(models_dir: Path):
    """Fit a tiny in-test model only; it is not real project training data."""
    models_dir.mkdir(parents=True, exist_ok=True)
    records = []
    labels = []
    for label, issuer in ((0, "Trusted CA"), (1, "Unknown CA")):
        for index in range(5):
            records.append({
                "total_url_length": (40 if label == 0 else 130) + index,
                "domain_length": 14 + index if label == 0 else 31 + index,
                "number_of_subdomains": index % 2,
                "uses_https": 1 - label,
                "https_available": 1 - label,
                "certificate_validity": 1 - label,
                "domain_age_days": 900 - index * 10 if label == 0 else 3 + index,
                "certificate_issuer": issuer,
                "certificate_signature_algorithm": "sha256" if label == 0 else "sha1",
                "public_key_type": "RSA",
                "dns_status": "resolved" if label == 0 else "dns_error",
            })
            labels.append(label)
    frame = make_feature_frame(records)
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", RandomForestClassifier(n_estimators=8, random_state=17)),
    ])
    pipeline.fit(frame, labels)
    joblib.dump({"pipeline": pipeline, "metadata": {"model_name": "random_forest", "feature_schema": list(FEATURE_SCHEMA)}}, models_dir / "random_forest.joblib")


@pytest.fixture
def app(tmp_path):
    app = create_app({
        "TESTING": True,
        "DATABASE_PATH": str(tmp_path / "db" / "scans.sqlite3"),
        "MODELS_DIR": str(tmp_path / "models"),
        "MODEL_NAME": "random_forest",
        "ANALYSIS_TIMEOUT": 0.01,
    })
    return app


@pytest.fixture
def client(app):
    return app.test_client()


def use_fake_analyzer(monkeypatch, analysis=None):
    calls = []

    def fake(url, timeout, include_tls):
        calls.append((url, timeout, include_tls))
        return analysis or example_analysis(url)

    monkeypatch.setattr(detection_service, "analyze_url", fake)
    return calls


def test_homepage_and_static_dashboard_are_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Check a website" in response.data
    assert b"scan-form" in response.data
    css = client.get("/static/css/styles.css")
    js = client.get("/static/js/dashboard.js")
    assert css.status_code == 200
    assert js.status_code == 200
    assert b"/api/analyze" in js.data


def test_health_reports_database_and_missing_model(app, client):
    assert Path(app.config["DATABASE_PATH"]).is_file()
    with sqlite3.connect(app.config["DATABASE_PATH"]) as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "scans" in tables
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.get_json()
    assert data["database"] == "available"
    assert data["model"] == {
        "available": False,
        "status": "model_not_trained",
        "name": "random_forest",
        "family": "certificate_aware",
    }
    assert data["ready"] is False


@pytest.mark.parametrize("body,expected_code", [
    ({"url": "not-a-url"}, "invalid_url"),
    ({"url": ""}, "invalid_url"),
    ({}, "invalid_url"),
])
def test_analyze_rejects_invalid_or_empty_url_before_network(client, monkeypatch, body, expected_code):
    monkeypatch.setattr(detection_service, "analyze_url", lambda *args, **kwargs: pytest.fail("analyzer must not run for invalid input"))
    response = client.post("/api/analyze", json=body)
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == expected_code


def test_analyze_requires_json_object(client):
    no_json = client.post("/api/analyze", data="url=https://example.com")
    malformed = client.post("/api/analyze", data="{bad json", content_type="application/json")
    assert no_json.status_code == 415
    assert no_json.get_json()["error"]["code"] == "unsupported_media_type"
    assert malformed.status_code == 400
    assert malformed.get_json()["error"]["code"] == "invalid_json"


def test_valid_scan_integrates_analyzers_ml_response_and_persistent_history(app, client, monkeypatch):
    install_test_model(Path(app.config["MODELS_DIR"]))
    calls = use_fake_analyzer(monkeypatch)
    target_url = "https://example.com/path"
    response = client.post("/api/analyze", json={"url": target_url})
    assert response.status_code == 200
    body = response.get_json()
    assert calls == [(target_url, 0.01, True)]
    assert body["status"] == "complete"
    assert body["url"] == target_url
    assert body["classification"] in {"Legitimate", "Potentially Phishing"}
    assert isinstance(body["risk_score"], (int, float)) and 0 <= body["risk_score"] <= 100
    assert isinstance(body["confidence"], (int, float)) and 0 <= body["confidence"] <= 100
    assert body["model_name"] == "random_forest"
    assert body["model_family"] == "certificate_aware"
    assert body["https_status"] == "available"
    assert body["certificate_details"]["issuer"]["organizationName"] == ["Example CA"]
    assert body["tls_analysis"]["verification"]["verified"] is True
    assert body["url_features"]["uses_https"] is True
    assert body["domain_information"]["dns_resolution"]["status"] == "resolved"
    assert body["feature_importance_scope"] == "global_model_importance"
    assert body["important_contributing_features"]

    stats = client.get("/api/statistics").get_json()
    assert stats["total_scans"] == 1
    assert stats["legitimate_scans"] + stats["potentially_phishing_scans"] == 1
    recent = stats["recent_scans"][0]
    assert recent["url"] == target_url
    assert recent["https_status"] == "available"
    assert 0 <= recent["risk_score"] <= 100
    with sqlite3.connect(app.config["DATABASE_PATH"]) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(scans)")}
    assert columns == {"id", "url", "scanned_at", "prediction", "risk_score", "https_status"}


def test_api_can_use_and_identifies_url_only_model(tmp_path, monkeypatch):
    dataset = tmp_path / "url_only.csv"
    rows = []
    for index in range(12):
        rows.append({"url": f"https://shop{index}.good{index}.org/products", "label": "legitimate"})
        rows.append({"url": f"http://secure-login{index}.bad{index}.net/account", "label": "phishing"})
    pd.DataFrame(rows).to_csv(dataset, index=False)
    models_dir = tmp_path / "models"
    train_url_only_models(dataset, models_dir=models_dir)
    app = create_app({
        "TESTING": True,
        "DATABASE_PATH": str(tmp_path / "url-only.sqlite3"),
        "MODELS_DIR": str(models_dir),
        "MODEL_NAME": "random_forest",
        "MODEL_FAMILY": "url_only",
    })
    client = app.test_client()
    use_fake_analyzer(monkeypatch)
    response = client.post("/api/analyze", json={"url": "https://example.com/path"})
    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "complete"
    assert body["model_family"] == "url_only"
    assert body["model_name"] == "random_forest"
    health = client.get("/api/health").get_json()
    assert health["model"]["family"] == "url_only"


@pytest.mark.skipif(not Path("models/url_only_svm.joblib").is_file(), reason="trained URL-only SVM artifact is not present")
@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://www.wikipedia.org/", "Legitimate"),
        ("http://paypal-account-verify-login-security.fakesite123.example/update/secure", "Potentially Phishing"),
    ],
)
def test_configured_real_url_only_svm_predicts_through_flask_without_probability(
    tmp_path, monkeypatch, url, expected
):
    from app.analyzers.url_domain.url_analyzer import extract_static_url_features

    artifact = load_url_only_model("svm", "models")
    assert artifact["metadata"]["feature_schema"] == list(URL_ONLY_FEATURE_SCHEMA)

    monkeypatch.setenv("PHISHING_MODEL_FAMILY", "url_only")
    monkeypatch.setenv("PHISHING_MODEL_NAME", "svm")
    monkeypatch.setenv("PHISHING_MODELS_DIR", str(Path("models").resolve()))
    monkeypatch.setenv("PHISHING_DATABASE_PATH", str(tmp_path / "svm-api.sqlite3"))
    app = create_app({"TESTING": True})
    assert app.config["MODEL_FAMILY"] == "url_only"
    assert app.config["MODEL_NAME"] == "svm"

    def fake_analyzer(submitted_url, timeout, include_tls):
        static = extract_static_url_features(submitted_url)
        return {
            "url": submitted_url,
            "valid_url": True,
            "url_features": static["url_features"],
            "domain": {
                "name": static["domain_name"],
                "number_of_subdomains": static["url_features"]["number_of_subdomains"],
                "dns_resolution": {"status": "not_checked", "records": {}},
            },
            "tls_analysis": None,
            "error": None,
        }

    seen_schemas = []
    real_predict = detection_service.predict_analyzer_result

    def checked_predict(analysis, model_name, models_dir, model_family):
        mapped = analyzer_result_to_url_features(analysis)
        seen_schemas.append(tuple(mapped.keys()))
        assert model_name == "svm"
        assert model_family == "url_only"
        return real_predict(analysis, model_name, models_dir, model_family)

    monkeypatch.setattr(detection_service, "analyze_url", fake_analyzer)
    monkeypatch.setattr(detection_service, "predict_analyzer_result", checked_predict)
    client = app.test_client()
    health = client.get("/api/health").get_json()
    assert health["model"] == {"available": True, "status": "trained", "name": "svm", "family": "url_only"}

    response = client.post("/api/analyze", json={"url": url})
    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "complete"
    assert body["classification"] == expected
    assert body["model_name"] == "svm"
    assert body["model_family"] == "url_only"
    assert body["risk_score"] is None
    assert body["confidence"] is None
    assert body["score_status"] == "unavailable_for_model"
    assert seen_schemas == [tuple(URL_ONLY_FEATURE_SCHEMA)]
    assert client.get("/").status_code == 200
    dashboard_js = client.get("/static/js/dashboard.js").data
    assert b"URL-only" in dashboard_js
    assert b"Certificate-aware" in dashboard_js


def test_model_unavailable_returns_clear_status_without_prediction(app, client, monkeypatch):
    use_fake_analyzer(monkeypatch)
    response = client.post("/api/analyze", json={"url": "https://example.com"})
    assert response.status_code == 503
    body = response.get_json()
    assert body["status"] == "model_not_trained"
    assert body["classification"] is None
    assert body["risk_score"] is None
    stats = client.get("/api/statistics").get_json()
    assert stats["total_scans"] == 1
    assert stats["legitimate_scans"] == 0
    assert stats["potentially_phishing_scans"] == 0
    assert stats["recent_scans"][0]["prediction"] is None


@pytest.mark.parametrize("dns_status", ["dns_error", "timeout"])
def test_dns_failures_still_return_prediction_with_unknown_https(app, client, monkeypatch, dns_status):
    install_test_model(Path(app.config["MODELS_DIR"]))
    monkeypatch.setattr(url_analyzer, "_resolve_dns", lambda host, timeout: {
        "status": dns_status,
        "addresses": [],
        "records": {"A": [], "AAAA": [], "CNAME": [], "MX": [], "NS": [], "TXT": []},
        "error": "simulated resolver failure",
    })
    response = client.post("/api/analyze", json={"url": "https://sample.example.com"})
    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "complete"
    assert body["domain_information"]["dns_resolution"]["status"] == dns_status
    assert body["https_status"] == "unknown"
    assert body["tls_analysis"] is None
    assert body["analysis_error"]["code"] == f"dns_{dns_status}"


def test_tls_connection_timeout_is_returned_without_false_https_claim(app, client, monkeypatch):
    install_test_model(Path(app.config["MODELS_DIR"]))
    monkeypatch.setattr(url_analyzer, "_resolve_dns", lambda host, timeout: {
        "status": "resolved", "addresses": ["93.184.216.34"],
        "records": {"A": ["93.184.216.34"], "AAAA": [], "CNAME": [], "MX": [], "NS": [], "TXT": []}, "error": None,
    })
    monkeypatch.setattr(url_analyzer, "_whois_info", lambda host, timeout: (None, None, "timeout"))
    monkeypatch.setattr(url_analyzer, "analyze_certificate", lambda *args, **kwargs: {
        "https_supported": False, "tls_established": False, "certificate": None,
        "verification": {"verified": False, "status": "not_checked", "message": None},
        "error": {"code": "connection_timeout", "message": "timed out"},
    })
    response = client.post("/api/analyze", json={"url": "https://sample.example.com"})
    assert response.status_code == 200
    body = response.get_json()
    assert body["https_status"] == "unknown"
    assert body["https_available"] is None
    assert body["certificate_details"] is None
    assert body["tls_analysis"]["error"]["code"] == "connection_timeout"


@pytest.mark.parametrize("url", ["http://127.0.0.1/", "http://10.1.2.3/", "https://localhost/", "http://router/"])
def test_private_ip_and_localhost_targets_blocked_before_external_calls(client, monkeypatch, url):
    monkeypatch.setattr(url_analyzer, "_resolve_dns", lambda *args: pytest.fail("local host must not be resolved"))
    monkeypatch.setattr(url_analyzer, "_whois_info", lambda *args: pytest.fail("WHOIS must not run"))
    monkeypatch.setattr(url_analyzer, "analyze_certificate", lambda *args, **kwargs: pytest.fail("TLS must not run"))
    response = client.post("/api/analyze", json={"url": url})
    assert response.status_code == 403
    assert response.get_json()["error"]["code"] == "ssrf_blocked"


def test_dns_rebinding_to_private_address_is_blocked_before_tls(client, monkeypatch):
    monkeypatch.setattr(url_analyzer, "_resolve_dns", lambda *args: {
        "status": "resolved", "addresses": ["127.0.0.1"],
        "records": {"A": ["127.0.0.1"], "AAAA": [], "CNAME": [], "MX": [], "NS": [], "TXT": []}, "error": None,
    })
    monkeypatch.setattr(url_analyzer, "_whois_info", lambda *args: pytest.fail("WHOIS must not run"))
    monkeypatch.setattr(url_analyzer, "analyze_certificate", lambda *args, **kwargs: pytest.fail("TLS must not run"))
    response = client.post("/api/analyze", json={"url": "https://rebinding.example.com"})
    assert response.status_code == 403
    assert response.get_json()["error"]["code"] == "ssrf_blocked"


def test_public_dns_address_is_pinned_into_verified_tls_analyzer(app, client, monkeypatch):
    install_test_model(Path(app.config["MODELS_DIR"]))
    tls_calls = []
    monkeypatch.setattr(url_analyzer, "_resolve_dns", lambda *args: {
        "status": "resolved", "addresses": ["93.184.216.34"],
        "records": {"A": ["93.184.216.34"], "AAAA": [], "CNAME": [], "MX": [], "NS": [], "TXT": []}, "error": None,
    })
    monkeypatch.setattr(url_analyzer, "_whois_info", lambda *args: (None, None, None))

    def tls_probe(url, timeout, resolved_addresses):
        tls_calls.append((url, timeout, resolved_addresses))
        return example_analysis(url)["tls_analysis"]

    monkeypatch.setattr(url_analyzer, "analyze_certificate", tls_probe)
    response = client.post("/api/analyze", json={"url": "https://example.com"})
    assert response.status_code == 200
    assert tls_calls == [("https://example.com", 0.01, ["93.184.216.34"])]
    assert response.get_json()["tls_analysis"]["verification"]["verified"] is True


def test_sql_parameters_preserve_url_query_without_affecting_other_rows(app, client, monkeypatch):
    install_test_model(Path(app.config["MODELS_DIR"]))
    use_fake_analyzer(monkeypatch)
    target = "https://example.com/?q=%27%20OR%201%3D1%20--"
    response = client.post("/api/analyze", json={"url": target})
    assert response.status_code == 200
    stats = client.get("/api/statistics").get_json()
    assert stats["total_scans"] == 1
    assert stats["recent_scans"][0]["url"] == target


def test_statistics_limit_and_unknown_api_path_errors_are_json(client):
    bad_limit = client.get("/api/statistics?limit=abc")
    not_found = client.get("/api/not-a-route")
    assert bad_limit.status_code == 400
    assert bad_limit.get_json()["error"]["code"] == "invalid_limit"
    assert not_found.status_code == 404
    assert not_found.is_json


def test_security_source_has_no_unverified_tls_or_redirect_fetch_path():
    tls_source = Path("app/analyzers/tls/certificate_analyzer.py").read_text(encoding="utf-8")
    url_source = Path("app/analyzers/url_domain/url_analyzer.py").read_text(encoding="utf-8")
    service_source = Path("app/services/detection_service.py").read_text(encoding="utf-8")
    assert "ssl.create_default_context()" in tls_source
    assert "_create_unverified_context" not in tls_source
    assert "CERT_NONE" not in tls_source
    assert "check_hostname = False" not in tls_source
    assert "requests." not in url_source
    assert "urlopen(" not in url_source
    assert "allow_redirects" not in url_source
    assert "requests." not in service_source
    assert "urlopen(" not in service_source

