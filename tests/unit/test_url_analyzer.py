import json
from unittest.mock import MagicMock

import pytest

from app.analyzers.url_domain import url_analyzer
from app.analyzers.url_domain.url_analyzer import analyze_url


def public_dns():
    return {
        "status": "resolved",
        "addresses": ["93.184.216.34"],
        "records": {"A": ["93.184.216.34"], "AAAA": [], "CNAME": [], "MX": ["10 mail.example.com."], "NS": ["ns1.example.com."], "TXT": ['"v=spf1 -all"']},
        "error": None,
    }


def mock_network(monkeypatch, *, dns=None):
    monkeypatch.setattr(url_analyzer, "_resolve_dns", lambda host, timeout: dns or public_dns())
    monkeypatch.setattr(url_analyzer, "_whois_info", lambda host, timeout: (420, {"registrar": "Example Registrar"}, None))
    monkeypatch.setattr(url_analyzer, "analyze_certificate", lambda url, timeout, **kwargs: {"https_supported": True, "verification": {"verified": True}})


def test_valid_url_extracts_url_domain_dns_whois_and_tls(monkeypatch):
    mock_network(monkeypatch)
    result = analyze_url("https://shop.example.com/account/login")
    assert result["valid_url"] is True
    features = result["url_features"]
    assert features["total_url_length"] == len("https://shop.example.com/account/login")
    assert features["domain_length"] == len("shop.example.com")
    assert features["number_of_dots"] == 2
    assert features["number_of_subdomains"] == 1
    assert features["uses_https"] is True
    assert features["suspicious_keywords"] == ["login", "account"]
    assert result["domain"]["name"] == "shop.example.com"
    assert result["domain"]["age_days"] == 420
    assert result["domain"]["dns_resolution"]["records"]["MX"]
    assert result["tls_analysis"]["https_supported"] is True
    json.dumps(result)  # Entire response is JSON serializable.


def test_suspicious_url_signals_and_shortener(monkeypatch):
    mock_network(monkeypatch)
    result = analyze_url("https://bit.ly/a%40b?next=verify")
    features = result["url_features"]
    assert features["has_at_symbol"] is False
    assert features["uses_url_shortener"] is True
    assert features["url_shortener_service"] == "bit.ly"
    assert "verify" in features["suspicious_keywords"]
    assert "url_shortener" in features["suspicious_patterns"]
    assert "encoded_url_delimiter" in features["suspicious_patterns"]


@pytest.mark.parametrize("url", ["", "https:///missing", "ftp://example.com", "https://user:pass@example.com", "https://example.com:bad"])
def test_invalid_urls_return_structured_error_without_network(monkeypatch, url):
    monkeypatch.setattr(url_analyzer, "_resolve_dns", lambda *args: pytest.fail("DNS should not run"))
    result = analyze_url(url)
    assert result["valid_url"] is False
    assert result["error"]["code"] == "invalid_url"
    assert result["url_features"] is None


def test_private_ip_is_extracted_but_network_work_is_blocked(monkeypatch):
    monkeypatch.setattr(url_analyzer, "_whois_info", lambda *args: pytest.fail("WHOIS should not run"))
    monkeypatch.setattr(url_analyzer, "analyze_certificate", lambda *args, **kwargs: pytest.fail("TLS should not run"))
    result = analyze_url("http://192.168.1.10/login")
    assert result["url_features"]["uses_ip_address"] is True
    assert result["url_features"]["uses_https"] is False
    assert result["url_features"]["number_of_subdomains"] == 0
    assert result["domain"]["dns_resolution"]["status"] == "blocked"
    assert result["error"]["code"] == "ssrf_blocked"


def test_public_ip_url_is_analyzed_without_dns_lookup(monkeypatch):
    monkeypatch.setattr(url_analyzer, "_resolve_dns", lambda *args: pytest.fail("literal IP should not query DNS"))
    monkeypatch.setattr(url_analyzer, "_whois_info", lambda *args: (None, None, "no registration data returned"))
    monkeypatch.setattr(url_analyzer, "analyze_certificate", lambda url, timeout, **kwargs: {"url": url})
    result = analyze_url("https://8.8.8.8/", include_tls=True)
    assert result["url_features"]["uses_ip_address"] is True
    assert result["domain"]["dns_resolution"]["addresses"] == ["8.8.8.8"]
    assert result["tls_analysis"]["url"] == "https://8.8.8.8/"
    assert result["domain"]["registration_info"] is None


@pytest.mark.parametrize(("status", "error_code"), [("timeout", "dns_timeout"), ("dns_error", "dns_dns_error"), ("no_records", "dns_no_records"), ("unavailable", "dns_unavailable")])
def test_missing_dns_information_is_reported_not_classified(monkeypatch, status, error_code):
    dns = {"status": status, "addresses": [], "records": {kind: [] for kind in url_analyzer.DNS_RECORD_TYPES}, "error": "lookup unavailable"}
    mock_network(monkeypatch, dns=dns)
    result = analyze_url("https://missing.example")
    assert result["valid_url"] is True
    assert result["domain"]["registration_info"] is None
    assert result["domain"]["dns_resolution"]["status"] == status
    assert result["error"]["code"] == error_code
    assert result["tls_analysis"] is None


def test_dns_resolving_to_private_address_is_blocked(monkeypatch):
    private_dns = public_dns()
    private_dns["addresses"] = ["127.0.0.1"]
    monkeypatch.setattr(url_analyzer, "_resolve_dns", lambda *args: private_dns)
    monkeypatch.setattr(url_analyzer, "_whois_info", lambda *args: pytest.fail("WHOIS should not run"))
    monkeypatch.setattr(url_analyzer, "analyze_certificate", lambda *args, **kwargs: pytest.fail("TLS should not run"))
    result = analyze_url("https://rebind.example")
    assert result["domain"]["dns_resolution"]["status"] == "blocked"
    assert result["error"]["code"] == "ssrf_blocked"


@pytest.mark.parametrize("host", ["localhost", "router", "service.internal", "host.test"])
def test_local_only_names_are_blocked_before_dns(monkeypatch, host):
    monkeypatch.setattr(url_analyzer, "_resolve_dns", lambda *args: pytest.fail("local names must be blocked before DNS"))
    monkeypatch.setattr(url_analyzer, "_whois_info", lambda *args: pytest.fail("WHOIS should not run"))
    monkeypatch.setattr(url_analyzer, "analyze_certificate", lambda *args, **kwargs: pytest.fail("TLS should not run"))
    result = analyze_url(f"https://{host}/")
    assert result["domain"]["dns_resolution"]["status"] == "blocked"
    assert result["error"]["code"] == "ssrf_blocked"


def test_missing_whois_data_does_not_make_phishing_verdict(monkeypatch):
    mock_network(monkeypatch)
    monkeypatch.setattr(url_analyzer, "_whois_info", lambda host, timeout: (None, None, "no registration data returned"))
    result = analyze_url("https://example.com", include_tls=False)
    assert result["domain"]["age_days"] is None
    assert result["domain"]["registration_info"] is None
    assert result["domain"]["registration_status"] == "missing"
    assert result["error"] is None
    assert result["tls_analysis"] is None


def test_tls_integration_receives_only_the_public_addresses_validated_by_dns(monkeypatch):
    validated = public_dns()
    monkeypatch.setattr(url_analyzer, "_resolve_dns", lambda *args: validated)
    monkeypatch.setattr(url_analyzer, "_whois_info", lambda *args: (None, None, "not available"))
    tls_analyzer = MagicMock(return_value={"https_supported": True})
    monkeypatch.setattr(url_analyzer, "analyze_certificate", tls_analyzer)
    analyze_url("https://example.com", include_tls=True)
    tls_analyzer.assert_called_once_with(
        "https://example.com",
        timeout=3.0,
        resolved_addresses=["93.184.216.34"],
    )
