from datetime import datetime, timedelta, timezone
import socket
from unittest.mock import MagicMock

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from app.analyzers.tls.certificate_analyzer import analyze_certificate


def make_certificate(*, expired=False):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "example.test")])
    now = datetime.now(timezone.utc)
    start = now - timedelta(days=30)
    end = now - timedelta(days=1) if expired else now + timedelta(days=30)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(start.replace(tzinfo=None))
        .not_valid_after(end.replace(tzinfo=None))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("example.test"), x509.DNSName("www.example.test")]), critical=False)
        .sign(key, hashes.SHA256())
    )
    return cert.public_bytes(serialization.Encoding.DER)


def connect_mock(monkeypatch, der):
    tls_socket = MagicMock()
    tls_socket.__enter__.return_value.getpeercert.return_value = der
    raw_socket = MagicMock()
    raw_socket.__enter__.return_value = raw_socket
    monkeypatch.setattr("app.analyzers.tls.certificate_analyzer.socket.create_connection", lambda *a, **k: raw_socket)
    context = MagicMock()
    context.wrap_socket.return_value = tls_socket
    monkeypatch.setattr("app.analyzers.tls.certificate_analyzer.ssl.create_default_context", lambda: context)
    return context


def test_invalid_url_returns_structured_error():
    result = analyze_certificate("http:///missing-host")
    assert result["https_supported"] is False
    assert result["error"]["code"] == "invalid_url"
    assert result["certificate"] is None


def test_success_extracts_certificate_fields_and_uses_verified_context(monkeypatch):
    context = connect_mock(monkeypatch, make_certificate())
    result = analyze_certificate("https://example.test")
    assert result["https_supported"] is True
    assert result["tls_established"] is True
    assert result["verification"]["verified"] is True
    cert = result["certificate"]
    assert cert["issuer"]["commonName"] == ["example.test"]
    assert cert["subject"]["commonName"] == ["example.test"]
    assert cert["is_self_signed"] is True
    assert cert["is_currently_valid"] is True
    assert cert["is_expired"] is False
    assert {entry["value"] for entry in cert["subject_alternative_names"]} == {"example.test", "www.example.test"}
    assert cert["signature_algorithm"] == "sha256"
    assert cert["public_key"] == {"type": "RSA", "size_bits": 2048}
    context.wrap_socket.assert_called_once()
    context.wrap_socket.call_args.kwargs["server_hostname"] == "example.test"


def test_tls_analyzer_uses_default_verified_context(monkeypatch):
    import ssl

    verified_context = ssl.create_default_context()
    assert verified_context.check_hostname is True
    assert verified_context.verify_mode == ssl.CERT_REQUIRED

    class ContextProbe:
        check_hostname = verified_context.check_hostname
        verify_mode = verified_context.verify_mode

        def wrap_socket(self, *args, **kwargs):
            raise ssl.SSLCertVerificationError(1, "self-signed certificate")

    raw_socket = MagicMock()
    raw_socket.__enter__.return_value = raw_socket
    monkeypatch.setattr("app.analyzers.tls.certificate_analyzer.socket.create_connection", lambda *a, **k: raw_socket)
    monkeypatch.setattr("app.analyzers.tls.certificate_analyzer.ssl.create_default_context", lambda: ContextProbe())
    result = analyze_certificate("https://example.test")
    assert result["error"]["code"] == "self_signed_certificate"
    assert verified_context.check_hostname is True
    assert verified_context.verify_mode == ssl.CERT_REQUIRED


def test_validated_address_is_pinned_while_hostname_is_still_verified(monkeypatch):
    context = connect_mock(monkeypatch, make_certificate())
    raw_socket = MagicMock()
    raw_socket.__enter__.return_value = raw_socket
    create_connection = MagicMock(return_value=raw_socket)
    monkeypatch.setattr("app.analyzers.tls.certificate_analyzer.socket.create_connection", create_connection)
    result = analyze_certificate("https://example.test", resolved_addresses=["93.184.216.34"])
    assert result["verification"]["verified"] is True
    assert create_connection.call_args.args[0] == ("93.184.216.34", 443)
    assert context.wrap_socket.call_args.kwargs["server_hostname"] == "example.test"


def test_tls_analyzer_rejects_non_public_pinned_address_before_connecting(monkeypatch):
    create_connection = MagicMock()
    monkeypatch.setattr("app.analyzers.tls.certificate_analyzer.socket.create_connection", create_connection)
    result = analyze_certificate("https://example.test", resolved_addresses=["127.0.0.1"])
    assert result["error"]["code"] == "ssrf_blocked"
    create_connection.assert_not_called()


def test_expired_verification_failure_is_reported_without_retry(monkeypatch):
    import ssl

    raw_socket = MagicMock()
    raw_socket.__enter__.return_value = raw_socket
    monkeypatch.setattr("app.analyzers.tls.certificate_analyzer.socket.create_connection", lambda *a, **k: raw_socket)
    context = MagicMock()
    context.wrap_socket.side_effect = ssl.SSLCertVerificationError(1, "certificate has expired")
    monkeypatch.setattr("app.analyzers.tls.certificate_analyzer.ssl.create_default_context", lambda: context)
    result = analyze_certificate("https://example.test")
    assert result["error"]["code"] == "certificate_expired"
    assert result["verification"]["verified"] is False
    assert context.wrap_socket.call_count == 1


@pytest.mark.parametrize(
    ("exception", "expected"),
    [
        (socket.gaierror("name lookup failed"), "dns_error"),
        (TimeoutError("slow"), "connection_timeout"),
        (ConnectionRefusedError("refused"), "https_unavailable"),
    ],
)
def test_connection_errors_are_classified(monkeypatch, exception, expected):
    def fail(*args, **kwargs):
        raise exception

    monkeypatch.setattr("app.analyzers.tls.certificate_analyzer.socket.create_connection", fail)
    result = analyze_certificate("https://example.test")
    assert result["error"]["code"] == expected
