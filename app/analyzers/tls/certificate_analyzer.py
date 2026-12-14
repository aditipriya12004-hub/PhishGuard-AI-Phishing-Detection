"""Verified HTTPS/TLS certificate inspection."""

from __future__ import annotations

import ipaddress
import socket
import ssl
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit

from cryptography import x509
from cryptography.hazmat.primitives.asymmetric import dh, dsa, ec, ed25519, ed448, rsa


def _base_result(url: str) -> dict[str, Any]:
    return {
        "url": url,
        "https_supported": False,
        "tls_established": False,
        "certificate": None,
        "verification": {"verified": False, "status": "not_checked", "message": None},
        "error": None,
    }


def _parse_url(url: str) -> tuple[str, int] | None:
    if not isinstance(url, str) or not url.strip():
        return None
    value = url.strip()
    if "://" not in value:
        value = "https://" + value
    try:
        parsed = urlsplit(value)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            return None
        # A URL explicitly using HTTP still gets checked on the conventional
        # HTTPS port; an explicit port is respected for either scheme.
        port = parsed.port or 443
        host = parsed.hostname
        if not host or any(ch.isspace() for ch in host):
            return None
        return host, port
    except ValueError:
        return None


def _name_to_dict(name: x509.Name) -> dict[str, list[str]]:
    fields: dict[str, list[str]] = {}
    for attribute in name:
        fields.setdefault(attribute.oid._name or attribute.oid.dotted_string, []).append(str(attribute.value))
    return fields


def _key_details(public_key: Any) -> dict[str, Any]:
    if isinstance(public_key, rsa.RSAPublicKey):
        return {"type": "RSA", "size_bits": public_key.key_size}
    if isinstance(public_key, dsa.DSAPublicKey):
        return {"type": "DSA", "size_bits": public_key.key_size}
    if isinstance(public_key, ec.EllipticCurvePublicKey):
        return {"type": "EC", "size_bits": public_key.key_size}
    if isinstance(public_key, dh.DHPublicKey):
        return {"type": "DH", "size_bits": public_key.key_size}
    if isinstance(public_key, ed25519.Ed25519PublicKey):
        return {"type": "Ed25519", "size_bits": 256}
    if isinstance(public_key, ed448.Ed448PublicKey):
        return {"type": "Ed448", "size_bits": 456}
    return {"type": type(public_key).__name__, "size_bits": getattr(public_key, "key_size", None)}


def _format_date(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _certificate_details(der_bytes: bytes) -> dict[str, Any]:
    cert = x509.load_der_x509_certificate(der_bytes)
    # cryptography's newer *_utc properties are timezone-aware. Fall back for
    # older supported versions, whose values are naive UTC datetimes.
    not_before = cert.not_valid_before_utc if hasattr(cert, "not_valid_before_utc") else cert.not_valid_before
    not_after = cert.not_valid_after_utc if hasattr(cert, "not_valid_after_utc") else cert.not_valid_after
    now = datetime.now(timezone.utc)
    if not_before.tzinfo is None:
        not_before = not_before.replace(tzinfo=timezone.utc)
    if not_after.tzinfo is None:
        not_after = not_after.replace(tzinfo=timezone.utc)
    try:
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        sans = [{"type": "DNS", "value": item} for item in san.get_values_for_type(x509.DNSName)]
        sans += [{"type": "IP", "value": str(item)} for item in san.get_values_for_type(x509.IPAddress)]
    except x509.ExtensionNotFound:
        sans = []
    self_signed = cert.issuer == cert.subject
    return {
        "issuer": _name_to_dict(cert.issuer),
        "subject": _name_to_dict(cert.subject),
        "valid_from": _format_date(not_before),
        "expires_at": _format_date(not_after),
        "is_expired": now > not_after,
        "is_currently_valid": not_before <= now <= not_after,
        "is_self_signed": self_signed,
        "subject_alternative_names": sans,
        "signature_algorithm": cert.signature_hash_algorithm.name if cert.signature_hash_algorithm else cert.signature_algorithm_oid._name,
        "public_key": _key_details(cert.public_key()),
    }


def analyze_certificate(
    url: str,
    timeout: float = 5.0,
    resolved_addresses: list[str] | None = None,
) -> dict[str, Any]:
    """Connect to a host with normal CA and hostname verification enabled.

    Returns only JSON-compatible values. Certificate verification failures are
    reported without retrying with a permissive or unverified TLS context.
    """
    result = _base_result(url if isinstance(url, str) else str(url))
    endpoint = _parse_url(url)
    if endpoint is None:
        result["error"] = {"code": "invalid_url", "message": "Provide a valid HTTP or HTTPS URL with a hostname."}
        return result
    host, port = endpoint
    connect_host = host
    if resolved_addresses is not None:
        # URL analysis can pin a connection to the public address it already
        # validated, preventing a second DNS lookup from enabling rebinding.
        if not resolved_addresses:
            result["error"] = {"code": "dns_error", "message": "No validated address was provided."}
            return result
        try:
            addresses = [ipaddress.ip_address(address) for address in resolved_addresses]
        except ValueError as exc:
            result["error"] = {"code": "invalid_dns_address", "message": str(exc)}
            return result
        if any(not address.is_global for address in addresses):
            result["error"] = {"code": "ssrf_blocked", "message": "TLS connection refused for a non-public address."}
            return result
        connect_host = str(addresses[0])
    try:
        context = ssl.create_default_context()
        # create_default_context enables CA verification and hostname checking.
        with socket.create_connection((connect_host, port), timeout=timeout) as raw_socket:
            with context.wrap_socket(raw_socket, server_hostname=host) as tls_socket:
                der = tls_socket.getpeercert(binary_form=True)
                if not der:
                    result["error"] = {"code": "certificate_unavailable", "message": "The peer did not provide a certificate."}
                    return result
                result["https_supported"] = True
                result["tls_established"] = True
                result["certificate"] = _certificate_details(der)
                result["verification"] = {"verified": True, "status": "verified", "message": "Certificate chain and hostname verified."}
    except ssl.SSLCertVerificationError as exc:
        reason = (getattr(exc, "verify_message", "") or str(exc)).lower()
        code = "certificate_expired" if "expired" in reason else "self_signed_certificate" if "self-signed" in reason else "certificate_verification_failed"
        result["https_supported"] = True
        result["verification"] = {"verified": False, "status": code, "message": getattr(exc, "verify_message", None) or str(exc)}
        result["error"] = {"code": code, "message": result["verification"]["message"]}
    except socket.gaierror as exc:
        result["error"] = {"code": "dns_error", "message": str(exc)}
    except (socket.timeout, TimeoutError) as exc:
        result["error"] = {"code": "connection_timeout", "message": str(exc) or "Connection timed out."}
    except (ConnectionRefusedError, OSError) as exc:
        # A refusal during TLS negotiation commonly means no HTTPS listener.
        result["error"] = {"code": "https_unavailable", "message": str(exc)}
    except ssl.SSLError as exc:
        result["https_supported"] = True
        result["error"] = {"code": "tls_error", "message": str(exc)}
    except (ValueError, x509.InvalidVersion, x509.UnsupportedGeneralNameType) as exc:
        result["error"] = {"code": "certificate_parse_error", "message": str(exc)}
    return result


__all__ = ["analyze_certificate"]
