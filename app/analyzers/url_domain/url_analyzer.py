"""URL and domain feature extraction with guarded optional network lookups.

No page content is fetched and no redirects are followed. Network-backed
features are only requested after the hostname resolves exclusively to public
IP addresses.
"""

from __future__ import annotations

import ipaddress
import socket
from datetime import date, datetime, timezone
from typing import Any
from urllib.parse import unquote, urlsplit

from app.analyzers.tls.certificate_analyzer import analyze_certificate

SUSPICIOUS_KEYWORDS = ("login", "verify", "update", "secure", "banking", "account")
URL_SHORTENERS = frozenset(
    {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "rebrand.ly", "cutt.ly", "shorturl.at"}
)
DNS_RECORD_TYPES = ("A", "AAAA", "CNAME", "MX", "NS", "TXT")


def _empty_dns() -> dict[str, Any]:
    return {"status": "not_checked", "addresses": [], "records": {kind: [] for kind in DNS_RECORD_TYPES}, "error": None}


def _parse_url(value: str) -> tuple[Any, str, str] | None:
    if not isinstance(value, str) or not value.strip():
        return None
    original = value.strip()
    candidate = original if "://" in original else "https://" + original
    try:
        parsed = urlsplit(candidate)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
            return None
        # Credentials make the displayed host ambiguous and are not needed for
        # this analyzer; reject them instead of silently interpreting the URL.
        if parsed.username is not None or parsed.password is not None:
            return None
        _ = parsed.port  # Raises ValueError for malformed ports.
        host = parsed.hostname.rstrip(".").lower()
        if not host or any(char.isspace() for char in host):
            return None
        try:
            host = host.encode("idna").decode("ascii")
        except UnicodeError:
            return None
        return parsed, host, candidate
    except (ValueError, UnicodeError):
        return None


def _host_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return None


def _subdomain_count(host: str, is_ip: bool) -> int:
    if is_ip:
        return 0
    labels = [label for label in host.split(".") if label]
    # This basic count treats the final two labels as the registrable domain.
    # It is intentionally transparent and does not claim public-suffix accuracy.
    return max(0, len(labels) - 2)


def _url_features(value: str, parsed: Any, host: str) -> dict[str, Any]:
    host_ip = _host_ip(host)
    decoded = unquote((parsed.path or "") + "?" + (parsed.query or "")).lower()
    keyword_hits = [word for word in SUSPICIOUS_KEYWORDS if word in decoded]
    shortener = next((service for service in URL_SHORTENERS if host == service or host.endswith("." + service)), None)
    patterns: list[str] = []
    if keyword_hits:
        patterns.append("suspicious_keyword")
    if host_ip:
        patterns.append("ip_address_host")
    if "@" in value:
        patterns.append("at_symbol")
    if host.startswith("xn--") or ".xn--" in host:
        patterns.append("punycode_hostname")
    if "%40" in value.lower() or "%2f%2f" in value.lower():
        patterns.append("encoded_url_delimiter")
    if host.count("-") >= 3:
        patterns.append("many_domain_hyphens")
    if shortener:
        patterns.append("url_shortener")
    return {
        "total_url_length": len(value),
        "domain_length": len(host),
        "number_of_dots": host.count("."),
        "number_of_hyphens": host.count("-"),
        "number_of_subdomains": _subdomain_count(host, bool(host_ip)),
        "uses_ip_address": bool(host_ip),
        "suspicious_keywords": keyword_hits,
        "has_at_symbol": "@" in value,
        "uses_url_shortener": shortener is not None,
        "url_shortener_service": shortener,
        "special_character_count": sum(not char.isalnum() for char in value),
        "uses_https": parsed.scheme.lower() == "https",
        "suspicious_patterns": patterns,
    }


def extract_static_url_features(url: str) -> dict[str, Any]:
    """Extract URL-only signals locally, without DNS, WHOIS, or TLS traffic.

    This is useful when preprocessing URL-only CSV datasets. Network-backed
    domain and certificate fields remain missing until explicitly analyzed.
    """
    parsed_data = _parse_url(url)
    if parsed_data is None:
        return {"valid_url": False, "domain_name": None, "url_features": None}
    parsed, host, _ = parsed_data
    return {"valid_url": True, "domain_name": host, "url_features": _url_features(url.strip(), parsed, host)}


def _is_public_target(host: str, addresses: list[str]) -> tuple[bool, str | None]:
    if _is_local_hostname(host):
        return False, "local_hostname"
    host_ip = _host_ip(host)
    if host_ip is not None and not host_ip.is_global:
        return False, "non_public_ip"
    if not addresses:
        return False, "unresolved_hostname"
    for value in addresses:
        try:
            address = ipaddress.ip_address(value)
        except ValueError:
            return False, "invalid_dns_address"
        if not address.is_global:
            return False, "dns_resolves_to_non_public_ip"
    return True, None


def _is_local_hostname(host: str) -> bool:
    """Identify local-only names before sending any DNS query."""
    return (
        host == "localhost"
        or "." not in host
        or host.endswith((".localhost", ".local", ".internal", ".home", ".lan", ".test", ".invalid"))
    )


def _resolve_dns(host: str, timeout: float) -> dict[str, Any]:
    """Resolve common records with dnspython's bounded resolver timeout."""
    try:
        import dns.exception
        import dns.resolver
    except ImportError:
        return {"status": "unavailable", "addresses": [], "records": {kind: [] for kind in DNS_RECORD_TYPES}, "error": "dnspython is not installed."}

    records = {kind: [] for kind in DNS_RECORD_TYPES}
    addresses: list[str] = []
    resolver = dns.resolver.Resolver()
    resolver.timeout = timeout
    resolver.lifetime = timeout
    errors: list[str] = []
    for kind in DNS_RECORD_TYPES:
        try:
            answer = resolver.resolve(host, kind, lifetime=timeout, raise_on_no_answer=False)
            if answer.rrset is not None:
                records[kind] = [item.to_text() for item in answer]
                if kind in {"A", "AAAA"}:
                    addresses.extend(records[kind])
        except dns.resolver.NXDOMAIN:
            return {"status": "no_records", "addresses": [], "records": records, "error": "The hostname does not exist in DNS."}
        except dns.exception.Timeout:
            errors.append(f"{kind}: timeout")
        except dns.resolver.NoNameservers as exc:
            errors.append(f"{kind}: {exc}")
        except dns.resolver.NoAnswer:
            continue
        except Exception as exc:  # DNS libraries expose several resolver-specific errors.
            errors.append(f"{kind}: {type(exc).__name__}: {exc}")
    if addresses:
        status = "resolved"
    elif errors and all("timeout" in error for error in errors):
        status = "timeout"
    elif errors:
        status = "dns_error"
    else:
        status = "no_records"
    return {"status": status, "addresses": sorted(set(addresses)), "records": records, "error": "; ".join(errors) or None}


def _as_values(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, (list, tuple, set)) else [value]


def _json_value(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        if isinstance(value, datetime) and value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _whois_info(domain: str, timeout: float) -> tuple[int | None, dict[str, Any] | None, str | None]:
    """Return normalized WHOIS metadata; absence or lookup failure is not a verdict."""
    try:
        import whois
    except ImportError:
        return None, None, "unavailable: python-whois is not installed"
    try:
        data = whois.whois(domain, timeout=timeout)
        if not data:
            return None, None, "no registration data returned"
        fields = {}
        for source, target in (("registrar", "registrar"), ("country", "country"), ("name_servers", "name_servers"), ("status", "status"), ("creation_date", "creation_date"), ("expiration_date", "expiration_date")):
            values = [_json_value(item) for item in _as_values(data.get(source) if hasattr(data, "get") else getattr(data, source, None))]
            if values:
                fields[target] = values[0] if len(values) == 1 else values
        created_values = _as_values(data.get("creation_date") if hasattr(data, "get") else getattr(data, "creation_date", None))
        created_dates = []
        for item in created_values:
            if isinstance(item, datetime):
                created_dates.append(item.date())
            elif isinstance(item, date):
                created_dates.append(item)
        age_days = (date.today() - min(created_dates)).days if created_dates else None
        return age_days, fields or None, None if fields else "registration data did not include recognized fields"
    except (TimeoutError, socket.timeout) as exc:
        return None, None, f"timeout: {exc or 'WHOIS lookup timed out'}"
    except Exception as exc:
        return None, None, f"lookup_error: {type(exc).__name__}: {exc}"


def _domain_error(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message}


def analyze_url(url: str, timeout: float = 3.0, include_tls: bool = True) -> dict[str, Any]:
    """Extract URL and domain signals without fetching website content.

    DNS/WHOIS/TLS details are best-effort. Private, loopback, link-local,
    reserved, and local-name destinations are blocked before network checks.
    TLS analysis uses the existing verified analyzer and is never given a URL
    that failed the public-address checks.
    """
    display_url = url if isinstance(url, str) else str(url)
    result: dict[str, Any] = {
        "url": display_url,
        "valid_url": False,
        "url_features": None,
        "domain": {"name": None, "age_days": None, "registration_info": None, "registration_status": "not_checked", "dns_resolution": _empty_dns(), "number_of_subdomains": None},
        "tls_analysis": None,
        "error": None,
    }
    parsed_data = _parse_url(url)
    if parsed_data is None:
        result["error"] = _domain_error("invalid_url", "Provide a valid HTTP or HTTPS URL with a hostname and no embedded credentials.")
        return result
    parsed, host, normalized_url = parsed_data
    is_ip = _host_ip(host) is not None
    result["valid_url"] = True
    result["url_features"] = _url_features(display_url, parsed, host)
    result["domain"].update({"name": host, "number_of_subdomains": _subdomain_count(host, is_ip)})

    # Literal IPs can be classified locally without invoking DNS or WHOIS.
    if is_ip:
        ip = _host_ip(host)
        if ip is None or not ip.is_global:
            result["domain"]["dns_resolution"].update({"status": "blocked", "error": "non_public_ip"})
            result["error"] = _domain_error("ssrf_blocked", "Network analysis is blocked for non-public IP addresses.")
            return result
        dns_info = {"status": "resolved", "addresses": [str(ip)], "records": {kind: [] for kind in DNS_RECORD_TYPES}, "error": None}
        result["domain"]["dns_resolution"] = dns_info
    else:
        if _is_local_hostname(host):
            result["domain"]["dns_resolution"].update({"status": "blocked", "error": "local_hostname"})
            result["error"] = _domain_error("ssrf_blocked", "Network analysis is blocked for local-only hostnames.")
            return result
        dns_info = _resolve_dns(host, timeout)
        result["domain"]["dns_resolution"] = dns_info

    safe, reason = _is_public_target(host, dns_info["addresses"])
    if not safe:
        if dns_info["status"] == "resolved":
            result["domain"]["dns_resolution"]["status"] = "blocked"
            result["domain"]["dns_resolution"]["error"] = reason
            result["error"] = _domain_error("ssrf_blocked", "Network analysis is blocked because the hostname resolves to a non-public address.")
        elif dns_info["status"] in {"timeout", "dns_error", "unavailable", "no_records"}:
            result["domain"]["registration_status"] = "not_checked"
            result["error"] = _domain_error("dns_" + dns_info["status"], dns_info["error"] or "The hostname could not be resolved safely.")
        return result

    age_days, registration, registration_error = _whois_info(host, timeout)
    result["domain"].update({"age_days": age_days, "registration_info": registration, "registration_status": "available" if registration else "missing", "registration_error": registration_error})
    if include_tls:
        result["tls_analysis"] = analyze_certificate(
            normalized_url,
            timeout=timeout,
            resolved_addresses=dns_info["addresses"],
        )
    return result


__all__ = ["analyze_url", "extract_static_url_features"]
