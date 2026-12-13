"""Decide whether a provider endpoint is local (loopback or user-listed) or cloud.

Anything that cannot be parsed with confidence is treated as CLOUD, so redaction applies.
"""
import ipaddress
from urllib.parse import urlsplit

LOOPBACK_NAMES = frozenset({"localhost"})


def _host_of(base_url):
    if not isinstance(base_url, str):
        return None
    value = base_url.strip()
    if not value:
        return None
    if "://" not in value:
        value = "http://" + value
    try:
        host = urlsplit(value).hostname
    except ValueError:
        return None
    if not host:
        return None
    return host.rstrip(".").lower() or None


def _as_ip(host):
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def parse_local_hosts(value):
    """Normalise the ``local_hosts`` setting to a tuple of hostnames, IPs, and networks.

    Accepts a list (or a single string); silently ignores entries that are not strings or do
    not parse. Returns an empty tuple for anything else.
    """
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return ()
    parsed = []
    for entry in value:
        if not isinstance(entry, str) or not entry.strip():
            continue
        entry = entry.strip().lower().rstrip(".")
        if "/" in entry:
            try:
                parsed.append(ipaddress.ip_network(entry, strict=False))
            except ValueError:
                continue
        elif _as_ip(entry.strip("[]")) is not None:
            parsed.append(_as_ip(entry.strip("[]")))
        else:
            parsed.append(entry)
    return tuple(parsed)


def _endpoint(base_url):
    """``(scheme, host, port)`` with default ports filled in and every loopback host folded to one
    value; None when the URL cannot be parsed."""
    if not isinstance(base_url, str) or not base_url.strip():
        return None
    value = base_url.strip()
    if "://" not in value:
        value = "http://" + value
    try:
        parts = urlsplit(value)
        port = parts.port
    except ValueError:
        return None
    host = _host_of(value)
    if host is None:
        return None
    scheme = (parts.scheme or "http").lower()
    if port is None:
        port = 443 if scheme == "https" else 80
    ip = _as_ip(host)
    if host in LOOPBACK_NAMES or (ip is not None and ip.is_loopback):
        host = "<loopback>"
    return scheme, host, port


def same_endpoint(first, second):
    """True when two base URLs reach the same server (scheme, host and port; ``localhost``,
    ``127.0.0.1`` and ``::1`` count as the same host). Paths are ignored."""
    a, b = _endpoint(first), _endpoint(second)
    return a is not None and a == b


def is_local_base_url(base_url, local_hosts=()):
    """True only for loopback hosts or hosts explicitly listed in ``local_hosts``."""
    host = _host_of(base_url)
    if host is None:
        return False
    ip = _as_ip(host)
    if host in LOOPBACK_NAMES or (ip is not None and ip.is_loopback):
        return True
    for entry in local_hosts or ():
        if isinstance(entry, str):
            if host == entry:
                return True
        elif ip is not None:
            if isinstance(entry, (ipaddress.IPv4Network, ipaddress.IPv6Network)):
                if ip.version == entry.version and ip in entry:
                    return True
            elif ip == entry:
                return True
    return False
