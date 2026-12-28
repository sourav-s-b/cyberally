"""HTTP transport for D6 probes, restricted to isolated/private lab targets."""
from __future__ import annotations

import ipaddress
import socket
import time
import urllib.error
import urllib.parse
import urllib.request

from .spec import HttpRequest, HttpResponse, TransportError, UnsafeTarget

LOOPBACK_NAMES = frozenset({"localhost", "localhost.localdomain"})


def _is_private_host(host: str) -> bool:
    if host.lower() in LOOPBACK_NAMES:
        return True
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local


def ensure_isolated(
        url: str, allowed_hosts: frozenset[str] = frozenset()) -> str:
    """Allow loopback/private lab addresses (or an explicit allow-list) only."""
    host = urllib.parse.urlsplit(url).hostname
    if not host:
        raise UnsafeTarget(f"no host in {url!r}")
    if host.lower() in {h.lower() for h in allowed_hosts}:
        return host
    if _is_private_host(host):
        return host
    raise UnsafeTarget(
        f"refusing non-isolated target {host!r}; D6 runs only against the "
        "private lab network or an explicit --allow-host")


class UrllibTransport:
    """Stdlib HTTP transport; no third-party dependency, no retries."""

    def __init__(self, timeout: float = 10.0,
                 allowed_hosts: frozenset[str] = frozenset()):
        self.timeout = timeout
        self.allowed_hosts = allowed_hosts

    def send(self, request: HttpRequest) -> HttpResponse:
        ensure_isolated(request.url, self.allowed_hosts)
        data = request.body.encode("utf-8") if request.body is not None else None
        headers = dict(request.headers)
        if data is not None and not any(
                k.lower() == "content-type" for k in headers):
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            request.url, data=data, headers=headers,
            method=request.method.upper())
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8", "replace")
                elapsed = (time.perf_counter() - start) * 1000.0
                return HttpResponse(
                    status=resp.status, body=body, url=resp.geturl(),
                    headers={k.lower(): v for k, v in resp.headers.items()},
                    elapsed_ms=round(elapsed, 2))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            elapsed = (time.perf_counter() - start) * 1000.0
            return HttpResponse(
                status=exc.code, body=body, url=request.url,
                headers={k.lower(): v for k, v in (exc.headers or {}).items()},
                elapsed_ms=round(elapsed, 2))
        except (urllib.error.URLError, socket.timeout, OSError) as exc:
            raise TransportError(
                f"{request.method} {request.url}: {exc}") from exc
