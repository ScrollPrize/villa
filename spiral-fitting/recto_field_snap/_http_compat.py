# SPDX-License-Identifier: MIT
# Copyright (c) 2026 stephen-side
"""Optional httpx compatibility layer with a stdlib urllib.request fallback."""

from __future__ import annotations

import json as _json
import urllib.error as _urlerr
import urllib.request as _urlreq
from typing import Any

try:
    import httpx as _httpx  # type: ignore[import-not-found]
except ImportError:
    _httpx = None


if _httpx is not None:
    Client = _httpx.Client
    Timeout = _httpx.Timeout
    Limits = _httpx.Limits
    HTTPError = _httpx.HTTPError
else:
    class HTTPError(Exception):
        """HTTP request error raised by the urllib fallback client."""

    class Timeout:
        def __init__(self, timeout: float = 30.0, connect: float | None = None, **_: Any) -> None:
            self.timeout = float(timeout)
            self.connect = float(connect) if connect is not None else float(timeout)

    class Limits:
        def __init__(self, max_connections: int = 32, max_keepalive_connections: int = 16, **_: Any) -> None:
            self.max_connections = max_connections
            self.max_keepalive_connections = max_keepalive_connections

    class _Response:
        def __init__(self, status_code: int, content: bytes, headers: dict[str, str]) -> None:
            self.status_code = int(status_code)
            self.content = content
            self.headers = headers

        @property
        def text(self) -> str:
            return self.content.decode("utf-8", errors="replace")

        def json(self) -> Any:
            return _json.loads(self.text)

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise HTTPError(f"HTTP {self.status_code}")

    class Client:
        def __init__(
            self,
            timeout: float | Timeout = 30.0,
            follow_redirects: bool = True,
            limits: Limits | None = None,
            headers: dict[str, str] | None = None,
            **_: Any,
        ) -> None:
            self._timeout = timeout.timeout if isinstance(timeout, Timeout) else float(timeout)
            self._headers = dict(headers or {})
            self._follow_redirects = follow_redirects
            self._limits = limits

        def __enter__(self) -> Client:
            return self

        def __exit__(self, *_: Any) -> None:
            self.close()

        def close(self) -> None:
            return None

        def _request(self, method: str, url: str, headers: dict[str, str] | None = None) -> _Response:
            merged = dict(self._headers)
            if headers:
                merged.update(headers)
            req = _urlreq.Request(url, headers=merged, method=method)
            try:
                with _urlreq.urlopen(req, timeout=self._timeout) as resp:
                    return _Response(resp.status, resp.read(), dict(resp.headers.items()))
            except _urlerr.HTTPError as exc:
                body = exc.read() if hasattr(exc, "read") else b""
                return _Response(exc.code, body, dict(exc.headers.items()) if exc.headers else {})
            except Exception as exc:
                raise HTTPError(str(exc)) from exc

        def get(self, url: str, headers: dict[str, str] | None = None, **_: Any) -> _Response:
            return self._request("GET", url, headers=headers)

        def head(self, url: str, headers: dict[str, str] | None = None, **_: Any) -> _Response:
            return self._request("HEAD", url, headers=headers)
