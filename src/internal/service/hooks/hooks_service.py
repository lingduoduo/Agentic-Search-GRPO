"""Hook endpoint safety and reachability checks behind the hook management API."""

from __future__ import annotations

import ipaddress
import logging
import socket

import httpx
from fastapi import HTTPException

from src.internal.schema.feature_hooks_schema import HookValidateResponse
from src.internal.schema.feature_hooks_schema import HookValidateStatus

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# SSRF guard
# ---------------------------------------------------------------------------


def _check_ssrf_safety(url: str) -> None:
    """Raise HTTPException 400 if *url* resolves to a private/loopback address."""
    try:
        from urllib.parse import urlparse

        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise HTTPException(
                status_code=400, detail="Only http/https URLs are allowed."
            )
        host = parsed.hostname
        if not host:
            raise HTTPException(status_code=400, detail="URL must have a hostname.")
        try:
            addr = ipaddress.ip_address(host)
        except ValueError:
            addr = ipaddress.ip_address(socket.gethostbyname(host))
        if addr.is_private or addr.is_loopback or addr.is_link_local:
            raise HTTPException(
                status_code=400,
                detail=f"Endpoint URL resolves to a private/loopback address ({addr}). "
                "Use a publicly reachable URL.",
            )
    except HTTPException:
        raise
    except OSError as exc:
        raise HTTPException(
            status_code=400, detail=f"Could not resolve host: {exc}"
        ) from exc


def _validate_endpoint(
    endpoint_url: str,
    api_key: str | None,
    timeout_seconds: float,
) -> HookValidateResponse:
    """POST an empty body to endpoint_url to check reachability."""
    _check_ssrf_safety(endpoint_url)
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        with httpx.Client(timeout=timeout_seconds, follow_redirects=False) as client:
            response = client.post(endpoint_url, headers=headers)
        if response.status_code in (401, 403):
            return HookValidateResponse(
                status=HookValidateStatus.auth_failed,
                error_message=f"Authentication failed (HTTP {response.status_code}).",
            )
        return HookValidateResponse(status=HookValidateStatus.passed)
    except httpx.TimeoutException as exc:
        logger.warning("Hook validation timed out for %s: %s", endpoint_url, exc)
        return HookValidateResponse(
            status=HookValidateStatus.timeout,
            error_message="Endpoint timed out — consider increasing timeout_seconds.",
        )
    except Exception as exc:
        logger.warning("Hook validation failed for %s: %s", endpoint_url, exc)
        return HookValidateResponse(
            status=HookValidateStatus.cannot_connect, error_message=str(exc)
        )
