"""Utility helpers for Agentic Search.

Exports are loaded lazily so importing one utility module does not require every
optional dependency used by the package.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "decrypt_bytes_to_string": (
        "src.internal.utils.encryption",
        "decrypt_bytes_to_string",
    ),
    "encrypt_string_to_bytes": (
        "src.internal.utils.encryption",
        "encrypt_string_to_bytes",
    ),
    "verify_encryption": ("src.internal.utils.encryption", "verify_encryption"),
    "ApplicationStatus": ("src.internal.utils.license", "ApplicationStatus"),
    "LicenseData": ("src.internal.utils.license", "LicenseData"),
    "LicensePayload": ("src.internal.utils.license", "LicensePayload"),
    "get_license_status": ("src.internal.utils.license", "get_license_status"),
    "is_license_valid": ("src.internal.utils.license", "is_license_valid"),
    "verify_license_signature": (
        "src.internal.utils.license",
        "verify_license_signature",
    ),
    "ExpiryWarningStage": ("src.internal.utils.license_expiry", "ExpiryWarningStage"),
    "get_expiry_warning_stage": (
        "src.internal.utils.license_expiry",
        "get_expiry_warning_stage",
    ),
    "get_grace_days_remaining": (
        "src.internal.utils.license_expiry",
        "get_grace_days_remaining",
    ),
    "get_grace_period_end": (
        "src.internal.utils.license_expiry",
        "get_grace_period_end",
    ),
    "notify_admins_for_stage": (
        "src.internal.utils.license_notifications",
        "notify_admins_for_stage",
    ),
    "alias_user": ("src.internal.utils.posthog_client", "alias_user"),
    "build_posthog_client": (
        "src.internal.utils.posthog_client",
        "build_posthog_client",
    ),
    "get_anon_id_from_request": (
        "src.internal.utils.posthog_client",
        "get_anon_id_from_request",
    ),
    "parse_posthog_cookie": (
        "src.internal.utils.posthog_client",
        "parse_posthog_cookie",
    ),
    "event_telemetry": ("src.internal.utils.telemetry", "event_telemetry"),
    "identify_user": ("src.internal.utils.telemetry", "identify_user"),
    "get_tier": ("src.internal.utils.tier", "get_tier"),
    "tier_at_least": ("src.internal.utils.tier", "tier_at_least"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attr_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
