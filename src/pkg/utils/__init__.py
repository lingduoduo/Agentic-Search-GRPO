"""Utility helpers for Agentic Search.

Exports are loaded lazily so importing one utility module does not require every
optional dependency used by the package.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "decrypt_bytes_to_string": (
        "src.pkg.utils.encryption",
        "decrypt_bytes_to_string",
    ),
    "encrypt_string_to_bytes": (
        "src.pkg.utils.encryption",
        "encrypt_string_to_bytes",
    ),
    "verify_encryption": ("src.pkg.utils.encryption", "verify_encryption"),
    "ApplicationStatus": ("src.pkg.utils.license", "ApplicationStatus"),
    "LicenseData": ("src.pkg.utils.license", "LicenseData"),
    "LicensePayload": ("src.pkg.utils.license", "LicensePayload"),
    "get_license_status": ("src.pkg.utils.license", "get_license_status"),
    "is_license_valid": ("src.pkg.utils.license", "is_license_valid"),
    "verify_license_signature": (
        "src.pkg.utils.license",
        "verify_license_signature",
    ),
    "ExpiryWarningStage": ("src.pkg.utils.license_expiry", "ExpiryWarningStage"),
    "get_expiry_warning_stage": (
        "src.pkg.utils.license_expiry",
        "get_expiry_warning_stage",
    ),
    "get_grace_days_remaining": (
        "src.pkg.utils.license_expiry",
        "get_grace_days_remaining",
    ),
    "get_grace_period_end": (
        "src.pkg.utils.license_expiry",
        "get_grace_period_end",
    ),
    "notify_admins_for_stage": (
        "src.pkg.utils.license_notifications",
        "notify_admins_for_stage",
    ),
    "alias_user": ("src.pkg.utils.posthog_client", "alias_user"),
    "build_posthog_client": (
        "src.pkg.utils.posthog_client",
        "build_posthog_client",
    ),
    "get_anon_id_from_request": (
        "src.pkg.utils.posthog_client",
        "get_anon_id_from_request",
    ),
    "parse_posthog_cookie": (
        "src.pkg.utils.posthog_client",
        "parse_posthog_cookie",
    ),
    "event_telemetry": ("src.pkg.utils.telemetry", "event_telemetry"),
    "identify_user": ("src.pkg.utils.telemetry", "identify_user"),
    "get_tier": ("src.pkg.utils.tier", "get_tier"),
    "tier_at_least": ("src.pkg.utils.tier", "tier_at_least"),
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
