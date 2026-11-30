"""License-status resolution behind the settings API."""

from __future__ import annotations

from src.config import AppSettings
from src.config import Tier
from src.pkg.utils.license import ApplicationStatus
from src.pkg.utils.license import get_license_status
from src.pkg.utils.license import load_stored_license
from src.pkg.utils.license import verify_license_signature
from src.pkg.utils.license_expiry import get_grace_period_end
from src.pkg.utils.tier import get_tier


def _load_license_status(
    app_settings: AppSettings,
) -> tuple[ApplicationStatus | None, bool, str]:
    """Return (application_status, ee_features_enabled, tier_value)."""
    if not app_settings.license_enforcement_enabled:
        current_tier = get_tier(app_settings)
        ee_on = current_tier == Tier.ENTERPRISE
        return None, ee_on, current_tier.value

    license_data = load_stored_license()
    if not license_data:
        return ApplicationStatus.GATED_ACCESS, False, Tier.FREE.value

    try:
        payload = verify_license_signature(license_data)
    except (ValueError, Exception):
        return ApplicationStatus.GATED_ACCESS, False, Tier.FREE.value

    grace_end = get_grace_period_end(payload.expires_at)
    status = get_license_status(payload, grace_end)
    ee_on = status != ApplicationStatus.GATED_ACCESS
    tier_val = Tier.ENTERPRISE.value if ee_on else Tier.FREE.value
    return status, ee_on, tier_val
