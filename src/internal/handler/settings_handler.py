"""Settings API.

py.
Redis, SQLAlchemy, and the license cache are replaced with the
project's file-backed license store (src/utils/license.py).
"""

from __future__ import annotations

import logging

from fastapi import APIRouter

from src.config import AppSettings
from src.internal.schema.settings_schema import Settings
from src.internal.service.settings_service import _load_license_status

logger = logging.getLogger(__name__)


def create_settings_router(app_settings: AppSettings) -> APIRouter:
    """Return a router exposing the /settings endpoint."""

    router = APIRouter(prefix="/settings", tags=["settings"])

    @router.get("")
    def get_settings() -> Settings:
        """Return current application status and tier for the UI."""
        status, ee_on, tier_val = _load_license_status(app_settings)
        return Settings(
            application_status=status,
            ee_features_enabled=ee_on,
            tier=tier_val,
            license_enforcement_enabled=app_settings.license_enforcement_enabled,
        )

    return router


__all__ = ["Settings", "create_settings_router"]
