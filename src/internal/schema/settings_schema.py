"""Pydantic models for the settings API."""

from __future__ import annotations

from pydantic import BaseModel

from src.config import Tier
from src.pkg.utils.license import ApplicationStatus


class Settings(BaseModel):
    """Application settings as exposed to the UI."""

    application_status: ApplicationStatus | None = None
    ee_features_enabled: bool = False
    tier: str = Tier.FREE.value
    license_enforcement_enabled: bool = False


__all__ = ["Settings"]
