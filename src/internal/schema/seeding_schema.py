"""Pydantic models of the environment-driven DB seed configuration."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class UserSeed(BaseModel):
    """Fields forwarded to ``AgenticSearchStore.upsert_user``."""

    id: str
    email: str | None = None
    name: str | None = None
    metadata: dict[str, Any] = {}


class SeedConfiguration(BaseModel):
    """Top-level seed configuration loaded from ``ENV_SEED_CONFIGURATION``."""

    users: list[UserSeed] = []
    # IDs to surface as admin in AppSettings.auth.super_users.
    # Recorded here for documentation; no DB action is taken.
    admin_user_ids: list[str] = []
