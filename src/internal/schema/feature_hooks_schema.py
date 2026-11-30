"""Pydantic request/response models for the hook management API."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel
from pydantic import Field
from pydantic import SecretStr

from src.internal.service.hooks.executor import HookFailStrategy
from src.internal.service.hooks.executor import HookPoint

_DEFAULT_TIMEOUT = 5.0


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class HookValidateStatus(str, Enum):
    passed = "passed"
    auth_failed = "auth_failed"
    timeout = "timeout"
    cannot_connect = "cannot_connect"


class HookValidateResponse(BaseModel):
    status: HookValidateStatus
    error_message: str | None = None


class HookCreateRequest(BaseModel):
    name: str = Field(..., min_length=1)
    hook_point: HookPoint
    endpoint_url: str
    api_key: SecretStr | None = None
    fail_strategy: HookFailStrategy = HookFailStrategy.SOFT
    timeout_seconds: float = Field(default=_DEFAULT_TIMEOUT, gt=0, le=60)


class HookUpdateRequest(BaseModel):
    name: str | None = None
    endpoint_url: str | None = None
    api_key: SecretStr | None = None
    fail_strategy: HookFailStrategy | None = None
    timeout_seconds: float | None = Field(default=None, gt=0, le=60)
    is_active: bool | None = None


class HookResponse(BaseModel):
    id: str
    name: str
    hook_point: str
    endpoint_url: str
    api_key_masked: str | None = None
    fail_strategy: str
    timeout_seconds: float
    is_active: bool
    is_reachable: bool | None
    creator_id: str | None
    created_at: str | None
    updated_at: str | None


class HookPointMetaResponse(BaseModel):
    hook_point: str
    display_name: str
    description: str


__all__ = [
    "HookCreateRequest",
    "HookPointMetaResponse",
    "HookResponse",
    "HookUpdateRequest",
    "HookValidateResponse",
    "HookValidateStatus",
]
