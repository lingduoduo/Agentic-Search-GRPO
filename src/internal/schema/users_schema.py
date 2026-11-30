"""Pydantic request/response models for the users API."""

from __future__ import annotations

from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class RegisterRequest(BaseModel):
    email: str
    username: str | None = None
    password: str


class UserResponse(BaseModel):
    id: str
    email: str
    role: str
    is_active: bool


class SetRoleRequest(BaseModel):
    user_email: str
    new_role: str
    explicit_override: bool = False


class SetStatusRequest(BaseModel):
    user_email: str


class InviteRequest(BaseModel):
    emails: list[str]


class PaginatedUsers(BaseModel):
    items: list[UserResponse]
    total_items: int
