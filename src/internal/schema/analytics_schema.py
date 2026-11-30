"""Pydantic response models for the analytics API."""

from __future__ import annotations

import datetime

from pydantic import BaseModel


class QueryAnalyticsResponse(BaseModel):
    """Daily session and message counts within the requested window."""

    date: datetime.date
    total_sessions: int
    total_messages: int


class UserAnalyticsResponse(BaseModel):
    """Daily count of distinct active users within the requested window."""

    date: datetime.date
    total_active_users: int


class BreakdownItem(BaseModel):
    """Single dimension-value with its session count."""

    label: str
    session_count: int


class BreakdownAnalyticsResponse(BaseModel):
    """Session counts grouped by a single dimension (LLM, persona, or flow)."""

    dimension: str
    items: list[BreakdownItem]
    total_sessions: int


__all__ = [
    "BreakdownAnalyticsResponse",
    "BreakdownItem",
    "QueryAnalyticsResponse",
    "UserAnalyticsResponse",
]
