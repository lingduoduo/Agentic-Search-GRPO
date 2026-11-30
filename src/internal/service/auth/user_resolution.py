"""Resolve the calling user from request credentials.

The shared identity boundary: route guards in src/internal/handler/users_handler.py
and the chat, search, tool, memory, feedback and middleware callers all resolve
callers through these functions.
"""

from __future__ import annotations

from dataclasses import replace

from fastapi import Request

from src.internal.service.auth import AuthenticatedUser
from src.internal.service.auth import user_from_headers
from src.internal.service.store_service import AgenticSearchStore

_COOKIE_NAME = "fastapiusersauth"


# ---------------------------------------------------------------------------
# Auth dependency
# ---------------------------------------------------------------------------


def resolve_request_user(request: Request) -> AuthenticatedUser | None:
    """Resolve a caller exactly as user-facing identity endpoints do.

    Keep this as the shared authentication boundary for endpoints that must
    accept every credential type supported by ``/me``.
    """
    user = user_from_headers(request.headers)
    if user:
        return user
    if "authorization" in request.headers:
        return None  # An explicitly supplied invalid bearer cannot borrow a cookie identity.
    cookie_val = request.cookies.get(_COOKIE_NAME)
    if cookie_val:
        try:
            from src.internal.service.auth import user_from_jwt_token

            return user_from_jwt_token(cookie_val)
        except ValueError:
            pass
    return None


def resolve_active_user(
    request: Request, store: AgenticSearchStore
) -> AuthenticatedUser | None:
    """Resolve an active stored caller and refresh their email and role.

    A JWT stays valid until it expires, so it outlives the row it names whenever
    the users table is rebuilt — which the dev default (`:memory:`) does on every
    restart. Such a token is worse than no token at all: the id it carries fails
    the ``chat_sessions.user_id`` foreign key, and re-registering the same email
    under a fresh id makes any auto-provisioning collide with ``users.email``
    UNIQUE. Both surface as a 500 on endpoints that persist a user id, while
    read-only endpoints keep working — the same cookie appearing to succeed and
    fail at once.

    The store is the source of truth: a token with no active matching row is
    treated as unauthenticated. Role and email changes take effect immediately.
    """
    user = resolve_request_user(request)
    if user is None or user.is_anonymous:
        return None
    record = store.get_user(user.id)
    if (
        record is None
        or not record.metadata.get("is_active", True)
        or not store.get_user_active(user.id)
    ):
        return None
    return replace(
        user,
        email=record.email,
        metadata={**user.metadata, "role": record.metadata.get("role", "basic")},
    )
