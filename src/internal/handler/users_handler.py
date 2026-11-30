"""User auth router for local development and integration tests.

Provides the endpoints that the integration test suite expects from a
full Danswer-style backend, implemented against AgenticSearchStore (SQLite).

Endpoints
---------
POST  /auth/register                   – register; first user becomes admin
POST  /auth/login                      – login, set fastapiusersauth cookie
GET   /me                              – current user info
GET   /me/permissions                  – current user permissions
PATCH /manage/set-user-role            – change a user's role (admin only)
PATCH /manage/admin/activate-user      – activate user (admin only)
PATCH /manage/admin/deactivate-user    – deactivate user (admin only)
GET   /manage/users/accepted           – paginated accepted user list (admin only)
GET   /manage/users/invited            – invited users stub (always empty)
PUT   /manage/admin/users              – invite users stub (no-op)
POST  /manage/admin/reset-test-data    – clear all users (integration test mode only)
"""

from __future__ import annotations

import os
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.security import OAuth2PasswordRequestForm

from src.internal.service.auth import (
    AuthenticatedUser,
    generate_user_jwt_token,
)
from src.config import AppSettings
from src.internal.service.store_service import AgenticSearchStore
from src.internal.entity.record_entity import UserRecord
from src.internal.middleware.auth_middleware import is_admin_user
from src.internal.schema.users_schema import InviteRequest
from src.internal.schema.users_schema import PaginatedUsers
from src.internal.schema.users_schema import RegisterRequest
from src.internal.schema.users_schema import SetRoleRequest
from src.internal.schema.users_schema import SetStatusRequest
from src.internal.schema.users_schema import UserResponse
from src.internal.service.users_service import _hash_password
from src.internal.service.users_service import _verify_password
from src.internal.service.auth.user_resolution import _COOKIE_NAME
from src.internal.service.auth.user_resolution import resolve_active_user

_TOKEN_TTL = 86400 * 7  # 7 days


def _require_auth(request: Request, store: AgenticSearchStore) -> AuthenticatedUser:
    user = resolve_active_user(request, store)
    if user is None or user.is_anonymous:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return user


def _require_admin_role(
    request: Request, store: AgenticSearchStore, app_settings: AppSettings
) -> AuthenticatedUser:
    user = _require_auth(request, store)
    if not is_admin_user(user, app_settings):
        raise HTTPException(status_code=403, detail="Admin access required.")
    return user


# ---------------------------------------------------------------------------
# Router factory
# ---------------------------------------------------------------------------


def create_users_router(
    store: AgenticSearchStore,
    app_settings: AppSettings,
) -> APIRouter:
    router = APIRouter(tags=["users"])
    integration_mode = os.getenv("INTEGRATION_TESTS_MODE", "").lower() == "true"

    def _get_user_record_by_email(email: str) -> UserRecord:
        all_users = store.list_users()
        for u in all_users:
            if u.email and u.email.lower() == email.lower():
                return u
        raise HTTPException(status_code=404, detail=f"User {email!r} not found.")

    def _user_response(record: UserRecord) -> UserResponse:
        return UserResponse(
            id=record.id,
            email=record.email or "",
            role=record.metadata.get("role", "basic"),
            is_active=bool(record.metadata.get("is_active", True))
            and store.get_user_active(record.id),
        )

    def _issue_token(record: UserRecord) -> str:
        return generate_user_jwt_token(
            user_id=record.id,
            email=record.email,
            expires_in_seconds=_TOKEN_TTL,
            extra={"role": record.metadata.get("role", "basic")},
        )

    # ------------------------------------------------------------------
    # POST /auth/register
    # ------------------------------------------------------------------
    @router.post("/auth/register")
    def register(body: RegisterRequest) -> UserResponse:
        email = body.email.lower().strip()
        password_hash = _hash_password(body.password)
        try:
            record = store.register_user(
                email=email,
                name=body.username or email,
                password_hash=password_hash,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _user_response(record)

    # ------------------------------------------------------------------
    # POST /auth/login  (form-encoded: username + password)
    # ------------------------------------------------------------------
    @router.post("/auth/login")
    def login(
        response: Response,
        form: Annotated[OAuth2PasswordRequestForm, Depends()],
    ) -> UserResponse:
        email = form.username.lower().strip()
        try:
            record = _get_user_record_by_email(email)
        except HTTPException:
            raise HTTPException(status_code=400, detail="Invalid credentials.")

        if not _verify_password(
            form.password, record.metadata.get("password_hash", "")
        ):
            raise HTTPException(status_code=400, detail="Invalid credentials.")

        if not _user_response(record).is_active:
            raise HTTPException(status_code=403, detail="Account deactivated.")

        stored_hash = record.metadata["password_hash"]
        if "$" not in stored_hash:
            store.upgrade_password_hash(
                record.id, stored_hash, _hash_password(form.password)
            )

        token = _issue_token(record)
        response.set_cookie(
            key=_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="lax",
            max_age=_TOKEN_TTL,
        )
        return _user_response(record)

    @router.post("/auth/logout", status_code=204)
    def logout() -> Response:
        # Clearing the browser cookie also works after the session has expired.
        response = Response(status_code=204)
        response.delete_cookie(_COOKIE_NAME, path="/", httponly=True, samesite="lax")
        return response

    # ------------------------------------------------------------------
    # GET /me
    # ------------------------------------------------------------------
    @router.get("/me")
    def me(request: Request) -> UserResponse:
        user = _require_auth(request, store)
        record = store.get_user(user.id)
        if record is None:
            raise HTTPException(status_code=404, detail="User not found.")
        return _user_response(record)

    # ------------------------------------------------------------------
    # GET /me/permissions
    # ------------------------------------------------------------------
    @router.get("/me/permissions")
    def me_permissions(request: Request) -> list[str]:
        user = _require_auth(request, store)
        if is_admin_user(user, app_settings):
            return ["basic_access", "full_admin_panel_access"]
        return ["basic_access"]

    # ------------------------------------------------------------------
    # PATCH /manage/set-user-role
    # ------------------------------------------------------------------
    @router.patch("/manage/set-user-role")
    def set_user_role(body: SetRoleRequest, request: Request) -> UserResponse:
        _require_admin_role(request, store, app_settings)
        record = _get_user_record_by_email(body.user_email)
        updated = store.upsert_user(
            UserRecord(
                id=record.id,
                email=record.email,
                name=record.name,
                metadata={**record.metadata, "role": body.new_role},
            )
        )
        return _user_response(updated)

    # ------------------------------------------------------------------
    # PATCH /manage/admin/activate-user
    # PATCH /manage/admin/deactivate-user
    # ------------------------------------------------------------------
    @router.patch("/manage/admin/activate-user")
    def activate_user(body: SetStatusRequest, request: Request) -> UserResponse:
        _require_admin_role(request, store, app_settings)
        record = _get_user_record_by_email(body.user_email)
        store.set_user_active(record.id, True)
        updated = store.upsert_user(
            UserRecord(
                id=record.id,
                email=record.email,
                name=record.name,
                metadata={**record.metadata, "is_active": True},
            )
        )
        return _user_response(updated)

    @router.patch("/manage/admin/deactivate-user")
    def deactivate_user(body: SetStatusRequest, request: Request) -> UserResponse:
        _require_admin_role(request, store, app_settings)
        record = _get_user_record_by_email(body.user_email)
        store.set_user_active(record.id, False)
        updated = store.upsert_user(
            UserRecord(
                id=record.id,
                email=record.email,
                name=record.name,
                metadata={**record.metadata, "is_active": False},
            )
        )
        return _user_response(updated)

    # ------------------------------------------------------------------
    # GET /manage/users/accepted
    # ------------------------------------------------------------------
    @router.get("/manage/users/accepted")
    def list_accepted_users(
        request: Request,
        page_num: int = 0,
        page_size: int = 10,
        q: str | None = None,
        roles: list[str] | None = None,
        is_active: bool | None = None,
    ) -> PaginatedUsers:
        _require_admin_role(request, store, app_settings)
        all_users = store.list_users()
        filtered = [
            u
            for u in all_users
            if (q is None or (u.email and q.lower() in u.email.lower()))
            and (roles is None or u.metadata.get("role") in roles)
            and (is_active is None or _user_response(u).is_active == is_active)
        ]
        start = page_num * page_size
        page = filtered[start : start + page_size]
        return PaginatedUsers(
            items=[_user_response(u) for u in page],
            total_items=len(filtered),
        )

    # ------------------------------------------------------------------
    # GET /manage/users/invited  (stub)
    # PUT /manage/admin/users    (stub)
    # ------------------------------------------------------------------
    @router.get("/manage/users/invited")
    def list_invited_users(request: Request) -> list[dict]:
        _require_admin_role(request, store, app_settings)
        return []

    @router.put("/manage/admin/users")
    def invite_users(body: InviteRequest, request: Request) -> dict:
        _require_admin_role(request, store, app_settings)
        return {"invited": body.emails}

    # ------------------------------------------------------------------
    # POST /manage/admin/reset-test-data  (integration test mode only)
    # ------------------------------------------------------------------
    if integration_mode:

        @router.post("/manage/admin/reset-test-data")
        def reset_test_data() -> dict:
            # No auth required — only registered when INTEGRATION_TESTS_MODE=true.
            for user in store.list_users():
                store.delete_user(user.id)
            return {"status": "ok"}

    return router
