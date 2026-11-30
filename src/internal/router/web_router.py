"""Attach every API router and exception handler of the web app."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import Depends, FastAPI

from src.config import AppSettings
from src.internal.core.rag import LLMClient
from src.internal.handler.admin_surface_handler import create_admin_surface_router
from src.internal.handler.analytics_handler import create_analytics_router
from src.internal.handler.billing_handler import create_billing_router
from src.internal.handler.chat_handler import create_chat_router
from src.internal.handler.datasets_handler import create_datasets_router
from src.internal.handler.enterprise_settings_handler import (
    create_enterprise_settings_routers,
)
from src.internal.handler.evals_handler import create_evals_router
from src.internal.handler.feature_hooks_handler import create_hooks_router
from src.internal.handler.license_handler import create_license_router
from src.internal.handler.oauth_handler import create_oauth_router
from src.internal.handler.query_handler import (
    basic_router as query_basic_router,
)
from src.internal.handler.query_history_handler import create_query_history_router
from src.internal.handler.reporting_handler import create_reporting_router
from src.internal.handler.scim_handler import create_scim_router
from src.internal.handler.scim_handler import register_scim_exception_handlers
from src.internal.handler.search_handler import create_search_router
from src.internal.handler.settings_handler import create_settings_router
from src.internal.handler.standard_answer_handler import create_manage_router
from src.internal.handler.tenants_handler import router as tenants_router
from src.internal.handler.token_rate_limits_handler import (
    create_token_rate_limits_router,
)
from src.internal.handler.tools_handler import create_tools_router
from src.internal.handler.user_group_handler import create_user_group_router
from src.internal.handler.users_handler import create_users_router
from src.internal.middleware.auth_middleware import make_require_admin
from src.internal.service.store_service import AgenticSearchStore


def _register_routers(
    app: FastAPI,
    db: AgenticSearchStore,
    settings: AppSettings,
    search_url: str,
    debug_panels: bool = False,
    llm: LLMClient | None = None,
    memory_require_auth: bool = False,
    memory_compression_direct: bool = False,
    memory_auto_curate: bool = False,
    memory_history_tokens: int | None = None,
    reload_retrieval: Callable[[], None] | None = None,
) -> None:
    """Attach all API routers and exception handlers to *app*."""

    # --- User auth ---
    app.include_router(create_users_router(db, settings))

    # --- Core search & chat ---
    app.include_router(
        create_chat_router(
            db,
            llm=llm,
            memory_compression=memory_compression_direct,
            memory_auto_curate=memory_auto_curate,
            memory_history_tokens=memory_history_tokens,
        )
    )
    app.include_router(create_search_router(db, search_url=search_url))

    from src.internal.handler.tool_handler import create_tool_router

    app.include_router(
        create_tool_router(
            db,
            search_url=search_url,
            resolved=settings,
            llm=llm,
            memory_compression=memory_compression_direct,
            memory_auto_curate=memory_auto_curate,
            memory_history_tokens=memory_history_tokens,
        )
    )
    app.include_router(query_basic_router)
    app.include_router(create_query_history_router(db, settings))

    app.include_router(create_tools_router(settings))
    app.include_router(create_datasets_router(settings, db, reload_retrieval))

    # --- Users & groups ---
    app.include_router(create_user_group_router(db, settings))
    app.include_router(tenants_router)

    # --- Admin: enterprise settings, evals, hooks ---
    ee_admin_router, ee_basic_router = create_enterprise_settings_routers(settings)
    app.include_router(ee_admin_router)
    app.include_router(ee_basic_router)
    app.include_router(create_evals_router(settings, search_url=search_url, db=db))
    app.include_router(create_hooks_router(db, settings))

    # --- Admin: license, billing ---
    app.include_router(create_license_router(settings))
    app.include_router(create_billing_router(settings))

    # --- Admin: rate limits, standard answers, reporting ---
    app.include_router(create_admin_surface_router(db, settings))
    app.include_router(create_token_rate_limits_router(db, settings))
    app.include_router(create_manage_router(db, settings))
    app.include_router(create_reporting_router(db, settings))

    # --- Admin: OAuth, settings, SCIM ---
    app.include_router(create_oauth_router(settings))
    app.include_router(create_settings_router(settings))
    app.include_router(create_scim_router(db, settings))
    register_scim_exception_handlers(app)

    # --- Analytics ---
    app.include_router(create_analytics_router(db, settings))

    # --- Retrieval feedback ---
    from src.internal.handler.retrieval_feedback_handler import create_feedback_router

    app.include_router(create_feedback_router(db))

    # --- Process telemetry (admin) ---
    from src.internal.handler.metrics_handler import create_metrics_router

    app.include_router(create_metrics_router(db, settings))

    # --- Memory ---
    from src.internal.handler.memory_handler import create_memory_router

    app.include_router(create_memory_router(db, llm, require_auth=memory_require_auth))

    # --- Dev console (gated; dev-only observability) ---
    if debug_panels:
        from src.internal.handler.debug_handler import create_debug_router

        app.include_router(
            create_debug_router(search_url=search_url, llm=llm, db=db),
            dependencies=[Depends(make_require_admin(settings))],
        )
