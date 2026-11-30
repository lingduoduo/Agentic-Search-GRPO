"""FastAPI app wrapping RetrievalService.

Replaces retrieval_server.py in M3. During M1-M2 both run in parallel.
"""

from __future__ import annotations

import logging
import os
import time

from fastapi import Depends, FastAPI

from src.config import AppSettings, load_app_settings

from src.internal.core.retrievers.service import RetrievalService
from src.internal.middleware.auth_middleware import make_require_admin
from src.internal.schema.retrieval_schema import (
    RetrievalConfigPatch,
    SearchRequest,
    SearchResponse,
    _to_item,
)

logger = logging.getLogger(__name__)


def create_app(
    service: RetrievalService | None = None,
    app_settings: AppSettings | None = None,
) -> FastAPI:
    from src.internal.handler.retrieval_eval_handler import create_eval_router

    _service = service or RetrievalService.from_env()
    # Everything but /health and /search is operator surface: stats, config,
    # per-mode eval search, and optimizers that read files the caller names.
    require_admin = make_require_admin(app_settings or load_app_settings())
    admin = [Depends(require_admin)]
    _backend_name = os.environ.get("RETRIEVAL_BACKEND", "local")
    app = FastAPI(title="Retrieval Service", version="1.0")

    @app.middleware("http")
    async def add_api_version_header(request, call_next):
        response = await call_next(request)
        response.headers["Retrieval-API-Version"] = "1.0"
        return response

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "backend": _backend_name}

    @app.post("/search", response_model=SearchResponse)
    def search(request: SearchRequest) -> SearchResponse:
        t0 = time.monotonic()
        results, mode = _service.search(
            request.query, top_k=request.top_k, filters=request.filters
        )
        latency_ms = round((time.monotonic() - t0) * 1000, 1)
        logger.info(
            "retrieval query completed",
            extra={
                "retrieval_mode": mode,
                "latency_ms": latency_ms,
                "top_k": request.top_k,
            },
        )
        return SearchResponse(
            results=[_to_item(r) for r in results],
            retrieval_mode=mode,
            executed_queries=[request.query],
            latency_ms=latency_ms,
        )

    app.include_router(create_eval_router(_service, require_admin=require_admin))

    # Optimization admin endpoints
    from src.internal.handler.retrieval_optimize_handler import create_optimize_router

    app.include_router(create_optimize_router(require_admin=require_admin))

    @app.get("/api/admin/retrieval/stats", dependencies=admin)
    def retrieval_stats() -> dict:
        stats: dict = {
            "backend": _backend_name,
            "query_expansion_enabled": os.environ.get(
                "QUERY_EXPANSION_ENABLED", "false"
            ),
        }
        if hasattr(_service, "_result_cache") and _service._result_cache is not None:
            stats.update(_service._result_cache.stats())
        return stats

    @app.patch("/api/admin/retrieval/config", dependencies=admin)
    def patch_config(patch: RetrievalConfigPatch) -> dict:
        applied: list[str] = []
        if (
            patch.result_cache_ttl is not None
            and getattr(_service, "_result_cache", None) is not None
        ):
            _service._result_cache._ttl = patch.result_cache_ttl
            applied.append("result_cache_ttl")
        return {"applied": applied}

    return app
