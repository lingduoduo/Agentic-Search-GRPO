"""FastAPI routes for managing web-search providers.

The admin surface is intentionally small and in-process. It mirrors the provider
management shape used by larger FastAPI apps without pulling in a database or
auth system, which keeps this repo useful as a compact search-agent playground.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, FastAPI, HTTPException, Response

from src.internal.core.tools.search import google_custom_search
from src.internal.core.tools.search import retrieval_search
from src.internal.core.tools.search import serpapi_search

from src.internal.schema.web_search_schema import WebContentProviderTestRequest
from src.internal.schema.web_search_schema import WebContentProviderUpsertRequest
from src.internal.schema.web_search_schema import WebContentProviderView
from src.internal.schema.web_search_schema import WebSearchProviderConfig
from src.internal.schema.web_search_schema import WebSearchProviderTestRequest
from src.internal.schema.web_search_schema import WebSearchProviderType
from src.internal.schema.web_search_schema import WebSearchProviderUpsertRequest
from src.internal.schema.web_search_schema import WebSearchProviderView
from src.internal.service.web_search_service import WebSearchProviderStore


def create_admin_router(
    store: WebSearchProviderStore | None = None,
) -> APIRouter:
    store = store or WebSearchProviderStore()
    router = APIRouter(prefix="/admin/web-search", tags=["web-search-admin"])

    @router.get("/search-providers", response_model=list[WebSearchProviderView])
    def list_search_providers() -> list[WebSearchProviderView]:
        return store.list_search_providers()

    @router.post("/search-providers", response_model=WebSearchProviderView)
    def upsert_search_provider(
        request: WebSearchProviderUpsertRequest,
    ) -> WebSearchProviderView:
        _validate_search_provider_config(
            request.provider_type, request.config, request.api_key
        )
        return store.upsert_search_provider(request)

    @router.delete(
        "/search-providers/{provider_id}",
        status_code=204,
        response_class=Response,
        response_model=None,
    )
    def delete_search_provider(provider_id: int) -> Response:
        store.delete_search_provider(provider_id)
        return Response(status_code=204)

    @router.post(
        "/search-providers/{provider_id}/activate",
        response_model=WebSearchProviderView,
    )
    def activate_search_provider(provider_id: int) -> WebSearchProviderView:
        return store.activate_search_provider(provider_id)

    @router.post("/search-providers/{provider_id}/deactivate")
    def deactivate_search_provider(provider_id: int) -> dict[str, str]:
        store.deactivate_search_provider(provider_id)
        return {"status": "ok"}

    @router.post("/search-providers/test")
    def test_search_provider(request: WebSearchProviderTestRequest) -> dict[str, str]:
        api_key = _resolve_search_api_key(store, request)
        _validate_search_provider_config(
            request.provider_type, request.config, api_key, for_test=True
        )
        if request.live:
            _run_async(_test_search_provider_live(request, api_key))
        return {"status": "ok"}

    @router.get("/content-providers", response_model=list[WebContentProviderView])
    def list_content_providers() -> list[WebContentProviderView]:
        return store.list_content_providers()

    @router.post("/content-providers", response_model=WebContentProviderView)
    def upsert_content_provider(
        request: WebContentProviderUpsertRequest,
    ) -> WebContentProviderView:
        return store.upsert_content_provider(request)

    @router.delete(
        "/content-providers/{provider_id}",
        status_code=204,
        response_class=Response,
        response_model=None,
    )
    def delete_content_provider(provider_id: int) -> Response:
        store.delete_content_provider(provider_id)
        return Response(status_code=204)

    @router.post(
        "/content-providers/{provider_id}/activate",
        response_model=WebContentProviderView,
    )
    def activate_content_provider(provider_id: int) -> WebContentProviderView:
        return store.activate_content_provider(provider_id)

    @router.post("/content-providers/reset-default")
    def reset_content_provider_default() -> dict[str, str]:
        store.reset_content_provider_default()
        return {"status": "ok"}

    @router.post("/content-providers/{provider_id}/deactivate")
    def deactivate_content_provider(provider_id: int) -> dict[str, str]:
        store.deactivate_content_provider(provider_id)
        return {"status": "ok"}

    @router.post("/content-providers/test")
    def test_content_provider(request: WebContentProviderTestRequest) -> dict[str, str]:
        _resolve_content_api_key(store, request)
        if request.live:
            from src.internal.core.tools.search import fetch_url

            body = _run_async(
                fetch_url(
                    request.url,
                    max_length=request.config.max_length,
                    timeout_seconds=request.config.timeout_seconds,
                )
            )
            if not body or body.startswith("[fetch error]"):
                raise HTTPException(
                    status_code=400,
                    detail="Content provider validation failed.",
                )
        return {"status": "ok"}

    return router


def create_app(store: WebSearchProviderStore | None = None) -> FastAPI:
    app = FastAPI(title="Web Search Admin Server")

    @app.get("/health")
    def healthcheck() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(create_admin_router(store))
    return app


def provider_requires_api_key(provider_type: WebSearchProviderType) -> bool:
    return provider_type in {
        WebSearchProviderType.GOOGLE,
        WebSearchProviderType.SERPAPI,
    }


def _validate_search_provider_config(
    provider_type: WebSearchProviderType,
    config: WebSearchProviderConfig,
    api_key: str | None,
    *,
    for_test: bool = False,
) -> None:
    if provider_requires_api_key(provider_type) and not api_key:
        raise HTTPException(
            status_code=400,
            detail="API key is required for this provider.",
        )
    if provider_type == WebSearchProviderType.RETRIEVAL and not config.search_url:
        raise HTTPException(
            status_code=400,
            detail="config.search_url is required for retrieval providers.",
        )
    if provider_type == WebSearchProviderType.GOOGLE and not config.cse_id:
        raise HTTPException(
            status_code=400,
            detail="config.cse_id is required for Google providers.",
        )
    if for_test and not config.page_size:
        raise HTTPException(status_code=400, detail="config.page_size is required.")


def _resolve_search_api_key(
    store: WebSearchProviderStore,
    request: WebSearchProviderTestRequest,
) -> str | None:
    if not request.use_stored_key:
        return request.api_key
    provider = store.get_search_provider_by_type(request.provider_type)
    if provider is None or not provider.api_key:
        raise HTTPException(
            status_code=400,
            detail="No stored API key found for this provider type.",
        )
    return provider.api_key


def _resolve_content_api_key(
    store: WebSearchProviderStore,
    request: WebContentProviderTestRequest,
) -> str | None:
    if not request.use_stored_key:
        return request.api_key
    provider = store.get_content_provider_by_type(request.provider_type)
    if provider is None or not provider.api_key:
        raise HTTPException(
            status_code=400,
            detail="No stored API key found for this provider type.",
        )
    return provider.api_key


async def _test_search_provider_live(
    request: WebSearchProviderTestRequest, api_key: str | None
) -> None:
    if request.provider_type == WebSearchProviderType.RETRIEVAL:
        assert request.config.search_url is not None
        pages = await retrieval_search(
            request.query,
            search_url=request.config.search_url,
            page_size=request.config.page_size,
            timeout_seconds=request.config.timeout_seconds,
        )
    elif request.provider_type == WebSearchProviderType.GOOGLE:
        pages = await google_custom_search(
            request.query,
            page_size=request.config.page_size,
            api_key=api_key,
            cse_id=request.config.cse_id,
            timeout_seconds=request.config.timeout_seconds,
        )
    else:
        pages = await serpapi_search(
            request.query,
            page_size=request.config.page_size,
            api_key=api_key,
            timeout_seconds=request.config.timeout_seconds,
        )
    if not pages or pages[0].error:
        raise HTTPException(
            status_code=400,
            detail=pages[0].error if pages else "Provider returned no results.",
        )


def _run_async(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    raise HTTPException(
        status_code=400,
        detail="Live provider tests cannot run from an active event loop.",
    )


admin_router = create_admin_router()
