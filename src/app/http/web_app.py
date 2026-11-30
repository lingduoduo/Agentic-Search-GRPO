"""FastAPI app for a browser-based search and agent experience."""

from __future__ import annotations

import asyncio
import logging
import os
import secrets as _secrets
import uuid as _uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.routing import APIRoute
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

from src.internal.service.sse_service import sse_frame
from src.internal.service.sse_service import sse_response
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from pydantic import ValidationError

from src.internal.service.auth import AuthenticatedUser
from src.internal.middleware.auth_middleware import (
    caller_may_use_session,
    require_loopback_client,
)
from src.config import AppSettings
from src.config import get_env_int
from src.config import load_app_settings
from src.internal.core.language_model.interfaces import LLMConfig
from src.internal.core.language_model.providers import OpenAICompatibleLLM
from src.pkg.utils.embedding_gate import (
    follow_up_cos_min,
    gate_embedder,
    make_cosine_fn,
)
from src.internal.core.agent.core.base import OnTurnCallback
from src.internal.core.agent.core.control_flow_trace import (
    ControlFlowEvent,
    EventSink,
)
from src.internal.core.rag import LLMClient
from src.internal.core.rag import answer_with_retrieval
from src.internal.core.rag.models import AnswerGenerationResult
from src.internal.core.rag.models import ContextDocument
from src.internal.core.rag.models import ModelUnavailableError
from src.internal.core.rag.models import SearchFilters
from src.internal.service.access.capabilities import resolve_capabilities
from src.internal.service.store_service import AgenticSearchStore
from src.internal.service.hooks import HookPoint
from src.internal.service.hooks import HookRegistry
from src.internal.service.hooks import HookSoftFailed
from src.internal.service.hooks import execute_hook
from src.internal.task.hook_lifecycle_task import (
    LifecycleHooks,
    ToolCallContext,
    TurnContext,
)
from src.internal.core.memory.lifecycle import register_memory_hooks
from src.internal.core.memory.service import maybe_build_encoder
from src.internal.core.rag.session.context import resolve_follow_up
from src.internal.extension.observability import request_capture_extension as _capture
from src.internal.router.route_auth_check import PUBLIC_ENDPOINT_SPECS
from src.internal.router.route_auth_check import check_router_auth
from src.internal.middleware.latency_logging import (
    add_latency_logging_middleware,
)
from src.internal.middleware.license_enforcement import (
    add_license_enforcement_middleware,
)
from src.internal.middleware.tenant_tracking import (
    add_api_server_tenant_id_middleware,
)
from src.internal.middleware.tier_gate import add_tier_gate_middleware
from src.internal.service.seeding_service import seed_db
from src.internal.core.tools.knowledge_base import seed_tools, tool_knowledge_base
from src.internal.core.tools.registry import tool_registry
from src.internal.extension.redis.redis_pool import WS_TOKEN_TTL_SECONDS
from src.internal.extension.redis.redis_pool import WsTokenRateLimitExceeded
from src.internal.extension.redis.redis_pool import store_ws_token
from src.internal.task.run_driver_task import AgentRunDriver
from src.internal.handler.ws_handler import WS_CLOSE_UNAUTHENTICATED
from src.internal.handler.ws_handler import RunHandle
from src.internal.handler.ws_handler import authenticate_ws
from src.internal.handler.ws_handler import WsSession
from src.internal.handler.ws_handler import serve
from src.internal.service.tool_approval_service import (
    ApprovalConflict,
    ApprovalExpired,
    ApprovalForbidden,
    ApprovalNotFound,
    ToolApprovalBroker,
    ToolEscalationBroker,
)
from src.internal.handler.users_handler import _require_auth
from src.internal.service.auth.user_resolution import resolve_active_user
from src.internal.core.tools.search import (
    DOMAIN_CATEGORIES,
    DOMAIN_REGISTRY,
    normalize_search_domain,
    normalize_search_domains,
    resolve_auto_domains,
)

from src.app.http.web_static_assets import APP_CSS
from src.app.http.web_static_assets import APP_HTML
from src.app.http.web_static_assets import APP_JS
from src.internal.core.routing.intent import RouteStrategy
from src.internal.service.tool_agent_service import (
    NO_LOCAL_MODEL_MESSAGE,
    _run_tool_agent,
)
from src.internal.extension.cache.interface import get_cache_backend
from src.internal.extension.cache.serving import (
    configure_serving_cache,
    reset_serving_cache,
)
from src.internal.core.memory.working import (
    DEFAULT_HISTORY_TOKENS,
    MAX_HISTORY_MESSAGES,
    load_working_memory,
    schedule_compression,
)
from src.internal.extension.observability import stage_metrics as _stage_metrics
from src.internal.extension.observability.stage_metrics import STAGE_LATENCY
from src.internal.extension.observability.prometheus import observe_readiness
from src.internal.extension.observability.prometheus import observe_stages
from src.internal.extension.observability.prometheus import render_latest
from src.internal.service.readiness_service import _check_retrieval, check_readiness
from src.internal.router.web_router import _register_routers
from src.internal.schema.web_schema import (
    AgentExperienceRequest,
    AgentExperienceResponse,
    ChatMessageView,
    ChatSessionView,
    ControlFlowEventView,
    QueryProcessingHookResponse,
    SessionCreateRequest,
    SourceDocumentView,
    ToolApprovalDecisionRequest,
    ToolApprovalDecisionResponse,
    ToolEscalationDecisionRequest,
    ToolEscalationDecisionResponse,
    WsTokenResponse,
)
from src.internal.service.tool_approval_service import (
    _request_tool_approval,
    _request_tool_escalation,
)
from src.internal.service.web_search_flow_service import (
    _auto_search_pipeline,
    _document_with_metadata,
    _domain_list,
    _enforce_access,
    _filters_payload,
    _ranking_metadata,
    _run_agentic_rag,
    _run_auto_routed,
    _run_direct_search,
    _run_hybrid_search,
    _run_search_agent,
    _search_only_answer,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchExperienceSettings:
    """Runtime settings for the browser search app."""

    search_url: str = "http://localhost:8001/retrieve"
    top_k: int = 5
    db_path: str | Path = ":memory:"
    browser_search_url: str | None = None
    rerank_url: str | None = None
    # When False (default), the retrieval URL is resolved server-side and any
    # client-supplied search_url is ignored — this closes the SSRF hole where a
    # client could point the backend at an arbitrary URL. Enable only for local
    # dev/debugging via AGENTIC_SEARCH_ALLOW_CLIENT_RETRIEVAL_URL=true.
    allow_client_search_url: bool = False
    # Dev-only observability console. Off by default; never enable in prod.
    debug_panels: bool = False
    # Refuse anonymous /api/memory callers instead of pooling them into the
    # shared default_user bucket. Off by default: the CLI is documented as
    # working unauthenticated for local research use.
    memory_require_auth: bool = False
    # Summarize turns that fall off the history tail into a system message the
    # next turn sees, using the configured LLM client; inert without one.
    # AGENTIC_SEARCH_MEMORY_COMPRESSION unset: on for /api/agent only, which
    # already sends history to that llm; truthy: every surface; else: off.
    memory_compression: bool = True
    # The same for /chat and /tool, which answer with the local model: on,
    # their older turns reach the remote llm, so it needs the explicit flag.
    memory_compression_direct: bool = False
    # Estimated-token budget of the history tail every surface sends.
    memory_history_tokens: int = DEFAULT_HISTORY_TOKENS
    # On each compression event, also curate the summarized turns into the
    # signed-in user's long-term memories. Off by default; inert unless
    # compression is on for that surface; anonymous sessions are never curated.
    memory_auto_curate: bool = False
    # Resolve follow-up turns into standalone retrieval queries (the answer
    # prompt still gets the raw message). Off by default until the multi-turn
    # eval's success criteria hold.
    follow_up_resolution: bool = False
    # Seconds a retrieval row, web-provider page or rerank score stays in the
    # process-local serving cache. 0 disables it. The lifespan configures it.
    search_cache_ttl: int = 300
    # Seconds past that TTL an expired entry answers a failed live call.
    search_cache_stale: int = 3600
    # Mount the unauthenticated Prometheus GET /metrics. Recording is always on;
    # this only controls exposure. Restrict the route at the network layer.
    metrics_enabled: bool = False

    @classmethod
    def from_app_settings(
        cls,
        settings: AppSettings | None = None,
    ) -> "SearchExperienceSettings":
        import os

        def _flag(name: str) -> bool:
            return os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}

        app_settings = settings or load_app_settings()
        compression_set = bool(
            os.environ.get("AGENTIC_SEARCH_MEMORY_COMPRESSION", "").strip()
        )
        history_tokens = get_env_int(
            os.environ, "AGENTIC_SEARCH_MEMORY_HISTORY_TOKENS", DEFAULT_HISTORY_TOKENS
        )
        if history_tokens <= 0:
            raise ValueError(
                "AGENTIC_SEARCH_MEMORY_HISTORY_TOKENS must be a positive integer."
            )
        return cls(
            search_url=app_settings.services.retrieval_url,
            rerank_url=app_settings.services.rerank_url,
            browser_search_url=app_settings.services.browser_search_url,
            top_k=app_settings.services.web_top_k,
            db_path=app_settings.services.web_db_path,
            allow_client_search_url=_flag("AGENTIC_SEARCH_ALLOW_CLIENT_RETRIEVAL_URL"),
            debug_panels=_flag("AGENTIC_SEARCH_DEBUG_PANELS"),
            memory_require_auth=_flag("AGENTIC_SEARCH_MEMORY_REQUIRE_AUTH"),
            memory_compression=(
                not compression_set or _flag("AGENTIC_SEARCH_MEMORY_COMPRESSION")
            ),
            memory_compression_direct=_flag("AGENTIC_SEARCH_MEMORY_COMPRESSION"),
            memory_history_tokens=history_tokens,
            memory_auto_curate=_flag("AGENTIC_SEARCH_MEMORY_AUTO_CURATE"),
            follow_up_resolution=_flag("AGENTIC_SEARCH_FOLLOW_UP_RESOLUTION"),
            search_cache_ttl=app_settings.services.search_cache_ttl_seconds,
            search_cache_stale=app_settings.services.search_cache_stale_seconds,
            metrics_enabled=_flag("AGENTIC_SEARCH_METRICS_ENABLED"),
        )


def _control_flow_event_view(event: ControlFlowEvent) -> ControlFlowEventView:
    return ControlFlowEventView(**event.to_dict())


class _SwappableRetriever:
    """Forwards to ``engine``, which a rebuild replaces in one assignment."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine

    def __getattr__(self, name: str) -> Any:
        return getattr(self.engine, name)


def _finalize_response(
    db,
    session_id: str,
    *,
    query: str,
    answer: str,
    citations: list,
    documents: list,
    intent: str,
    hook_metadata: dict,
    extra: dict,
    mode: str,
    domains: list[str] | None = None,
    auto_domains: dict | None = None,
) -> "AgentExperienceResponse":
    """Persist the assistant turn and build the response. Single response tail.

    ``extra`` carries loop-specific data on the canonical tuple. ``tool_calls``
    and ``control_flow_trace`` are response fields (not metadata); everything else
    in ``extra`` is merged into the persisted metadata and the response's
    ``hook_metadata``. The private ``_assistant_fallback`` key is dropped.
    """
    extra = dict(extra)
    extra.pop("_assistant_fallback", None)
    tool_calls = extra.pop("tool_calls", [])
    clarification = extra.pop("clarification", None)
    raw_trace = extra.pop("control_flow_trace", None)
    trace_views = (
        [_control_flow_event_view(event) for event in raw_trace] if raw_trace else []
    )
    pipeline_stages = _capture.pipeline_stage_summary(
        query,
        citations=citations,
        documents=documents,
        metadata=extra,
    )
    metadata = {
        "citations": citations,
        "document_ids": [d.id for d in documents],
        "hooks": hook_metadata,
        "mode": mode,
        "intent": intent,
        "pipeline_stages": pipeline_stages,
        **extra,
    }
    if trace_views:
        metadata["control_flow_trace"] = [view.model_dump() for view in trace_views]
    stage_metrics = _stage_metrics.current()
    if stage_metrics is not None:
        # Retrieval time/docs and generation time/tokens for this turn, kept
        # apart so a slow or bad turn can be attributed to one side.
        metadata["stage_metrics"] = stage_metrics.snapshot()
    _capture.record_pipeline_stages(pipeline_stages)
    _capture.record_stage(
        "final",
        "answer",
        {
            "answer": answer,
            "citations": citations,
            "documents": [d.id for d in documents],
            "intent": intent,
            "route": extra.get("route"),
            "route_degraded": extra.get("route_degraded"),
        },
    )
    db.add_chat_message(session_id, role="assistant", content=answer, metadata=metadata)
    messages = [
        ChatMessageView(role=m.role, content=m.content, metadata=m.metadata)
        for m in db.list_chat_messages(session_id)
    ]
    return AgentExperienceResponse(
        session_id=session_id,
        answer=answer,
        citations=citations,
        documents=[_document_view(d) for d in documents],
        messages=messages,
        hook_metadata={**hook_metadata, **extra},
        intent=intent,
        clarification=clarification,
        tool_calls=tool_calls,
        control_flow_trace=trace_views,
        domains=domains,
        auto_domains=auto_domains,
    )


def _dispatch_failure(exc: Exception) -> HTTPException:
    """The 502 an agent dispatch failure becomes, carrying its message."""
    logger.exception("Agent dispatch error: %s", exc)
    detail = str(exc) if str(exc).strip() else "Unexpected error during agent dispatch"
    return HTTPException(status_code=502, detail=detail)


def _cors_origins() -> list[str]:
    """Origins allowed to call this API cross-origin with the session cookie."""
    raw = os.environ.get("AGENTIC_SEARCH_CORS_ORIGINS", "")
    origins = [
        origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()
    ]
    if "*" in origins:
        # With credentials, Starlette would echo any caller's origin back.
        raise ValueError("AGENTIC_SEARCH_CORS_ORIGINS must list origins, not '*'")
    return origins


def create_web_app(
    settings: SearchExperienceSettings | None = None,
    *,
    app_settings: AppSettings | None = None,
    store: AgenticSearchStore | None = None,
    llm: LLMClient | None = None,
    hook_registry: HookRegistry | None = None,
) -> FastAPI:
    """Create the user-facing web app.

    The app serves a dependency-free HTML/JS interface and a small JSON API that
    runs the repo's retrieval-grounded answer pipeline. Chat state is persisted
    through `AgenticSearchStore`, which defaults to an in-memory SQLite DB.
    """
    load_dotenv()
    resolved = app_settings or load_app_settings()
    if resolved.auth.dev_admin_bypass:
        logger.warning(
            "ADMIN AUTH BYPASSED via AGENTIC_SEARCH_DEV_ADMIN — every admin "
            "endpoint accepts unauthenticated requests. Dev only; never set "
            "this in production."
        )
    settings = settings or SearchExperienceSettings.from_app_settings(resolved)
    owns_store = store is None
    db = store or AgenticSearchStore(settings.db_path)
    if llm is None:
        import os

        api_key = resolved.llm.api_key or os.environ.get("OPENAI_API_KEY")
        if api_key:
            llm = OpenAICompatibleLLM(
                LLMConfig(
                    model_provider=resolved.llm.model_provider,
                    model_name=resolved.llm.model_name,
                    api_key=api_key,
                    api_base=resolved.llm.api_base,
                    max_input_tokens=resolved.llm.max_input_tokens,
                )
            )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # Fail before seeding, background discovery, or loading a model.
        check_router_auth(_app, PUBLIC_ENDPOINT_SPECS)
        seed_db(db)
        seed_tools(
            tool_registry,
            tools=tool_knowledge_base(
                search_url=resolved.services.retrieval_url, llm=llm
            ),
        )
        # Pull tools in from configured MCP servers. Off unless
        # AGENTIC_SEARCH_MCP_SERVERS is set; unreachable servers are skipped.
        #
        # Deliberately a background task rather than an await: our own MCP server
        # authenticates by calling back into this process's /me, which does not
        # accept connections until lifespan startup finishes. Awaiting here would
        # make discovery fail against exactly the server we ship.
        from src.internal.core.tools.mcp_client import (
            parse_mcp_servers,
            register_mcp_tools,
        )

        mcp_specs = parse_mcp_servers(
            resolved.mcp_servers,
            token=resolved.mcp_token,
            agent_exclude=resolved.mcp_agent_exclude,
        )
        _app.state.mcp_discovery_task = (
            asyncio.create_task(register_mcp_tools(tool_registry, mcp_specs))
            if mcp_specs
            else None
        )
        _app.state.search_agent_manager = None
        _app.state.search_agent_tokenizer = None
        # One encoder per process for relevance-aware memory recall. None
        # unless AGENTIC_SEARCH_MEMORY_SEMANTIC is set; the lexical fallback
        # needs nothing. Never built per request.
        _app.state.memory_encoder = maybe_build_encoder()
        if resolved.search_agent_server_url:
            try:
                from transformers import AutoTokenizer
                from src.internal.core.language_model.serving import (
                    build_server_manager,
                )

                model = resolved.search_agent_model or "Qwen/Qwen2.5-1.5B-Instruct"
                tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
                if tokenizer.pad_token_id is None:
                    tokenizer.pad_token_id = tokenizer.eos_token_id
                manager = build_server_manager(
                    tokenizer,
                    server_url=resolved.search_agent_server_url,
                    model=model,
                )
                _app.state.search_agent_tokenizer = tokenizer
                _app.state.search_agent_manager = manager
                logger.info(
                    "search_agent: connected to OpenAI-compatible server at %s (model %s)",
                    resolved.search_agent_server_url,
                    model,
                )
            except Exception:
                logger.exception(
                    "search_agent: failed to init OpenAI server manager — mode will return 400"
                )
        elif resolved.search_agent_model:
            try:
                from transformers import AutoTokenizer
                from src.internal.core.language_model.serving import (
                    build_server_manager,
                )

                tokenizer = AutoTokenizer.from_pretrained(
                    resolved.search_agent_model,
                    trust_remote_code=True,
                    local_files_only=True,
                )
                if tokenizer.pad_token_id is None:
                    tokenizer.pad_token_id = tokenizer.eos_token_id
                manager = build_server_manager(
                    tokenizer,
                    model=resolved.search_agent_model,
                    device=resolved.search_agent_device,
                    allow_unsafe_mps=True,
                    local_files_only=True,
                    generation_timeout_seconds=resolved.generation_timeout_seconds,
                )
                _app.state.search_agent_tokenizer = tokenizer
                _app.state.search_agent_manager = manager
                logger.info(
                    "search_agent: loaded %s on %s",
                    resolved.search_agent_model,
                    resolved.search_agent_device,
                )
            except Exception:
                logger.exception(
                    "search_agent: failed to load model — mode will return 400"
                )
        try:
            gate_embedder()  # warm the direct-gate e5 model (no-op when SEMANTIC=0)
        except Exception:
            logger.exception("direct-gate: embedder warmup failed")
        # Process-local cache behind SearchClient.retrieve, the web providers in
        # search_tool, and RerankHTTPRankingStage. Owned here so nothing is
        # cached in a process that never started the web app.
        configure_serving_cache(
            settings.search_cache_ttl, stale_seconds=settings.search_cache_stale
        )
        try:
            yield
        finally:
            reset_serving_cache()
            if owns_store:
                db.close()

    app = FastAPI(title="Agentic Search Web", lifespan=lifespan)
    app.state.auth_store = db
    lifecycle_hooks = LifecycleHooks()
    register_memory_hooks(lifecycle_hooks, settings)
    app.state.lifecycle_hooks = lifecycle_hooks
    app.state.tool_approval_broker = ToolApprovalBroker(
        resolved.tool_approval_timeout_seconds
    )
    app.state.tool_escalation_broker = ToolEscalationBroker(
        resolved.timeouts.tool_loop.escalation_timeout_seconds
    )
    import os as _os
    from src.internal.extension.observability.request_capture_store_extension import (
        RequestCaptureStore,
    )

    app.state.request_captures = RequestCaptureStore(
        max_size=int(_os.environ.get("AGENTIC_SEARCH_REQUEST_CAPTURE_MAX", "20"))
    )
    add_api_server_tenant_id_middleware(app, resolved)
    add_license_enforcement_middleware(app, resolved)
    add_tier_gate_middleware(app, resolved)
    # Cheap enough to run everywhere: one monotonic pair and a bounded deque
    # append per request. /api/debug/latency reads what it records.
    add_latency_logging_middleware(app, logging.LoggerAdapter(logger, {}))
    # The bundled UI calls the backend same-origin (the Vite dev server and nginx
    # proxy it), so CORS stays off unless a frontend on another origin is listed.
    # Added last so it is outermost: preflights and gate rejections carry headers.
    cors_origins = _cors_origins()
    if cors_origins:
        logger.info("CORS origins: %s", cors_origins)
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    if resolved.services.embedded_retrieval:
        # A static corpus needs no process of its own: serve the demo TF-IDF
        # server's routes in-process. load_app_settings already points
        # retrieval_url here unless AGENTIC_SEARCH_RETRIEVAL_URL overrides it.
        # Imported lazily so the default path does not load scikit-learn.
        from src.internal.service.corpus_registry_service import (
            resolve_corpus_docs,
        )
        from src.internal.core.retrievers.tfidf import TfidfRetriever
        from src.app.http.retrieval_demo import (
            create_app as create_retrieval_app,
        )

        embedded_spec = resolved.services.embedded_retrieval

        def build_retriever() -> TfidfRetriever:
            return TfidfRetriever.from_docs(resolve_corpus_docs(embedded_spec))

        # The routes hold this proxy, so a dataset change can swap in a rebuilt
        # index (see reload_retrieval) without remounting them.
        retriever = _SwappableRetriever(build_retriever())

        def reload_retrieval() -> None:
            retriever.engine = build_retriever()
            logger.info("Rebuilt in-process retrieval (corpus: %s)", embedded_spec)

        # Only its API routes (/retrieve, /health), not its /docs pages, and
        # only for same-host callers, as the standalone server binds 127.0.0.1.
        retrieval_routes = APIRouter()
        retrieval_routes.routes.extend(
            route
            for route in create_retrieval_app(retriever).routes
            if isinstance(route, APIRoute)
        )
        app.include_router(
            retrieval_routes,
            prefix="/retrieval",
            dependencies=[Depends(require_loopback_client)],
        )
        logger.info(
            "Serving retrieval in-process at %s (corpus: %s)",
            resolved.services.retrieval_url,
            resolved.services.embedded_retrieval,
        )

    else:
        reload_retrieval = None

    _register_routers(
        app,
        db,
        resolved,
        search_url=settings.search_url,
        debug_panels=settings.debug_panels,
        llm=llm,
        memory_require_auth=settings.memory_require_auth,
        memory_compression_direct=settings.memory_compression_direct,
        memory_auto_curate=settings.memory_auto_curate,
        memory_history_tokens=settings.memory_history_tokens,
        reload_retrieval=reload_retrieval,
    )

    frontend_dist = _frontend_dist_path()

    @app.get("/health")
    def healthcheck() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    async def readiness_probe() -> JSONResponse:
        ready, checks = await check_readiness(db, settings.search_url)
        observe_readiness(ready, {name: check["ok"] for name, check in checks.items()})
        return JSONResponse(
            {"status": "ready" if ready else "not_ready", "checks": checks},
            status_code=200 if ready else 503,
        )

    if settings.metrics_enabled:

        @app.get("/metrics")
        def metrics() -> Response:
            body, content_type = render_latest()
            return Response(body, media_type=content_type)

    def _app_shell() -> str:
        if frontend_dist:
            return (frontend_dist / "index.html").read_text(encoding="utf-8")
        return APP_HTML

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _app_shell()

    # The frontend routes these client-side. They are listed explicitly rather
    # than served from a catch-all so a mistyped API path stays a 404 instead of
    # silently returning HTML. Keep in sync with ROUTES in src/router.tsx of the
    # frontend repository (Agentic-Search-UI).
    @app.get("/assist", response_class=HTMLResponse)
    @app.get("/search", response_class=HTMLResponse)
    @app.get("/chat", response_class=HTMLResponse)
    @app.get("/tools", response_class=HTMLResponse)
    @app.get("/home", response_class=HTMLResponse)
    # GET is the sign-in page; POST /auth/login (users router) signs in.
    @app.get("/auth/login", response_class=HTMLResponse)
    @app.get("/account", response_class=HTMLResponse)
    @app.get("/admin", response_class=HTMLResponse)
    @app.get("/space/apps", response_class=HTMLResponse)
    @app.get("/space/apps/{app_id}", response_class=HTMLResponse)
    @app.get("/space/sources", response_class=HTMLResponse)
    @app.get("/space/tools", response_class=HTMLResponse)
    @app.get("/space/datasets", response_class=HTMLResponse)
    @app.get("/space/datasets/{name}", response_class=HTMLResponse)
    def spa_page() -> str:
        return _app_shell()

    @app.get("/assets/app.css")
    def stylesheet() -> Response:
        return Response(APP_CSS, media_type="text/css")

    @app.get("/assets/app.js")
    def javascript() -> Response:
        return Response(APP_JS, media_type="application/javascript")

    if frontend_dist:
        app.mount(
            "/assets",
            StaticFiles(directory=frontend_dist / "assets"),
            name="frontend-assets",
        )

    @app.post("/api/sessions")
    def create_session(
        request: SessionCreateRequest, http_request: Request
    ) -> ChatSessionView:
        caller = _optional_user_from_request(http_request, db)
        session = db.create_chat_session(
            user_id=caller.id if caller else None,
            title=request.title or "Search session",
            metadata={"source": "web"},
        )
        return ChatSessionView(
            id=session.id,
            title=session.title,
            user_id=session.user_id,
            messages=[],
        )

    @app.get("/api/search-domains")
    def list_search_domains() -> dict[str, list[dict[str, str | list[str]]]]:
        """Expose the taxonomy so the UI has one source for names, order and grouping."""
        return {
            "domains": [
                {
                    "name": name,
                    "description": entry.description,
                    "typical_sources": list(entry.typical_sources),
                    "source_sites": list(entry.source_sites),
                    "category": entry.category,
                    # Seeded public-data tools that answer inside this category.
                    "tools": [c.tool_name for c in entry.capabilities if c.tool_name],
                }
                for name, entry in DOMAIN_REGISTRY.items()
            ],
            "categories": [
                {"category": key, "name": name}
                for key, name in DOMAIN_CATEGORIES.items()
            ],
        }

    @app.get("/api/retrieval/status")
    async def retrieval_status(http_request: Request) -> dict[str, object]:
        """Which retrieval server answers queries, and whether it is reachable.

        Only scheme, host and port: the configured URL may carry credentials.
        """
        _require_auth(http_request, db)
        parts = urlsplit(settings.search_url)
        port = f":{parts.port}" if parts.port else ""
        check = await _check_retrieval(settings.search_url)
        return {
            "url": f"{parts.scheme}://{parts.hostname}{port}",
            "embedded": bool(resolved.services.embedded_retrieval),
            "ok": check["ok"],
        }

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str, http_request: Request) -> ChatSessionView:
        session = db.get_chat_session(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Session not found")
        if not caller_may_use_session(
            session, _optional_user_from_request(http_request, db)
        ):
            # 404 rather than 403: a 403 confirms the id exists, which is the
            # one bit an id-guessing caller does not already have.
            raise HTTPException(status_code=404, detail="Session not found")
        return ChatSessionView(
            id=session.id,
            title=session.title,
            user_id=session.user_id,
            messages=[
                ChatMessageView(
                    role=message.role,
                    content=message.content,
                    metadata=message.metadata,
                )
                for message in db.list_chat_messages(session.id)
            ],
        )

    async def _run_agent_impl(
        request: AgentExperienceRequest,
        http_request: Request,
        *,
        request_id: str,
        on_turn: "OnTurnCallback | None" = None,
        on_trace: EventSink | None = None,
        on_approval=None,
        on_escalation=None,
        on_token=None,
        on_claim=None,
        caller: "AuthenticatedUser | None" = None,
    ) -> AgentExperienceResponse:
        query = request.query.strip()
        if not query:
            raise HTTPException(status_code=422, detail="query is required")
        auto_info = None
        try:
            # Before any provider call, per the taxonomy and multi-category specs.
            if request.domains is not None:
                if normalize_search_domain(request.domain) != "web":
                    raise ValueError("send either domain or domains, not both")
                _reject_auto_for_mode(request.domains, request.mode)
                requested, auto_info = await resolve_auto_domains(
                    query, request.domains
                )
                selected = normalize_search_domains(requested)
                domain = selected[0] if len(selected) == 1 else tuple(selected)
            else:
                domain = normalize_search_domain(request.domain)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _reject_domain_for_mode(domain, request.mode)
        if auto_info is not None:
            # An auto pick is echoed even when it is a single category.
            echoed_domains = list(selected)
        else:
            echoed_domains = list(domain) if isinstance(domain, tuple) else None
        hook_metadata: dict[str, object] = {}

        # `caller` is supplied by transports that do not authenticate from
        # request headers -- the WebSocket channel authenticates from a
        # single-use token, so there is nothing on the socket to resolve.
        auth_user = caller or _optional_user_from_request(http_request, db)
        # Resolved before the QUERY_PROCESSING hook on purpose: the hook payload
        # needs user_id, which comes from capabilities. Memory is not loaded
        # here: it is recalled later through the before_turn lifecycle hook,
        # once the query is rewritten and the session exists, so recall sees
        # the rewritten query.
        capabilities = await asyncio.to_thread(
            resolve_capabilities, auth_user, db, include_memory=False
        )
        # Attribution and entitlement both come from the authenticated caller.
        user_id = capabilities.user_id
        hook_result = execute_hook(
            hook_point=HookPoint.QUERY_PROCESSING,
            payload={"query": query, "user_id": user_id},
            response_type=QueryProcessingHookResponse,
            registry=hook_registry,
        )
        if isinstance(hook_result, QueryProcessingHookResponse):
            if hook_result.query and hook_result.query.strip():
                query = hook_result.query.strip()
            hook_metadata = hook_result.metadata
        elif isinstance(hook_result, HookSoftFailed):
            hook_metadata = {"query_processing_hook_error": hook_result.error_message}

        mode_str = request.mode.strip().lower() if request.mode else None
        normalized_mode = _normalize_agent_mode(mode_str) if mode_str else None
        forced_route = _normalize_route(request.route) if request.route else None

        session_request = _copy_agent_request(request, user_id=user_id)
        session_id = _ensure_session(db, session_request, auth_user)
        # Memory-augmented generation: a signed-in caller's stored memories are
        # injected because they are signed in. Anonymous callers have none.
        turn_ctx = TurnContext(
            user_id=user_id,
            session_id=session_id,
            query=query,
            store=db,
            llm=llm,
            encoder=getattr(http_request.app.state, "memory_encoder", None),
        )
        user_memory = (await lifecycle_hooks.before_turn(turn_ctx)) or None

        def _finalize_tracked(*args, **kwargs):
            response = _finalize_response(*args, **kwargs)
            turn_ctx.answer = kwargs.get("answer")
            turn_ctx.route = (kwargs.get("extra") or {}).get("route")
            return response

        async def _after_tool_call(tool_name, arguments, response_text):
            await lifecycle_hooks.after_tool_call(
                ToolCallContext(
                    tool_name=tool_name,
                    arguments=arguments,
                    result_summary=response_text,
                    user_id=turn_ctx.user_id,
                    session_id=turn_ctx.session_id,
                )
            )

        # Signed-in callers only: the search_memory tool is bound to this one
        # user for this one request.
        tool_agent_kwargs = {
            "memory_store": db if user_id is not None else None,
            "memory_user_id": user_id,
            "memory_encoder": getattr(http_request.app.state, "memory_encoder", None),
            "on_tool_call": _after_tool_call,
        }
        working = load_working_memory(
            db,
            session_id,
            keep_last=MAX_HISTORY_MESSAGES,
            token_budget=settings.memory_history_tokens,
            cache=get_cache_backend() if settings.memory_compression else None,
        )
        history = working.messages
        # Resolved once, for retrieval only: routing and the answer prompt keep
        # the message as typed.
        follow_up_meta: dict = {}
        retrieval_query: str | None = None
        if settings.follow_up_resolution:
            resolution = await asyncio.to_thread(
                resolve_follow_up,
                query,
                history,
                cosine=make_cosine_fn(gate_embedder()),
                tau=follow_up_cos_min(),
            )
            retrieval_query = resolution.query
            follow_up_meta = {
                "follow_up": {
                    "continuation": resolution.continuation,
                    "reason": resolution.reason,
                    "query": resolution.query,
                }
            }
        db.add_chat_message(session_id, role="user", content=query)

        # Resolve the retrieval URL server-side. A client-supplied search_url is
        # honored only when explicitly allowed (dev/debug); otherwise it is
        # ignored so the backend, not the browser, decides what it will fetch.
        search_url = (
            request.search_url
            if settings.allow_client_search_url and request.search_url
            else settings.search_url
        )
        top_k = request.top_k or settings.top_k
        # Always filtered: anonymous means ["public"], not "unfiltered".
        filters = SearchFilters(access_acl=capabilities.access_acl)

        manager = getattr(http_request.app.state, "search_agent_manager", None)
        tokenizer = getattr(http_request.app.state, "search_agent_tokenizer", None)

        capture_on = (
            getattr(http_request.app.state, "request_captures", None) is not None
        )
        capture_token = (
            _capture.start_capture(request_id, query)
            if capture_on and settings.debug_panels
            else None
        )
        # Always on, unlike the capture: the retrieval/generation split every
        # path's choke points write into, persisted with the turn and rolled
        # into the per-stage window /api/admin/metrics reads.
        stage_token = _stage_metrics.start_request()

        try:
            try:
                if normalized_mode is None:
                    # Auto-routing path
                    (
                        answer,
                        citations,
                        documents,
                        intent,
                        extra,
                    ) = await _run_auto_routed(
                        query,
                        app_settings=resolved,
                        llm=llm,
                        manager=manager,
                        tokenizer=tokenizer,
                        search_url=search_url,
                        browser_search_url=settings.browser_search_url,
                        rerank_url=settings.rerank_url,
                        top_k=top_k,
                        filters=filters,
                        history=history,
                        resolved=resolved,
                        source_provider=_normalize_source_provider(
                            request.source_provider
                        ),
                        domain=domain,
                        on_turn=on_turn,
                        on_approval=on_approval,
                        on_escalation=on_escalation,
                        on_claim=on_claim,
                        user_memory=user_memory,
                        user_present=capabilities.user_present,
                        forced_route=forced_route,
                        retrieval_query=retrieval_query,
                        tool_agent_kwargs=tool_agent_kwargs,
                    )
                    extra.update(follow_up_meta)
                    _cap = _capture.active()
                    if _cap is not None:
                        _cap.route = extra.get("route")
                        _cap.route_degraded = extra.get("route_degraded")
                    return _finalize_tracked(
                        db,
                        session_id,
                        query=query,
                        answer=answer,
                        citations=citations,
                        documents=documents,
                        intent=intent,
                        hook_metadata=hook_metadata,
                        extra=extra,
                        mode="auto",
                        domains=echoed_domains,
                        auto_domains=auto_info,
                    )

                # Explicit mode — pin the dispatch, then share the runners + tail.
                mode = normalized_mode

                if mode == "search_tool":
                    source_provider = _normalize_source_provider(
                        request.source_provider
                    )
                    documents = await _run_direct_search(
                        query,
                        source_provider=source_provider,
                        search_url=search_url,
                        browser_search_url=settings.browser_search_url,
                        rerank_url=settings.rerank_url,
                        top_k=top_k,
                        filters=_filters_payload(filters),
                        domain=domain,
                    )
                    # Serializing the filters for the wire and enforcing on the
                    # result are one change: the server may ignore what it was
                    # sent, so sending without checking is a silent leak.
                    documents = _enforce_access(documents, filters)
                    answer = _search_only_answer(
                        "Direct search tool",
                        queries=[query],
                        documents=documents,
                        source_provider=source_provider,
                    )
                    return _finalize_tracked(
                        db,
                        session_id,
                        query=query,
                        answer=answer,
                        citations=[doc.citation for doc in documents],
                        documents=documents,
                        intent="search",
                        hook_metadata=hook_metadata,
                        extra={
                            "source_provider": source_provider,
                            "retrieval_query": query,
                            "ranking": _ranking_metadata(
                                documents, fallback_operations=["direct_ranking"]
                            ),
                            "inference": {"mode": "deterministic", "model": None},
                        },
                        mode=mode,
                        domains=echoed_domains,
                        auto_domains=auto_info,
                    )

                if mode == "hybrid_search":
                    source_provider = _normalize_source_provider(
                        request.source_provider
                    )
                    search_result = await _run_hybrid_search(
                        query,
                        llm=llm,
                        search_url=search_url,
                        browser_search_url=settings.browser_search_url,
                        rerank_url=settings.rerank_url,
                        top_k=top_k,
                        filters=filters,
                        source_provider=source_provider,
                        domain=domain,
                    )
                    answer = _search_only_answer(
                        "Hybrid search",
                        queries=search_result.executed_queries,
                        documents=search_result.documents,
                        source_provider=source_provider,
                    )
                    return _finalize_tracked(
                        db,
                        session_id,
                        query=query,
                        answer=answer,
                        citations=[doc.citation for doc in search_result.documents],
                        documents=search_result.documents,
                        intent="search",
                        hook_metadata=hook_metadata,
                        extra={
                            "source_provider": source_provider,
                            "retrieval_query": query,
                            "executed_queries": search_result.executed_queries,
                            "ranking": search_result.ranking
                            or {
                                "operations": ["hybrid_ranking"],
                                "candidate_count": len(search_result.documents),
                            },
                            "inference": {"mode": "deterministic", "model": None},
                        },
                        mode=mode,
                        domains=echoed_domains,
                        auto_domains=auto_info,
                    )

                if mode == "chat_loop":
                    (
                        answer,
                        citations,
                        documents,
                        intent,
                        extra,
                    ) = await _run_agentic_rag(
                        query,
                        llm=llm,
                        search_url=search_url,
                        top_k=top_k,
                        filters=filters,
                        history=history,
                        user_memory=user_memory,
                        on_claim=on_claim,
                        retrieval_query=retrieval_query,
                    )
                    extra.update(follow_up_meta)
                    return _finalize_tracked(
                        db,
                        session_id,
                        query=query,
                        answer=answer,
                        citations=citations,
                        documents=documents,
                        intent=intent,
                        hook_metadata=hook_metadata,
                        extra=extra,
                        mode=mode,
                        domains=echoed_domains,
                        auto_domains=auto_info,
                    )

                if mode == "search_agent":
                    if manager is None or tokenizer is None:
                        raise HTTPException(
                            status_code=400,
                            detail=(
                                "search_agent mode is not configured. "
                                "Set SEARCH_AGENT_MODEL in .env and restart the server."
                            ),
                        )
                    (
                        answer,
                        citations,
                        documents,
                        intent,
                        extra,
                    ) = await _run_search_agent(
                        query,
                        manager=manager,
                        tokenizer=tokenizer,
                        search_url=search_url,
                        top_k=top_k,
                        history=history,
                        # The object, not the payload: the loop serialises it for the
                        # request and enforces it on the results, before the documents
                        # reach the model's context.
                        filters=filters,
                        on_turn=on_turn,
                        on_trace=on_trace,
                        user_memory=user_memory,
                    )
                    # Same pairing as above: the loop's retrieval went out with
                    # a filters payload the server is free to ignore, so the
                    # documents it came back with are checked here.
                    documents = _enforce_access(documents, filters)
                    citations = [doc.citation for doc in documents]
                    return _finalize_tracked(
                        db,
                        session_id,
                        query=query,
                        answer=answer,
                        citations=citations,
                        documents=documents,
                        intent=intent,
                        hook_metadata=hook_metadata,
                        extra=extra,
                        mode=mode,
                        domains=echoed_domains,
                        auto_domains=auto_info,
                    )

                if mode == "tool_agent":
                    if manager is None or tokenizer is None:
                        raise HTTPException(
                            status_code=400,
                            detail=NO_LOCAL_MODEL_MESSAGE,
                        )
                    answer, citations, documents, intent, extra = await _run_tool_agent(
                        query,
                        manager=manager,
                        tokenizer=tokenizer,
                        search_url=search_url,
                        history=history,
                        resolved=resolved,
                        on_turn=on_turn,
                        on_approval=on_approval,
                        on_escalation=on_escalation,
                        with_search_tool=True,
                        user_present=capabilities.user_present,
                        filters=filters,
                        user_memory=user_memory,
                        **tool_agent_kwargs,
                    )
                    # Explicit mode falls back to the last assistant message on an
                    # empty final answer (the auto-route instead degrades to RAG).
                    answer = answer or extra.pop("_assistant_fallback", "")
                    return _finalize_tracked(
                        db,
                        session_id,
                        query=query,
                        answer=answer,
                        citations=citations,
                        documents=documents,
                        intent=intent,
                        hook_metadata=hook_metadata,
                        extra=extra,
                        mode=mode,
                        domains=echoed_domains,
                        auto_domains=auto_info,
                    )

                result = await answer_with_retrieval(
                    query,
                    llm=llm,
                    chat_history=history,
                    search_url=search_url,
                    top_k=top_k,
                    filters=filters,
                    user_memory=user_memory,
                    retrieval_query=retrieval_query,
                )
            except HTTPException:
                raise
            except ModelUnavailableError as exc:
                logger.warning("Model unavailable, degrading to search-only: %s", exc)
                # Explicit modes are corpus-only: an outage must not send the
                # query to an external web provider they never contacted. Auto
                # mode already validated and uses the request's own choice.
                degraded_provider = (
                    _normalize_source_provider(request.source_provider)
                    if normalized_mode in (None, "auto")
                    else "retrieval"
                )
                try:
                    (
                        answer,
                        citations,
                        documents,
                        intent,
                        extra,
                    ) = await _auto_search_pipeline(
                        query,
                        # Not the request's llm: that model is what just failed,
                        # and query expansion would call it again.
                        llm=None,
                        search_url=search_url,
                        browser_search_url=settings.browser_search_url,
                        rerank_url=settings.rerank_url,
                        top_k=top_k,
                        filters=filters,
                        history=history,
                        source_provider=degraded_provider,
                        extra={"route_degraded": "model_unavailable"},
                        domain=domain,
                        retrieval_query=retrieval_query,
                    )
                except Exception as fallback_exc:
                    raise _dispatch_failure(fallback_exc) from fallback_exc
                extra.update(follow_up_meta)
                _cap = _capture.active()
                if _cap is not None:
                    _cap.route_degraded = extra.get("route_degraded")
                return _finalize_tracked(
                    db,
                    session_id,
                    query=query,
                    answer=answer,
                    citations=citations,
                    documents=documents,
                    intent=intent,
                    hook_metadata=hook_metadata,
                    extra=extra,
                    mode=normalized_mode or "auto",
                    domains=echoed_domains,
                    auto_domains=auto_info,
                )
            except Exception as exc:
                raise _dispatch_failure(exc) from exc

            documents = [
                _document_with_metadata(
                    document,
                    source_provider="retrieval",
                    query=query,
                    entry_point="rag",
                )
                for document in result.context.documents
            ]
            return _finalize_tracked(
                db,
                session_id,
                query=query,
                answer=result.answer,
                citations=result.citations,
                documents=documents,
                intent="chat",
                hook_metadata=hook_metadata,
                extra=dict(follow_up_meta),
                mode=mode,
                domains=echoed_domains,
                auto_domains=auto_info,
            )
        finally:
            finished_stages = _stage_metrics.finish_request(stage_token)
            STAGE_LATENCY.record(finished_stages)
            observe_stages(finished_stages)
            cap = _capture.active()
            if cap is not None:
                cap.finish()
                http_request.app.state.request_captures.put(cap.snapshot())
            if capture_token is not None:
                _capture.reset_capture(capture_token)
            # Last: a failure to schedule compression must never mask the
            # request result above or skip the metrics/capture teardown.
            # Per-turn capture (after_turn) supersedes compression-time curation.
            try:
                lifecycle_hooks.after_turn(turn_ctx)
            except Exception:  # noqa: BLE001 - never mask the result
                logger.warning("after_turn hooks failed to schedule", exc_info=True)
            schedule_compression(
                working,
                session_id=session_id,
                llm=llm,
                enabled=settings.memory_compression,
                store=db,
                user_id=user_id,
                auto_curate=False,
            )

    @app.post("/api/agent")
    async def run_agent(
        request: AgentExperienceRequest,
        http_request: Request,
    ) -> AgentExperienceResponse:
        request_id = _uuid.uuid4().hex
        return await _run_agent_impl(
            request, http_request, request_id=request_id, on_turn=None
        )

    @app.post(
        "/api/agent/approvals/{approval_id}",
        response_model=ToolApprovalDecisionResponse,
    )
    async def decide_tool_approval(
        approval_id: str,
        request: ToolApprovalDecisionRequest,
        http_request: Request,
    ) -> ToolApprovalDecisionResponse:
        from src.internal.core.agent.tool import ApprovalDecision

        auth_user = _require_auth(http_request, db)
        try:
            await http_request.app.state.tool_approval_broker.decide(
                approval_id,
                auth_user.id,
                ApprovalDecision(request.decision),
            )
        except ApprovalForbidden as exc:
            raise HTTPException(status_code=403, detail="Approval forbidden") from exc
        except ApprovalNotFound as exc:
            raise HTTPException(status_code=404, detail="Approval not found") from exc
        except ApprovalConflict as exc:
            raise HTTPException(
                status_code=409, detail="Approval already decided"
            ) from exc
        except ApprovalExpired as exc:
            raise HTTPException(status_code=410, detail="Approval expired") from exc
        return ToolApprovalDecisionResponse(id=approval_id, decision=request.decision)

    @app.post(
        "/api/agent/escalations/{escalation_id}",
        response_model=ToolEscalationDecisionResponse,
    )
    async def decide_tool_escalation(
        escalation_id: str,
        request: ToolEscalationDecisionRequest,
        http_request: Request,
    ) -> ToolEscalationDecisionResponse:
        from src.internal.core.agent.tool import EscalationDecision

        auth_user = _require_auth(http_request, db)
        try:
            await http_request.app.state.tool_escalation_broker.decide(
                escalation_id,
                auth_user.id,
                EscalationDecision(request.decision),
            )
        except ApprovalForbidden as exc:
            raise HTTPException(status_code=403, detail="Escalation forbidden") from exc
        except ApprovalNotFound as exc:
            raise HTTPException(status_code=404, detail="Escalation not found") from exc
        except ApprovalConflict as exc:
            raise HTTPException(
                status_code=409, detail="Escalation already decided"
            ) from exc
        except ApprovalExpired as exc:
            raise HTTPException(status_code=410, detail="Escalation expired") from exc
        return ToolEscalationDecisionResponse(
            id=escalation_id, decision=request.decision
        )

    @app.websocket("/api/agent/ws")
    async def agent_ws(websocket: WebSocket) -> None:
        """Bidirectional control channel for one agent run.

        Authenticates from a single-use token, then carries the same events
        /api/agent/stream emits, driven by the same AgentRunDriver and
        resolving approvals through the same broker.
        """
        user_id = await authenticate_ws(websocket)
        caller = _ws_caller(user_id, db) if user_id else None
        if caller is None:
            # Either no valid token, or the row it names is gone or inactive.
            await websocket.close(code=WS_CLOSE_UNAUTHENTICATED)
            return

        async def start_run(session: WsSession, message: dict) -> None:
            if session._run is not None:
                await session.error("A run is already in flight", code=409)
                return
            try:
                request = AgentExperienceRequest(**message.get("request", {}))
            except ValidationError as exc:
                await session.error(
                    f"Invalid request: {exc.error_count()} errors", code=400
                )
                return

            driver = AgentRunDriver(_uuid.uuid4().hex)
            await session.send({"type": "session.started", "run_id": driver.run_id})

            async def on_trace(event: ControlFlowEvent) -> None:
                await driver.on_trace(_control_flow_event_view(event).model_dump())

            async def on_approval(approval_request):
                return await _request_tool_approval(
                    websocket.app.state.tool_approval_broker,
                    session.user_id,
                    approval_request,
                    driver.queue,
                )

            async def on_escalation(escalation_request):
                return await _request_tool_escalation(
                    websocket.app.state.tool_escalation_broker,
                    session.user_id,
                    escalation_request,
                    driver.queue,
                )

            async def pump() -> None:
                events = driver.run(
                    _run_agent_impl(
                        request,
                        websocket,
                        request_id=driver.run_id,
                        on_turn=driver.on_turn,
                        on_trace=on_trace,
                        on_approval=on_approval,
                        on_escalation=on_escalation,
                        on_claim=driver.on_claim,
                        caller=caller,
                    ),
                    finalize=lambda result: _terminal_events(driver.run_id, result),
                    on_error=_error_event,
                )
                try:
                    async for event in events:
                        await session.send({**event, "run_id": driver.run_id})
                finally:
                    session._run = None

            session._run = RunHandle(driver.run_id, asyncio.create_task(pump()))

        async def submit_approval(session: WsSession, message: dict) -> None:
            # Function-local, matching the HTTP approval endpoint above.
            from src.internal.core.agent.tool import ApprovalDecision

            approval_id = message.get("approval_id")
            decision = message.get("decision")
            if not approval_id or not decision:
                await session.error("approval_id and decision are required", code=400)
                return
            try:
                await websocket.app.state.tool_approval_broker.decide(
                    approval_id,
                    session.user_id,
                    ApprovalDecision(decision),
                )
            except ValueError:
                await session.error("Unknown decision", code=400)
            except ApprovalForbidden:
                await session.error("Approval forbidden", code=403)
            except ApprovalNotFound:
                await session.error("Approval not found", code=404)
            except ApprovalConflict:
                await session.error("Approval already decided", code=409)
            except ApprovalExpired:
                await session.error("Approval expired", code=410)

        async def submit_escalation(session: WsSession, message: dict) -> None:
            from src.internal.core.agent.tool import EscalationDecision

            escalation_id = message.get("escalation_id")
            decision = message.get("decision")
            if not escalation_id or not decision:
                await session.error("escalation_id and decision are required", code=400)
                return
            try:
                await websocket.app.state.tool_escalation_broker.decide(
                    escalation_id,
                    session.user_id,
                    EscalationDecision(decision),
                )
            except ValueError:
                await session.error("Unknown decision", code=400)
            except ApprovalForbidden:
                await session.error("Escalation forbidden", code=403)
            except ApprovalNotFound:
                await session.error("Escalation not found", code=404)
            except ApprovalConflict:
                await session.error("Escalation already decided", code=409)
            except ApprovalExpired:
                await session.error("Escalation expired", code=410)

        await serve(
            websocket,
            user_id=caller.id,
            start_run=start_run,
            submit_approval=submit_approval,
            submit_escalation=submit_escalation,
        )

    @app.post("/api/agent/ws-token", response_model=WsTokenResponse)
    async def mint_ws_token(http_request: Request) -> WsTokenResponse:
        """Mint a short-lived, single-use token for the WebSocket channel.

        The socket cannot carry the session cookie through a FastAPI
        dependency, so authentication happens here, over ordinary HTTP, and the
        socket presents the resulting token exactly once.
        """
        user = _require_auth(http_request, db)
        token = _secrets.token_urlsafe(32)
        try:
            await store_ws_token(token, user.id)
        except WsTokenRateLimitExceeded as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - Redis down, any driver error
            logger.warning("ws-token mint failed: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="WebSocket transport unavailable",
            ) from exc
        return WsTokenResponse(token=token, expires_in=WS_TOKEN_TTL_SECONDS)

    @app.post("/api/agent/stream")
    async def stream_agent(
        request: AgentExperienceRequest,
        http_request: Request,
    ) -> StreamingResponse:
        """Stream agent progress as Server-Sent Events.

        Emits:
          {"type": "progress", "turn": N, "text": "..."}  — per-turn progress
          {"type": "claim",    "text": "..."}             — one verified claim
          {"type": "answer",   "text": "..."}             — final answer text
          {"type": "done",     "session_id": "...", "citations": [...], "documents": [...], "intent": "..."}
          {"type": "error",    "detail": "..."}           — on failure
        """

        driver = AgentRunDriver(_uuid.uuid4().hex)
        auth_user = _optional_user_from_request(http_request, db)

        async def on_trace(event: ControlFlowEvent) -> None:
            await driver.on_trace(_control_flow_event_view(event).model_dump())

        async def on_approval(approval_request):
            return await _request_tool_approval(
                http_request.app.state.tool_approval_broker,
                auth_user.id,
                approval_request,
                driver.queue,
            )

        async def on_escalation(escalation_request):
            return await _request_tool_escalation(
                http_request.app.state.tool_escalation_broker,
                auth_user.id,
                escalation_request,
                driver.queue,
            )

        async def _generate():
            events = driver.run(
                _run_agent_impl(
                    request,
                    http_request,
                    request_id=driver.run_id,
                    on_turn=driver.on_turn,
                    on_trace=on_trace,
                    on_approval=on_approval if auth_user is not None else None,
                    on_escalation=on_escalation if auth_user is not None else None,
                    on_claim=driver.on_claim,
                ),
                finalize=lambda result: _terminal_events(driver.run_id, result),
                on_error=_error_event,
            )
            async for event in events:
                yield sse_frame(event)

        return sse_response(_generate())

    return app


def _ws_caller(user_id: str, store: AgenticSearchStore) -> "AuthenticatedUser | None":
    """Rebuild a caller from a WebSocket token's subject.

    The token carries only an id, so group membership -- which drives ACL --
    must come from the store. Reading it at connect time rather than trusting
    the mint is also what keeps a socket's access equal to the same user's over
    SSE after their groups change.
    """
    record = store.get_user(user_id)
    if (
        record is None
        or not record.metadata.get("is_active", True)
        or not store.get_user_active(user_id)
    ):
        return None
    return AuthenticatedUser(
        id=user_id,
        email=record.email,
        group_ids=frozenset(store.list_group_ids_for_user(user_id)),
        metadata={"role": record.metadata.get("role", "basic")},
    )


def _terminal_events(run_id: str, result: "AgentExperienceResponse") -> list[dict]:
    """The answer/done pair that closes a successful run, on any transport."""
    return [
        {"type": "answer", "text": result.answer},
        {
            "type": "done",
            "request_id": run_id,
            "session_id": result.session_id,
            "citations": result.citations,
            "documents": [d.model_dump() for d in result.documents],
            "intent": result.intent,
            "clarification": result.clarification,
            "route": result.hook_metadata.get("route"),
            "route_degraded": result.hook_metadata.get("route_degraded"),
            "tool_calls": [tc.model_dump() for tc in result.tool_calls],
            "control_flow_trace": [
                event.model_dump() for event in result.control_flow_trace
            ],
            "domains": result.domains,
            "auto_domains": result.auto_domains,
        },
    ]


def _error_event(exc: BaseException) -> dict:
    detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
    return {"type": "error", "detail": detail}


def _ensure_session(
    store: AgenticSearchStore,
    request: AgentExperienceRequest,
    caller: "AuthenticatedUser | None" = None,
) -> str:
    if request.session_id:
        existing = store.get_chat_session(request.session_id)
        if existing is not None:
            if not caller_may_use_session(existing, caller):
                # Reusing someone else's session is worse than reading it: the
                # handler loads its history into the model context and appends
                # the caller's message to it.
                raise HTTPException(status_code=404, detail="Session not found")
            return request.session_id
    # Body-supplied identities must never attribute a conversation to another user.
    user_id = caller.id if caller and not caller.is_anonymous else None
    session = store.create_chat_session(
        user_id=user_id,
        title=request.query[:80],
        metadata={"source": "web"},
        session_id=request.session_id,
    )
    return session.id


def _copy_agent_request(
    request: AgentExperienceRequest,
    *,
    user_id: str | None,
) -> AgentExperienceRequest:
    model_copy = getattr(request, "model_copy", None)
    if callable(model_copy):
        return model_copy(update={"user_id": user_id})
    return request.copy(update={"user_id": user_id})


_MODE_ALIASES = {
    "standard": "chat_once",
    "agentic_rag": "chat_loop",
}
_VALID_AGENT_MODES = {
    "search_tool",
    "hybrid_search",
    "chat_once",
    "chat_loop",
    "search_agent",
    "tool_agent",
}

# Modes where one caller-supplied query reaches a provider. Agent loops build
# their own per-round queries inside src/internal/core/agent, so a single entry-point hint
# cannot apply exactly once across rounds; chat_once does no retrieval.
_DOMAIN_HONORING_MODES = {"search_tool", "hybrid_search"}


def _reject_auto_for_mode(domains: list[str], mode: str | None) -> None:
    """Refuse ``["auto"]`` on a mode that ignores domains, before resolving.

    Resolving first would encode the query, then 400 or not depending on what
    was picked; the outcome must not depend on the pick or on index state.
    """
    if mode is None or [str(d).strip().lower() for d in domains] != ["auto"]:
        return
    resolved = _MODE_ALIASES.get(mode, mode)
    if resolved not in _DOMAIN_HONORING_MODES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"mode {resolved!r} does not support automatic search sources; "
                "use 'search_tool', 'hybrid_search', or omit mode"
            ),
        )


def _reject_domain_for_mode(domain: "str | tuple[str, ...]", mode: str | None) -> None:
    """Refuse a real domain on a mode that would ignore it.

    Dropping the field quietly is what the taxonomy spec's rollout boundary
    exists to prevent, so this raises rather than shrugging. ``web`` is
    always fine: it leaves the query unchanged, so no mode can ignore it.
    ``domain`` must already be canonical (``normalize_search_domain``).
    """
    if all(d == "web" for d in _domain_list(domain)) or mode is None:
        return
    resolved = _MODE_ALIASES.get(mode, mode)
    if resolved not in _DOMAIN_HONORING_MODES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"mode {resolved!r} does not support a search domain; use "
                "'search_tool', 'hybrid_search', or omit mode for auto"
            ),
        )


def _normalize_agent_mode(mode: str) -> str:
    requested = mode.strip().lower()
    normalized = _MODE_ALIASES.get(requested, requested)
    if normalized not in _VALID_AGENT_MODES:
        valid = ", ".join(sorted(_VALID_AGENT_MODES))
        raise HTTPException(status_code=422, detail=f"mode must be one of: {valid}")
    return normalized


_VALID_ROUTES = {"chat", "search", "tool"}


def _normalize_route(route: str) -> RouteStrategy:
    requested = route.strip().lower()
    if requested not in _VALID_ROUTES:
        valid = ", ".join(sorted(_VALID_ROUTES))
        raise HTTPException(status_code=422, detail=f"route must be one of: {valid}")
    return RouteStrategy(requested)


_SOURCE_PROVIDER_ALIASES = {
    "local": "retrieval",
    "direct": "retrieval",
    "serp": "serpapi",
    "web": "all",
}
_VALID_SOURCE_PROVIDERS = {
    "auto",
    "retrieval",
    "serpapi",
    "browser",
    "all",
}


def _normalize_source_provider(source_provider: str) -> str:
    requested = source_provider.strip().lower()
    normalized = _SOURCE_PROVIDER_ALIASES.get(requested, requested)
    if normalized not in _VALID_SOURCE_PROVIDERS:
        valid = ", ".join(sorted(_VALID_SOURCE_PROVIDERS))
        raise HTTPException(
            status_code=422,
            detail=f"source_provider must be one of: {valid}",
        )
    return normalized


def _response_from_result(
    session_id: str,
    result: AnswerGenerationResult,
    messages: list[ChatMessageView],
    *,
    hook_metadata: dict[str, object] | None = None,
) -> AgentExperienceResponse:
    return AgentExperienceResponse(
        session_id=session_id,
        answer=result.answer,
        citations=result.citations,
        documents=[_document_view(document) for document in result.context.documents],
        messages=messages,
        hook_metadata=hook_metadata or {},
    )


def _document_view(document: ContextDocument) -> SourceDocumentView:
    return SourceDocumentView(
        id=document.id,
        citation=document.citation,
        title=document.title,
        content=document.content,
        url=document.url,
        score=document.score,
        metadata=document.metadata,
    )


def _optional_user_from_request(
    request: Request, store: AgenticSearchStore
) -> AuthenticatedUser | None:
    return resolve_active_user(request, store)


def _frontend_dist_path() -> Path | None:
    import os

    # The frontend is a separate repository (Agentic-Search-UI) and normally
    # ships as its own nginx image. Point AGENTIC_SEARCH_FRONTEND_DIST at a
    # built `dist/` to serve it from this process instead; unset, the inline
    # fallback shell is served.
    configured = os.environ.get("AGENTIC_SEARCH_FRONTEND_DIST", "").strip()
    if not configured:
        return None
    dist = Path(configured).expanduser().resolve()
    if (dist / "index.html").exists() and (dist / "assets").is_dir():
        return dist
    return None


app = create_web_app()
