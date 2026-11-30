"""Search and agent-routing flow behind the web app's /api/agent surfaces.

Provider fan-out (retrieval, SerpAPI, Google, browser), hybrid search and
ranking, the loop runners (search agent, agentic RAG), the direct-or-escalate
search policy and the auto router. Moved out of the web app module unchanged;
the route closures that call these stay with ``create_web_app``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice


from src.config import AppSettings
from src.config import get_timeout_policies
from src.pkg.utils.embedding_gate import (
    gate_embedder,
    make_cosine_fn,
    search_direct_cos_min,
)
from src.pkg.utils.text_processing import levenshtein_lt2, normalize_for_match
from src.internal.core.rag.session.process_search_query import run_expanded_search
from src.internal.service.secondary_llm_flows import expand_keywords
from src.internal.service.secondary_llm_flows.query_expansion import (
    with_temporal_context,
)
from src.internal.core.agent.search import AgenticRAGConfig, AgenticRAGLoop
from src.internal.core.agent.core.control_flow_trace import (
    ControlFlowRecorder,
)
from src.internal.core.rag import LLMClient
from src.internal.core.rag import build_context_bundle
from src.internal.core.rag.models import ContextDocument
from src.internal.core.rag.models import SearchFilters
from src.internal.core.rag.search_state import SearchResult, citation_key
from src.internal.core.rag.session.models import CandidateSet
from src.internal.core.rag.session.models import GeneratedAnswer
from src.internal.core.rag.session.models import RankedEvidence
from src.internal.core.rag.session.pipeline import SearchPipeline
from src.internal.core.rag.session.ranking import DefaultRankingStage
from src.internal.core.rag.session.stages import RerankHTTPRankingStage
from src.internal.extension.observability import request_capture_extension as _capture
from src.internal.core.tools import SearchPage
from src.internal.core.tools import fetch_pages_concurrently
from src.internal.core.tools import search_tool
from src.internal.core.tools.search import (
    RESTRICTABLE_PROVIDERS,
    category_sites_enabled,
    prepare_domain_query,
    search_categories,
    search_category,
)

from src.internal.core.routing.intent import RouteStrategy, recognize_intent
from src.internal.service.tool_agent_service import (
    _run_tool_agent,
)
from src.internal.core.memory.working import (
    MAX_HISTORY_MESSAGES,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _HybridSearchResult:
    executed_queries: list[str]
    documents: list[ContextDocument]
    status: str = "ok"  # "ok" | "empty" | "unreachable"
    ranking: dict | None = None


class _RankedDocumentList(list[ContextDocument]):
    """List-compatible ranked documents carrying the ranking stage facts."""

    def __init__(self, documents: list[ContextDocument], ranking: dict) -> None:
        super().__init__(documents)
        self.ranking = ranking


def _ranking_metadata(
    documents: list[ContextDocument], *, fallback_operations: list[str]
) -> dict:
    ranking = getattr(documents, "ranking", None)
    if ranking is not None:
        return dict(ranking)
    return {
        "operations": fallback_operations,
        "candidate_count": len(documents),
    }


class _WebHybridRetrievalStage:
    """Adapt the established hybrid/provider policy to normalized candidates."""

    def __init__(
        self,
        *,
        llm,
        search_url,
        browser_search_url,
        rerank_url,
        source_provider,
        domain: "str | tuple[str, ...]" = "web",
    ) -> None:
        self._llm = llm
        self._search_url = search_url
        self._browser_search_url = browser_search_url
        self._rerank_url = rerank_url
        self._source_provider = source_provider
        self._domain = domain

    async def retrieve(self, query, history, filters, top_k) -> CandidateSet:
        result = await _run_hybrid_search(
            query,
            llm=self._llm,
            search_url=self._search_url,
            browser_search_url=self._browser_search_url,
            rerank_url=self._rerank_url,
            top_k=top_k,
            filters=filters,
            source_provider=self._source_provider,
            domain=self._domain,
        )
        candidates = [
            SearchResult(
                contents=document.content,
                score=document.score,
                title=document.title,
                url=document.url,
                metadata=document.metadata,
            )
            for document in result.documents
        ]
        return CandidateSet(
            query=query,
            candidates=candidates,
            provider=self._source_provider,
            filters=filters,
            metadata={
                "status": result.status,
                "executed_queries": result.executed_queries,
            },
        )


class _WebEvidenceStage:
    """Preserve the already-ranked hybrid result while normalizing its IDs."""

    async def rank(self, query, candidates, top_k) -> RankedEvidence:
        documents = DefaultRankingStage.documents(candidates)[:top_k]
        return RankedEvidence(
            query=query,
            evidence=documents,
            metadata={
                "operations": ["hybrid_ranking"],
                "executed_queries": candidates.metadata.get("executed_queries", []),
            },
        )


class _WebSearchAnswerStage:
    """Keep the existing deterministic search answer behind inference protocol."""

    def __init__(self, source_provider: str) -> None:
        self._source_provider = source_provider

    async def generate(self, query, history, evidence) -> GeneratedAnswer:
        answer = _search_only_answer(
            "Search",
            queries=evidence.metadata.get("executed_queries", [query]),
            documents=evidence.evidence,
            source_provider=self._source_provider,
        )
        return GeneratedAnswer(
            answer=answer,
            citations=[document.citation for document in evidence.evidence],
        )


async def _auto_search_pipeline(
    query: str,
    *,
    llm,
    search_url: str,
    browser_search_url,
    rerank_url,
    top_k: int,
    filters,
    history: list,
    source_provider: str,
    extra: dict,
    domain: "str | tuple[str, ...]" = "web",
    retrieval_query: str | None = None,
) -> tuple:
    """Run the shared stage composer as the grounded degraded fallback."""
    pipeline = SearchPipeline(
        _WebHybridRetrievalStage(
            llm=llm,
            search_url=search_url,
            browser_search_url=browser_search_url,
            rerank_url=rerank_url,
            source_provider=source_provider,
            domain=domain,
        ),
        _WebEvidenceStage(),
        _WebSearchAnswerStage(source_provider),
    )
    result = await pipeline.run(
        query,
        history,
        filters,
        top_k,
        source_provider,
        retrieval_query=retrieval_query,
    )
    result[4].update(extra)
    return result


# ---------------------------------------------------------------------------
# Loop runners — single source of truth for building + running each agent loop.
# Each returns the canonical (answer, citations, documents, intent, extra) tuple
# consumed by both _run_auto_routed and the explicit-mode chain. Runners hold no
# capability policy: degradation lives in _run_auto_routed and the explicit-mode
# 400 guards live at those call sites.
# ---------------------------------------------------------------------------


def _search_agent_documents(output) -> list[ContextDocument]:
    """Extract documents from a SearchAgentLoop output, preserving each result's
    real ``[RxQyDz]`` citation label so answer markers resolve to source cards.

    Rounds/queries/docs are enumerated 1-based to match
    ``SearchAgentLoop._format_round_information`` (the labels the model cited).
    Dedup is intentionally skipped here: every cited label needs its own card so
    no citation dangles, even when the same doc is retrieved under two queries.
    """
    documents: list[ContextDocument] = []
    rounds = getattr(output.context, "rounds", None) or []
    for round_idx, round_ctxs in enumerate(rounds, 1):
        for query_idx, ctx in enumerate(round_ctxs, 1):
            for doc_idx, result in enumerate(ctx.results, 1):
                key = citation_key(round_idx, query_idx, doc_idx)
                base = ContextDocument.from_search_result(result, index=doc_idx)
                documents.append(
                    ContextDocument(
                        id=key,
                        title=base.title,
                        content=base.content,
                        url=base.url,
                        score=base.score,
                        metadata=base.metadata,
                    )
                )
    return documents


async def _run_search_agent(
    query: str,
    *,
    manager,
    tokenizer,
    search_url: str,
    top_k: int,
    history: list | None = None,
    # A SearchFilters, not the wire dict: SearchAgentLoop serialises it for the
    # request and enforces it on the results, so a backend that ignores the
    # field cannot put an unreadable document into the model's context.
    filters: "SearchFilters | None" = None,
    allow_internal_knowledge_answer: bool = True,
    on_turn=None,
    on_trace=None,
    user_memory: str | None = None,
) -> tuple:
    """Run the multi-turn SearchAgentLoop. Assumes a local model is configured."""
    from src import get_registered_agent_loop, resolve_agent_name
    from src.internal.core.agent.search import (
        SearchAgentLoopConfig,
        build_search_agent_instruction,
    )

    history = list(history or [])
    summary = ""
    if history and history[0].role == "system":
        # Working-memory summary: context, not a prompt. The loop skips its own
        # instruction when it sees a leading system message, so the summary
        # rides inside the loop's instruction instead of ahead of it.
        summary = history.pop(0).content
    max_turns = 3
    system_prompt = None
    if summary or user_memory:
        system_prompt = "\n\n".join(
            part
            for part in (
                build_search_agent_instruction(
                    max_search_limit=max_turns,
                    max_url_fetch=SearchAgentLoopConfig().max_url_fetch,
                ),
                summary,
                user_memory,
            )
            if part
        )

    loop_cls = get_registered_agent_loop(resolve_agent_name("search_agent"))
    loop = loop_cls(
        tokenizer=tokenizer,
        server_manager=manager,
        search_config=SearchAgentLoopConfig(
            search_url=search_url,
            topk=top_k,
            max_turns=max_turns,
            filters=filters,
            allow_internal_knowledge_answer=allow_internal_knowledge_answer,
            system_prompt=system_prompt,
        ),
    )
    output = await loop.run(
        _build_search_agent_messages(query, history),
        sampling_params={"temperature": 0.0, "max_tokens": 256},
        on_turn=on_turn,
        on_trace=on_trace,
    )
    documents = [
        _document_with_metadata(
            document,
            source_provider="retrieval",
            query=query,
            entry_point="search_agent",
        )
        for document in _search_agent_documents(output)
    ]
    extra = {
        "control_flow_trace": output.control_flow_trace,
        "num_turns": output.num_turns,
    }
    return (
        output.final_answer or "",
        [d.citation for d in documents],
        documents,
        "search",
        extra,
    )


async def _run_agentic_rag(
    query: str,
    *,
    llm,
    search_url: str,
    top_k: int,
    filters=None,
    history: list,
    user_memory: str | None = None,
    on_claim=None,
    retrieval_query: str | None = None,
) -> tuple:
    """Run the AgenticRAGLoop (decompose + HyDE). Assumes an LLM is configured."""
    rag_loop = AgenticRAGLoop(
        AgenticRAGConfig(
            max_rounds=3,
            topk=top_k,
            retrieval_url=search_url,
            filters=filters,
        ),
        llm=llm,
    )
    from uuid import uuid4

    recorder = ControlFlowRecorder(uuid4().hex)
    rag = await rag_loop.run(
        query,
        retrieval_query=retrieval_query,
        chat_history=history,
        recorder=recorder,
        user_memory=user_memory,
        on_claim=on_claim,
    )
    documents = [
        _document_with_metadata(
            document,
            source_provider="retrieval",
            query=query,
            entry_point="agentic_rag",
        )
        for document in rag.context.documents
    ]
    return (
        rag.answer,
        rag.citations,
        documents,
        "chat",
        {
            "rounds_used": rag.rounds_used,
            "control_flow_trace": recorder.snapshot(),
        },
    )


def _direct_gate_decision(
    query: str,
    docs: list[ContextDocument],
    *,
    cos_min: float,
    cosine_fn: Callable[[str, str], float | None],
) -> tuple[bool, str, float, float | None]:
    """Tiered strong/weak gate over the rank-1 retrieval result.

    exact title match → direct; typo (Levenshtein<2) confirmed by cosine → direct;
    semantic cosine > cos_min → direct; otherwise escalate. Backend-independent.
    """
    top_score = max((d.score or 0.0 for d in docs), default=0.0)
    if not docs:
        return False, "weak", top_score, None

    top = docs[0]
    q = normalize_for_match(query)
    t = normalize_for_match(top.title)

    if q and q == t:
        return True, "exact", top_score, None

    passage = f"{top.title} {top.content}".strip()

    if q and t and levenshtein_lt2(q, t):
        cosine = cosine_fn(query, passage)
        if cosine is not None and cosine > cos_min:
            return True, "fuzzy", top_score, cosine
        return False, "weak", top_score, cosine

    cosine = cosine_fn(query, passage)
    if cosine is not None and cosine > cos_min:
        return True, "semantic", top_score, cosine
    return False, "weak", top_score, cosine


def _enforce_access(documents: list, filters) -> list:
    """Drop documents the caller may not see.

    Filters are sent to the retrieval server, and `retrieval_demo.py`, `retrieval_hybrid.py` and the
    full RetrievalService all honour them — but a third-party backend need not,
    so passing filters down is not enforcement on its own and this route checks
    the returned documents itself. Documents that declare no ACL are public (see
    ``SearchFilters.matches``).
    """
    if filters is None or not documents:
        return documents
    matches = getattr(filters, "matches", None)
    if matches is None:
        return documents
    return [d for d in documents if matches(getattr(d, "metadata", None) or {})]


def _filters_payload(filters):
    """Serialise ``filters`` for a helper that posts them straight over the wire.

    ``search_tool`` and the hybrid leg need a plain dict, not the
    ``SearchFilters`` object ``_enforce_access`` uses for its ``.matches()``
    check. Convert when given the object; pass a dict through unchanged.

    **Do not wrap the value handed to ``SearchAgentLoopConfig``.** That loop
    holds the object on purpose: it serialises for its own request *and*
    enforces on the results, before the documents reach the model's context.
    Passing it a payload here would silently disable that enforcement — the
    unpaired-serialisation shape this repo has already been burned by twice."""
    to_payload = getattr(filters, "to_payload", None)
    return to_payload() if to_payload else filters


async def _run_search_direct_or_escalate(
    query: str,
    *,
    manager,
    tokenizer,
    llm,
    search_url: str,
    browser_search_url,
    rerank_url,
    top_k: int,
    filters,
    history: list,
    source_provider: str,
    domain: "str | tuple[str, ...]" = "web",
    on_turn=None,
    retrieval_query: str | None = None,
    user_memory: str | None = None,
) -> tuple:
    """Direct retrieval first; return docs when the query matches, else escalate.

    A tiered match gate (`_direct_gate_decision`) compares the query to the
    rank-1 result: exact title match, or a typo (Levenshtein<2) confirmed by
    cosine, or semantic cosine > threshold → return the ranked docs with a
    non-LLM summary (no agent loop). Otherwise escalate to the SearchAgentLoop
    (local model) or the degraded pipeline, preserving today's behavior.
    """

    # What retrieval searches for: the resolved standalone query when follow-up
    # resolution is on. The escalated agent loop still gets the raw message and
    # history, and writes its own queries.
    search_query = retrieval_query or query

    # Signing in narrows results; it does not change which route runs. Filters
    # used to divert the whole query to `_auto_search_pipeline` because the
    # direct and agent paths took no `filters` and would have retrieved across
    # every user's documents. Both thread them end-to-end now (#407) and every
    # call below passes `filters`, so that diversion only made an authenticated
    # query slower and differently-answered than the same query anonymously.

    async def _escalate(top_score: float, reason: str) -> tuple:
        escalate_extra = {
            "search_mode": "escalated",
            "top_score": top_score,
            "escalate_reason": reason,
        }
        has_local_model = manager is not None and tokenizer is not None
        if has_local_model:
            answer, _citations, docs, intent, run_extra = await _run_search_agent(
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
                allow_internal_knowledge_answer=False,
                on_turn=on_turn,
                on_trace=None,
                user_memory=user_memory,
            )
            run_extra.update(escalate_extra)
            docs = _enforce_access(docs, filters)
            # Citations are rebuilt from the surviving documents: `citations`
            # as returned still names anything `_enforce_access` just dropped.
            return (
                answer,
                [d.citation for d in docs],
                docs,
                intent,
                run_extra,
            )

        escalate_extra["route_degraded"] = "no_local_model"
        return await _auto_search_pipeline(
            query,
            llm=llm,
            search_url=search_url,
            browser_search_url=browser_search_url,
            rerank_url=rerank_url,
            top_k=top_k,
            filters=filters,
            history=history,
            source_provider=source_provider,
            extra=escalate_extra,
            domain=domain,
            retrieval_query=retrieval_query,
        )

    # Explicit non-default source: honor it via the existing escalation path
    # (no direct-first local retrieval short-circuit).
    if source_provider not in ("auto", "retrieval"):
        return await _escalate(0.0, "explicit_source")

    internal_unreachable = False
    try:
        documents = await _run_direct_search(
            search_query,
            source_provider="retrieval",
            search_url=search_url,
            rerank_url=rerank_url,
            top_k=top_k,
            filters=_filters_payload(filters),
        )
    except Exception:
        internal_unreachable = True
        documents = []
    documents = _enforce_access(documents, filters)
    real = [d for d in documents if not d.metadata.get("error")]
    if documents and not real:
        internal_unreachable = True
    is_strong, tier, top_score, cosine = await asyncio.to_thread(
        _direct_gate_decision,
        search_query,
        real,
        cos_min=search_direct_cos_min(),
        cosine_fn=make_cosine_fn(gate_embedder()),
    )
    _capture.record_stage(
        "search",
        "direct_retrieval",
        {
            "query": search_query,
            "top_k": top_k,
            "top_score": top_score,
            "documents": [
                {"id": d.id, "title": d.title, "score": d.score} for d in real
            ],
        },
    )

    if is_strong:
        ranking = _ranking_metadata(documents, fallback_operations=["direct_ranking"])
        ranking["operations"] = [*ranking["operations"], "sufficiency_gate"]
        _capture.record_stage(
            "search",
            "sufficiency",
            {"mode": "direct", "tier": tier, "cosine": cosine, "top_score": top_score},
        )
        answer = _search_only_answer(
            "Direct retrieval",
            queries=[search_query],
            documents=real,
            source_provider="retrieval",
        )
        return (
            answer,
            [d.citation for d in real],
            real,
            "search",
            {
                "search_mode": "direct",
                "tier": tier,
                "top_score": top_score,
                "source_provider": "retrieval",
                "retrieval_query": search_query,
                "ranking": ranking,
                "inference": {"mode": "deterministic", "model": None},
            },
        )

    _capture.record_stage(
        "search",
        "sufficiency",
        {"mode": "escalated", "tier": tier, "cosine": cosine, "top_score": top_score},
    )

    if source_provider == "auto":
        external_providers = ["serpapi"]
        if browser_search_url:
            external_providers.append("browser")
        providers_attempted = 1
        unreachable_providers = 1 if internal_unreachable else 0

        for provider in external_providers:
            providers_attempted += 1
            try:
                external_documents = await _run_direct_search(
                    search_query,
                    source_provider=provider,
                    search_url=search_url,
                    browser_search_url=(
                        browser_search_url if provider == "browser" else None
                    ),
                    rerank_url=rerank_url,
                    top_k=top_k,
                    filters=None,
                    domain=domain,
                )
            except Exception as exc:
                logger.warning("%s fallback failed for %r: %s", provider, query, exc)
                unreachable_providers += 1
                external_documents = []

            external_real = [
                doc for doc in external_documents if not doc.metadata.get("error")
            ]
            if external_documents and not external_real:
                unreachable_providers += 1
            if external_real:
                _capture.record_stage(
                    "search",
                    "external_fallback",
                    {"provider": provider, "documents": len(external_real)},
                )
                answer = _search_only_answer(
                    "External search",
                    queries=[search_query],
                    documents=external_real,
                    source_provider=provider,
                )
                return (
                    answer,
                    [doc.citation for doc in external_real],
                    external_real,
                    "search",
                    {
                        "search_mode": "external_fallback",
                        "external_provider": provider,
                        "source_provider": provider,
                        "retrieval_query": search_query,
                        "top_score": top_score,
                        "ranking": _ranking_metadata(
                            external_documents,
                            fallback_operations=["direct_ranking"],
                        ),
                        "inference": {"mode": "deterministic", "model": None},
                    },
                )

        _capture.record_stage(
            "search",
            "external_fallback",
            {"provider": "none", "documents": 0},
        )
        all_unreachable = unreachable_providers == providers_attempted
        return (
            (
                "No sources are reachable right now. Please try again shortly."
                if all_unreachable
                else f"No results found for: {query}"
            ),
            [],
            [],
            "search",
            {
                "search_mode": "external_empty",
                "top_score": top_score,
            },
        )

    return await _escalate(top_score, "weak_retrieval")


async def _run_auto_routed(
    query: str,
    *,
    app_settings: AppSettings | None = None,
    llm,
    manager,
    tokenizer,
    search_url: str,
    browser_search_url,
    rerank_url,
    top_k: int,
    filters,
    history: list,
    resolved,
    source_provider: str = "retrieval",
    domain: "str | tuple[str, ...]" = "web",
    on_turn=None,
    on_approval=None,
    on_escalation=None,
    on_claim=None,
    user_memory: str | None = None,
    user_present: bool = False,
    forced_route: RouteStrategy | None = None,
    retrieval_query: str | None = None,
    tool_agent_kwargs: dict | None = None,
) -> tuple:
    """3-way agentic routing. Returns (answer, citations, documents, intent, extra).

    `recognize_intent` picks one of {chat, search, tool}, or asks the user when no
    signal in the cascade dominates; dispatch is capability-aware and degrades
    gracefully when a required backend (local model vs LLM client) is
    unavailable. `extra["route"]` records the chosen strategy and
    `extra["route_degraded"]` records any degradation.
    """
    extra: dict = {}
    explicit_source = source_provider != "auto"
    has_local_model = manager is not None and tokenizer is not None

    if forced_route is not None:
        strategy = forced_route
        extra["route_mechanism"] = "user_selected"
    else:
        # Off the event loop: the routing classifier is a blocking LLM call,
        # and on the loop it would freeze every in-flight request meanwhile.
        decision = await asyncio.to_thread(
            recognize_intent,
            query,
            llm=llm,
            explicit_source=explicit_source,
            settings=app_settings,
        )
        extra.update(decision.metadata)
        if decision.clarification is not None:
            extra["route"] = "clarify"
            extra["clarification"] = {
                "question": decision.clarification.question,
                "options": [
                    {"route": option.route, "label": option.label}
                    for option in decision.clarification.options
                ],
            }
            return decision.clarification.question, [], [], "clarify", extra
        strategy = decision.strategy
    extra["route"] = strategy.value

    # ---- TOOL: run ToolAgentLoop with the real registered tools ----
    # ``with_search_tool=True`` so this branch gets a corpus search bound to
    # this request, carrying the caller's ACL. It used to pass False, meaning
    # "use whatever the registry holds rather than synthesising one" — but the
    # seeded corpus search is built at process start with no identity, so it is
    # now registered non-agent-callable and this branch would otherwise get no
    # corpus search at all.
    if strategy is RouteStrategy.TOOL:
        if has_local_model:
            result = None
            try:
                result = await _run_tool_agent(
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
                    user_present=user_present,
                    filters=filters,
                    user_memory=user_memory,
                    **(tool_agent_kwargs or {}),
                )
            except Exception as exc:
                logger.warning("ToolAgentLoop failed, degrading to RAG: %s", exc)
            if result is not None:
                answer, citations, documents, intent, run_extra = result
                run_extra.pop("_assistant_fallback", None)
                if answer.strip():
                    extra.update(run_extra)
                    return answer, citations, documents, intent, extra
            extra["route_degraded"] = "tool_unavailable"
        else:
            extra["route_degraded"] = "no_local_model"
        strategy = RouteStrategy.CHAT

    # ---- SEARCH: direct retrieval first, escalate to the agent loop if weak ----
    if strategy is RouteStrategy.SEARCH:
        (
            answer,
            citations,
            documents,
            intent,
            run_extra,
        ) = await _run_search_direct_or_escalate(
            query,
            manager=manager,
            tokenizer=tokenizer,
            llm=llm,
            search_url=search_url,
            browser_search_url=browser_search_url,
            rerank_url=rerank_url,
            top_k=top_k,
            filters=filters,
            history=history,
            source_provider=source_provider,
            domain=domain,
            on_turn=on_turn,
            retrieval_query=retrieval_query,
            user_memory=user_memory,
        )
        extra.update(run_extra)
        return answer, citations, documents, intent, extra

    # ---- CHAT: grounded synthesis via AgenticRAGLoop (degrade to pipeline) ----
    if strategy is RouteStrategy.CHAT:
        if llm is not None:
            answer, citations, documents, intent, run_extra = await _run_agentic_rag(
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
            extra.update(run_extra)
            return answer, citations, documents, intent, extra
        extra.setdefault("route_degraded", "no_llm")
        return await _auto_search_pipeline(
            query,
            llm=llm,
            search_url=search_url,
            browser_search_url=browser_search_url,
            rerank_url=rerank_url,
            top_k=top_k,
            filters=filters,
            history=history,
            source_provider=source_provider,
            extra=extra,
            domain=domain,
            retrieval_query=retrieval_query,
        )


def _trim_history(history: list, max_messages: int = MAX_HISTORY_MESSAGES) -> list:
    """Keep only the tail of chat history to avoid overflowing the LLM context."""
    if len(history) <= max_messages:
        return history
    return history[-max_messages:]


# Search mode stacks long <information> observations on top of history each turn,
# so cap threaded history tighter than MAX_HISTORY_MESSAGES.
SEARCH_AGENT_HISTORY_MESSAGES = 6


def _build_search_agent_messages(query: str, history: list) -> list[dict[str, str]]:
    """Build the SearchAgentLoop message buffer: capped prior turns + the query.

    History is capped to the last ``SEARCH_AGENT_HISTORY_MESSAGES`` messages and
    mapped to ``{"role", "content"}`` dicts; the current user query is appended
    last. ``SearchAgentLoop._with_system_prompt`` prepends the system prompt.
    """
    capped = _trim_history(history, max_messages=SEARCH_AGENT_HISTORY_MESSAGES)
    messages = [{"role": m.role, "content": m.content} for m in capped]
    messages.append({"role": "user", "content": query})
    return messages


_SOURCE_PROVIDER_LABELS = {
    "auto": "Auto (internal + web)",
    "retrieval": "Local Retrieval",
    "serpapi": "SerpAPI",
    "browser": "Browser Retrieval",
    "all": "All Active Sources",
}


# Default provider set when the user does not pick a source: fan out to internal
# RAG + fast web search, merged. Browser is excluded (too slow for the default).
_DEFAULT_FANOUT_PROVIDERS = ["retrieval", "serpapi"]


def _source_providers_for(source_provider: str) -> list[str]:
    if source_provider == "all":
        return ["retrieval", "serpapi", "browser"]
    if source_provider == "auto":
        return list(_DEFAULT_FANOUT_PROVIDERS)
    return [source_provider]


_WEB_PROVIDERS = {"serpapi"}


def _is_web_provider(source_provider: str) -> bool:
    """Returns True for providers that return URL snippets needing full-page fetch."""
    return source_provider in _WEB_PROVIDERS


def _category_search_fns(provider: str, **search_kwargs):
    """(search_fn, restricted_fn) for one web provider; restricted is None
    when the setting is off or the provider cannot take site: operators."""

    async def provider_search(query: str, page_size: int) -> list[SearchPage]:
        return await search_tool(
            query, provider=provider, page_size=page_size, **search_kwargs
        )

    restrictable = provider in RESTRICTABLE_PROVIDERS and category_sites_enabled()
    return provider_search, (provider_search if restrictable else None)


def _domain_list(domain: "str | tuple[str, ...]") -> list[str]:
    return [domain] if isinstance(domain, str) else list(domain)


def _tool_provider_for(source_provider: str):
    return "retrieval" if source_provider == "browser" else source_provider


def _source_label(source_provider: str) -> str:
    return _SOURCE_PROVIDER_LABELS.get(source_provider, source_provider)


async def _run_direct_search(
    query: str,
    *,
    source_provider: str,
    search_url: str,
    browser_search_url: str | None = None,
    rerank_url: str | None = None,
    top_k: int,
    filters: dict | None = None,
    domain: "str | tuple[str, ...]" = "web",
) -> list[ContextDocument]:
    # Over-fetch so MMR has candidates beyond top_k to diversify from.
    fetch_k = top_k * 2
    domains = _domain_list(domain)
    # Several categories have no single hint; the browser gets the raw query.
    browser_query = (
        query if len(domains) > 1 else prepare_domain_query(query, domains[0])
    )
    documents: list[ContextDocument] = []
    for provider in _source_providers_for(source_provider):
        if provider == "browser":
            if browser_search_url:
                browser_docs = await _run_browser_search(
                    query,
                    browser_search_url=browser_search_url,
                    top_k=fetch_k,
                    existing_count=len(documents),
                )
                documents.extend(browser_docs)
            continue
        # Hint web providers only: appending a topic word to a corpus query
        # upweights documents containing that word rather than focusing the
        # search. Not _is_web_provider — that set is {"serpapi"} and means
        # "needs full-page fetch", so it excludes google and serper.
        if provider == "retrieval":
            provider_query = query
            pages = await search_tool(
                query,
                provider=provider,
                search_url=search_url,
                page_size=fetch_k,
                # Access filters apply to the internal corpus only.
                filters=filters,
            )
        else:
            search_fn, restricted_fn = _category_search_fns(
                provider, search_url=search_url
            )
            category = await search_categories(
                query,
                domains=domains,
                page_size=fetch_k,
                search_fn=search_fn,
                restricted_fn=restricted_fn,
            )
            pages = category.pages
            provider_query = category.executed_queries[0]
        if _is_web_provider(provider):
            pages = await fetch_pages_concurrently(pages, max_chars=2000)
        documents.extend(
            _documents_from_search_pages(
                pages,
                source_provider=provider,
                query=provider_query,
                start_index=len(documents) + 1,
            )
        )
    # Sidecar: add browser when it isn't already the primary or part of "all".
    # "auto" (internal + serpapi) deliberately excludes the slow browser.
    if browser_search_url and source_provider not in {"browser", "all", "auto"}:
        browser_docs = await _run_browser_search(
            browser_query,
            browser_search_url=browser_search_url,
            top_k=fetch_k,
            existing_count=len(documents),
        )
        documents.extend(browser_docs)
    return await _rank_documents(documents, query, rerank_url, top_k)


async def _run_browser_search(
    query: str,
    *,
    browser_search_url: str,
    top_k: int,
    existing_count: int,
) -> list[ContextDocument]:
    """Call a running web_search_browser /retrieve server and convert results to ContextDocuments."""
    try:
        pages = await search_tool(
            query,
            provider="retrieval",
            search_url=browser_search_url,
            page_size=top_k,
        )
    except Exception as exc:
        logger.warning("Browser search failed for %r: %s", query, exc)
        return []
    return _documents_from_search_pages(
        pages,
        source_provider="browser",
        query=query,
        start_index=existing_count + 1,
    )


async def _rerank_documents(
    docs: list[ContextDocument],
    query: str,
    rerank_url: str,
) -> list[ContextDocument]:
    """Compatibility wrapper around the shared ranking policy."""
    return await _rank_documents(docs, query, rerank_url, len(docs))


async def _rank_documents(
    documents: list[ContextDocument],
    query: str,
    rerank_url: str | None,
    top_k: int,
) -> list[ContextDocument]:
    """Adapt web documents to the shared default ranking policy."""
    candidates = CandidateSet(
        query=query,
        provider="web",
        candidates=[
            SearchResult(
                contents=document.content,
                title=document.title,
                url=document.url,
                score=document.score,
                metadata=document.metadata,
            )
            for document in documents
        ],
    )
    reranker = (
        RerankHTTPRankingStage(
            rerank_url,
            document_contents=lambda candidate: (
                f"{candidate.title}\n{candidate.contents}"
            ),
            send_top_k=False,
        )
        if rerank_url
        else None
    )
    ranked = await DefaultRankingStage(reranker=reranker).rank(query, candidates, top_k)
    return _RankedDocumentList(ranked.evidence, ranked.metadata)


def _provider_error_doc(provider: str, message: str) -> ContextDocument:
    """A placeholder doc marking a provider that failed/timed out. Filtered from
    results; its presence signals 'unreachable' when no real docs were found."""
    return ContextDocument(
        id="D0",
        title="Search error",
        content=message,
        url=None,
        score=0.0,
        metadata={
            "source_provider": provider,
            "source": _source_label(provider),
            "error": True,
        },
    )


async def _finalize_hybrid(
    documents: list[ContextDocument],
    *,
    executed_queries: list[str],
    query: str,
    rerank_url: str | None,
    top_k: int,
) -> _HybridSearchResult:
    real = [d for d in documents if not d.metadata.get("error")]
    errored = [d for d in documents if d.metadata.get("error")]
    if not real:
        status = "unreachable" if errored else "empty"
        return _HybridSearchResult(
            executed_queries=executed_queries,
            documents=[],
            status=status,
            ranking={"operations": [], "candidate_count": 0},
        )
    diversified = await _rank_documents(real, query, rerank_url, top_k)
    ranking = _ranking_metadata(diversified, fallback_operations=["hybrid_ranking"])
    return _HybridSearchResult(
        executed_queries=executed_queries,
        documents=_reindex_documents(diversified),
        status="ok" if diversified else "empty",
        ranking=ranking,
    )


async def _run_hybrid_search(
    query: str,
    *,
    llm: LLMClient | None,
    search_url: str,
    browser_search_url: str | None = None,
    rerank_url: str | None = None,
    top_k: int,
    filters: SearchFilters | None,
    source_provider: str,
    domain: "str | tuple[str, ...]" = "web",
) -> _HybridSearchResult:
    hybrid = get_timeout_policies().retrieval.web_hybrid
    domains = _domain_list(domain)
    # Several categories have no single hint; the browser gets the raw query.
    browser_query = (
        query if len(domains) > 1 else prepare_domain_query(query, domains[0])
    )
    if source_provider == "retrieval":
        # Path A — corpus retrieval with its own query expansion pipeline.
        # Over-fetch so MMR has candidates beyond top_k to diversify from.
        search_result = await run_expanded_search(
            query,
            llm=llm,
            search_url=search_url,
            top_k=top_k * 2,
            filters=filters,
            expand=True,
        )
        context = build_context_bundle(
            query,
            search_result.results,
            max_documents=top_k * 2,
        )
        diversified = await _rank_documents(context.documents, query, None, top_k)
        ranking = _ranking_metadata(diversified, fallback_operations=["hybrid_ranking"])
        return _HybridSearchResult(
            executed_queries=search_result.executed_queries,
            documents=[
                _document_with_metadata(
                    doc,
                    source_provider=source_provider,
                    query=query,
                    entry_point="hybrid_search",
                )
                for doc in diversified
            ],
            status="ok" if diversified else "empty",
            ranking=ranking,
        )

    if source_provider == "browser":
        # Path B-browser — playwright browser server; no query expansion (too slow).
        browser_docs: list[ContextDocument] = []
        if browser_search_url:
            browser_docs = await _run_browser_search(
                browser_query,
                browser_search_url=browser_search_url,
                top_k=top_k * 2,
                existing_count=0,
            )
        diversified_b = await _rank_documents(browser_docs, query, rerank_url, top_k)
        ranking = _ranking_metadata(
            diversified_b, fallback_operations=["hybrid_ranking"]
        )
        return _HybridSearchResult(
            executed_queries=[query],
            documents=_reindex_documents(diversified_b),
            status="ok" if diversified_b else "empty",
            ranking=ranking,
        )

    executed_queries = _expanded_queries(query, llm)

    async def _fetch_provider(provider: str) -> list[ContextDocument]:
        if provider == "browser":
            if not browser_search_url:
                return []
            # IDs are globally reassigned by _finalize_hybrid -> _reindex_documents, so starting at 0 here is safe.
            return await _run_browser_search(
                browser_query,
                browser_search_url=browser_search_url,
                top_k=top_k * 2,
                existing_count=0,
            )
        # One hint per dispatched query. Applied here rather than before
        # _expanded_queries: hinting the base query would feed the topic word
        # to the LLM expander and duplicate it into every variant. The corpus
        # is never hinted — a topic word there is just another scored term.
        if provider == "retrieval":
            dispatched = list(executed_queries)
            page_lists: list[list[SearchPage]] = list(
                await asyncio.gather(
                    *[
                        search_tool(
                            eq,
                            provider=provider,
                            search_url=search_url,
                            page_size=top_k,
                            timeout_seconds=hybrid.provider_timeout_seconds,
                            max_retries=hybrid.provider_max_retries,
                            filters=_filters_payload(filters),
                        )
                        for eq in executed_queries
                    ]
                )
            )
        else:
            # One category search per expanded query, applied after expansion:
            # hinting the base query would feed the hint to the LLM expander.
            search_fn, restricted_fn = _category_search_fns(
                provider,
                search_url=search_url,
                timeout_seconds=hybrid.provider_timeout_seconds,
                max_retries=hybrid.provider_max_retries,
            )
            # Leaves a quarter of the leg budget for SerpAPI page fetch.
            budget = 0.75 * hybrid.provider_wait_seconds
            if len(domains) == 1:
                results = await asyncio.gather(
                    *[
                        search_category(
                            eq,
                            domain=domains[0],
                            page_size=top_k,
                            search_fn=search_fn,
                            restricted_fn=restricted_fn,
                            time_budget=budget,
                        )
                        for eq in executed_queries
                    ]
                )
            else:
                results = await asyncio.gather(
                    search_categories(
                        executed_queries[0],
                        domains=domains,
                        page_size=top_k,
                        search_fn=search_fn,
                        restricted_fn=restricted_fn,
                        time_budget=budget,
                    ),
                    *[
                        # Variants run plain: categories apply to the original
                        # query only.
                        search_category(
                            eq,
                            domain="web",
                            page_size=top_k,
                            search_fn=search_fn,
                            time_budget=budget,
                        )
                        for eq in executed_queries[1:]
                    ],
                )
            dispatched = [r.executed_queries[0] for r in results]
            page_lists = [r.pages for r in results]
        if _is_web_provider(provider):
            all_pages = [p for pages in page_lists for p in pages]
            enriched = await fetch_pages_concurrently(all_pages, max_chars=2000)
            it = iter(enriched)
            page_lists = [list(islice(it, len(pages))) for pages in page_lists]
        docs: list[ContextDocument] = []
        for dispatched_query, pages in zip(dispatched, page_lists):
            docs.extend(
                _documents_from_search_pages(
                    pages,
                    source_provider=provider,
                    query=dispatched_query,
                    start_index=len(docs) + 1,
                    entry_point="hybrid_search",
                )
            )
        if provider == "retrieval":
            # Paired with the `_filters_payload` sent above: the retrieval
            # server may ignore the `filters` field (retrieval_demo.py and retrieval_hybrid.py do),
            # so what it returned is checked here rather than by each caller of
            # `_run_hybrid_search` — one of which was missed and leaked.
            docs = _enforce_access(docs, filters)
        return docs

    async def _fetch_provider_guarded(provider: str) -> list[ContextDocument]:
        try:
            return await asyncio.wait_for(
                _fetch_provider(provider), timeout=hybrid.provider_wait_seconds
            )
        except Exception as exc:  # timeout or provider error → mark unreachable
            logger.warning("Provider %s failed/timed out: %s", provider, exc)
            return [_provider_error_doc(provider, str(exc))]

    def _has_usable(docs: list[ContextDocument]) -> bool:
        return any(not doc.metadata.get("error") for doc in docs)

    async def _fetch_web_with_fallback() -> list[ContextDocument]:
        """Cascade the web leg for 'auto': try fast web search (SerpAPI) first;
        if it yields no usable results (missing key, error, or empty), fall back
        to the browser provider. Keeps internal+web hybrid useful without a key."""
        web_docs = await _fetch_provider_guarded("serpapi")
        if _has_usable(web_docs):
            return web_docs
        if browser_search_url:
            browser_docs = await _fetch_provider_guarded("browser")
            if _has_usable(browser_docs):
                return browser_docs
        return web_docs  # propagate error doc so status reflects 'unreachable'

    if source_provider == "auto":
        # Local retrieval ∥ (SerpAPI → browser fallback); MMR picks top_k below.
        legs = await asyncio.gather(
            _fetch_provider_guarded("retrieval"),
            _fetch_web_with_fallback(),
        )
    else:
        legs = await asyncio.gather(
            *[
                _fetch_provider_guarded(provider)
                for provider in _source_providers_for(source_provider)
            ]
        )
    documents = [doc for docs in legs for doc in docs]
    return await _finalize_hybrid(
        documents,
        executed_queries=executed_queries,
        query=query,
        rerank_url=rerank_url,
        top_k=top_k,
    )


def _expanded_queries(query: str, llm: LLMClient | None) -> list[str]:
    if llm is None:
        expansions = []
    else:
        try:
            expansions = expand_keywords(query, llm)
        except Exception:
            logger.exception("Query expansion failed for hybrid web search")
            expansions = []
    queries = [query] + [e for e in expansions if e != query]
    temporal = with_temporal_context(query)
    if temporal != query and temporal not in queries:
        queries.append(temporal)
    return queries


def _documents_from_search_pages(
    pages: list[SearchPage],
    *,
    source_provider: str,
    query: str,
    start_index: int = 1,
    entry_point: str = "search_tool",
) -> list[ContextDocument]:
    documents: list[ContextDocument] = []
    # A blank page is an empty-message provider timeout: an empty result, not a
    # "Result N" source that would also count as usable and skip the fallback.
    real_pages = [page for page in pages if not page.is_blank]
    for offset, page in enumerate(real_pages):
        index = start_index + offset
        documents.append(
            ContextDocument(
                id=f"D{index}",
                title=page.title
                or ("Search error" if page.error else f"Result {index}"),
                content=page.error or page.summary or "No summary available.",
                url=page.url or None,
                score=page.score,
                metadata={
                    # Retrieval metadata first so the labels below win on a
                    # key clash, but the document's own acl survives.
                    **(page.metadata or {}),
                    "entry_point": entry_point,
                    "source": _source_label(source_provider),
                    "source_provider": source_provider,
                    "query": query,
                    "error": bool(page.error),
                },
            )
        )
    return documents


def _document_with_metadata(
    document: ContextDocument,
    *,
    source_provider: str,
    query: str,
    entry_point: str,
) -> ContextDocument:
    return ContextDocument(
        id=document.id,
        title=document.title,
        content=document.content,
        url=document.url,
        score=document.score,
        metadata={
            **document.metadata,
            "entry_point": entry_point,
            # Prefer the document's real per-corpus/per-doc source when the
            # retrieval layer supplied one; otherwise fall back to the provider
            # label ("Local Retrieval"). source_provider always records which
            # provider fetched the document.
            "source": document.metadata.get("source") or _source_label(source_provider),
            "source_provider": source_provider,
            "query": query,
        },
    )


def _reindex_documents(documents: list[ContextDocument]) -> list[ContextDocument]:
    return [
        ContextDocument(
            id=f"D{index}",
            title=document.title,
            content=document.content,
            url=document.url,
            score=document.score,
            metadata={**document.metadata, "mmr_rank": index},
        )
        for index, document in enumerate(documents, 1)
    ]


def _search_only_answer(
    label: str,
    *,
    queries: list[str],
    documents: list[ContextDocument],
    source_provider: str,
) -> str:
    query_lines = "\n".join(f"- {query}" for query in queries)
    if not documents:
        return (
            f"{label} returned no results from {_source_label(source_provider)}.\n\n"
            f"Executed queries:\n{query_lines}"
        )
    citation_list = ", ".join(doc.citation for doc in documents)
    return (
        f"{label} returned {len(documents)} result(s) from "
        f"{_source_label(source_provider)}.\n\n"
        f"Executed queries:\n{query_lines}\n\n"
        f"Open the Sources panel to inspect {citation_list}."
    )
