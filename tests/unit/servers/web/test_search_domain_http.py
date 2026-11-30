"""HTTP surface for the 20-category search-source taxonomy.

Covers the request field, its validation, the registry endpoint that feeds the
UI selector, and where the topic hint is applied. The load-bearing rule is that
hints reach web providers only: appending a topic word to a corpus query
upweights documents containing that word rather than focusing the search.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.config.timeouts import WebHybridPolicy
from src.app.http.web_app import (
    AgentExperienceRequest,
    _reject_domain_for_mode,
    _run_direct_search,
    _run_hybrid_search,
    create_web_app,
)
from src.internal.core.tools.search import (
    AVAILABLE_DOMAINS,
    DOMAIN_CATEGORIES,
    DOMAIN_REGISTRY,
    SearchPage,
    normalize_search_domain,
    prepare_domain_query,
    restricted_query,
)
import src.app.http.web_app as web_app
from src.internal.service import web_search_flow_service


@pytest.fixture
def client():
    with TestClient(create_web_app()) as c:
        yield c


# --- request field and registry endpoint ------------------------------------


def test_domain_defaults_to_web():
    assert AgentExperienceRequest(query="q").domain == "web"


def test_registry_endpoint_lists_all_domains_in_order(client):
    body = client.get("/api/search-domains").json()
    assert [d["name"] for d in body["domains"]] == AVAILABLE_DOMAINS
    assert len(body["domains"]) == 20


def test_registry_endpoint_carries_descriptions(client):
    body = client.get("/api/search-domains").json()
    by_name = {d["name"]: d["description"] for d in body["domains"]}
    assert by_name["financial"] == DOMAIN_REGISTRY["financial"].description


def test_registry_endpoint_groups_domains_into_families(client):
    body = client.get("/api/search-domains").json()
    assert body["categories"] == [
        {"category": key, "name": name} for key, name in DOMAIN_CATEGORIES.items()
    ]
    by_name = {d["name"]: d["category"] for d in body["domains"]}
    assert by_name["web"] == ""
    assert by_name["academic"] == "research"
    assert by_name["legal"] == "government"


def test_registry_endpoint_lists_each_category_tools(client):
    body = client.get("/api/search-domains").json()
    tools = {d["name"]: d["tools"] for d in body["domains"]}
    assert tools["academic"] == ["search_arxiv"]
    assert tools["financial"] == [
        "get_stock_quote",
        "get_crypto_price",
        "convert_currency",
    ]
    assert tools["news"] == []


def test_invalid_domain_is_rejected(client):
    r = client.post("/api/agent", json={"query": "q", "domain": "nonsense"})
    assert r.status_code == 400
    assert "domain must be one of" in r.json()["detail"]


# --- direct search ----------------------------------------------------------


async def _passthrough_fetch(pages, **_kwargs):
    return pages


def _capture_search_tool(seen: dict[str, str]):
    async def fake_search_tool(query, *, provider, **_kwargs):
        seen[provider] = query
        return [SearchPage(title="t", url="http://x", summary="c")]

    return fake_search_tool


def _patch_providers(monkeypatch, seen: dict[str, str]) -> None:
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.search_tool",
        _capture_search_tool(seen),
    )
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.fetch_pages_concurrently",
        _passthrough_fetch,
    )


@pytest.mark.asyncio
async def test_direct_search_hints_web_providers(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "0")
    seen: dict[str, str] = {}
    _patch_providers(monkeypatch, seen)
    await _run_direct_search(
        "etf fees",
        source_provider="serpapi",
        search_url="http://x/retrieve",
        top_k=2,
        domain="financial",
    )
    assert seen["serpapi"] == "etf fees financial market data filings"


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["google", "serper"])
async def test_direct_search_hints_providers_outside_web_provider_set(
    monkeypatch, provider
):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "0")
    # _WEB_PROVIDERS is {"serpapi"} and means "needs full-page fetch".
    # google and serper are absent from it but must still be hinted.
    seen: dict[str, str] = {}
    _patch_providers(monkeypatch, seen)
    await _run_direct_search(
        "etf fees",
        source_provider=provider,
        search_url="http://x/retrieve",
        top_k=2,
        domain="financial",
    )
    assert seen[provider] == "etf fees financial market data filings"


@pytest.mark.asyncio
async def test_direct_search_leaves_the_corpus_query_raw(monkeypatch):
    seen: dict[str, str] = {}
    _patch_providers(monkeypatch, seen)
    await _run_direct_search(
        "etf fees",
        source_provider="retrieval",
        search_url="http://x/retrieve",
        top_k=2,
        domain="financial",
    )
    assert seen["retrieval"] == "etf fees"


@pytest.mark.asyncio
@pytest.mark.parametrize("domain", ["web", "general"])
async def test_direct_search_web_domain_is_a_no_op(monkeypatch, domain):
    seen: dict[str, str] = {}
    _patch_providers(monkeypatch, seen)
    await _run_direct_search(
        "etf fees",
        source_provider="serpapi",
        search_url="http://x/retrieve",
        top_k=2,
        domain=domain,
    )
    assert seen["serpapi"] == "etf fees"


# --- hybrid search ----------------------------------------------------------


@pytest.mark.asyncio
async def test_hybrid_hints_each_expanded_query_exactly_once(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "0")
    seen: list[str] = []

    async def fake_search_tool(query, *, provider, **_kwargs):
        if provider != "retrieval":
            seen.append(query)
        return [SearchPage(title="t", url="http://x", summary="c")]

    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.search_tool", fake_search_tool
    )
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.fetch_pages_concurrently",
        _passthrough_fetch,
    )
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service._expanded_queries",
        lambda query, llm: [query, f"{query} alt"],
    )
    await _run_hybrid_search(
        "etf fees",
        llm=None,
        search_url="http://x/retrieve",
        top_k=2,
        filters=None,
        source_provider="serpapi",
        domain="financial",
    )
    assert seen == [
        "etf fees financial market data filings",
        "etf fees alt financial market data filings",
    ]
    assert all(q.count("financial") == 1 for q in seen)


@pytest.mark.asyncio
async def test_hybrid_corpus_branch_stays_raw(monkeypatch):
    from src.internal.core.rag.session.process_search_query import SearchQueryResult

    seen: list[str] = []

    async def fake_expanded(query, **_kwargs):
        seen.append(query)
        return SearchQueryResult(
            original_query=query, executed_queries=[query], results=[]
        )

    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.run_expanded_search",
        fake_expanded,
    )
    await _run_hybrid_search(
        "etf fees",
        llm=None,
        search_url="http://x/retrieve",
        top_k=2,
        filters=None,
        source_provider="retrieval",
        domain="financial",
    )
    assert seen == ["etf fees"]


# --- category source sites ---------------------------------------------------


def _recording_search_tool(calls, answers=None):
    async def fake(query, *, provider, **_kwargs):
        calls.append((provider, query))
        return list((answers or {}).get(query, []))

    return fake


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["serpapi", "google", "serper"])
async def test_direct_search_scopes_web_providers_then_falls_back(
    monkeypatch, provider
):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "1")
    calls: list = []
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.search_tool",
        _recording_search_tool(calls),
    )
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.fetch_pages_concurrently",
        _passthrough_fetch,
    )
    await _run_direct_search(
        "etf fees",
        source_provider=provider,
        search_url="http://x/retrieve",
        top_k=2,
        domain="financial",
    )
    assert calls == [
        (provider, restricted_query("etf fees", "financial")),
        (provider, "etf fees financial market data filings"),
    ]


@pytest.mark.asyncio
async def test_direct_search_corpus_leg_stays_raw(monkeypatch):
    calls: list = []
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.search_tool",
        _recording_search_tool(calls),
    )
    await _run_direct_search(
        "etf fees",
        source_provider="retrieval",
        search_url="http://x/retrieve",
        top_k=2,
        domain="financial",
    )
    assert calls == [("retrieval", "etf fees")]


@pytest.mark.asyncio
async def test_direct_search_setting_off_issues_todays_query(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "0")
    calls: list = []
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.search_tool",
        _recording_search_tool(calls),
    )
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.fetch_pages_concurrently",
        _passthrough_fetch,
    )
    await _run_direct_search(
        "etf fees",
        source_provider="serpapi",
        search_url="http://x/retrieve",
        top_k=2,
        domain="financial",
    )
    assert calls == [("serpapi", "etf fees financial market data filings")]


@pytest.mark.asyncio
async def test_direct_search_tags_documents_with_their_leg(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "1")
    scoped = restricted_query("etf fees", "financial")
    answers = {
        scoped: [
            SearchPage(title=f"t{i}", url=f"https://sec.gov/{i}", summary="c")
            for i in range(3)
        ]
    }
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.search_tool",
        _recording_search_tool([], answers),
    )
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.fetch_pages_concurrently",
        _passthrough_fetch,
    )
    docs = await _run_direct_search(
        "etf fees",
        source_provider="serpapi",
        search_url="http://x/retrieve",
        top_k=3,
        domain="financial",
    )
    assert docs and all(d.metadata["category_leg"] == "restricted" for d in docs)


@pytest.mark.asyncio
async def test_direct_search_keeps_leg_tags_through_the_real_page_fetch(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "1")
    scoped = restricted_query("etf fees", "financial")
    answers = {
        scoped: [
            SearchPage(title=f"t{i}", url=f"https://sec.gov/{i}", summary="snippet")
            for i in range(3)
        ]
    }

    async def fake_fetch_url(url, **_kwargs):
        return "FETCHED BODY"

    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.search_tool",
        _recording_search_tool([], answers),
    )
    monkeypatch.setattr("src.internal.core.tools.search.fetch_url", fake_fetch_url)
    docs = await _run_direct_search(
        "etf fees",
        source_provider="serpapi",
        search_url="http://x/retrieve",
        top_k=3,
        domain="financial",
    )
    assert docs
    assert all(d.metadata["category_leg"] == "restricted" for d in docs)
    assert all("FETCHED BODY" in d.content for d in docs)


@pytest.mark.asyncio
async def test_hybrid_scopes_each_expanded_query_once(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "1")
    calls: list = []
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.search_tool",
        _recording_search_tool(calls),
    )
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.fetch_pages_concurrently",
        _passthrough_fetch,
    )
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service._expanded_queries",
        lambda query, llm: [query, f"{query} alt"],
    )
    await _run_hybrid_search(
        "etf fees",
        llm=None,
        search_url="http://x/retrieve",
        top_k=2,
        filters=None,
        source_provider="all",
        domain="financial",
    )
    web = [q for p, q in calls if p == "serpapi"]
    assert sorted(web) == sorted(
        [
            restricted_query("etf fees", "financial"),
            "etf fees financial market data filings",
            restricted_query("etf fees alt", "financial"),
            "etf fees alt financial market data filings",
        ]
    )
    assert sorted(q for p, q in calls if p == "retrieval") == [
        "etf fees",
        "etf fees alt",
    ]


def _small_hybrid_wait(monkeypatch, wait_seconds: float) -> None:
    policies = SimpleNamespace(
        retrieval=SimpleNamespace(
            web_hybrid=WebHybridPolicy(
                provider_timeout_seconds=1.0,
                provider_max_retries=1,
                provider_wait_seconds=wait_seconds,
            )
        )
    )
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.get_timeout_policies",
        lambda: policies,
    )


@pytest.mark.asyncio
async def test_hybrid_slow_fallback_keeps_restricted_results(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "1")
    scoped = restricted_query("etf fees", "financial")

    async def fake(query, *, provider, **_kwargs):
        if query == scoped:
            return [SearchPage(title="t", url="https://sec.gov/a", summary="c")]
        await asyncio.sleep(5)  # the suffix fallback outlives the leg budget
        return []

    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.search_tool", fake
    )
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.fetch_pages_concurrently",
        _passthrough_fetch,
    )
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service._expanded_queries",
        lambda query, llm: [query],
    )
    _small_hybrid_wait(monkeypatch, 0.2)
    result = await asyncio.wait_for(
        _run_hybrid_search(
            "etf fees",
            llm=None,
            search_url="http://x/retrieve",
            top_k=2,
            filters=None,
            source_provider="serpapi",
            domain="financial",
        ),
        timeout=2.0,
    )
    assert result.status != "unreachable"
    assert [d.url for d in result.documents] == ["https://sec.gov/a"]
    assert result.documents[0].metadata["category_leg"] == "restricted"


@pytest.mark.asyncio
async def test_hybrid_auto_browser_fallback_gets_the_suffix_query(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "1")
    calls: list = []
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.search_tool",
        _recording_search_tool(calls),
    )
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service._expanded_queries",
        lambda query, llm: [query],
    )
    browser_queries: list[str] = []

    async def fake_browser(query, **_kwargs):
        browser_queries.append(query)
        return []

    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service._run_browser_search", fake_browser
    )
    await _run_hybrid_search(
        "etf fees",
        llm=None,
        search_url="http://x/retrieve",
        browser_search_url="http://browser/retrieve",
        top_k=2,
        filters=None,
        source_provider="auto",
        domain="financial",
    )
    # SerpAPI was scoped first and came back empty; the browser never is.
    assert ("serpapi", restricted_query("etf fees", "financial")) in calls
    assert browser_queries == ["etf fees financial market data filings"]


# --- mode guard -------------------------------------------------------------

# The guard is tested as a helper rather than by driving /api/agent to
# completion: in this environment search_agent and tool_agent already return
# 400 for want of a local model, and chat_once returns 502 for want of a
# retrieval server, so a status-code assertion would report the environment
# rather than the feature.

_NON_HONORING_MODES = ["chat_once", "chat_loop", "search_agent", "tool_agent"]


@pytest.mark.parametrize("mode", _NON_HONORING_MODES)
def test_non_honoring_mode_rejects_a_domain(mode):
    with pytest.raises(HTTPException) as exc:
        _reject_domain_for_mode("financial", mode)
    assert exc.value.status_code == 400
    assert "does not support" in exc.value.detail


@pytest.mark.parametrize("mode", _NON_HONORING_MODES)
def test_non_honoring_mode_accepts_web(mode):
    _reject_domain_for_mode("web", mode)


@pytest.mark.parametrize("mode", ["search_tool", "hybrid_search", None])
def test_honoring_modes_accept_a_domain(mode):
    _reject_domain_for_mode("financial", mode)


def test_mode_aliases_resolve_before_the_guard():
    # "agentic_rag" aliases to chat_loop, which does not honor domains.
    with pytest.raises(HTTPException):
        _reject_domain_for_mode("financial", "agentic_rag")


def test_rejection_happens_over_http_before_any_dispatch(client):
    # chat_once does no retrieval, so a 400 here cannot come from a provider.
    r = client.post(
        "/api/agent", json={"query": "q", "mode": "chat_once", "domain": "finance"}
    )
    assert r.status_code == 400
    assert "does not support" in r.json()["detail"]


# --- threading from the request body to the leaves --------------------------

# The leaf tests above prove the hint is applied correctly; these prove the
# selected domain actually arrives there from an HTTP request body.


def _capture_kwarg(monkeypatch, target: str, captured: dict) -> None:
    async def fake(query, **kwargs):
        captured["query"] = query
        captured["domain"] = kwargs.get("domain")
        return []

    monkeypatch.setattr(f"src.app.http.web_app.{target}", fake)
    monkeypatch.setattr(web_search_flow_service, target, fake)


def test_explicit_search_tool_mode_forwards_the_domain(client, monkeypatch):
    captured: dict = {}
    _capture_kwarg(monkeypatch, "_run_direct_search", captured)
    client.post(
        "/api/agent",
        json={"query": "etf fees", "mode": "search_tool", "domain": "finance"},
    )
    assert captured["domain"] == "financial"
    # The route never rewrites the query: only providers see the hint.
    assert captured["query"] == "etf fees"


def test_explicit_hybrid_mode_forwards_the_domain(client, monkeypatch):
    captured: dict = {}

    async def fake_hybrid(query, **kwargs):
        captured["query"] = query
        captured["domain"] = kwargs.get("domain")
        from src.internal.service.web_search_flow_service import _HybridSearchResult

        return _HybridSearchResult(
            executed_queries=[query], documents=[], status="empty", ranking={}
        )

    monkeypatch.setattr("src.app.http.web_app._run_hybrid_search", fake_hybrid)
    monkeypatch.setattr(
        web_search_flow_service, "_run_hybrid_search", web_app._run_hybrid_search
    )
    client.post(
        "/api/agent",
        json={"query": "etf fees", "mode": "hybrid_search", "domain": "finance"},
    )
    assert captured["domain"] == "financial"
    assert captured["query"] == "etf fees"


@pytest.mark.asyncio
async def test_auto_pipeline_forwards_the_domain_to_the_hybrid_leaf(monkeypatch):
    from src.app.http.web_app import _auto_search_pipeline
    from src.internal.service.web_search_flow_service import _HybridSearchResult

    captured: dict = {}

    async def fake_hybrid(query, **kwargs):
        captured["domain"] = kwargs.get("domain")
        return _HybridSearchResult(
            executed_queries=[query], documents=[], status="empty", ranking={}
        )

    monkeypatch.setattr("src.app.http.web_app._run_hybrid_search", fake_hybrid)
    monkeypatch.setattr(
        web_search_flow_service, "_run_hybrid_search", web_app._run_hybrid_search
    )
    await _auto_search_pipeline(
        "etf fees",
        llm=None,
        search_url="http://x/retrieve",
        browser_search_url=None,
        rerank_url=None,
        top_k=2,
        filters=None,
        history=[],
        source_provider="auto",
        extra={},
        domain="financial",
    )
    assert captured["domain"] == "financial"


def test_persisted_transcript_keeps_the_unhinted_question(client, monkeypatch):
    captured: dict = {}
    _capture_kwarg(monkeypatch, "_run_direct_search", captured)
    r = client.post(
        "/api/agent",
        json={"query": "etf fees", "mode": "search_tool", "domain": "finance"},
    )
    messages = r.json()["messages"]
    user_turns = [m["content"] for m in messages if m["role"] == "user"]
    assert user_turns == ["etf fees"]


@pytest.mark.asyncio
async def test_direct_or_escalate_forwards_the_domain_to_external_fallback(monkeypatch):
    """The direct-first auto path is the default, and it is its own function.

    Threading `domain` into its body without adding the parameter raised a
    NameError that the broad `except Exception` turned into "internal
    unreachable" rather than a visible failure, so this asserts the parameter
    exists and arrives at the external fallback.
    """
    from src.internal.service.web_search_flow_service import (
        _run_search_direct_or_escalate,
    )

    seen: list[tuple[str, str | None]] = []

    async def fake_direct(_query, **kwargs):
        seen.append((kwargs["source_provider"], kwargs.get("domain")))
        return []

    async def fake_agent(*_a, **_k):
        return ("answer", [], [], "search", {})

    monkeypatch.setattr("src.app.http.web_app._run_direct_search", fake_direct)
    monkeypatch.setattr(
        web_search_flow_service, "_run_direct_search", web_app._run_direct_search
    )
    monkeypatch.setattr("src.app.http.web_app._run_search_agent", fake_agent)
    monkeypatch.setattr(
        web_search_flow_service, "_run_search_agent", web_app._run_search_agent
    )
    await _run_search_direct_or_escalate(
        "etf fees",
        manager=object(),
        tokenizer=object(),
        llm=None,
        search_url="http://x/retrieve",
        browser_search_url=None,
        rerank_url=None,
        top_k=5,
        filters=None,
        history=[],
        source_provider="auto",
        domain="financial",
    )
    assert seen, "the direct-first path never dispatched"
    by_provider = dict(seen)
    # The corpus leg is called without a domain; web legs carry it.
    assert by_provider.get("retrieval") in (None, "web")
    assert any(d == "financial" for p, d in seen if p != "retrieval")


def test_registry_endpoint_exposes_source_metadata(client):
    domains = client.get("/api/search-domains").json()["domains"]
    assert domains[0]["name"] == "web"
    assert domains[0]["typical_sources"] == ["Web search engines"]
    academic = next(d for d in domains if d["name"] == "academic")
    assert academic["typical_sources"] == ["arXiv", "Semantic Scholar", "OpenAlex"]


@pytest.mark.parametrize("domain", ["web", "general", "health", "environment"])
def test_neutral_sources_are_accepted_by_non_search_modes(domain):
    # The route normalizes before the mode check; legacy topics become web.
    _reject_domain_for_mode(normalize_search_domain(domain), "chat_once")


def test_legacy_topic_alias_reaches_search_mode_as_web(client, monkeypatch):
    captured: dict = {}
    _capture_kwarg(monkeypatch, "_run_direct_search", captured)
    client.post(
        "/api/agent",
        json={"query": "etf fees", "mode": "search_tool", "domain": "health"},
    )
    assert captured["domain"] == "web"
    assert captured["query"] == "etf fees"


def test_registry_endpoint_exposes_source_sites(client):
    domains = {
        d["name"]: d for d in client.get("/api/search-domains").json()["domains"]
    }
    assert domains["patent"]["source_sites"] == [
        "patents.google.com",
        "uspto.gov",
        "wipo.int",
        "epo.org",
    ]
    assert domains["web"]["source_sites"] == []


@pytest.mark.asyncio
async def test_direct_search_default_sends_both_legs(monkeypatch):
    # On by default: with no setting, a site-listed category sends the
    # restricted and suffix legs; AGENTIC_SEARCH_CATEGORY_SITES=0 opts out.
    monkeypatch.delenv("AGENTIC_SEARCH_CATEGORY_SITES", raising=False)
    calls: list = []
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.search_tool",
        _recording_search_tool(calls),
    )
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.fetch_pages_concurrently",
        _passthrough_fetch,
    )
    await _run_direct_search(
        "etf fees",
        source_provider="serpapi",
        search_url="http://x/retrieve",
        top_k=2,
        domain="financial",
    )
    assert sorted(calls) == sorted(
        [
            ("serpapi", restricted_query("etf fees", "financial")),
            ("serpapi", "etf fees financial market data filings"),
        ]
    )


# --- several categories (multi-category search) ------------------------------


def test_request_domains_reach_the_search_as_a_tuple(client, monkeypatch):
    captured: dict = {}
    _capture_kwarg(monkeypatch, "_run_direct_search", captured)
    r = client.post(
        "/api/agent",
        json={
            "query": "acme earnings",
            "mode": "search_tool",
            "domains": ["finance", "news"],
        },
    )
    assert captured["domain"] == ("financial", "news")
    assert r.status_code == 200


def test_single_entry_domains_is_a_plain_domain(client, monkeypatch):
    captured: dict = {}
    _capture_kwarg(monkeypatch, "_run_direct_search", captured)
    client.post(
        "/api/agent",
        json={"query": "q", "mode": "search_tool", "domains": ["finance"]},
    )
    assert captured["domain"] == "financial"


@pytest.mark.parametrize(
    "body",
    [
        {"domains": ["financial", "news", "code", "legal"]},
        {"domains": []},
        {"domains": ["nope"]},
        {"domain": "news", "domains": ["code"]},
    ],
)
def test_bad_domains_are_rejected_before_any_search(client, monkeypatch, body):
    called = []

    async def boom(*a, **k):
        called.append(1)
        return []

    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.search_tool", boom
    )
    r = client.post("/api/agent", json={"query": "q", "mode": "search_tool", **body})
    assert r.status_code == 400
    assert called == []


def test_domains_respect_the_mode_rule(client):
    r = client.post(
        "/api/agent",
        json={"query": "q", "mode": "chat_once", "domains": ["news", "code"]},
    )
    assert r.status_code == 400


@pytest.mark.asyncio
async def test_direct_search_fans_out_and_tags_categories(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "0")
    answers = {
        prepare_domain_query("q", "news"): [
            SearchPage(title="n", url="https://shared.example/x", summary="c")
        ],
        prepare_domain_query("q", "code"): [
            SearchPage(title="c", url="https://shared.example/x", summary="c")
        ],
    }
    calls: list = []
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.search_tool",
        _recording_search_tool(calls, answers),
    )
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.fetch_pages_concurrently",
        _passthrough_fetch,
    )
    docs = await _run_direct_search(
        "q",
        source_provider="serpapi",
        search_url="http://x/retrieve",
        top_k=2,
        domain=("news", "code"),
    )
    assert sorted(q for _, q in calls) == sorted(
        [prepare_domain_query("q", "news"), prepare_domain_query("q", "code")]
    )
    assert docs and docs[0].metadata["categories"] == ["news", "code"]


@pytest.mark.asyncio
async def test_hybrid_several_categories_scope_only_the_original_query(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "0")
    calls: list = []
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.search_tool",
        _recording_search_tool(calls),
    )
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.fetch_pages_concurrently",
        _passthrough_fetch,
    )
    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service._expanded_queries",
        lambda query, llm: [query, f"{query} alt"],
    )
    browser: list = []

    async def fake_browser(query, **_k):
        browser.append(query)
        return []

    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service._run_browser_search", fake_browser
    )
    await _run_hybrid_search(
        "q",
        llm=None,
        search_url="http://x/retrieve",
        browser_search_url="http://b/retrieve",
        top_k=2,
        filters=None,
        source_provider="all",
        domain=("news", "code"),
    )
    web = sorted(q for p, q in calls if p == "serpapi")
    assert web == sorted(
        [prepare_domain_query("q", "news"), prepare_domain_query("q", "code"), "q alt"]
    )
    assert browser == ["q"]


def test_response_echoes_domains(client, monkeypatch):
    _capture_kwarg(monkeypatch, "_run_direct_search", {})
    r = client.post(
        "/api/agent",
        json={"query": "q", "mode": "search_tool", "domains": ["news", "code"]},
    )
    assert r.json()["domains"] == ["news", "code"]


def _sse_events(text: str) -> list[dict]:
    import json

    return [
        json.loads(line[len("data:") :].strip())
        for line in text.splitlines()
        if line.strip().startswith("data:") and line[len("data:") :].strip()
    ]


def test_stream_done_event_echoes_domains(client, monkeypatch):
    _capture_kwarg(monkeypatch, "_run_direct_search", {})
    r = client.post(
        "/api/agent/stream",
        json={"query": "q", "mode": "search_tool", "domains": ["news", "code"]},
    )
    assert r.status_code == 200
    done = next(e for e in _sse_events(r.text) if e["type"] == "done")
    assert done["domains"] == ["news", "code"]


def test_single_entry_domains_echoes_null(client, monkeypatch):
    _capture_kwarg(monkeypatch, "_run_direct_search", {})
    r = client.post(
        "/api/agent",
        json={"query": "q", "mode": "search_tool", "domains": ["finance"]},
    )
    assert r.status_code == 200
    assert r.json()["domains"] is None


def test_auto_mode_forwards_several_domains_to_the_search_leaf(client, monkeypatch):
    from src.internal.core.routing.intent import RouteDecision, RouteStrategy

    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.recognize_intent",
        lambda *a, **k: RouteDecision(RouteStrategy.SEARCH),
    )
    captured: dict = {}

    async def fake_search(query, **kwargs):
        captured["domain"] = kwargs.get("domain")
        return "answer", [], [], "search", {}

    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service._run_search_direct_or_escalate",
        fake_search,
    )
    client.post("/api/agent", json={"query": "q", "domains": ["news", "code"]})
    assert captured["domain"] == ("news", "code")


# --- domains=["auto"] -------------------------------------------------------


def _patch_resolver(monkeypatch, selected, status="ok"):
    seen: list = []

    async def fake_resolve(query, domains):
        seen.append((query, domains))
        if domains == ["auto"]:
            return list(selected), {"selected": list(selected), "status": status}
        return domains, None

    monkeypatch.setattr("src.app.http.web_app.resolve_auto_domains", fake_resolve)
    return seen


def test_auto_domains_resolve_before_the_search(client, monkeypatch):
    seen = _patch_resolver(monkeypatch, ["news", "code"])
    captured: dict = {}
    _capture_kwarg(monkeypatch, "_run_direct_search", captured)
    r = client.post(
        "/api/agent",
        json={"query": "acme", "mode": "search_tool", "domains": ["auto"]},
    )
    assert r.status_code == 200
    assert seen == [("acme", ["auto"])]
    assert captured["domain"] == ("news", "code")
    assert r.json()["domains"] == ["news", "code"]
    assert r.json()["auto_domains"] == {"selected": ["news", "code"], "status": "ok"}


def test_single_category_auto_travels_as_a_str_and_is_echoed(client, monkeypatch):
    _patch_resolver(monkeypatch, ["news"])
    captured: dict = {}
    _capture_kwarg(monkeypatch, "_run_direct_search", captured)
    r = client.post(
        "/api/agent", json={"query": "q", "mode": "search_tool", "domains": ["auto"]}
    )
    assert captured["domain"] == "news"
    assert isinstance(captured["domain"], str)
    assert r.json()["domains"] == ["news"]


def test_request_without_auto_reports_no_auto_domains(client, monkeypatch):
    _capture_kwarg(monkeypatch, "_run_direct_search", {})
    r = client.post(
        "/api/agent",
        json={"query": "q", "mode": "search_tool", "domains": ["news", "code"]},
    )
    assert r.json()["auto_domains"] is None


def test_stream_done_event_carries_auto_domains(client, monkeypatch):
    _patch_resolver(monkeypatch, ["news", "code"])
    _capture_kwarg(monkeypatch, "_run_direct_search", {})
    r = client.post(
        "/api/agent/stream",
        json={"query": "q", "mode": "search_tool", "domains": ["auto"]},
    )
    done = next(e for e in _sse_events(r.text) if e["type"] == "done")
    assert done["auto_domains"] == {"selected": ["news", "code"], "status": "ok"}
    assert done["domains"] == ["news", "code"]
    r = client.post(
        "/api/agent/stream",
        json={"query": "q", "mode": "search_tool", "domains": ["news", "code"]},
    )
    done = next(e for e in _sse_events(r.text) if e["type"] == "done")
    assert "auto_domains" in done and done["auto_domains"] is None


def test_unavailable_auto_still_searches_web(client, monkeypatch):
    _patch_resolver(monkeypatch, ["web"], status="unavailable")
    captured: dict = {}
    _capture_kwarg(monkeypatch, "_run_direct_search", captured)
    r = client.post(
        "/api/agent", json={"query": "q", "mode": "search_tool", "domains": ["auto"]}
    )
    assert r.status_code == 200
    assert captured["domain"] == "web"
    assert r.json()["auto_domains"]["status"] == "unavailable"


def test_auto_mixed_with_names_is_rejected_before_any_search(client, monkeypatch):
    called = []

    async def boom(*a, **k):
        called.append(1)
        return []

    monkeypatch.setattr(
        "src.internal.service.web_search_flow_service.search_tool", boom
    )
    r = client.post(
        "/api/agent",
        json={"query": "q", "mode": "search_tool", "domains": ["auto", "news"]},
    )
    assert r.status_code == 400
    assert "auto" in r.json()["detail"]
    assert called == []


@pytest.mark.parametrize("mode", ["chat_once", "standard", "tool_agent"])
@pytest.mark.parametrize("domains", [["auto"], [" AUTO "]])
def test_auto_on_a_non_search_mode_is_rejected_before_resolving(
    client, monkeypatch, mode, domains
):
    seen = _patch_resolver(monkeypatch, ["web"])
    r = client.post("/api/agent", json={"query": "q", "mode": mode, "domains": domains})
    assert r.status_code == 400
    assert "automatic search sources" in r.json()["detail"]
    assert seen == []


@pytest.mark.parametrize("mode", [None, "search_tool"])
def test_auto_on_omitted_or_search_mode_still_resolves(client, monkeypatch, mode):
    seen = _patch_resolver(monkeypatch, ["web"])
    _capture_kwarg(monkeypatch, "_run_direct_search", {})
    body = {"query": "q", "domains": ["auto"]}
    if mode:
        body["mode"] = mode
    r = client.post("/api/agent", json=body)
    assert r.status_code == 200
    assert seen == [("q", ["auto"])]
