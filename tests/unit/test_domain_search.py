"""Domain features delegate to existing repository tools and search helpers."""

import asyncio
import json

import pytest

from src.internal.core.tools.base import FunctionTool, InvalidToolInput, ToolEffect
from src.internal.core.tools.search import DomainSearch
from src.internal.core.tools.search import SearchPage
from src.internal.core.tools.search import AVAILABLE_DOMAINS
from src.internal.core.tools.search import restricted_query


@pytest.fixture
def service():
    calls = []

    async def web(query, *, page_size, **kwargs):
        calls.append(("web", query, page_size))
        return [SearchPage(title="Page", summary="Body", url="https://example.test")]

    async def quote(symbol):
        calls.append(("quote", symbol))
        return json.dumps({"symbol": symbol, "price": 123})

    async def paper(query, limit=3):
        calls.append(("paper", query, limit))
        return json.dumps(
            [{"title": query, "content": "Abstract", "url": "https://paper.test"}]
        )

    async def fetch(url, *, max_length):
        calls.append(("fetch", url, max_length))
        return "Extracted text"

    tools = [
        FunctionTool(
            quote,
            name="get_stock_quote",
            description="Stock quote",
            parameters={
                "type": "object",
                "properties": {"symbol": {"type": "string", "description": "Ticker"}},
                "required": ["symbol"],
            },
            effect=ToolEffect.READ_ONLY,
        ),
        FunctionTool(
            paper,
            name="search_arxiv",
            description="Papers",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
            effect=ToolEffect.READ_ONLY,
            citeable=True,
        ),
    ]
    return DomainSearch(web_search_fn=web, tools=tools, fetch_fn=fetch), calls


def test_discovery_uses_real_schemas_and_all_domains(service):
    client, calls = service
    for domain in AVAILABLE_DOMAINS:
        directory = client.get_sub_domains([domain])["domains"][0]
        assert directory["domain"] == domain
        assert directory["sub_domains"][0]["sub_domain"] == f"{domain}.web"
    finance = client.get_sub_domains(["Finance"])["domains"][0]["sub_domains"]
    quote = next(item for item in finance if item["sub_domain"] == "financial.quote")
    assert quote["tool_name"] == "get_stock_quote"
    assert quote["query_parameter"] == "symbol"
    assert quote["parameters"]["properties"]["symbol"]["description"] == "Ticker"
    quote["parameters"]["properties"].clear()
    fresh = client.get_sub_domains(["finance"])["domains"][0]["sub_domains"][1]
    assert "symbol" in fresh["parameters"]["properties"]
    assert calls == []


def test_discovery_describes_an_aliased_category_once(service):
    client, _ = service
    directories = client.get_sub_domains(["environment", "health", "web"])["domains"]
    assert [d["domain"] for d in directories] == ["web"]


@pytest.mark.asyncio
async def test_domain_query_routes_existing_web_search_once(service):
    client, calls = service
    result = await client.search("battery", domain="academic", max_results=3)
    assert calls == [("web", "battery academic research", 3)]
    assert result["tag"] == "academic.web"
    assert result["query"] == "battery"
    assert result["executed_query"] == "battery academic research"
    assert result["results"][0]["content"] == "Body"


@pytest.mark.asyncio
async def test_native_capability_uses_actual_tool_without_hints(service):
    client, calls = service
    result = await client.search("AAPL", tag="finance.quote")
    assert calls == [("quote", "AAPL")]
    assert result["results"] == {"symbol": "AAPL", "price": 123}
    assert result["domain"] == "financial"
    assert result["tag"] == "financial.quote"
    result = await client.search(
        "battery",
        domain="academic",
        tag="academic.arxiv",
        params='{"limit":2}',
    )
    assert calls[-1] == ("paper", "battery", 2)
    assert result["results"][0]["content"] == "Abstract"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [
        {"domain": "unknown"},
        {"tag": "legal.nonexistent"},
        {"tag": "finance.quote", "domain": "code"},
        {"tag": "finance.quote", "params": {"bad": "value"}},
        {"tag": "finance.quote", "params": {"symbol": "MSFT"}},
        {"tag": "academic.arxiv", "params": {"limit": False}},
        {"domain": "general", "params": {"zone": "cn"}},
    ],
)
async def test_invalid_routes_and_params_fail_before_dispatch(service, options):
    client, calls = service
    with pytest.raises(ValueError):
        await client.search("AAPL", **options)
    assert calls == []


@pytest.mark.parametrize("domains", [[], ["general"] * 6, ["unknown"], "finance"])
def test_invalid_discovery_request(service, domains):
    with pytest.raises(ValueError):
        service[0].get_sub_domains(domains)


@pytest.mark.asyncio
async def test_extraction_reuses_existing_fetcher(service):
    client, calls = service
    assert await client.extract("https://example.test", max_length=100) == [
        {
            "title": "https://example.test",
            "content": "Extracted text",
            "url": "https://example.test",
        }
    ]
    assert calls == [("fetch", "https://example.test", 100)]
    with pytest.raises(ValueError):
        await client.extract("file:///etc/passwd")


@pytest.mark.asyncio
async def test_batch_concurrent_ordered_failures_and_overrides(service, monkeypatch):
    client, _ = service
    started = []
    ready = asyncio.Event()

    async def search(query, **options):
        started.append((query, options))
        if len(started) == 3:
            ready.set()
        await asyncio.wait_for(ready.wait(), timeout=1)
        if query == "broken":
            raise ValueError("failed")
        return {"query": query, "results": []}

    monkeypatch.setattr(client, "search", search)
    queries = [
        {"query": "one"},
        {"query": "broken"},
        {"query": "paper", "tag": "academic.arxiv"},
    ]
    results = await client.batch_search(queries, domain="finance", tag="finance.quote")
    assert [r["query"] for r in results] == ["one", "broken", "paper"]
    assert results[1]["error"] == "failed"
    assert started[0][1] == {"domain": "finance", "tag": "finance.quote"}
    assert started[2][1] == {"tag": "academic.arxiv"}
    assert queries[0] == {"query": "one"}
    for bad in ([], [{"query": "x"}] * 6):
        with pytest.raises(ValueError):
            await client.batch_search(bad)


@pytest.mark.asyncio
async def test_backend_error_is_not_reported_as_empty_results(service):
    client, _ = service

    async def broken(*args, **kwargs):
        return [SearchPage(error="no provider configured")]

    client.web_search_fn = broken
    with pytest.raises(ValueError, match="no provider configured"):
        await client.search("x")


@pytest.mark.asyncio
async def test_finance_route_reuses_real_stock_tool(monkeypatch):
    from src.internal.core.tools.public_data import market

    calls = []

    async def get_json(url, **kwargs):
        calls.append(url)
        return {
            "chart": {
                "result": [{"meta": {"regularMarketPrice": 123, "currency": "USD"}}]
            }
        }

    monkeypatch.setattr(market, "get_json", get_json)
    result = await DomainSearch().search("AAPL", tag="finance.quote")
    assert result["results"]["symbol"] == "AAPL"
    assert result["results"]["current_price"] == 123
    assert calls == [market.YAHOO_CHART_URL.format(symbol="AAPL")]


def test_discovery_excludes_side_effecting_and_arbitrary_tools():
    tools = [
        FunctionTool(lambda: "x", name="search", effect=ToolEffect.READ_ONLY),
        FunctionTool(
            lambda: "x", name="get_stock_quote", effect=ToolEffect.SIDE_EFFECTING
        ),
    ]
    directory = DomainSearch(tools=tools).get_sub_domains(["finance"])
    assert [item["sub_domain"] for item in directory["domains"][0]["sub_domains"]] == [
        "financial.web"
    ]


@pytest.mark.asyncio
async def test_batch_cancellation_cancels_workers(service, monkeypatch):
    client, _ = service
    started, cancelled = [], []
    ready = asyncio.Event()

    async def search(query, **kwargs):
        started.append(query)
        if len(started) == 2:
            ready.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(query)
            raise

    monkeypatch.setattr(client, "search", search)
    task = asyncio.create_task(
        client.batch_search([{"query": "one"}, {"query": "two"}])
    )
    await asyncio.wait_for(ready.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert set(cancelled) == {"one", "two"}


@pytest.mark.parametrize(
    "tag,canonical",
    [
        ("general.wikipedia", "web.wikipedia"),
        ("finance.quote", "financial.quote"),
        ("environment.weather", "local.weather"),
        ("environment.web", "web.web"),
    ],
)
def test_legacy_tag_alias(tag, canonical):
    from src.internal.core.tools.search import normalize_search_tag

    assert normalize_search_tag(tag) == canonical


@pytest.mark.asyncio
async def test_legacy_environment_capabilities_migrate_by_tag():
    calls = []

    async def weather(location):
        calls.append(("weather", location))
        return {"location": location}

    async def web(query, **kwargs):
        calls.append(("web", query))
        return []

    tool = FunctionTool(
        fn=weather,
        name="get_weather",
        description="Weather",
        parameters={
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"],
        },
        effect=ToolEffect.READ_ONLY,
    )
    client = DomainSearch(web_search_fn=web, tools=[tool])
    result = await client.search("Boston", tag="environment.weather")
    assert result["domain"] == "local" and result["tag"] == "local.weather"
    result = await client.search("climate", tag="environment.web")
    assert result["domain"] == "web" and result["executed_query"] == "climate"
    # Old get_sub_domains output paired this domain with this tag; a client
    # replaying it must still reach the weather tool.
    result = await client.search(
        "Boston", domain="environment", tag="environment.weather"
    )
    assert result["domain"] == "local" and result["tag"] == "local.weather"
    result = await client.search("climate", domain="environment", tag="environment.web")
    assert result["domain"] == "web"
    assert calls == [
        ("weather", "Boston"),
        ("web", "climate"),
        ("weather", "Boston"),
        ("web", "climate"),
    ]
    # A genuine conflict is still rejected before dispatch.
    with pytest.raises(ValueError, match="domain must match"):
        await client.search("Boston", domain="finance", tag="environment.weather")
    with pytest.raises(ValueError, match="domain must match"):
        await client.search("Boston", domain="health", tag="environment.weather")
    assert len(calls) == 4


@pytest.mark.asyncio
async def test_web_capability_scopes_with_a_browser_free_function(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "1")
    seen = []

    async def cascade(query, *, page_size):
        seen.append(("cascade", query))
        return [SearchPage(title="f", summary="s", url="https://blog.example/1")]

    async def serp_only(query, *, page_size):
        seen.append(("serp", query))
        return []

    client = DomainSearch(
        web_search_fn=cascade, restricted_search_fn=serp_only, tools=[]
    )
    result = await client.search("battery", domain="academic")
    assert seen == [
        ("serp", restricted_query("battery", "academic")),
        ("cascade", "battery academic research"),
    ]
    assert result["executed_query"] == restricted_query("battery", "academic")
    assert result["executed_queries"] == [
        restricted_query("battery", "academic"),
        "battery academic research",
    ]


@pytest.mark.asyncio
async def test_web_capability_keeps_restricted_results_when_fallback_errors(
    monkeypatch,
):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "1")

    async def cascade(query, *, page_size):
        return [SearchPage(error="quota exhausted")]

    async def serp_only(query, *, page_size):
        return [SearchPage(title="a", summary="s", url="https://arxiv.org/abs/1")]

    client = DomainSearch(
        web_search_fn=cascade, restricted_search_fn=serp_only, tools=[]
    )
    result = await client.search("battery", domain="academic")
    assert [r["url"] for r in result["results"]] == ["https://arxiv.org/abs/1"]


def test_default_service_never_scopes_through_the_browser(monkeypatch):
    built = []
    import src.internal.core.tools.search as module

    real = module.make_web_cascade_search
    monkeypatch.setattr(
        module, "make_web_cascade_search", lambda **kw: built.append(kw) or real(**kw)
    )
    monkeypatch.setenv("AGENTIC_SEARCH_BROWSER_SEARCH_URL", "http://browser/retrieve")
    built_fns = []
    monkeypatch.setattr(
        module,
        "make_web_cascade_search",
        lambda **kw: built_fns.append((kw, real(**kw))) or built_fns[-1][1],
    )
    service = DomainSearch(tools=[])
    browser_free = [fn for kw, fn in built_fns if kw == {"browser_search_url": None}]
    assert len(browser_free) == 1
    assert service.restricted_search_fn is browser_free[0]


@pytest.mark.asyncio
async def test_web_capability_setting_off_issues_one_suffix_call(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "0")
    normal, restricted = [], []

    async def web(query, *, page_size):
        normal.append(query)
        return []

    async def serp_only(query, *, page_size):
        restricted.append(query)
        return []

    client = DomainSearch(web_search_fn=web, restricted_search_fn=serp_only, tools=[])
    await client.search("battery", domain="academic")
    assert normal == ["battery academic research"]
    assert restricted == []


def _recording_web():
    calls = []

    async def web(query, *, page_size, **kwargs):
        calls.append(query)
        return [SearchPage(title=query, summary="Body", url=f"https://x.test/{query}")]

    return DomainSearch(web_search_fn=web, tools=[]), calls


@pytest.mark.asyncio
async def test_search_domains_fans_out_and_reports_categories(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "0")
    client, calls = _recording_web()
    result = await client.search("rust", domains=["news", "code"])
    assert sorted(calls) == sorted(result["executed_queries"])
    assert len(calls) == 2
    assert result["domains"] == ["news", "code"]
    assert set(result) >= {"query", "domains", "executed_queries", "results"}
    assert len(result["results"]) == 2


@pytest.mark.asyncio
async def test_search_domains_rejects_tag_and_other_selectors_before_dispatch():
    client, calls = _recording_web()
    for extra in (
        {"tag": "financial.quote"},
        {"domain": "news"},
    ):
        with pytest.raises(InvalidToolInput):
            await client.search("rust", domains=["news", "code"], **extra)
    with pytest.raises(InvalidToolInput):
        await client.search("rust", domains=["news", "code", "film", "academic"])
    assert calls == []


@pytest.mark.asyncio
async def test_search_domains_accepts_a_web_alias_domain(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "0")
    client, calls = _recording_web()
    result = await client.search("rust", domain="general", domains=["news", "code"])
    assert result["domains"] == ["news", "code"]
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_search_one_domains_entry_equals_domain(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "0")
    client, _ = _recording_web()
    single = await client.search("rust", domain="news")
    via_list = await client.search("rust", domains=["news"])
    assert via_list == single


@pytest.mark.asyncio
async def test_batch_domains_and_tag_override_shared_selectors(monkeypatch):
    client, _ = _recording_web()
    seen = []

    async def search(query, **options):
        seen.append(options)
        return {"query": query}

    monkeypatch.setattr(client, "search", search)
    await client.batch_search(
        [
            {"query": "a", "domains": ["news", "code"]},
            {"query": "b", "domain": "film"},
            {"query": "c", "tag": "academic.arxiv"},
            {"query": "d"},
        ],
        domain="finance",
        domains=["news", "code"],
        tag="finance.quote",
    )
    assert seen[0] == {"domains": ["news", "code"]}
    assert seen[1] == {"domain": "film"}
    assert seen[2] == {"tag": "academic.arxiv"}
    assert seen[3] == {
        "domain": "finance",
        "domains": ["news", "code"],
        "tag": "finance.quote",
    }


def _patch_search_resolver(monkeypatch, selected, status="ok"):
    seen = []

    async def fake_resolve(query, domains):
        seen.append((query, domains))
        if domains == ["auto"]:
            return list(selected), {"selected": list(selected), "status": status}
        return domains, None

    monkeypatch.setattr(
        "src.internal.core.tools.search.resolve_auto_domains", fake_resolve
    )
    return seen


@pytest.mark.asyncio
async def test_search_auto_reports_domains_and_auto_domains(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "0")
    seen = _patch_search_resolver(monkeypatch, ["news", "code"])
    client, calls = _recording_web()
    result = await client.search("rust", domains=["auto"])
    assert seen == [("rust", ["auto"])]
    assert len(calls) == 2
    assert result["domains"] == ["news", "code"]
    assert result["auto_domains"] == {"selected": ["news", "code"], "status": "ok"}


@pytest.mark.asyncio
async def test_search_single_category_auto_reports_its_pick(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "0")
    _patch_search_resolver(monkeypatch, ["news"])
    client, calls = _recording_web()
    result = await client.search("rust", domains=["auto"])
    assert result["domain"] == "news"
    assert result["domains"] == ["news"]
    assert result["auto_domains"]["selected"] == ["news"]
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_search_without_auto_has_no_auto_domains(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "0")
    client, _ = _recording_web()
    assert "auto_domains" not in await client.search("rust", domains=["news", "code"])
    assert "auto_domains" not in await client.search("rust", domain="news")


@pytest.mark.asyncio
async def test_search_auto_rejects_tag_and_mixed_names_before_dispatch():
    client, calls = _recording_web()
    with pytest.raises(InvalidToolInput):
        await client.search("rust", domains=["auto"], tag="financial.quote")
    with pytest.raises(InvalidToolInput):
        await client.search("rust", domains=["auto", "news"])
    assert calls == []


@pytest.mark.asyncio
async def test_batch_search_resolves_auto_per_item(monkeypatch):
    monkeypatch.setenv("AGENTIC_SEARCH_CATEGORY_SITES", "0")
    seen = _patch_search_resolver(monkeypatch, ["news", "code"])
    client, _ = _recording_web()
    out = await client.batch_search([{"query": "a"}, {"query": "b"}], domains=["auto"])
    assert sorted(seen) == [("a", ["auto"]), ("b", ["auto"])]
    assert all(item["auto_domains"]["selected"] == ["news", "code"] for item in out)
