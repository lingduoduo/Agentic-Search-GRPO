from __future__ import annotations
import json
import subprocess
from unittest.mock import MagicMock, patch

from src.internal.core.retrievers.web_search.browser import (
    BrowserSearchEngine,
    BrowserSearchConfig,
)

FAKE_RESULTS = json.dumps(
    [
        {
            "title": "FAISS - Wikipedia",
            "url": "https://en.wikipedia.org/wiki/FAISS",
            "snippet": "A library for similarity search.",
        },
        {
            "title": "GitHub facebookresearch/faiss",
            "url": "https://github.com/facebookresearch/faiss",
            "snippet": "Efficient similarity search.",
        },
    ]
)


def _make_proc(stdout: str = "", returncode: int = 0):
    m = MagicMock()
    m.stdout = stdout
    m.returncode = returncode
    return m


def test_search_query_returns_formatted_documents():
    engine = BrowserSearchEngine(BrowserSearchConfig(topk=2, fetch_content=False))
    with patch(
        "src.internal.core.retrievers.web_search.browser.subprocess.run"
    ) as mock_run:
        mock_run.side_effect = [
            _make_proc(),  # open about:blank
            _make_proc(),  # goto search URL
            _make_proc(),  # snapshot
            _make_proc(FAKE_RESULTS),  # --raw eval
            _make_proc(),  # close
        ]
        results = engine._search_and_process("what is FAISS")

    assert len(results) == 2
    assert results[0]["document"]["title"] == "FAISS - Wikipedia"
    assert results[0]["document"]["url"] == "https://en.wikipedia.org/wiki/FAISS"
    assert "FAISS - Wikipedia" in results[0]["document"]["contents"]


def test_empty_results_when_eval_returns_empty_list():
    engine = BrowserSearchEngine(BrowserSearchConfig(topk=5, fetch_content=False))
    with patch(
        "src.internal.core.retrievers.web_search.browser.subprocess.run"
    ) as mock_run:
        mock_run.side_effect = [
            _make_proc(),  # open
            _make_proc(),  # goto Google
            _make_proc(),  # snapshot Google
            _make_proc("[]"),  # eval Google → empty list
            _make_proc(),  # goto Yahoo
            _make_proc(),  # snapshot Yahoo
            _make_proc("[]"),  # eval Yahoo → empty list
            _make_proc(),  # goto Wikipedia
            _make_proc(),  # snapshot Wikipedia
            _make_proc("[]"),  # eval Wikipedia → empty list
            _make_proc(),  # close
        ]
        results = engine._search_and_process("obscure query xyz")
    assert results == []


def test_subprocess_timeout_returns_empty_and_closes():
    engine = BrowserSearchEngine(BrowserSearchConfig(topk=5, fetch_content=False))
    with patch(
        "src.internal.core.retrievers.web_search.browser.subprocess.run"
    ) as mock_run:
        mock_run.side_effect = [
            _make_proc(),
            subprocess.TimeoutExpired(cmd="playwright-cli", timeout=30),
            subprocess.TimeoutExpired(cmd="playwright-cli", timeout=30),
            subprocess.TimeoutExpired(cmd="playwright-cli", timeout=30),
            _make_proc(),  # close in finally block
        ]
        results = engine._search_and_process("query")
    assert results == []
    assert mock_run.call_count == 5  # open, three target timeouts, close


def test_topk_truncates_results():
    engine = BrowserSearchEngine(BrowserSearchConfig(topk=1, fetch_content=False))
    many = json.dumps(
        [
            {"title": f"Result {i}", "url": f"https://example{i}.com", "snippet": "x"}
            for i in range(5)
        ]
    )
    with patch(
        "src.internal.core.retrievers.web_search.browser.subprocess.run"
    ) as mock_run:
        mock_run.side_effect = [
            _make_proc(),
            _make_proc(),
            _make_proc(),
            _make_proc(many),
            _make_proc(),
        ]
        results = engine._search_and_process("query")
    assert len(results) == 1
    assert results[0]["document"]["title"] == "Result 0"


def test_batch_search_runs_queries_in_parallel():
    engine = BrowserSearchEngine(
        BrowserSearchConfig(topk=2, batch_workers=2, fetch_content=False)
    )
    single = json.dumps([{"title": "T", "url": "https://t.com", "snippet": "s"}])
    with patch(
        "src.internal.core.retrievers.web_search.browser.subprocess.run"
    ) as mock_run:
        # 5 calls per query × 2 queries = 10 calls
        mock_run.side_effect = [
            _make_proc(),
            _make_proc(),
            _make_proc(),
            _make_proc(single),
            _make_proc(),
            _make_proc(),
            _make_proc(),
            _make_proc(),
            _make_proc(single),
            _make_proc(),
        ]
        results = engine.batch_search(["q1", "q2"])
    assert len(results) == 2
    assert results[0][0]["document"]["title"] == "T"


def test_non_dict_eval_items_are_filtered():
    # Live test revealed: CAPTCHA/error pages can produce non-dict items in eval output.
    engine = BrowserSearchEngine(BrowserSearchConfig(topk=5, fetch_content=False))
    mixed = json.dumps(
        ["unexpected string", {"title": "T", "url": "https://t.com", "snippet": "s"}]
    )
    with patch(
        "src.internal.core.retrievers.web_search.browser.subprocess.run"
    ) as mock_run:
        mock_run.side_effect = [
            _make_proc(),
            _make_proc(),
            _make_proc(),
            _make_proc(mixed),
            _make_proc(),
        ]
        results = engine._search_and_process("query")
    assert len(results) == 1
    assert results[0]["document"]["title"] == "T"


def test_quoted_json_eval_output_is_decoded():
    engine = BrowserSearchEngine(BrowserSearchConfig(topk=5, fetch_content=False))
    quoted = json.dumps(
        json.dumps([{"title": "T", "url": "https://t.com", "snippet": "s"}])
    )
    with patch(
        "src.internal.core.retrievers.web_search.browser.subprocess.run"
    ) as mock_run:
        mock_run.side_effect = [
            _make_proc(),
            _make_proc(),
            _make_proc(),
            _make_proc(quoted),
            _make_proc(),
        ]
        results = engine._search_and_process("query")
    assert len(results) == 1
    assert results[0]["document"]["title"] == "T"


def test_google_empty_falls_back_to_wikipedia_article():
    engine = BrowserSearchEngine(BrowserSearchConfig(topk=5, fetch_content=False))
    wiki = json.dumps(
        [
            {
                "title": "FAISS",
                "url": "https://en.wikipedia.org/wiki/FAISS",
                "snippet": "FAISS is an open-source library.",
            }
        ]
    )
    with patch(
        "src.internal.core.retrievers.web_search.browser.subprocess.run"
    ) as mock_run:
        mock_run.side_effect = [
            _make_proc(),  # open
            _make_proc(),  # goto Google
            _make_proc(),  # snapshot Google
            _make_proc("[]"),  # eval Google
            _make_proc(),  # goto Yahoo
            _make_proc(),  # snapshot Yahoo
            _make_proc("[]"),  # eval Yahoo
            _make_proc(),  # goto Wikipedia
            _make_proc(),  # snapshot Wikipedia
            _make_proc(wiki),  # eval Wikipedia
            _make_proc(),  # close
        ]
        results = engine._search_and_process("FAISS")
    assert len(results) == 1
    assert results[0]["document"]["url"] == "https://en.wikipedia.org/wiki/FAISS"


def test_fetch_content_navigates_to_result_url():
    """With fetch_content=True, each hit URL is navigated to and full text replaces snippet."""
    engine = BrowserSearchEngine(BrowserSearchConfig(topk=1, fetch_content=True))
    page_text = "Full article: FAISS is a library for efficient similarity search."
    single_hit = json.dumps(
        [
            {
                "title": "FAISS - Wikipedia",
                "url": "https://en.wikipedia.org/wiki/FAISS",
                "snippet": "A library for similarity search.",
            }
        ]
    )
    with patch(
        "src.internal.core.retrievers.web_search.browser.subprocess.run"
    ) as mock_run:
        mock_run.side_effect = [
            _make_proc(),  # open about:blank
            _make_proc(),  # goto Google search URL
            _make_proc(),  # snapshot Google
            _make_proc(single_hit),  # eval Google extract JS  → 1 hit, break
            _make_proc(),  # goto result[0].url
            _make_proc(),  # snapshot result page
            _make_proc(json.dumps(page_text)),  # eval _PAGE_TEXT_JS
            _make_proc(),  # close
        ]
        results = engine._search_and_process("what is FAISS")
    assert len(results) == 1
    assert page_text in results[0]["document"]["contents"]
    assert results[0]["document"]["url"] == "https://en.wikipedia.org/wiki/FAISS"


def test_fetch_content_falls_back_to_snippet_on_timeout():
    """When page navigation times out, the original SERP snippet is used instead."""
    engine = BrowserSearchEngine(BrowserSearchConfig(topk=1, fetch_content=True))
    single_hit = json.dumps(
        [
            {
                "title": "FAISS - Wikipedia",
                "url": "https://en.wikipedia.org/wiki/FAISS",
                "snippet": "A library for similarity search.",
            }
        ]
    )
    with patch(
        "src.internal.core.retrievers.web_search.browser.subprocess.run"
    ) as mock_run:
        mock_run.side_effect = [
            _make_proc(),  # open
            _make_proc(),  # goto Google
            _make_proc(),  # snapshot Google
            _make_proc(single_hit),  # eval Google → 1 hit
            subprocess.TimeoutExpired(
                "playwright-cli", 10
            ),  # goto result URL → timeout
            _make_proc(),  # close
        ]
        results = engine._search_and_process("what is FAISS")
    assert len(results) == 1
    assert "A library for similarity search." in results[0]["document"]["contents"]
