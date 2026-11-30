"""FastAPI retrieval server that uses playwright-cli for browser-based search."""

from __future__ import annotations

import argparse
import shutil

from fastapi import FastAPI

from src.app.http.search_server_common import (
    add_host_port_args,
    create_search_app,
    load_environment,
    run_uvicorn_app,
)
from src.internal.core.retrievers.web_search.browser import (
    DEFAULT_TOPK,
    PLAYWRIGHT_CMD,
    BrowserSearchConfig,
    BrowserSearchEngine,
)

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000


def playwright_cli_available() -> bool:
    """Whether PLAYWRIGHT_CMD resolves on PATH, without running a search."""
    return shutil.which(PLAYWRIGHT_CMD) is not None


def create_app(config: BrowserSearchConfig) -> FastAPI:
    return create_search_app(
        "Browser Retrieval (playwright-cli)", BrowserSearchEngine(config)
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Browser-based retrieval server (playwright-cli)"
    )
    add_host_port_args(
        parser,
        "BROWSER_RETRIEVAL_HOST",
        "BROWSER_RETRIEVAL_PORT",
        DEFAULT_HOST,
        DEFAULT_PORT,
    )
    parser.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    load_environment()
    args = parse_args()
    if not playwright_cli_available():
        # Checked here rather than in create_app so tests can still build the
        # app. A server whose every request shells out to a missing binary would
        # start, report healthy, and answer every query with no results.
        raise SystemExit(
            f"{PLAYWRIGHT_CMD!r} is not installed or not on PATH.\n"
            f"This server is a thin wrapper around that binary, so refusing to "
            f"start beats serving empty results. It is not a pip package: the "
            f"`playwright` wheel provides `playwright`, not {PLAYWRIGHT_CMD!r}, "
            f"and the container image does not install it -- run this on a host "
            f"that has it, and point AGENTIC_SEARCH_BROWSER_SEARCH_URL there."
        )
    config = BrowserSearchConfig(topk=args.topk, batch_workers=args.workers)
    app = create_app(config)
    run_uvicorn_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
