"""FastAPI server for Google Custom Search retrieval."""

from __future__ import annotations

import argparse
import os

from src.app.http.search_server_common import (
    add_host_port_args,
    create_search_app,
    load_environment,
    run_uvicorn_app,
)
from src.internal.core.retrievers.web_search.google import (
    DEFAULT_TOPK,
    OnlineSearchConfig,
    OnlineSearchEngine,
)

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000


def create_app(config: OnlineSearchConfig):
    return create_search_app("Google Search Proxy Server", OnlineSearchEngine(config))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch online search server.")
    parser.add_argument(
        "--api_key",
        type=str,
        default=os.getenv("GOOGLE_API_KEY"),
        help="API key for Google search",
    )
    parser.add_argument(
        "--cse_id",
        type=str,
        default=os.getenv("GOOGLE_CSE_ID"),
        help="CSE ID for Google search",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=DEFAULT_TOPK,
        help="Number of results to return per query",
    )
    parser.add_argument(
        "--snippet_only",
        action="store_true",
        help="If set, only return snippets; otherwise, return fetched page context.",
    )
    add_host_port_args(parser, "GOOGLE_SEARCH_HOST", "GOOGLE_SEARCH_PORT")
    return parser.parse_args()


def main() -> None:
    load_environment()
    args = parse_args()
    config = OnlineSearchConfig(
        api_key=args.api_key,
        cse_id=args.cse_id,
        topk=args.topk,
        snippet_only=args.snippet_only,
    )
    app = create_app(config)
    run_uvicorn_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
