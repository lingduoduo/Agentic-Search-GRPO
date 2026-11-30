"""FastAPI server for SerpAPI-backed retrieval."""

from __future__ import annotations

import argparse
import os

from src.app.http.search_server_common import (
    add_host_port_args,
    create_search_app,
    load_environment,
    run_uvicorn_app,
)
from src.internal.core.retrievers.web_search.serp import (
    DEFAULT_SERP_ENGINE,
    DEFAULT_SERP_URL,
    DEFAULT_TOPK,
    SerpSearchConfig,
    SerpSearchEngine,
)

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000


def create_app(config: SerpSearchConfig):
    return create_search_app("SerpAPI Search Proxy Server", SerpSearchEngine(config))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch SerpAPI search server.")
    parser.add_argument(
        "--search_url", type=str, default=os.getenv("SERP_SEARCH_URL", DEFAULT_SERP_URL)
    )
    parser.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    parser.add_argument("--serp_api_key", type=str, default=os.getenv("SERP_API_KEY"))
    parser.add_argument(
        "--serp_engine", type=str, default=os.getenv("SERP_ENGINE", DEFAULT_SERP_ENGINE)
    )
    add_host_port_args(parser, "SERP_SEARCH_HOST", "SERP_SEARCH_PORT")
    return parser.parse_args()


def main() -> None:
    load_environment()
    args = parse_args()
    config = SerpSearchConfig(
        search_url=args.search_url,
        topk=args.topk,
        serp_api_key=args.serp_api_key,
        serp_engine=args.serp_engine,
    )
    app = create_app(config)
    run_uvicorn_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
