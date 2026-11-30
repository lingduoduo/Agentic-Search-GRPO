"""Lightweight demo retrieval server — no index, no Java, no pyserini.

Loads corpus.jsonl at startup and scores documents with TF-IDF.
Exposes the same /retrieve API as the full retrieval server so the
web frontend works out of the box for local demos.

Usage:
    python3 -m src.app.http.retrieval_demo --corpus_path data/corpus.jsonl
"""

from __future__ import annotations

import argparse

from src.internal.core.retrievers.acl import acl_allows
from src.app.http.search_server_common import (
    add_host_port_args,
    create_base_app,
    load_environment,
    run_uvicorn_app,
)
from src.internal.core.retrievers.tfidf import TfidfRetriever
from src.internal.schema.retrieval_demo_schema import DEFAULT_TOPK, RetrieveRequest

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8001


def _allowed_by_acl(document: dict, filters: dict | None) -> bool:
    """Whether *document* is readable under *filters* (see ``acl_allows``)."""
    return acl_allows(document.get("metadata"), filters)


def create_app(retriever: TfidfRetriever, *, ignore_acl: bool = False):
    app = create_base_app("Demo Retrieval Server")

    @app.post("/retrieve")
    def retrieve_endpoint(body: RetrieveRequest):
        queries = body.resolved_queries()
        rows = retriever.retrieve(queries, topk=body.topk)
        filters = None if ignore_acl else body.filters
        rows = [
            [item for item in row if _allowed_by_acl(item["document"], filters)]
            for row in rows
        ]
        if not body.return_scores:
            rows = [[item["document"] for item in row] for row in rows]
        if body.query is not None:
            return {"results": rows[0] if rows else []}
        return {"results": rows}

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demo TF-IDF retrieval server")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--corpus_path", type=str, help="Path to a corpus .jsonl file")
    source.add_argument(
        "--corpus",
        type=str,
        help="Registered corpus name, comma-list, or 'all' (see data/corpora.json)",
    )
    parser.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    parser.add_argument(
        "--ignore-acl",
        action="store_true",
        help=(
            "Serve documents regardless of the request's access_acl, so a "
            "client's own enforcement can be tested with nothing behind it."
        ),
    )
    add_host_port_args(
        parser,
        "DEMO_RETRIEVAL_HOST",
        "DEMO_RETRIEVAL_PORT",
        default_host=DEFAULT_HOST,
        default_port=DEFAULT_PORT,
    )
    return parser.parse_args()


def main() -> None:
    load_environment()
    args = parse_args()
    # Imported here (not at module top), so importing this module for
    # create_app alone does not load the corpus registry.
    from src.internal.service.corpus_registry_service import resolve_corpus_docs

    docs = resolve_corpus_docs(args.corpus or args.corpus_path)
    retriever = TfidfRetriever.from_docs(docs)
    app = create_app(retriever, ignore_acl=args.ignore_acl)
    run_uvicorn_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
