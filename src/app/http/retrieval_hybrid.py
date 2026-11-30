"""Hybrid retrieval server — RRF-fused dense (e5, in-memory) + sparse (TF-IDF).

Java-free and FAISS-free. Exposes the same /retrieve API as retrieval_demo.py so the web
backend's "Local Retrieval" provider gets hybrid results with no changes.
"""

from __future__ import annotations

import argparse
import logging

from src.app.http.search_server_common import (
    add_host_port_args,
    create_base_app,
    load_environment,
    run_uvicorn_app,
)
from src.app.http.retrieval_demo import _allowed_by_acl
from src.internal.core.retrievers.local_hybrid import (
    DenseEmbeddingRetriever,
    _fuse_rows,
    build_e5_encoder,
)
from src.internal.core.retrievers.tfidf import TfidfRetriever
from src.internal.schema.retrieval_demo_schema import DEFAULT_TOPK, RetrieveRequest


logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8001


def create_app(*, dense: object | None, sparse: object):
    app = create_base_app("Hybrid Retrieval Server")

    @app.post("/retrieve")
    def retrieve_endpoint(body: RetrieveRequest):
        queries = body.resolved_queries()
        if not queries:
            return {"results": []}
        fetch_k = body.topk * 2
        sparse_rows = sparse.retrieve(queries, topk=fetch_k)
        if dense is not None:
            dense_rows = dense.retrieve(queries, topk=fetch_k)
        else:
            dense_rows = [[] for _ in queries]
        rows = _fuse_rows(dense_rows, sparse_rows, body.topk)
        rows = [
            [item for item in row if _allowed_by_acl(item["document"], body.filters)]
            for row in rows
        ]
        if not body.return_scores:
            rows = [[item["document"] for item in row] for row in rows]
        if body.query is not None:
            return {"results": rows[0] if rows else []}
        return {"results": rows}

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hybrid (dense + sparse) retrieval server"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--corpus_path", type=str, help="Path to a corpus .jsonl file")
    source.add_argument(
        "--corpus",
        type=str,
        help="Registered corpus name, comma-list, or 'all' (see data/corpora.json)",
    )
    parser.add_argument("--topk", type=int, default=DEFAULT_TOPK)
    parser.add_argument(
        "--device", type=str, default="mps", help="Device for e5 (mps/cpu/cuda)"
    )
    parser.add_argument(
        "--no-dense", action="store_true", help="Disable the dense leg (TF-IDF only)"
    )
    add_host_port_args(
        parser,
        "HYBRID_RETRIEVAL_HOST",
        "HYBRID_RETRIEVAL_PORT",
        default_host=DEFAULT_HOST,
        default_port=DEFAULT_PORT,
    )
    return parser.parse_args()


def _build_dense(docs: list[dict], device: str) -> DenseEmbeddingRetriever | None:
    try:
        encoder = build_e5_encoder(device=device)
        return DenseEmbeddingRetriever(docs, encoder=encoder)
    except Exception as exc:  # missing deps, model download, MPS unavailable
        logger.warning(
            "Dense leg unavailable, serving TF-IDF only. This usually means the "
            "embedding stack is misconfigured: sentence-transformers < 3.0, or a "
            "torch/torchvision version mismatch from a shared env. Install into a "
            "clean venv per docs/hybrid-dense-setup.md. Cause: %s",
            exc,
        )
        return None


def main() -> None:
    load_environment()
    args = parse_args()
    from src.internal.service.corpus_registry_service import resolve_corpus_docs

    docs = resolve_corpus_docs(args.corpus or args.corpus_path)
    sparse = TfidfRetriever.from_docs(docs)
    dense = None if args.no_dense else _build_dense(docs, args.device)
    app = create_app(dense=dense, sparse=sparse)
    run_uvicorn_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
