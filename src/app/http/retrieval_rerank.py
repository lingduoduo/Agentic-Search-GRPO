"""Standalone cross-encoder rerank server (``POST /rerank``)."""

from __future__ import annotations

import argparse
import logging
import os

from fastapi import HTTPException

from src.app.http.search_server_common import (
    add_host_port_args,
    create_base_app,
    run_uvicorn_app,
)
from src.internal.core.retrievers.sentence_transformer_reranker import (
    RerankerConfig,
    get_reranker,
    passage_to_string,
)
from src.internal.schema.retrieval_schema import RerankRequest

logger = logging.getLogger(__name__)

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 6980


def create_app(config: RerankerConfig):
    reranker = get_reranker(config)
    app = create_base_app("Rerank Server")

    @app.post("/rerank")
    def rerank_endpoint(request: RerankRequest) -> dict[str, list]:
        try:
            reranked = reranker.rerank(
                request.queries,
                request.documents,
                topk=request.rerank_topk or config.rerank_topk,
            )
        except Exception as exc:
            logger.exception("Rerank request failed: %s", exc)
            raise HTTPException(
                status_code=500, detail="Rerank request failed"
            ) from exc

        if request.return_scores:
            return {"result": reranked}

        return {
            "result": [
                [passage_to_string(item["document"]) for item in query_results]
                for query_results in reranked
            ]
        }

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the rerank server.")
    parser.add_argument(
        "--rerank_model_name_or_path",
        type=str,
        default=os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L12-v2"),
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--rerank_topk", type=int, default=3)
    add_host_port_args(parser, "RERANK_SERVER_HOST", "RERANK_SERVER_PORT")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app(
        RerankerConfig(
            model_name_or_path=args.rerank_model_name_or_path,
            batch_size=args.batch_size,
            rerank_topk=args.rerank_topk,
        )
    )
    run_uvicorn_app(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
