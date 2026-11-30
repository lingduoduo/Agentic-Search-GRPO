"""Route-free logic behind the retrieval server's eval and optimize routers."""

from __future__ import annotations

from src.internal.core.retrievers.backends.base import RetrievalResult
from src.internal.core.retrievers.fusion import FusionWeights
from src.internal.core.retrievers.reranker_factory import build_reranker_from_env


def _maybe_rerank(
    results: list[RetrievalResult], query: str, top_k: int, mode: str, do_rerank: bool
) -> tuple[list[RetrievalResult], str]:
    """Apply the env-configured cross-encoder when requested.

    Returns ``(reranked, "{mode}+reranked")`` if a reranker is configured, else
    ``(results, mode)`` unchanged — so "no reranker active" stays visible and the
    debug surface never errors.
    """
    if not do_rerank:
        return results, mode
    reranker = build_reranker_from_env()
    if reranker is None:
        return results, mode
    return reranker.rerank(query, results, top_k), f"{mode}+reranked"


def _make_service(
    *,
    bm25_k1: float | None = None,
    bm25_b: float | None = None,
    fusion_weights: FusionWeights | None = None,
) -> object:
    from src.internal.core.retrievers.service import RetrievalService

    return RetrievalService.from_env(
        bm25_k1=bm25_k1,
        bm25_b=bm25_b,
        fusion_weights=fusion_weights,
        use_result_cache=False,
    )
