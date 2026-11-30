"""Request/response models of the retrieval servers and their admin routers."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from src.internal.core.retrievers.backends.base import RetrievalResult


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    filters: dict | None = None


class SearchResultItem(BaseModel):
    doc_id: str
    title: str
    text: str
    url: str | None = None
    score: float
    metadata: dict = Field(default_factory=dict)


class SearchResponse(BaseModel):
    results: list[SearchResultItem]
    retrieval_mode: str
    executed_queries: list[str]
    latency_ms: float


class RetrievalConfigPatch(BaseModel):
    """Only what the running service actually applies. RRF k and MMR lambda
    are fixed when the service is built, so they are not accepted here."""

    model_config = ConfigDict(extra="forbid")

    result_cache_ttl: int | None = Field(default=None, ge=0)


def _to_item(r: RetrievalResult) -> SearchResultItem:
    return SearchResultItem(
        doc_id=r.doc_id,
        title=r.title,
        text=r.text,
        url=r.url,
        score=r.score,
        metadata=r.metadata,
    )


class RerankRequest(BaseModel):
    queries: list[str] = Field(..., min_length=1)
    documents: list[list[dict]]
    rerank_topk: int | None = None
    return_scores: bool = False


class InternalSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=100)
    rerank: bool = False


class HybridSearchRequest(InternalSearchRequest):
    rrf_k: int = Field(default=60, ge=10, le=200)
    mmr_lambda: float = Field(default=0.5, ge=0.0, le=1.0)
    over_fetch: int = Field(default=2, ge=1, le=4)


class GraphSearchRequest(InternalSearchRequest):
    initial_k: int = Field(default=5, ge=1, le=50)
    max_entity_queries: int = Field(default=3, ge=0, le=10)


class BM25TuneRequest(BaseModel):
    qa_pairs_path: str
    k1_range: list[float] | None = None
    b_range: list[float] | None = None


class FusionWeightsRequest(BaseModel):
    qa_pairs_path: str
    w_sparse_range: list[float] | None = None
