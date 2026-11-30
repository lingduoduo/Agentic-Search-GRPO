"""Request/response models of the evaluation API."""

from __future__ import annotations

from pydantic import BaseModel
from pydantic import Field

from src.internal.core.rag.models import SearchFilters


class EvalConfigurationOptions(BaseModel):
    """Parameters for a single evaluation run."""

    query: str = Field(..., min_length=1)
    num_hits: int = Field(default=5, ge=1, le=50)
    run_query_expansion: bool = False
    filters: SearchFilters | None = None


class EvalResultDoc(BaseModel):
    title: str | None
    url: str | None
    score: float
    content_preview: str


class EvalRunResult(BaseModel):
    success: bool
    query: str
    executed_queries: list[str]
    num_results: int
    results: list[EvalResultDoc]
    error: str | None = None


class EvalRunAck(BaseModel):
    """Returned immediately when an eval is queued (Celery mode) or completed."""

    success: bool
    message: str | None = None


class EvalsSummary(BaseModel):
    thumbs_up_rate: float
    ctr: float
    rated_queries: int
    # Per feedback target (retrieval / generation / overall): rated count and
    # thumbs-up rate, so retrieval complaints read apart from answer complaints.
    by_target: dict[str, dict[str, float]] = Field(default_factory=dict)
