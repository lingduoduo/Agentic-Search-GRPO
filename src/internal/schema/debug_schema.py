"""Request models of the dev-console debug router."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class DebugRetrievalRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=10, le=200)
    mmr_lambda: float = Field(default=0.5, ge=0.0, le=1.0)
    over_fetch: int = Field(default=2, ge=1, le=4)
    rerank: bool = False


class DebugQueryTransformRequest(BaseModel):
    query: str = Field(..., min_length=1)
    filters: dict | None = None


class DebugToolDiscoverRequest(BaseModel):
    query: str = Field(..., min_length=1)

    @field_validator("query")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank")
        return v
