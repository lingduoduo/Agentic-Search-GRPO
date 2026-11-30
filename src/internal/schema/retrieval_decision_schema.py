"""Request model of the decision-navigation retrieval server's ``POST /retrieve``."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class RetrieveRequest(BaseModel):
    query: str | None = Field(default=None, min_length=1)
    queries: list[str] | None = Field(default=None, min_length=1, max_length=32)
    topk: int = Field(default=5, ge=1)
    return_scores: bool = False
    filters: dict | None = None
    include_trace: bool = False

    @model_validator(mode="after")
    def validate_queries(self) -> RetrieveRequest:
        if (self.query is None) == (self.queries is None):
            raise ValueError("Provide exactly one of query or queries")
        if any(not query.strip() for query in self.resolved_queries()):
            raise ValueError("Queries must not be blank")
        return self

    def resolved_queries(self) -> list[str]:
        return [self.query] if self.query is not None else self.queries or []
