"""Request model of the demo and hybrid retrieval servers' ``POST /retrieve``."""

from __future__ import annotations

from pydantic import BaseModel


DEFAULT_TOPK = 5


class RetrieveRequest(BaseModel):
    queries: list[str] | None = None
    query: str | None = None
    topk: int = DEFAULT_TOPK
    return_scores: bool = False
    filters: dict | None = None

    def resolved_queries(self) -> list[str]:
        if self.queries:
            return self.queries
        if self.query:
            return [self.query]
        return []
