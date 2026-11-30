"""Request models shared by the standalone search servers."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    queries: list[str] = Field(..., min_length=1)


class FetchRequest(BaseModel):
    urls: list[str] = Field(..., min_length=1)
