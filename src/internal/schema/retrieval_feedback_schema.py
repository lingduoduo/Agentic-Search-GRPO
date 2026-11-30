"""Request/response models of ``POST /api/feedback``."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


FeedbackTarget = Literal["retrieval", "generation", "overall"]


class FeedbackRequest(BaseModel):
    session_id: str
    signal: Literal["thumbs_up", "thumbs_down"]
    # What the signal is about: the documents that were retrieved, the answer
    # written from them, or the turn as a whole. A thumbs-down on "retrieval"
    # says the sources were wrong; on "generation" that the answer was wrong
    # given the sources.
    target: FeedbackTarget = "overall"
    note: str | None = None
    source: str | None = None
    parent_feedback_id: str | None = None
    correlation_id: str | None = None


class FeedbackResponse(BaseModel):
    ok: bool
