"""POST /api/feedback — persists thumbs_up / thumbs_down signals."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from src.internal.schema.retrieval_feedback_schema import FeedbackRequest
from src.internal.schema.retrieval_feedback_schema import FeedbackResponse
from src.internal.service.store_service import AgenticSearchStore
from src.internal.middleware.auth_middleware import caller_may_use_session
from src.internal.service.auth.user_resolution import resolve_active_user


def create_feedback_router(db: AgenticSearchStore) -> APIRouter:
    """Return a router with POST /api/feedback."""
    router = APIRouter(tags=["feedback"])

    @router.post("/api/feedback", response_model=FeedbackResponse)
    def submit_feedback(
        request: FeedbackRequest, http_request: Request
    ) -> FeedbackResponse:
        # An unknown session id is refused, not accepted: this row feeds the
        # SFT and feedback-GRPO loaders, so accepting feedback for a session
        # that does not exist would let an unauthenticated caller write
        # training data. A known session is refused unless the caller may use
        # it (an anonymous session's id is its capability, as elsewhere).
        session = db.get_chat_session(request.session_id)
        if session is None or not caller_may_use_session(
            session, resolve_active_user(http_request, db)
        ):
            raise HTTPException(status_code=404, detail="Session not found")
        db.save_retrieval_feedback(
            request.session_id,
            request.signal,
            target=request.target,
            note=request.note,
            source=request.source,
            parent_feedback_id=request.parent_feedback_id,
            correlation_id=request.correlation_id,
        )
        return FeedbackResponse(ok=True)

    return router
