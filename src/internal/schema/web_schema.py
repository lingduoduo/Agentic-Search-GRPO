"""Request/response models of the web app's session, agent and tool-decision routes."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.internal.schema.tool_agent_schema import ToolCallView


class SessionCreateRequest(BaseModel):
    title: str | None = None
    user_id: str | None = None


class ToolApprovalDecisionRequest(BaseModel):
    decision: Literal["approve", "deny"]


class ToolApprovalDecisionResponse(BaseModel):
    id: str
    decision: str


class ToolEscalationDecisionRequest(BaseModel):
    decision: Literal["retry", "skip", "cancel"]


class ToolEscalationDecisionResponse(BaseModel):
    id: str
    decision: str


class ChatMessageView(BaseModel):
    role: str
    content: str
    metadata: dict[str, object] = Field(default_factory=dict)


class ChatSessionView(BaseModel):
    id: str
    title: str | None = None
    user_id: str | None = None
    messages: list[ChatMessageView] = Field(default_factory=list)


class SourceDocumentView(BaseModel):
    id: str
    citation: str
    title: str
    content: str
    url: str | None = None
    score: float = 0.0
    metadata: dict[str, object] = Field(default_factory=dict)


class WsTokenResponse(BaseModel):
    token: str
    expires_in: int


class AgentExperienceRequest(BaseModel):
    query: str = Field(..., min_length=1)
    session_id: str | None = None
    user_id: str | None = None
    search_url: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)
    source_provider: str = Field(
        default="auto",
        description=(
            "'auto' (default — internal retrieval first, then SerpAPI and the "
            "configured browser fallback when evidence is weak or empty), "
            "'retrieval', 'serpapi', 'google', 'browser', or 'all'. An explicit "
            "value other "
            "than 'auto' forces a search against that single provider (dev only)."
        ),
    )
    mode: str | None = Field(
        default=None,
        description=(
            "Optional explicit mode override: 'search_tool', 'hybrid_search', 'chat_once', "
            "'chat_loop', 'search_agent', 'tool_agent'. When None, intent is auto-detected."
        ),
    )
    route: str | None = Field(
        default=None,
        description=(
            "Optional route chosen by the user after a clarification: 'chat', "
            "'search', or 'tool'. Skips the router and dispatches directly."
        ),
    )
    domain: str = Field(
        default="web",
        description=(
            "Optional search-source category hint applied to web search "
            "providers only. One of the 20 identifiers in DOMAIN_REGISTRY; "
            "'web' (default) leaves the query unchanged. Legacy topic "
            "identifiers are accepted as aliases. Not a result filter."
        ),
    )
    domains: list[str] | None = Field(
        default=None,
        description=(
            "Up to three search-source categories searched in parallel and "
            "fused. Mutually exclusive with a non-'web' domain."
        ),
    )


class ControlFlowEventView(BaseModel):
    sequence: int
    timestamp: str
    turn: int
    component: str
    action: str
    status: str
    duration_ms: int | None = None
    details: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class AgentExperienceResponse(BaseModel):
    session_id: str
    answer: str
    citations: list[str]
    documents: list[SourceDocumentView]
    messages: list[ChatMessageView]
    hook_metadata: dict[str, object] = Field(default_factory=dict)
    intent: str = "chat"  # "search" | "chat" | "tool" | "clarify"
    clarification: dict | None = None
    tool_calls: list[ToolCallView] = Field(default_factory=list)
    control_flow_trace: list[ControlFlowEventView] = Field(default_factory=list)
    domains: list[str] | None = None
    # Set only when the request asked for domains=["auto"].
    auto_domains: dict | None = None


class QueryProcessingHookResponse(BaseModel):
    query: str | None = None
    metadata: dict[str, object] = Field(default_factory=dict)
