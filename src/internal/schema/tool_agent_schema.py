"""Pydantic model of one tool call in a ToolAgentLoop trace."""

from __future__ import annotations

from pydantic import BaseModel


class ToolCallView(BaseModel):
    tool_name: str
    status: str
    arguments: dict[str, object]
    result_summary: str
    latency_ms: int
    error: str | None = None
