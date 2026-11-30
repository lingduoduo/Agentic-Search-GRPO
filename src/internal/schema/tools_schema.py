"""Request/response models of the tool management API (``/admin/tools``)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ToolView(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]
    source: str
    provider_id: str | None
    # What to show for the provider: the registered OpenAPI provider name (its
    # provider_id is a UUID) or the MCP server name; None for function tools.
    provider_name: str | None = None
    # The OpenAPI schema's info description; None for function and MCP tools.
    provider_description: str | None = None
    # Both come from ToolEntry and were being dropped here: all_summaries()
    # returns them, but a field absent from the model is silently discarded, so
    # no caller could tell a registered-but-not-agent-offered tool from a normal
    # one. That distinction is the usual answer to "why did the agent ignore it".
    agent_callable: bool = True
    user_scoped: bool = False
    effect: str = "unspecified"
    result_kind: str | None = None
    citeable: bool = False
    retries_internally: bool = False


class OpenAPIRegisterRequest(BaseModel):
    name: str = Field(..., description="Human-readable name for this API provider")
    openapi_json: str = Field(..., description="OpenAPI 3.x JSON schema as a string")
    headers: dict[str, str] = Field(
        default_factory=dict,
        description="HTTP headers to include in every API call (e.g. Authorization)",
    )


class OpenAPIRegisterResponse(BaseModel):
    provider_id: str
    tool_names: list[str]


class OpenAPIValidateRequest(BaseModel):
    openapi_json: str


class OpenAPIOperation(BaseModel):
    name: str
    description: str
    method: str
    path: str


class OpenAPIValidateResponse(BaseModel):
    tools: list[OpenAPIOperation]


class OpenAPIProviderDetail(BaseModel):
    provider_id: str
    name: str
    description: str
    openapi_json: str
    headers: dict[str, str]


class ToolProviderView(BaseModel):
    """The tools from one place: an OpenAPI provider, an MCP server, or
    ``local`` (built-in function tools)."""

    id: str
    name: str
    description: str
    source: str
    tools: list[ToolView]


class Paginator(BaseModel):
    current_page: int
    page_size: int
    total_page: int
    total_record: int


class ToolProviderPage(BaseModel):
    list: list[ToolProviderView]
    paginator: Paginator


class DiscoverRequest(BaseModel):
    query: str = Field(..., description="Query to rank the registered tools against")


class InvokeRequest(BaseModel):
    arguments: dict[str, Any] = Field(default_factory=dict)


class InvokeResponse(BaseModel):
    response: str
    raw: Any
    errors: list[str]
