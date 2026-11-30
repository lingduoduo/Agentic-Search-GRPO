"""Request/response models of the knowledge-base (datasets) API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.internal.schema.tools_schema import Paginator

# The name is the corpus key (``--corpus``, the manifest, the export file name),
# so it is fixed at creation and kept to characters safe in all three.
NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"


class DatasetView(BaseModel):
    name: str
    path: str | None
    docs: int | None
    domain: str | None
    # The label results from this corpus cite.
    source: str
    # Its file exists on the server.
    available: bool
    # Loaded by the in-process retriever; None when a separate retrieval
    # server answers, since its corpus is not known here.
    served: bool | None
    # Its documents live in the store and can be edited.
    managed: bool
    description: str | None
    updated_at: str | None


class DatasetPage(BaseModel):
    list: list[DatasetView]
    paginator: Paginator


class DatasetDocumentView(BaseModel):
    # The corpus id search results cite.
    id: str | None
    # The store's id, for the document routes; None for an unmanaged corpus.
    document_id: str | None
    title: str | None
    contents: str | None
    source: str | None
    acl: list[str]
    # Disabled documents stay in the store but are not exported to search.
    enabled: bool
    updated_at: str | None


class DatasetDocumentPage(BaseModel):
    list: list[DatasetDocumentView]
    paginator: Paginator


class CreateDatasetRequest(BaseModel):
    name: str = Field(pattern=NAME_PATTERN)
    description: str = Field(default="", max_length=2000)
    domain: str | None = Field(default=None, max_length=200)
    source: str | None = Field(default=None, max_length=200)


class UpdateDatasetRequest(BaseModel):
    """Only the fields sent change; a blank domain or source clears it."""

    description: str | None = Field(default=None, max_length=2000)
    domain: str | None = Field(default=None, max_length=200)
    source: str | None = Field(default=None, max_length=200)


class UpdateDocumentRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=500)
    enabled: bool | None = None


class UploadFileView(BaseModel):
    filename: str
    # waiting -> parsing -> completed | error
    status: str
    error: str | None
    document_count: int


class DocumentBatchView(BaseModel):
    batch: str
    files: list[UploadFileView]
    # Every file is completed or error.
    done: bool


class HitRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)


class HitResult(BaseModel):
    id: str | None
    title: str | None
    contents: str | None
    source: str | None
    score: float


class HitResponse(BaseModel):
    query: str
    top_k: int
    results: list[HitResult]
    latency_ms: float


class DatasetQueryView(BaseModel):
    query: str
    top_k: int
    result_count: int
    created_at: str | None
