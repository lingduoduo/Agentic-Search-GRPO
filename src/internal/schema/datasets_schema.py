"""Request/response models of the knowledge-base (datasets) API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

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
    # Managed datasets only: characters across its documents, and how many
    # times search tests have returned them.
    character_count: int | None
    hit_count: int | None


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
    # Its order in the dataset, from 0 (the line of an unmanaged corpus's
    # file); deleting documents leaves gaps.
    position: int
    character_count: int
    # Search tests that returned it; None for an unmanaged corpus.
    hit_count: int | None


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


class PreProcessRule(BaseModel):
    id: Literal["remove_extra_space", "remove_url_and_email"]
    enabled: bool


class SegmentRule(BaseModel):
    """How text is cut into passages; sizes count words."""

    # Split on these, coarsest first, e.g. ["\n\n", "\n", ". "].
    separators: list[str] = Field(min_length=1, max_length=20)
    chunk_size: int = Field(ge=50, le=2000)
    chunk_overlap: int = Field(default=0, ge=0)

    @field_validator("separators")
    @classmethod
    def _separators_are_short_text(cls, separators: list[str]) -> list[str]:
        if any(not 0 < len(sep) <= 20 for sep in separators):
            raise ValueError("each separator must be 1-20 characters")
        return separators

    @model_validator(mode="after")
    def _overlap_is_under_half(self) -> SegmentRule:
        if self.chunk_overlap * 2 >= self.chunk_size:
            raise ValueError("chunk_overlap must be under half of chunk_size")
        return self


class ProcessRuleRequest(BaseModel):
    """The ``rule`` form field of a custom upload, as JSON."""

    pre_process_rule: list[PreProcessRule] = Field(default_factory=list)
    segment: SegmentRule


class UploadFileView(BaseModel):
    filename: str
    # waiting -> parsing -> splitting -> indexing -> completed | error
    status: str
    error: str | None
    document_count: int
    # Bytes uploaded.
    size: int
    # Passages the file was split into, and how many are stored so far.
    segment_count: int
    completed_segment_count: int
    # When each stage finished; None until it has.
    processing_started_at: str | None
    parsing_completed_at: str | None
    splitting_completed_at: str | None
    indexing_completed_at: str | None
    completed_at: str | None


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
    # The store's id; None for an unmanaged corpus.
    document_id: str | None
    # Its order in the dataset, from 0 (the line of an unmanaged corpus's
    # file); deleting documents leaves gaps.
    position: int
    character_count: int
    # Search tests that returned it, this one included; None for an unmanaged
    # corpus.
    hit_count: int | None
    # The uploaded file it came from, when it was uploaded.
    filename: str | None
    # The query's terms that occur in it (lowercase, stop words left out).
    keywords: list[str]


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
