"""HTTP DTOs for vision blueprint and documentation Q&A endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class StructureFromImagesResponse(BaseModel):
    project_name: str
    summary: str
    tree: str
    files: list[dict[str, Any]]
    architecture_notes: list[str]
    indexed_chunks: int


class AskDocsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    metadata_filter: dict[str, Any] | None = None


class SourceChunk(BaseModel):
    doc_id: str
    title: str
    score: float
    metadata: dict[str, Any]


class AskDocsResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    sources: list[SourceChunk]


class QaAskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    docs_prefix: str | None = Field(
        default=None,
        description="Optional relative path filter inside ingested docs, e.g. 'architecture/'",
    )
