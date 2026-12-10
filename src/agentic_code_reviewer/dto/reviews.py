"""HTTP DTOs for code review and HITL resume endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pr_id: str = Field(..., min_length=1)
    code_snippet: str = Field(..., min_length=1)
    query: str | None = None


class ResumeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    thread_id: str = Field(..., min_length=1)
    approved: bool


class ReviewResponse(BaseModel):
    thread_id: str
    status: str
    findings: list[str]
    interrupt_payload: dict[str, Any] | None = None
    retrieved_docs: list[str] = Field(default_factory=list)