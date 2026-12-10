"""LangGraph state definitions for review and HITL workflows."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class ReviewState(TypedDict):
    code_snippet: str
    findings: Annotated[list[str], operator.add]
    attempts: int
    approved: bool


class PRReviewState(TypedDict):
    pr_id: str
    code_snippet: str
    findings: Annotated[list[str], operator.add]
    human_approved: bool
    status: str
    retrieved_docs: list[str]