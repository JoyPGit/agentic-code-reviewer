from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    doc_id: str
    title: str
    content: str
    score: float
    dense_similarity: float | None = None
    bm25_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RetrievalOutcome:
    query: str
    chunks: tuple[RetrievedChunk, ...]
    abstained: bool
    abstention_reason: str | None = None


