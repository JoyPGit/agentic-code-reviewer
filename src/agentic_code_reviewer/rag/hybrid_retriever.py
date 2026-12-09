
"""Hybrid BM25 and dense retrieval with relevance-based abstention."""

from __future__ import annotations

import math
import re

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence


@dataclass(frozen=True)
class Document:
    """A document in the retrieval corpus."""

    id: str
    text: str
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalResult:
    """Result returned by HybridRetriever."""

    documents: list[Document]
    scores: dict[str, float]
    abstained: bool
    reason: str | None = None


# Dense search returns (document_id, similarity_score).
# Scores must be higher-is-better and use a consistent scale.
DenseSearch = Callable[
    [str, int],
    Sequence[tuple[str, float]],
]


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase alphanumeric tokens."""
    return re.findall(r"\b\w+\b", text.lower())


class HybridRetriever:
    """BM25 + optional dense retrieval with weighted RRF."""

    def __init__(
        self,
        documents: Sequence[Document],
        dense_search: DenseSearch | None = None,
        *,
        top_k: int = 5,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        min_bm25_score: float = 0.5,
        min_dense_score: float = 0.35,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
    ) -> None:
        if not documents:
            raise ValueError("Document corpus cannot be empty.")

        if top_k < 1 or rrf_k < 1:
            raise ValueError("top_k and rrf_k must be positive.")

        if bm25_weight < 0 or dense_weight < 0:
            raise ValueError("Weights cannot be negative.")

        if bm25_weight + dense_weight == 0:
            raise ValueError("At least one weight must be positive.")

        if not 0 <= bm25_b <= 1 or bm25_k1 <= 0:
            raise ValueError("Invalid BM25 parameters.")

        if min_bm25_score < 0:
            raise ValueError("BM25 threshold cannot be negative.")

        if not math.isfinite(min_dense_score):
            raise ValueError("Dense threshold must be finite.")

        ids = [doc.id for doc in documents]

        if len(ids) != len(set(ids)):
            raise ValueError("Document IDs must be unique.")

        self.documents = {doc.id: doc for doc in documents}
        self.dense_search = dense_search

        self.top_k = top_k
        self.rrf_k = rrf_k

        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

        self.min_bm25_score = min_bm25_score
        self.min_dense_score = min_dense_score

        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b

        self.tokens = {
            doc.id: tokenize(doc.text)
            for doc in documents
        }

        self.doc_lengths = {
            doc_id: len(tokens)
            for doc_id, tokens in self.tokens.items()
        }

        self.avg_doc_length = (
            sum(self.doc_lengths.values()) / len(documents)
        )

        self.term_frequencies = {
            doc_id: Counter(tokens)
            for doc_id, tokens in self.tokens.items()
        }

        self.document_frequencies: Counter[str] = Counter()

        for tokens in self.tokens.values():
            self.document_frequencies.update(set(tokens))

    def _bm25(self, query: str) -> list[tuple[str, float]]:
        """Calculate BM25 scores and rank documents."""

        terms = set(tokenize(query))

        if not terms:
            return []

        total_docs = len(self.documents)
        results = []

        for doc_id, frequencies in self.term_frequencies.items():
            doc_length = self.doc_lengths[doc_id]
            score = 0.0

            for term in terms:
                tf = frequencies.get(term, 0)

                if tf == 0:
                    continue

                df = self.document_frequencies[term]

                idf = math.log(
                    1 + (total_docs - df + 0.5) / (df + 0.5)
                )

                denominator = tf + self.bm25_k1 * (
                    1 - self.bm25_b
                    + self.bm25_b * doc_length
                    / max(self.avg_doc_length, 1)
                )

                score += idf * (
                    tf * (self.bm25_k1 + 1) / denominator
                )

            if score > 0:
                results.append((doc_id, score))

        return sorted(
            results,
            key=lambda item: item[1],
            reverse=True,
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> RetrievalResult:
        """Retrieve documents or abstain if relevance is insufficient."""

        if not isinstance(query, str) or not query.strip():
            return RetrievalResult(
                documents=[],
                scores={},
                abstained=True,
                reason="Empty query.",
            )

        limit = self.top_k if top_k is None else top_k

        if limit < 1:
            raise ValueError("top_k must be positive.")

        sparse = self._bm25(query)

        dense = []

        if self.dense_search is not None:
            raw_dense = self.dense_search(query, limit)

            for doc_id, score in raw_dense:
                if doc_id not in self.documents:
                    continue

                if not math.isfinite(score):
                    continue

                dense.append((doc_id, score))

            dense.sort(
                key=lambda item: item[1],
                reverse=True,
            )

        # Check relevance independently before fusion.
        bm25_confident = (
            bool(sparse)
            and sparse[0][1] >= self.min_bm25_score
        )

        dense_confident = (
            bool(dense)
            and dense[0][1] >= self.min_dense_score
        )

        if not bm25_confident and not dense_confident:
            return RetrievalResult(
                documents=[],
                scores={},
                abstained=True,
                reason=(
                    "No retrieval signal exceeded the "
                    "configured relevance thresholds."
                ),
            )

        # Weighted Reciprocal Rank Fusion.
        fused_scores: dict[str, float] = {}

        rankings = [
            (self.bm25_weight, sparse),
            (self.dense_weight, dense),
        ]

        for weight, ranking in rankings:
            for rank, (doc_id, _) in enumerate(
                ranking,
                start=1,
            ):
                fused_scores[doc_id] = (
                    fused_scores.get(doc_id, 0.0)
                    + weight / (self.rrf_k + rank)
                )

        ranked = sorted(
            fused_scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:limit]

        return RetrievalResult(
            documents=[
                self.documents[doc_id]
                for doc_id, _ in ranked
            ],
            scores=dict(ranked),
            abstained=False,
        )
