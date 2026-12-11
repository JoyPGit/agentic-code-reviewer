from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import re
import threading
from typing import Callable, Collection, Mapping, Sequence

from sqlalchemy import select

from agentic_code_reviewer.db.entities import RagDocumentEntity
from agentic_code_reviewer.db.session import session_scope


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    text: str
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    documents: list[Document]
    scores: dict[str, float]
    abstained: bool
    reason: str | None = None


DenseSearch = Callable[[str, int, Collection[str] | None], Sequence[tuple[str, float]]]


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def load_rag_documents_from_db(
    *,
    source: str | None = None,
    source_prefix: str | None = None,
) -> list[Document]:
    with session_scope() as db:
        rows = db.scalars(select(RagDocumentEntity)).all()
        docs: list[Document] = []
        for row in rows:
            meta = dict(row.metadata_ or {})
            if source and meta.get("source") != source:
                continue
            file_path = str(meta.get("file_path") or meta.get("source") or "")
            if source_prefix and not file_path.startswith(source_prefix.lstrip("./")):
                continue
            docs.append(
                Document(id=row.id, text=row.content, metadata={**meta, "title": row.title})
            )
        return docs


def make_pgvector_cosine_search(embed_query: Callable[[str], list[float]]) -> DenseSearch:
    def _search(
        query: str,
        limit: int,
        allowed_ids: Collection[str] | None = None,
    ) -> list[tuple[str, float]]:
        if allowed_ids is not None and not allowed_ids:
            return []

        q_vec = embed_query(query)
        sim_col = (1.0 - RagDocumentEntity.embedding.cosine_distance(q_vec)).label("sim")
        with session_scope() as db:
            stmt = select(RagDocumentEntity.id, sim_col).where(
                RagDocumentEntity.embedding.is_not(None)
            )
            if allowed_ids is not None:
                stmt = stmt.where(RagDocumentEntity.id.in_(list(allowed_ids)))
            stmt = stmt.order_by(RagDocumentEntity.embedding.cosine_distance(q_vec)).limit(limit)
            return [(str(doc_id), float(sim)) for doc_id, sim in db.execute(stmt).all()]

    return _search


class HybridRetriever:
    def __init__(
        self,
        documents: Sequence[Document] = (),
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
        load_from_db: bool = False,
        source: str | None = None,
        source_prefix: str | None = None,
        is_scoped: bool = False,
    ) -> None:
        if top_k < 1 or rrf_k < 1:
            raise ValueError("top_k and rrf_k must be positive.")
        if bm25_weight < 0 or dense_weight < 0 or bm25_weight + dense_weight == 0:
            raise ValueError("Invalid weights.")
        if not 0 <= bm25_b <= 1 or bm25_k1 <= 0:
            raise ValueError("Invalid BM25 parameters.")
        if min_bm25_score < 0 or not math.isfinite(min_dense_score):
            raise ValueError("Invalid relevance thresholds.")

        self._lock = threading.RLock()
        self.dense_search = dense_search
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.min_bm25_score = min_bm25_score
        self.min_dense_score = min_dense_score
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self._source = source
        self._source_prefix = source_prefix
        self._is_scoped = is_scoped or bool(source or source_prefix)

        initial_docs = (
            load_rag_documents_from_db(source=source, source_prefix=source_prefix)
            if load_from_db
            else documents
        )
        self._rebuild_index(initial_docs)

    def _rebuild_index(self, documents: Sequence[Document]) -> None:
        ids = [doc.id for doc in documents]
        if len(ids) != len(set(ids)):
            raise ValueError("Document IDs must be unique.")

        with self._lock:
            self.documents = {doc.id: doc for doc in documents}
            self.tokens = {doc.id: tokenize(doc.text) for doc in documents}
            self.doc_lengths = {doc_id: len(toks) for doc_id, toks in self.tokens.items()}
            self.avg_doc_length = (
                sum(self.doc_lengths.values()) / len(documents) if documents else 0.0
            )
            self.term_frequencies = {
                doc_id: Counter(toks) for doc_id, toks in self.tokens.items()
            }
            doc_freqs: Counter[str] = Counter()
            for toks in self.tokens.values():
                doc_freqs.update(set(toks))
            self.document_frequencies = doc_freqs

    def refresh_from_db(
        self,
        *,
        source: str | None = None,
        source_prefix: str | None = None,
    ) -> int:
        eff_source = source if source is not None else self._source
        eff_prefix = source_prefix if source_prefix is not None else self._source_prefix
        docs = load_rag_documents_from_db(source=eff_source, source_prefix=eff_prefix)
        self._rebuild_index(docs)
        return len(docs)

    def scoped(
        self,
        predicate: Callable[[Document], bool],
        *,
        top_k: int | None = None,
    ) -> HybridRetriever:
        """Create a filtered view (e.g., for /rag/ask folder docs) sharing dense_search."""
        with self._lock:
            filtered = [doc for doc in self.documents.values() if predicate(doc)]
        return HybridRetriever(
            documents=filtered,
            dense_search=self.dense_search,
            top_k=top_k or self.top_k,
            rrf_k=self.rrf_k,
            bm25_weight=self.bm25_weight,
            dense_weight=self.dense_weight,
            min_bm25_score=self.min_bm25_score,
            min_dense_score=self.min_dense_score,
            bm25_k1=self.bm25_k1,
            bm25_b=self.bm25_b,
            is_scoped=True,
        )

    def _bm25_locked(self, query: str) -> list[tuple[str, float]]:
        terms = set(tokenize(query))
        if not terms or not self.documents:
            return []

        total_docs = len(self.documents)
        results: list[tuple[str, float]] = []
        for doc_id, freqs in self.term_frequencies.items():
            doc_len = self.doc_lengths[doc_id]
            score = 0.0
            for term in terms:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                df = self.document_frequencies[term]
                idf = math.log(1 + (total_docs - df + 0.5) / (df + 0.5))
                denom = tf + self.bm25_k1 * (
                    1 - self.bm25_b + self.bm25_b * doc_len / max(self.avg_doc_length, 1)
                )
                score += idf * (tf * (self.bm25_k1 + 1) / denom)
            if score > 0:
                results.append((doc_id, score))

        return sorted(results, key=lambda item: item[1], reverse=True)

    def retrieve(self, query: str, top_k: int | None = None) -> RetrievalResult:
        if not isinstance(query, str) or not query.strip():
            return RetrievalResult([], {}, True, "Empty query.")

        limit = self.top_k if top_k is None else top_k
        if limit < 1:
            raise ValueError("top_k must be positive.")

        with self._lock:
            if not self.documents:
                return RetrievalResult([], {}, True, "Document corpus is empty.")
            docs_snapshot = dict(self.documents)
            sparse = self._bm25_locked(query)
            allowed_ids = set(docs_snapshot.keys()) if self._is_scoped else None

        dense: list[tuple[str, float]] = []
        if self.dense_search is not None:
            raw_dense = self.dense_search(query, limit, allowed_ids)
            dense = [
                (doc_id, score)
                for doc_id, score in raw_dense
                if doc_id in docs_snapshot and math.isfinite(score)
            ]
            dense.sort(key=lambda item: item[1], reverse=True)

        bm25_ok = bool(sparse) and sparse[0][1] >= self.min_bm25_score
        dense_ok = bool(dense) and dense[0][1] >= self.min_dense_score
        if not bm25_ok and not dense_ok:
            return RetrievalResult(
                [], {}, True, "No retrieval signal exceeded the configured relevance thresholds."
            )

        fused: dict[str, float] = {}
        for weight, ranking in ((self.bm25_weight, sparse), (self.dense_weight, dense)):
            for rank, (doc_id, _) in enumerate(ranking, start=1):
                fused[doc_id] = fused.get(doc_id, 0.0) + weight / (self.rrf_k + rank)

        ranked = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:limit]
        return RetrievalResult(
            documents=[docs_snapshot[doc_id] for doc_id, _ in ranked],
            scores=dict(ranked),
            abstained=False,
        )