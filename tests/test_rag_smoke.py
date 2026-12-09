
import pytest

from agentic_code_reviewer.rag import Document, HybridRetriever


@pytest.fixture
def retriever():
    documents = [
        Document(
            id="doc-001",
            text=(
                "Hybrid retrieval combines BM25 keyword search "
                "with dense vector search. Reciprocal Rank Fusion "
                "combines rankings to improve document retrieval."
            ),
        ),
        Document(
            id="doc-002",
            text=(
                "Security code review identifies hardcoded "
                "credentials, unsafe execution and injection risks."
            ),
        ),
        Document(
            id="doc-003",
            text=(
                "Pull requests should include tests, documentation "
                "and clear descriptions of code changes."
            ),
        ),
    ]

    return HybridRetriever(
        documents=documents,
        top_k=3,
        min_bm25_score=0.5,
    )


def test_matching_query_returns_relevant_document(retriever):
    result = retriever.retrieve(
        "How does hybrid retrieval combine BM25 and dense vector search?"
    )

    assert result.abstained is False
    assert len(result.documents) > 0
    assert result.documents[0].id == "doc-001"


def test_out_of_domain_query_abstains(retriever):
    result = retriever.retrieve(
        "How do I bake a chocolate cake?"
    )

    assert result.abstained is True
    assert result.documents == []
    assert result.reason is not None


def test_empty_query_abstains(retriever):
    result = retriever.retrieve("")

    assert result.abstained is True
    assert result.documents == []
