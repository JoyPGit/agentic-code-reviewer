
"""MCP server exposing the code reviewer's RAG functionality."""

from __future__ import annotations

from fastmcp import FastMCP

from agentic_code_reviewer.rag import Document, HybridRetriever


# --------------------------------------------------
# 1. Initialize MCP server
# --------------------------------------------------

mcp = FastMCP("CodeReviewerMCP")


# --------------------------------------------------
# 2. Sample documentation corpus
# --------------------------------------------------

documents = [
    Document(
        id="security-001",
        text=(
            "Never hardcode API keys, passwords, tokens, or "
            "database credentials in source code. Use environment "
            "variables or a secure secrets manager."
        ),
        metadata={
            "category": "security",
            "severity": "critical",
            "source": "security-guidelines",
        },
    ),
    Document(
        id="security-002",
        text=(
            "Avoid eval and exec when processing untrusted input. "
            "Use parameterized SQL queries to prevent SQL injection."
        ),
        metadata={
            "category": "security",
            "severity": "high",
            "source": "secure-python",
        },
    ),
    Document(
        id="security-003",
        text=(
            "Never store passwords in plaintext. "
            "Use Argon2id or bcrypt for secure password "
            "hashing and unique salts for each password."
        ),
        metadata={"category": "security"},
    ),
    Document(
        id="architecture-001",
        text=(
            "Use modular architecture with separate retrieval, "
            "analysis, and review components. Keep business logic "
            "independent from external interfaces."
        ),
        metadata={
            "category": "architecture",
            "severity": "medium",
            "source": "architecture-guidelines",
        },
    ),
    Document(
        id="code-review-001",
        text=(
            "Every pull request should include meaningful tests, "
            "clear documentation, and a description of the changes. "
            "Reviewers should check correctness and maintainability."
        ),
        metadata={
            "category": "code-review",
            "severity": "medium",
            "source": "review-guidelines",
        },
    ),
]


# --------------------------------------------------
# 3. Initialize HybridRetriever
# --------------------------------------------------

retriever = HybridRetriever(
    documents=documents,
    top_k=3,
    min_bm25_score=0.5,
)


# --------------------------------------------------
# 4. MCP Tool: Search documentation
# --------------------------------------------------

@mcp.tool()
def search_docs(
    query: str,
    top_k: int = 3,
) -> dict:
    """Search code review documentation using hybrid retrieval.

    Args:
        query: Natural-language question about code,
            security, or software architecture.
        top_k: Maximum number of documents to return.
            Must be at least 1.

    Returns:
        Structured retrieval results containing abstention
        status, reason, scores, and matching documents.
    """

    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    if not isinstance(query, str):
        raise ValueError("query must be a string.")

    result = retriever.retrieve(
        query,
        top_k=top_k,
    )

    # print("Abstained:", result.abstained)
    # print("Reason:", result.reason)
    # print("Scores:", result.scores)
    # print("Retrieved IDs:", [doc.id for doc in result.documents])

    return {
        "abstained": result.abstained,
        "reason": result.reason,
        "scores": result.scores,
        "documents": [
            {
                "id": doc.id,
                "text": doc.text,
                "metadata": dict(doc.metadata),
            }
            for doc in result.documents
        ],
    }


# --------------------------------------------------
# 5. MCP Resource: Corpus statistics
# --------------------------------------------------

@mcp.resource("repo://corpus/stats")
def corpus_stats() -> dict:
    """Return read-only statistics about the retrieval corpus."""
    # corpus from the documents json above
    metadata_keys = sorted({
        key
        for doc in documents
        for key in doc.metadata.keys()
    })

    return {
        "document_count": len(documents),
        "document_ids": [
            doc.id for doc in documents
        ],
        "metadata_keys": metadata_keys,
    }


# --------------------------------------------------
# 6. Run MCP server
# --------------------------------------------------

if __name__ == "__main__":
    mcp.run()


########
# flowchart TD
#     A[MCP Client / AI Agent] --> B[search_docs]
#     B --> C   [HybridRetriever]
#     C --> D   [BM25 Retrieval]
#     D --> E   {Relevant document?}
#     E --> Yes -> F[Return documents and scores]
#     E --> No  -> G[Return abstention]
#     F --> H   [Structured JSON]
#     G --> H
#     H --> A