
import operator

import pytest

from typing import Annotated, TypedDict

from fastapi.testclient import TestClient

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import START, END
from langgraph.graph import StateGraph
from langgraph.types import Command, interrupt

from agentic_code_reviewer.api.app import app, configure_app
from agentic_code_reviewer.rag import Document, HybridRetriever

# don't have class names starting with Test
class ReviewTestState(TypedDict):
    pr_id: str
    code_snippet: str
    findings: Annotated[list[str], operator.add]
    human_approved: bool
    status: str
    retrieved_docs: list[str]


def scan_node(state: ReviewTestState) -> dict:
    return {
        "findings": ["Security review completed"]
    }


def approval_node(state: ReviewTestState) -> Command:
    decision = interrupt({
        "pr_id": state["pr_id"],
        "findings": state["findings"],
        "question": "Approve posting these findings?",
    })

    approved = (
        decision is True
        or (
            isinstance(decision, dict)
            and decision.get("approved") is True
        )
    )

    return Command(
        update={
            "human_approved": approved,
        },
        goto="publish_node" if approved else "reject_node",
    )


def publish_node(state: ReviewTestState) -> dict:
    return {"status": "published"}


def reject_node(state: ReviewTestState) -> dict:
    return {"status": "rejected"}


@pytest.fixture
def client():
    builder = StateGraph(ReviewTestState)

    builder.add_node("scan_node", scan_node)
    builder.add_node("approval_node", approval_node)
    builder.add_node("publish_node", publish_node)
    builder.add_node("reject_node", reject_node)

    builder.add_edge(START, "scan_node")
    builder.add_edge("scan_node", "approval_node")
    builder.add_edge("publish_node", END)
    builder.add_edge("reject_node", END)

    graph = builder.compile(
        checkpointer=InMemorySaver()
    )

    retriever = HybridRetriever(
        documents=[
            Document(
                id="security-001",
                text=(
                    "Never hardcode API keys, passwords, "
                    "or database credentials in source code."
                    "Passwords should never be stored in plaintext."
                    "Use secure password hashing algorithms such as "
                    "Argon2id or bcrypt, with unique salts."
                ),
                metadata={"category": "security"},
            ),
        ],
        min_bm25_score=0.5,
    )

    configure_app(graph, retriever)

    with TestClient(app) as test_client:
        yield test_client

    configure_app(None, None)


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_review_and_retrieve_docs(client):
    response = client.post(
        "/reviews",
        json={
            "pr_id": "PR-101",
            "code_snippet": "password = '12345'",
            "query": "How should passwords be stored?",
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["thread_id"] == "PR-101"
    assert body["status"] == "awaiting_approval"
    assert body["interrupt_payload"] is not None
    assert "security-001" in body["retrieved_docs"]
    assert body["findings"] == [
        "Hardcoded secret detected",
        "No injection patterns",
    ]


def test_resume_review(client):
    initial = client.post(
        "/reviews",
        json={
            "pr_id": "PR-102",
            "code_snippet": "print('hello')",
        },
    )

    assert initial.status_code == 200
    assert initial.json()["status"] == "awaiting_approval"

    response = client.post(
        "/reviews/resume",
        json={
            "thread_id": "PR-102",
            "approved": True,
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["thread_id"] == "PR-102"
    assert body["status"] == "published"
    assert body["interrupt_payload"] is None
    assert body["findings"] == [
        "No hardcoded secrets",
        "No injection patterns",
    ]
