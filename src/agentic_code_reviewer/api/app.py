"""FastAPI endpoints for the agentic code reviewer."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, status
from fastapi.encoders import jsonable_encoder
from agentic_code_reviewer.schemas.schema import (
    ResumeRequest,
    ReviewRequest,
    ReviewResponse,
)

from langgraph.types import Command

from agentic_code_reviewer.rag import HybridRetriever
# API needs the PR review graph, not the iterative review-loop graph.
from agentic_code_reviewer.graphs.hitl_review import graph

# 1. import Pydantic v2 request/response schemas from schema

# --------------------------------------------------
# 2. Initialize FastAPI
# --------------------------------------------------

app = FastAPI(
    title="Agentic Code Reviewer API",
    description="REST API for RAG-powered PR reviews.",
    version="1.0.0",
)

app.state.review_graph = None
app.state.retriever = None


def configure_app(
        review_graph: Any,
        retriever: HybridRetriever | None = None,
) -> None:
    """Inject the compiled LangGraph and optional retriever."""

    app.state.review_graph = review_graph
    app.state.retriever = retriever


# import graph from module creating langgraph


def get_interrupt_payload(result: dict) -> dict | None:
    """Convert LangGraph interrupt objects into JSON-compatible data."""

    interrupts = result.get("__interrupt__")

    if not interrupts:
        return None

    payload = []

    for item in interrupts:
        value = getattr(item, "value", item)
        payload.append(jsonable_encoder(value))

    return {"interrupts": payload}


# --------------------------------------------------
# 3. GET /health
# --------------------------------------------------

@app.get(
    "/health",
    status_code=status.HTTP_200_OK,
)
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


# --------------------------------------------------
# 4. POST /reviews
# --------------------------------------------------

@app.post(
    "/reviews",
    response_model=ReviewResponse,
    status_code=status.HTTP_200_OK,
)
async def create_review(
        payload: ReviewRequest,
) -> ReviewResponse:

    retrieved_docs: list[str] = []

    # Optional RAG retrieval.
    retriever: HybridRetriever | None = app.state.retriever

    if payload.query is not None and payload.query.strip():
        if retriever is not None:
            retrieval_result = retriever.retrieve(payload.query)

            if not retrieval_result.abstained:
                retrieved_docs = [
                    doc.id
                    for doc in retrieval_result.documents
                ]

    # LangGraph thread ID.
    config = {
        "configurable": {
            "thread_id": payload.pr_id,
        }
    }

    # Initial graph state.
    initial_state = {
        "pr_id": payload.pr_id,
        "code_snippet": payload.code_snippet,
        "findings": [],
        "human_approved": False,
        "status": "pending",
        "retrieved_docs": retrieved_docs,
    }

    result = graph.invoke(
        initial_state,
        config=config,
    )

    interrupt_payload = get_interrupt_payload(result)

    if interrupt_payload is not None:
        return ReviewResponse(
            thread_id=payload.pr_id,
            status="awaiting_approval",
            findings=result.get("findings", []),
            interrupt_payload=interrupt_payload,
            retrieved_docs=retrieved_docs,
        )

    return ReviewResponse(
        thread_id=payload.pr_id,
        status=result.get("status", "pending"),
        findings=result.get("findings", []),
        retrieved_docs=retrieved_docs,
    )


# --------------------------------------------------
# 5. POST /reviews/resume
# --------------------------------------------------

@app.post(
    "/reviews/resume",
    response_model=ReviewResponse,
    status_code=status.HTTP_200_OK,
)
async def resume_review(
        payload: ResumeRequest,
) -> ReviewResponse:

    config = {
        "configurable": {
            "thread_id": payload.thread_id,
        }
    }

    # Ensure the requested thread exists and is paused.
    snapshot = graph.get_state(config)

    if snapshot is None or not snapshot.next:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No interrupted review found for this thread.",
        )

    # Resume the interrupted graph.
    result = graph.invoke(
        Command(
            resume={
                "approved": payload.approved,
            }
        ),
        config=config,
    )

    interrupt_payload = get_interrupt_payload(result)

    if interrupt_payload is not None:
        response_status = "awaiting_approval"
    else:
        response_status = result.get("status", "pending")

    return ReviewResponse(
        thread_id=payload.thread_id,
        status=response_status,
        findings=result.get("findings", []),
        interrupt_payload=interrupt_payload,
        retrieved_docs=result.get("retrieved_docs", []),
    )
