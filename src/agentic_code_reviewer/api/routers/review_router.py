"""PR review and HITL resume endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from langgraph.types import Command

from agentic_code_reviewer.rag import HybridRetriever
from agentic_code_reviewer.schemas.reviews import ResumeRequest, ReviewRequest, ReviewResponse

router = APIRouter(prefix="/reviews", tags=["reviews"])


def _get_review_graph(request: Request) -> Any:
    review_graph = getattr(request.app.state, "review_graph", None)
    if review_graph is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Review graph is not initialized.",
        )
    return review_graph


def _format_interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    payload = [jsonable_encoder(getattr(item, "value", item)) for item in interrupts]
    return {"interrupts": payload}


@router.post("", response_model=ReviewResponse, status_code=status.HTTP_200_OK)
async def create_review(request: Request, payload: ReviewRequest) -> ReviewResponse:
    graph = _get_review_graph(request)
    retriever: HybridRetriever | None = getattr(request.app.state, "retriever", None)

    retrieved_docs: list[str] = []
    if payload.query and payload.query.strip() and retriever is not None:
        retrieval_result = retriever.retrieve(payload.query)
        if not retrieval_result.abstained:
            retrieved_docs = [doc.id for doc in retrieval_result.documents]

    config = {"configurable": {"thread_id": payload.pr_id}}
    initial_state = {
        "pr_id": payload.pr_id,
        "code_snippet": payload.code_snippet,
        "findings": [],
        "human_approved": False,
        "status": "pending",
        "retrieved_docs": retrieved_docs,
    }

    result = await graph.ainvoke(initial_state, config=config)
    interrupt_payload = _format_interrupt_payload(result)

    return ReviewResponse(
        thread_id=payload.pr_id,
        status="awaiting_approval" if interrupt_payload else result.get("status", "pending"),
        findings=result.get("findings", []),
        interrupt_payload=interrupt_payload,
        retrieved_docs=retrieved_docs,
    )


@router.post("/resume", response_model=ReviewResponse, status_code=status.HTTP_200_OK)
async def resume_review(request: Request, payload: ResumeRequest) -> ReviewResponse:
    graph = _get_review_graph(request)
    config = {"configurable": {"thread_id": payload.thread_id}}

    snapshot = await graph.aget_state(config)
    if snapshot is None or not snapshot.next:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No interrupted review found for this thread.",
        )

    result = await graph.ainvoke(
        Command(resume={"approved": payload.approved}),
        config=config,
    )
    interrupt_payload = _format_interrupt_payload(result)

    return ReviewResponse(
        thread_id=payload.thread_id,
        status="awaiting_approval" if interrupt_payload else result.get("status", "pending"),
        findings=result.get("findings", []),
        interrupt_payload=interrupt_payload,
        retrieved_docs=result.get("retrieved_docs", []),
    )