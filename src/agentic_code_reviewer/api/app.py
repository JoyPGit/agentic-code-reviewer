"""FastAPI endpoints for the agentic code reviewer."""

from __future__ import annotations

import asyncio

from dotenv import load_dotenv

from agentic_code_reviewer.rag.vision_structure import UploadedImage, generate_project_blueprint, \
    index_blueprint_in_pgvector

# add at the very top before langchain imports
load_dotenv()

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, status, Request, UploadFile, Form, File
from fastapi.encoders import jsonable_encoder
from agentic_code_reviewer.schemas.schema import (
    ResumeRequest,
    ReviewRequest,
    ReviewResponse, StructureFromImagesResponse,
)

from langgraph.types import Command

from agentic_code_reviewer.rag import HybridRetriever
# API needs the PR review graph from hitl, not the iterative review-loop graph.
from agentic_code_reviewer.graphs.hitl_review import build_review_graph
import os
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

# 1. import Pydantic v2 request/response schemas from schema


## Add db connection
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://acr_user:acr_pass@localhost:5433/acr_db",
)




# AsyncPostgresSaver.from_conn_string(...) is entered.
# await checkpointer.setup() runs.
# app.state.review_graph stays
@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncPostgresSaver.from_conn_string(DATABASE_URL) as checkpointer:
        await checkpointer.setup()
        app.state.review_graph = build_review_graph(checkpointer=checkpointer)
        yield

# --------------------------------------------------
# 2. Initialize FastAPI
# --------------------------------------------------

app = FastAPI(
    title="Agentic Code Reviewer API",
    description="REST API for RAG-powered PR reviews.",
    version="1.0.0",
    lifespan=lifespan,
)

# app.state.review_graph = None # already set in lifespan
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


# Request from fastapi
def _get_review_graph(request: Request) -> Any:
    review_graph = getattr(request.app.state, "review_graph", None)
    if review_graph is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Review graph is not initialized.",
        )
    return review_graph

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

# One critical detail still before running this against AsyncPostgresSaver:
# .invoke(...) and .get_state(...) are synchronous,
# while AsyncPostgresSaver requires await graph.ainvoke(...) and
# await graph.aget_state(...) inside async def routes.
# async await
# use aget_state() and ainvoke()

#
@app.post(
    "/reviews",
    response_model=ReviewResponse,
    status_code=status.HTTP_200_OK,
)
async def create_review(request: Request, payload: ReviewRequest) -> ReviewResponse:
    graph = _get_review_graph(request)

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

    result = await graph.ainvoke(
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
async def resume_review(request : Request,  payload: ResumeRequest) -> ReviewResponse:
    graph = _get_review_graph(request)
    config = {
        "configurable": {
            "thread_id": payload.thread_id,
        }
    }

    # Ensure the requested thread exists and is paused.
    snapshot = await graph.aget_state(config)

    if snapshot is None or not snapshot.next:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="No interrupted review found for this thread.",
        )

    # Resume the interrupted graph.
    result = await graph.ainvoke(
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


ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB per file
@app.post(
    "/rag/structure-from-images",
    response_model=StructureFromImagesResponse,
    status_code=status.HTTP_200_OK,
)
async def structure_from_images(
    files: list[UploadFile] = File(...),
    prompt_context: str | None = Form(default=None),
    index_into_rag: bool = Form(default=True),
) -> StructureFromImagesResponse:
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Upload at least one image.",
        )

    uploaded: list[UploadedImage] = []
    for upload in files:
        content_type = (upload.content_type or "").lower()
        if content_type not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"Unsupported image type '{content_type}' for {upload.filename}.",
            )
        raw = await upload.read()
        if not raw:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Empty file uploaded: {upload.filename}.",
            )
        if len(raw) > MAX_IMAGE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Image {upload.filename} exceeds 10 MB limit.",
            )
        uploaded.append(
            UploadedImage(
                filename=upload.filename or "image",
                mime_type=content_type,
                data=raw,
            )
        )

    blueprint = await asyncio.to_thread(
        generate_project_blueprint,
        uploaded,
        prompt_context,
    )

    indexed_chunks = 0
    if index_into_rag:
        indexed_chunks = await asyncio.to_thread(
            index_blueprint_in_pgvector,
            blueprint,
        )

    return StructureFromImagesResponse(
        project_name=blueprint.project_name,
        summary=blueprint.summary,
        tree=blueprint.tree,
        files=[f.model_dump() for f in blueprint.files],
        architecture_notes=blueprint.architecture_notes,
        indexed_chunks=indexed_chunks,
    )


# start app
# uv run uvicorn agentic_code_reviewer.api.app:app --reload --port 8000