"""FastAPI application assembly and lifespan management."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from agentic_code_reviewer.db.init_db import init_db_schema
from agentic_code_reviewer.db.session import engine, session_scope

load_dotenv()

from fastapi import FastAPI, status
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from agentic_code_reviewer.api.routers import rag_router, review_router, image_router
from agentic_code_reviewer.graphs.hitl_review import build_review_graph
from agentic_code_reviewer.rag.docs_ingestor import ingest_docs_folder
from sqlalchemy import select

from agentic_code_reviewer.db.entities import RagDocumentEntity
from agentic_code_reviewer.db.session import session_scope
from agentic_code_reviewer.rag.hybrid_retriever import Document, HybridRetriever, make_pgvector_cosine_search

EMBEDDING_MODEL = "text-embedding-3-small"

def get_database_url() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError("DATABASE_URL environment variable is required.")
    return url
DATABASE_URL = get_database_url()

def _make_embed_query_fn() -> Any:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    client = OpenAI(api_key=api_key)

    def _embed_query(text: str) -> list[float]:
        resp = client.embeddings.create(model=EMBEDDING_MODEL, input=[text])
        return list(resp.data[0].embedding)

    return _embed_query


def _create_retriever() -> HybridRetriever:
    embed_fn = _make_embed_query_fn()
    dense_search = make_pgvector_cosine_search(embed_fn) if embed_fn is not None else None
    # Tolerates an empty corpus at startup and loads rows from rag_documents.
    return HybridRetriever(documents=(), dense_search=dense_search, load_from_db=True)

#
# @asynccontextmanager
# async def lifespan(app: FastAPI):
#     if getattr(app.state, "retriever", None) is None:
#         app.state.retriever = await asyncio.to_thread(_create_retriever)
#
#     # Ensure pgvector extension and ORM tables (uploaded_vision_files, rag_documents) exist first
#     await asyncio.to_thread(init_db_schema)
#     # TODO checkpointer, async with; await
#     async with AsyncPostgresSaver.from_conn_string(DATABASE_URL) as checkpointer:
#         await checkpointer.setup()
#         app.state.review_graph = build_review_graph(checkpointer=checkpointer)
#         # ingest on startup
#         if os.getenv("INGEST_DOCS_ON_STARTUP", "true").lower() == "true":
#             app.state.startup_ingested_chunks = await asyncio.to_thread(ingest_docs_folder)
#         else:
#             app.state.startup_ingested_chunks = 0
#
#         yield
#
#     # Dispose SQLAlchemy engine connection pool cleanly on shutdown
#     engine.dispose()
#


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Ensure pgvector extension and ORM tables exist first
    await asyncio.to_thread(init_db_schema)

    # 2. Ingest startup docs BEFORE building/refreshing the retriever
    if os.getenv("INGEST_DOCS_ON_STARTUP", "true").lower() == "true":
        app.state.startup_ingested_chunks = await asyncio.to_thread(ingest_docs_folder)
    else:
        app.state.startup_ingested_chunks = 0

    # 3. Now load rag_documents (including freshly ingested rows) into HybridRetriever
    if getattr(app.state, "retriever", None) is None:
        app.state.retriever = await asyncio.to_thread(_create_retriever)
    else:
        await asyncio.to_thread(app.state.retriever.refresh_from_db)

    async with AsyncPostgresSaver.from_conn_string(DATABASE_URL) as checkpointer:
        await checkpointer.setup()
        app.state.review_graph = build_review_graph(checkpointer=checkpointer)
        yield

    engine.dispose()

app = FastAPI(
    title="Agentic Code Reviewer API",
    description="REST API for RAG-powered PR reviews and documentation Q&A.",
    version="1.0.0",
    lifespan=lifespan,
)

app.state.review_graph = None
app.state.retriever = None
app.state.startup_ingested_chunks = 0

app.include_router(review_router.router)
app.include_router(rag_router.router)
app.include_router(image_router.router)

def configure_app(
    review_graph: Any,
    retriever: HybridRetriever | None = None,
) -> None:
    """Override compiled graph and retriever for tests or custom wiring."""
    app.state.review_graph = review_graph
    app.state.retriever = retriever


@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check() -> dict[str, str]:
    return {"status": "ok"}