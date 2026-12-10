"""FastAPI application assembly and lifespan management."""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv

from agentic_code_reviewer.db.init_db import init_db_schema
from agentic_code_reviewer.db.session import engine

load_dotenv()

from fastapi import FastAPI, status
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from agentic_code_reviewer.api.routers import rag_router, review_router, image_router
from agentic_code_reviewer.graphs.hitl_review import build_review_graph
from agentic_code_reviewer.rag import HybridRetriever
from agentic_code_reviewer.rag.docs_ingestor import ingest_docs_folder


def get_database_url() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError("DATABASE_URL environment variable is required.")
    return url
DATABASE_URL = get_database_url()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure pgvector extension and ORM tables (uploaded_vision_files, rag_documents) exist first
    await asyncio.to_thread(init_db_schema)

    async with AsyncPostgresSaver.from_conn_string(DATABASE_URL) as checkpointer:
        await checkpointer.setup()
        app.state.review_graph = build_review_graph(checkpointer=checkpointer)
        # ingest on startup
        if os.getenv("INGEST_DOCS_ON_STARTUP", "true").lower() == "true":
            app.state.startup_ingested_chunks = await asyncio.to_thread(ingest_docs_folder)
        else:
            app.state.startup_ingested_chunks = 0

        yield

    # Dispose SQLAlchemy engine connection pool cleanly on shutdown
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