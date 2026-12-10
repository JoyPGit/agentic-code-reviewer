"""RAG blueprint generation and documentation Q&A endpoints."""

from __future__ import annotations

import asyncio
import os

from fastapi import APIRouter, HTTPException, Request, status
from openai import OpenAI

from agentic_code_reviewer.rag import HybridRetriever
from agentic_code_reviewer.schemas.rag import (
    AskDocsRequest,
    AskDocsResponse,
    SourceChunk,
)

router = APIRouter(prefix="/rag", tags=["rag"])


ANSWER_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")


def _synthesize_answer(question: str, chunks: list[dict], client: OpenAI) -> str:
    context_blocks = "\n\n".join(
        f"[Source {idx + 1}: {c.get('title', c.get('id', 'doc'))}]\n{c['content']}"
        for idx, c in enumerate(chunks)
    )
    resp = client.chat.completions.create(
        model=ANSWER_MODEL,
        temperature=0.1,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the user's question using ONLY the provided documentation context. "
                    "If the context does not contain enough information to answer reliably, "
                    "say you do not have enough information in the indexed docs."
                ),
            },
            {
                "role": "user",
                "content": f"Question:\n{question}\n\nContext:\n{context_blocks}",
            },
        ],
    )
    return (resp.choices[0].message.content or "").strip()



@router.post("/ask", response_model=AskDocsResponse, status_code=status.HTTP_200_OK)
async def ask_docs(request: Request, payload: AskDocsRequest) -> AskDocsResponse:
    retriever: HybridRetriever | None = getattr(request.app.state, "retriever", None)
    if retriever is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retriever is not initialized.",
        )

    retrieval = await asyncio.to_thread(
        retriever.retrieve,
        payload.question,
        top_k=payload.top_k,
        metadata_filter=payload.metadata_filter,
    )

    if retrieval.abstained or not retrieval.documents:
        return AskDocsResponse(
            question=payload.question,
            answer="I could not find sufficiently relevant information in the indexed documents to answer that question.",
            abstained=True,
            sources=[],
        )

    answer = await asyncio.to_thread(
        _synthesize_answer,
        payload.question,
        retrieval.documents,
        OpenAI(),
    )

    sources = [
        SourceChunk(
            doc_id=str(doc.get("id", "")),
            title=str(doc.get("title", "")),
            score=float(doc.get("score", 0.0)),
            metadata=dict(doc.get("metadata") or {}),
        )
        for doc in retrieval.documents
    ]

    return AskDocsResponse(
        question=payload.question,
        answer=answer,
        abstained=False,
        sources=sources,
    )