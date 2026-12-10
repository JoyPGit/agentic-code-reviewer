"""RAG blueprint generation and documentation Q&A endpoints."""

from __future__ import annotations

import asyncio
import os

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from openai import OpenAI

from agentic_code_reviewer.rag import HybridRetriever
from agentic_code_reviewer.rag.vision_structure import (
    UploadedImage,
    generate_project_blueprint,
    index_blueprint_in_pgvector,
)
from agentic_code_reviewer.dto.rag import (
    AskDocsRequest,
    AskDocsResponse,
    SourceChunk,
    StructureFromImagesResponse,
)

router = APIRouter(prefix="/rag", tags=["rag"])

ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024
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


@router.post(
    "/structure-from-images",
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

    blueprint = await asyncio.to_thread(generate_project_blueprint, uploaded, prompt_context)

    indexed_chunks = 0
    if index_into_rag:
        indexed_chunks = await asyncio.to_thread(index_blueprint_in_pgvector, blueprint)

    return StructureFromImagesResponse(
        project_name=blueprint.project_name,
        summary=blueprint.summary,
        tree=blueprint.tree,
        files=[f.model_dump() for f in blueprint.files],
        architecture_notes=blueprint.architecture_notes,
        indexed_chunks=indexed_chunks,
    )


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