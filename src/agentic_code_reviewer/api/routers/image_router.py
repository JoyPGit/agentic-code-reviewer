import asyncio
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status

from agentic_code_reviewer.db.session import SessionLocal
from agentic_code_reviewer.image.vision_structure import (
    compute_vision_batch_hash,
    get_cached_blueprint,
    save_cached_blueprint,
)
from agentic_code_reviewer.image.vision_structure import (
    generate_project_blueprint,
    index_blueprint_in_pgvector,
)
from agentic_code_reviewer.schemas.image import ProjectBlueprint, UploadedImage
from agentic_code_reviewer.schemas.rag import StructureFromImagesResponse

router = APIRouter(prefix="/image", tags=["image"])

ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp"}
MAX_IMAGE_BYTES = 10 * 1024 * 1024


def _resolve_or_generate_blueprint(
    images: list[UploadedImage],
    prompt_context: str | None,
    retriever: Any | None = None,
) -> tuple[ProjectBlueprint, bool]:
    """Return cached blueprint on hit; otherwise retrieve context, call vision LLM, and cache."""
    batch_hash = compute_vision_batch_hash(images, prompt_context)

    # 1. Cache lookup first: return immediately on hit so we skip RAG retrieval and avoid
    # LLM cost
    with SessionLocal() as db:
        cached_blueprint = get_cached_blueprint(db, batch_hash)
        if cached_blueprint is not None:
            return cached_blueprint, True

    # 2. Cache miss only: fetch similar past blueprints/docs before calling the vision LLM
    prior_context: list[str] = []
    if retriever is not None:
        query_parts = [
            part.strip()
            for part in [prompt_context or "", *(img.filename for img in images)]
            if part and part.strip()
        ]
        if query_parts:
            outcome = retriever.retrieve(" | ".join(query_parts), top_k=3)
            if not getattr(outcome, "abstained", False):
                prior_context = [chunk.content for chunk in getattr(outcome, "chunks", [])]

    # 3. Generate a new blueprint via vision LLM using optional retrieved context
    blueprint = generate_project_blueprint(
        images=images,
        prompt_context=prompt_context,
        reference_context=prior_context,
    )

    # 4. Store the generated blueprint in cache for future identical image + context batches
    with SessionLocal() as db:
        save_cached_blueprint(
            db=db,
            batch_hash=batch_hash,
            images=images,
            prompt_context=prompt_context,
            blueprint=blueprint,
        )

    return blueprint, False


@router.post(
    "/structure-from-images",
    response_model=StructureFromImagesResponse,
    status_code=status.HTTP_200_OK,
)
async def structure_from_images(
    request: Request,
    files: list[UploadFile] = File(...),
    prompt_context: str | None = Form(default=None),
    index_into_rag: bool = Form(default=True), # is it reqd?
) -> StructureFromImagesResponse:
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Upload at least one image.",
        )

    uploaded: list[UploadedImage] = []
    for upload in files:
        # Reject unsupported media types before reading bytes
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

    retriever = getattr(request.app.state, "retriever", None)

    # Run DB cache check, optional RAG lookup, and vision LLM generation in a worker thread
    blueprint, cache_hit = await asyncio.to_thread(
        _resolve_or_generate_blueprint,
        uploaded,
        prompt_context,
        retriever,
    )

    # Only index newly generated blueprints (or if your indexer idempotently upserts cached ones)
    indexed_chunks = 0
    if index_into_rag and not cache_hit:
        indexed_chunks = await asyncio.to_thread(index_blueprint_in_pgvector, blueprint)

    return StructureFromImagesResponse(
        project_name=blueprint.project_name,
        summary=blueprint.summary,
        tree=blueprint.tree,
        files=[f.model_dump() for f in blueprint.files],
        architecture_notes=blueprint.architecture_notes,
        indexed_chunks=indexed_chunks,
    )