import base64
import hashlib
import json
import os
from typing import Any

from openai import OpenAI
from pgvector.psycopg import register_vector
import psycopg
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentic_code_reviewer.db.entities import UploadedVisionFileEntity
from agentic_code_reviewer.schemas.image import ProjectBlueprint, UploadedImage

VISION_MODEL = os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = "text-embedding-3-small"


def _build_vision_messages(
    images: list[UploadedImage],
    prompt_context: str | None,
    reference_context: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Build multimodal user content combining prompt instructions, retrieved context, and images."""
    instructions = (
        "Inspect all provided images (diagrams, sketches, screenshots, notes) and "
        "produce a complete, concrete software project structure. Include an ASCII "
        "directory tree, every key file with its responsibility, and concise "
        "architecture notes.\n"
        f"Additional instructions: {prompt_context or 'None'}"
    )

    # Include prior RAG context only when similar blueprints/docs were retrieved prior to generation
    if reference_context:
        joined_refs = "\n\n---\n\n".join(reference_context)
        instructions += (
            "\n\nReference context from previously indexed blueprints/docs "
            "(use for naming/architecture consistency only; do not copy unrelated details):\n"
            f"{joined_refs}"
        )

    content: list[dict[str, Any]] = [{"type": "text", "text": instructions}]

    # Encode each image as a data URL so the vision model inspects every file at high detail
    for img in images:
        b64 = base64.b64encode(img.data).decode("utf-8")
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{img.mime_type};base64,{b64}",
                    "detail": "high",
                },
            }
        )
    return [{"role": "user", "content": content}]



def compute_vision_batch_hash(
    images: list[UploadedImage],
    prompt_context: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 hash for a set of images + prompt context."""
    # Sort individual image hashes so upload order does not alter the batch cache key
    individual_hashes = sorted(hashlib.sha256(img.data).hexdigest() for img in images)
    combined = "|".join(individual_hashes) + f"|ctx:{(prompt_context or '').strip()}"
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


def blueprint_to_chunks(blueprint: ProjectBlueprint) -> list[tuple[str, str, str, dict[str, Any]]]:
    """Convert a ProjectBlueprint into (doc_id, title, content, metadata) rows for rag_documents."""
    sections: list[tuple[str, str]] = [
        (
            "overview_and_tree",
            (
                f"Project: {blueprint.project_name}\n"
                f"Summary: {blueprint.summary}\n\n"
                f"Directory Tree:\n{blueprint.tree}"
            ),
        ),
    ]

    if blueprint.files:
        file_lines = "\n".join(
            f"- {f.path}: {f.purpose} (symbols: {', '.join(f.key_symbols) or 'n/a'})"
            for f in blueprint.files
        )
        sections.append(
            ("file_specifications", f"Files for {blueprint.project_name}:\n{file_lines}")
        )

    if blueprint.architecture_notes:
        notes_text = "\n".join(f"- {note}" for note in blueprint.architecture_notes)
        sections.append(
            ("architecture_notes", f"Architecture Notes for {blueprint.project_name}:\n{notes_text}")
        )

    rows: list[tuple[str, str, str, dict[str, Any]]] = []
    for section_key, text in sections:
        # Include a content hash suffix so updated blueprints for the same project get distinct IDs
        digest = hashlib.sha256(
            f"{blueprint.project_name}:{section_key}:{text}".encode("utf-8")
        ).hexdigest()[:16]
        doc_id = f"blueprint:{blueprint.project_name}:{section_key}:{digest}"
        metadata = {
            "source": "vision_blueprint",
            "kind": "blueprint",
            "project_name": blueprint.project_name,
            "section": section_key,
        }
        rows.append((doc_id, f"{blueprint.project_name} — {section_key}", text, metadata))
    return rows




def generate_project_blueprint(
    images: list[UploadedImage],
    prompt_context: str | None = None,
    reference_context: list[str] | None = None,
    client: OpenAI | None = None,
) -> ProjectBlueprint:
    """Call the vision LLM to produce a structured ProjectBlueprint from uploaded images."""
    if not images:
        raise ValueError("At least one image is required.")

    openai_client = client or OpenAI()
    # .parse() enforces the ProjectBlueprint schema and returns a parsed Pydantic instance
    response = openai_client.chat.completions.parse(
        model=VISION_MODEL,
        messages=_build_vision_messages(images, prompt_context, reference_context),
        response_format=ProjectBlueprint,
    )
    parsed = response.choices[0].message.parsed
    if parsed is None:
        raise RuntimeError("Model did not return a structured ProjectBlueprint.")
    return parsed


def index_blueprint_in_pgvector(
    blueprint: ProjectBlueprint,
    database_url: str | None = None,
    client: OpenAI | None = None,
) -> int:
    """Embed blueprint chunks and upsert them into rag_documents for hybrid retrieval."""
    rows_raw = blueprint_to_chunks(blueprint)
    if not rows_raw:
        return 0

    # Batch-embed all chunk texts in one embeddings call
    openai_client = client or OpenAI()
    texts = [item[2] for item in rows_raw]
    emb_resp = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    vectors = [item.embedding for item in emb_resp.data]

    # Resolve connection string from explicit argument or environment variable
    db_url = (database_url or os.getenv("DATABASE_URL", "")).strip()
    if not db_url:
        raise RuntimeError("DATABASE_URL is not configured.")

    sql = """
    INSERT INTO rag_documents (id, title, content, metadata, embedding)
    VALUES (%s, %s, %s, %s::jsonb, %s)
    ON CONFLICT (id) DO UPDATE SET
        title = EXCLUDED.title,
        content = EXCLUDED.content,
        metadata = EXCLUDED.metadata,
        embedding = EXCLUDED.embedding
    """
    payload = [
        (doc_id, title, content, json.dumps(meta), vec)
        for (doc_id, title, content, meta), vec in zip(rows_raw, vectors)
    ]

    # Register pgvector adapter on the psycopg connection before writing vector columns
    with psycopg.connect(db_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.executemany(sql, payload)
        conn.commit()
    return len(payload)


# matches via batch_hash
def get_cached_blueprint(db: Session, batch_hash: str) -> ProjectBlueprint | None:
    """Return a previously generated ProjectBlueprint if this exact batch was already cached."""
    record = db.scalar(
        select(UploadedVisionFileEntity).where(UploadedVisionFileEntity.batch_hash == batch_hash)
    )
    if record is None:
        return None
    return ProjectBlueprint.model_validate(record.blueprint_json)

# Raw image bytes are not stored in uploaded_vision_files, only a deterministic
# SHA-256 batch_hash along with the filenames, prompt_context, and
# the generated ProjectBlueprint JSON (blueprint_json).
def save_cached_blueprint(
    db: Session,
    batch_hash: str,
    images: list[UploadedImage],
    prompt_context: str | None,
    blueprint: ProjectBlueprint,
) -> None:
    """Persist the generated blueprint in uploaded_vision_files for future cache hits."""
    record = UploadedVisionFileEntity(
        batch_hash=batch_hash,
        filenames=[img.filename for img in images],
        prompt_context=prompt_context,
        blueprint_json=blueprint.model_dump(),
    )
    # merge() handles insert-or-update cleanly across repeated or concurrent writes
    db.merge(record)
    db.commit()