"""Generate a full project structure from uploaded images and optionally index into pgvector."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import json
import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from pgvector.psycopg import register_vector
import psycopg
from pydantic import BaseModel, Field

load_dotenv()

DEFAULT_DATABASE_URL = "postgresql://acr_user:acr_pass@localhost:5433/acr_db"
VISION_MODEL = os.getenv("OPENAI_VISION_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = "text-embedding-3-small"


class FileSpec(BaseModel):
    path: str
    purpose: str
    key_symbols: list[str] = Field(default_factory=list)


class ProjectBlueprint(BaseModel):
    project_name: str
    summary: str
    tree: str
    files: list[FileSpec] = Field(default_factory=list)
    architecture_notes: list[str] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class UploadedImage:
    filename: str
    mime_type: str
    data: bytes


def _build_vision_messages(
    images: list[UploadedImage],
    prompt_context: str | None,
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Inspect all provided images (diagrams, sketches, screenshots, notes) and "
                "produce a complete, concrete software project structure. Include an ASCII "
                "directory tree, every key file with its responsibility, and concise "
                "architecture notes.\n"
                f"Additional instructions: {prompt_context or 'None'}"
            ),
        }
    ]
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


def generate_project_blueprint(
    images: list[UploadedImage],
    prompt_context: str | None = None,
    client: OpenAI | None = None,
) -> ProjectBlueprint:
    if not images:
        raise ValueError("At least one image is required.")

    openai_client = client or OpenAI()
    response = openai_client.chat.completions.parse(
        model=VISION_MODEL,
        messages=_build_vision_messages(images, prompt_context),
        response_format=ProjectBlueprint,
    )
    parsed = response.choices[0].message.parsed
    if parsed is None:
        raise RuntimeError("Model did not return a structured ProjectBlueprint.")
    return parsed


def blueprint_to_chunks(blueprint: ProjectBlueprint) -> list[tuple[str, str, str, dict[str, Any]]]:
    """Convert a ProjectBlueprint into (doc_id, title, content, metadata) rows for rag_documents."""
    sections: list[tuple[str, str]] = [
        (
            "overview_and_tree",
            f"Project: {blueprint.project_name}\nSummary: {blueprint.summary}\n\nDirectory Tree:\n{blueprint.tree}",
        ),
    ]
    if blueprint.files:
        file_lines = "\n".join(
            f"- {f.path}: {f.purpose} (symbols: {', '.join(f.key_symbols) or 'n/a'})"
            for f in blueprint.files
        )
        sections.append(("file_specifications", f"Files for {blueprint.project_name}:\n{file_lines}"))

    if blueprint.architecture_notes:
        notes_text = "\n".join(f"- {note}" for note in blueprint.architecture_notes)
        sections.append(("architecture_notes", f"Architecture Notes for {blueprint.project_name}:\n{notes_text}"))

    rows: list[tuple[str, str, str, dict[str, Any]]] = []
    for section_key, text in sections:
        digest = hashlib.sha256(f"{blueprint.project_name}:{section_key}:{text}".encode("utf-8")).hexdigest()[:16]
        doc_id = f"blueprint:{blueprint.project_name}:{section_key}:{digest}"
        metadata = {
            "source": "vision_blueprint",
            "kind": "blueprint",
            "project_name": blueprint.project_name,
            "section": section_key,
        }
        rows.append((doc_id, f"{blueprint.project_name} — {section_key}", text, metadata))
    return rows


def index_blueprint_in_pgvector(
    blueprint: ProjectBlueprint,
    database_url: str | None = None,
    client: OpenAI | None = None,
) -> int:
    rows_raw = blueprint_to_chunks(blueprint)
    if not rows_raw:
        return 0

    openai_client = client or OpenAI()
    texts = [item[2] for item in rows_raw]
    emb_resp = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    vectors = [item.embedding for item in emb_resp.data]

    db_url = database_url or os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)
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

    with psycopg.connect(db_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.executemany(sql, payload)
        conn.commit()
    return len(payload)