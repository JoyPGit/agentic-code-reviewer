from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()

"""Ingest local documentation files from a folder into rag_documents on startup."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from openai import OpenAI
from pgvector.psycopg import register_vector
import psycopg
from datetime import datetime, timezone
import logging


logger = logging.getLogger(__name__)
DEFAULT_DATABASE_URL = os.getenv("DATABASE_URL")
DEFAULT_DOCS_DIR = "/Users/swagatpatra/Desktop/WORK/PYTHON/agentic-code-reviewer/docs"
EMBEDDING_MODEL = "text-embedding-3-small"
SUPPORTED_EXTS = {".pdf",".md", ".txt", ".rst", ".py", ".sql", ".json", ".yaml", ".yml"}
IGNORED_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"}


def _sanitize_text(value: str) -> str:
    return value.replace("\x00", "")

def _read_document_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")

def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    start = 0
    while start < len(cleaned):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        start += step
    return chunks


def collect_doc_rows(docs_dir: Path) -> list[tuple[str, str, str, dict[str, Any]]]:
    if not docs_dir.exists() or not docs_dir.is_dir():
        return []

    rows: list[tuple[str, str, str, dict[str, Any]]] = []
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTS:
            continue
        raw_text = _sanitize_text(_read_document_text(path))
        rel_path = path.relative_to(docs_dir).as_posix()
        chunks = chunk_text(raw_text)
        for idx, chunk in enumerate(chunks):
            digest = hashlib.sha256(chunk.encode("utf-8")).hexdigest()[:12]
            doc_id = f"doc:{rel_path}:{idx}:{digest}"
            title = f"{rel_path} (chunk {idx + 1}/{len(chunks)})"
            metadata = {
                "source": "folder_docs",
                "kind": "doc",
                "file_path": rel_path,
                "chunk_index": idx,
            }
            rows.append((doc_id, title, chunk, metadata))
    return rows


def ingest_docs_folder(
    docs_dir: str | None = None,
    database_url: str | None = None,
    client: OpenAI | None = None,
) -> int:
    folder = Path(docs_dir or os.getenv("RAG_DOCS_DIR", DEFAULT_DOCS_DIR))
    rows_raw = collect_doc_rows(folder)
    if not rows_raw:
        return 0

    logger.info("RAG ingestion starting: %d chunks from %s", len(rows_raw), folder)

    openai_client = client or OpenAI()
    vectors: list[list[float]] = []
    batch_size = 64

    for i in range(0, len(rows_raw), batch_size):
        batch_texts = [item[2] for item in rows_raw[i : i + batch_size]]
        resp = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=batch_texts)
        vectors.extend(item.embedding for item in resp.data) # TODO ??

    db_url = database_url or os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)
    sql = """
          INSERT INTO rag_documents (id, title, content, metadata, embedding, created_at)
          VALUES (%s, %s, %s, %s::jsonb, %s, %s) ON CONFLICT (id) DO \
          UPDATE SET
              title = EXCLUDED.title, \
              content = EXCLUDED.content, \
              metadata = EXCLUDED.metadata, \
              embedding = EXCLUDED.embedding \
          """
    now = datetime.now(timezone.utc)
    payload = [
        (
            _sanitize_text(doc_id),
            _sanitize_text(title),
            _sanitize_text(content),
            json.dumps(meta).replace("\x00", "").replace("\\u0000", ""),
            vec,
            now,
        )
        for (doc_id, title, content, meta), vec in zip(rows_raw, vectors)
    ]

    with psycopg.connect(db_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.executemany(sql, payload)
        conn.commit()

    logger.info("RAG ingestion committed %d chunks into rag_documents", len(payload))
    return len(payload)