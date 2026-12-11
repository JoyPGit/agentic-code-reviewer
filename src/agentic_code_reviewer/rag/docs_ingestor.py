from __future__ import annotations

# Load environment variables from .env before reading configuration.
from dotenv import load_dotenv

load_dotenv()

"""
RAG DOCUMENT INGESTION MODULE

Purpose:
    Reads local documentation files, extracts their text, splits them
    into chunks, generates OpenAI embeddings, and stores the chunks
    and embeddings in PostgreSQL (rag_documents).

Overall flow:
    1. Discover supported documentation files.
    2. Extract readable text (including PDF extraction).
    3. Split documents into smaller overlapping chunks.
    4. Generate vector embeddings using OpenAI.
    5. Sanitize document data for PostgreSQL compatibility.
    6. Insert or update records in rag_documents.
"""

# Standard library imports
import hashlib
import json
import os
import logging

from pathlib import Path
from typing import Any
from datetime import datetime, timezone

# Third-party imports
from pypdf import PdfReader
from openai import OpenAI
from pgvector.psycopg import register_vector
import psycopg

# -------------------------------------------------------------------
# LOGGING CONFIGURATION
# -------------------------------------------------------------------

# Creates a module-level logger.
# INFO messages can be used to track document ingestion progress.
logger = logging.getLogger(__name__)

# -------------------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------------------

# PostgreSQL connection URL loaded from environment variables.
DEFAULT_DATABASE_URL = os.getenv("DATABASE_URL")

# Default folder containing documentation files.
# RAG_DOCS_DIR from .env can override this value.
DEFAULT_DOCS_DIR = (
    "/Users/swagatpatra/Desktop/WORK/PYTHON/"
    "agentic-code-reviewer/docs"
)

# OpenAI embedding model used to convert document chunks into vectors.
# The same model should be used when embedding user queries.
EMBEDDING_MODEL = "text-embedding-3-small"

# File extensions supported by the ingestion pipeline.
SUPPORTED_EXTS = {
    ".pdf",
    ".md",
    ".txt",
    ".rst",
    ".py",
    ".sql",
    ".json",
    ".yaml",
    ".yml",
}

# Directories excluded from recursive document discovery.
# These generally contain dependencies, caches, or version-control data.
IGNORED_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
}


# -------------------------------------------------------------------
# 1. TEXT SANITIZATION
# -------------------------------------------------------------------

def _sanitize_text(value: str) -> str:
    """
    Removes NUL characters from a string.

    Why is this necessary?

    PostgreSQL TEXT and JSONB fields do not support NUL (\\x00)
    characters.

    Some extracted documents may contain these characters.
    Removing them prevents PostgreSQL DataError exceptions
    during database insertion.

    Used for:
        - Document IDs
        - Titles
        - Document content
        - Other text fields
    """
    return value.replace("\x00", "")


# -------------------------------------------------------------------
# 2. DOCUMENT TEXT EXTRACTION
# -------------------------------------------------------------------

def _read_document_text(path: Path) -> str:
    """
    Reads a document and returns its readable text.

    PDF:
        Uses pypdf.PdfReader to extract text page-by-page.

    Other supported formats:
        Reads the file as UTF-8 text.

    Why separate PDF handling?

    A PDF is not a regular text file. Reading it directly with
    read_text() may produce PDF syntax, binary-related characters,
    or compressed stream data instead of meaningful document text.

    Returns:
        Extracted document text as a string.
    """

    if path.suffix.lower() == ".pdf":
        # Open the PDF and extract text from each page.
        reader = PdfReader(str(path))

        # Some PDF pages may not contain extractable text.
        # Use an empty string when extraction returns None.
        return "\n".join(
            (page.extract_text() or "")
            for page in reader.pages
        )

    # Read regular text-based documents.
    # errors="ignore" skips invalid UTF-8 byte sequences.
    return path.read_text(
        encoding="utf-8",
        errors="ignore"
    )


# -------------------------------------------------------------------
# 3. DOCUMENT CHUNKING
# -------------------------------------------------------------------

def chunk_text(
        text: str,
        chunk_size: int = 900,
        overlap: int = 150
) -> list[str]:
    """
    Splits a large document into smaller overlapping text chunks.

    Why chunking?

    Sending an entire document to an embedding model is inefficient.
    Smaller chunks allow retrieval to identify specific relevant
    sections instead of retrieving an entire document.

    Parameters:
        text:
            Original extracted document text.

        chunk_size:
            Maximum number of characters in each chunk.

        overlap:
            Number of characters shared between consecutive chunks.

    Example:
        chunk_size = 900
        overlap = 150

        Chunk 1: characters 0-899
        Chunk 2: characters 750-1649
        Chunk 3: characters 1500-2399

    The overlap preserves context between adjacent chunks.

    Returns:
        A list of non-empty text chunks.
    """

    # Remove leading and trailing whitespace.
    cleaned = text.strip()

    # Ignore empty documents.
    if not cleaned:
        return []

    # Avoid unnecessary chunking for small documents.
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []

    # Calculate how far the starting position moves each iteration.
    # Subtracting overlap ensures adjacent chunks share context.
    step = max(1, chunk_size - overlap)

    start = 0

    while start < len(cleaned):

        # Extract a chunk using the configured character limit.
        piece = cleaned[start:start + chunk_size].strip()

        # Do not add empty chunks.
        if piece:
            chunks.append(piece)

        # Move forward while retaining the configured overlap.
        start += step

    return chunks


# -------------------------------------------------------------------
# 4. DOCUMENT DISCOVERY AND ROW PREPARATION
# -------------------------------------------------------------------

def collect_doc_rows(
        docs_dir: Path
) -> list[tuple[str, str, str, dict[str, Any]]]:
    """
    Discovers documentation files and converts them into
    database-ready document chunks.

    Processing:
        1. Validate the documentation directory.
        2. Recursively discover supported files.
        3. Extract text from each file.
        4. Sanitize extracted text.
        5. Split text into chunks.
        6. Generate a unique ID for each chunk.
        7. Attach metadata to each chunk.

    Returns:
        A list containing tuples in the following format:

        (
            doc_id,
            title,
            content,
            metadata
        )

    Important:
        This function does NOT generate embeddings or insert records
        into PostgreSQL. It only prepares document rows.
    """

    # Ensure the configured directory exists.
    if not docs_dir.exists() or not docs_dir.is_dir():
        logger.warning(
            "RAG documentation directory does not exist: %s",
            docs_dir
        )
        return []

    rows: list[tuple[str, str, str, dict[str, Any]]] = []

    # Recursively scan all files inside the documentation directory.
    for path in sorted(docs_dir.rglob("*")):

        # Ignore directories and unsupported file extensions.
        if (
                not path.is_file()
                or path.suffix.lower() not in SUPPORTED_EXTS
        ):
            continue

        # Ignore files located inside excluded directories.
        # Check relative path components rather than just the filename.
        if any(part in IGNORED_DIRS for part in path.parts):
            continue

        # Extract readable text and remove NUL characters.
        raw_text = _sanitize_text(
            _read_document_text(path)
        )

        # Store a relative path instead of the full machine-specific path.
        # Example: guides/setup.md
        rel_path = path.relative_to(docs_dir).as_posix()

        # Split extracted document content into smaller chunks.
        chunks = chunk_text(raw_text)

        # Generate a separate database row for every chunk.
        for idx, chunk in enumerate(chunks):
            # Generate a short SHA-256 digest from chunk content.
            # This helps identify changes in document content.
            digest = hashlib.sha256(
                chunk.encode("utf-8")
            ).hexdigest()[:12]

            # Construct a deterministic document chunk ID.
            # Example:
            # doc:guides/setup.md:0:a1b2c3d4e5f6
            doc_id = f"doc:{rel_path}:{idx}:{digest}"

            # Store source filename and chunk position in the title.
            title = (
                f"{rel_path} "
                f"(chunk {idx + 1}/{len(chunks)})"
            )

            # Metadata provides additional information for retrieval
            # and filtering.
            metadata = {
                "source": "folder_docs",
                "kind": "doc",
                "file_path": rel_path,
                "chunk_index": idx,
            }

            # Add the prepared chunk to the collection.
            rows.append(
                (doc_id, title, chunk, metadata)
            )

    logger.info(
        "Collected %d document chunks from %s",
        len(rows),
        docs_dir
    )

    return rows


# -------------------------------------------------------------------
# 5. MAIN DOCUMENT INGESTION FUNCTION
# -------------------------------------------------------------------

def ingest_docs_folder(
        docs_dir: str | None = None,
        database_url: str | None = None,
        client: OpenAI | None = None,
) -> int:
    """
    Main orchestration function for RAG document ingestion.

    Responsibilities:
        1. Resolve the documentation directory.
        2. Collect document chunks.
        3. Generate embeddings using OpenAI.
        4. Prepare database insertion payloads.
        5. Insert or update records in PostgreSQL.
        6. Commit the transaction.

    Parameters:
        docs_dir:
            Optional documentation directory override.

        database_url:
            Optional PostgreSQL connection URL override.

        client:
            Optional OpenAI client, useful for dependency injection
            and testing.

    Returns:
        Number of document chunks successfully committed.

    This function is generally called during FastAPI startup
    through the application's lifespan.
    """

    # Resolve the documentation directory.
    # Priority:
    # 1. Explicit docs_dir argument.
    # 2. RAG_DOCS_DIR environment variable.
    # 3. DEFAULT_DOCS_DIR.
    folder = Path(
        docs_dir
        or os.getenv("RAG_DOCS_DIR", DEFAULT_DOCS_DIR)
    )

    # Discover files, extract text, and prepare chunks.
    rows_raw = collect_doc_rows(folder)

    # Stop ingestion if no supported documents or chunks are found.
    if not rows_raw:
        logger.warning(
            "No document chunks found for ingestion in %s",
            folder
        )
        return 0

    logger.info(
        "RAG ingestion starting: %d chunks from %s",
        len(rows_raw),
        folder
    )

    # Use the injected OpenAI client if provided.
    # Otherwise, initialize a client using OPENAI_API_KEY.
    openai_client = client or OpenAI()

    # Stores the embedding vector corresponding to each document chunk.
    vectors: list[list[float]] = []

    # Process multiple document chunks in one API request.
    # This reduces the number of embedding API calls.
    batch_size = 64

    # ---------------------------------------------------------------
    # 5A. GENERATE DOCUMENT EMBEDDINGS
    # ---------------------------------------------------------------

    for i in range(0, len(rows_raw), batch_size):
        # Extract the content of the current batch.
        batch_texts = [
            item[2]
            for item in rows_raw[i:i + batch_size]
        ]

        logger.info(
            "Generating embeddings for batch %d-%d",
            i,
            min(i + batch_size, len(rows_raw))
        )

        # Send document chunks to the OpenAI embedding API.
        resp = openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch_texts
        )

        # Append embedding vectors in input order.
        #
        # Each embedding is a numerical representation of a document
        # chunk, used later for cosine-similarity retrieval.
        #
        # TODO:
        # Consider validating the response count and ordering before
        # associating vectors with document rows.
        vectors.extend(
            item.embedding
            for item in resp.data
        )

    # ---------------------------------------------------------------
    # 5B. PREPARE DATABASE CONNECTION AND SQL
    # ---------------------------------------------------------------

    # Resolve the PostgreSQL connection URL.
    db_url = (
            database_url
            or os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)
    )

    # Insert new documents or update existing records.
    #
    # ON CONFLICT (id):
    # If a document chunk with the same ID already exists,
    # update its title, content, metadata, and embedding.
    #
    # This makes ingestion repeatable without creating duplicate
    # rows for unchanged document chunks.
    sql = """
          INSERT INTO rag_documents
              (id, title, content, metadata, embedding, created_at)
          VALUES (%s, %s, %s, %s::jsonb, %s, %s) ON CONFLICT (id) DO
          UPDATE SET
              title = EXCLUDED.title,
              content = EXCLUDED.content,
              metadata = EXCLUDED.metadata,
              embedding = EXCLUDED.embedding \
          """

    # Generate one UTC timestamp for this ingestion operation.
    # Explicitly supplied because raw psycopg inserts do not execute
    # SQLAlchemy Python-side column defaults.
    now = datetime.now(timezone.utc)

    # ---------------------------------------------------------------
    # 5C. BUILD DATABASE INSERT PAYLOAD
    # ---------------------------------------------------------------

    # Associate every document chunk with its corresponding embedding.
    #
    # Each tuple follows the SQL placeholder order:
    # (id, title, content, metadata, embedding, created_at)
    #
    # Metadata is serialized into JSON before insertion.
    # NUL characters are removed from serialized metadata.
    payload = [
        (
            _sanitize_text(doc_id),
            _sanitize_text(title),
            _sanitize_text(content),
            json.dumps(meta)
            .replace("\x00", "")
            .replace("\\u0000", ""),
            vec,
            now,
        )
        for (doc_id, title, content, meta), vec
        in zip(rows_raw, vectors)
    ]

    logger.info(
        "Prepared %d document records for PostgreSQL",
        len(payload)
    )

    # ---------------------------------------------------------------
    # 5D. INSERT OR UPDATE DOCUMENTS IN POSTGRESQL
    # ---------------------------------------------------------------

    # Establish a PostgreSQL connection.
    #
    # The context manager automatically closes the connection.
    # psycopg also manages the transaction context.
    with psycopg.connect(db_url) as conn:

        # Register pgvector's vector type with psycopg.
        # This allows Python embedding lists to be adapted correctly
        # when writing to PostgreSQL vector columns.
        register_vector(conn)

        with conn.cursor() as cur:
            # Execute the same parameterized INSERT for every payload.
            # Parameterization avoids manually constructing SQL values.
            cur.executemany(sql, payload)

        # Commit the transaction so inserted/updated records persist.
        conn.commit()

    logger.info(
        "RAG ingestion committed %d chunks into rag_documents",
        len(payload)
    )

    # Return the number of successfully processed database records.
    return len(payload)

# -------------------------------------------------------------------
# END OF DOCUMENT INGESTION MODULE
# -------------------------------------------------------------------

# This module defines ingestion functions.
# It does not automatically execute ingestion when imported.
#
# The FastAPI lifespan should call:
#
#     init_db_schema()
#     ingest_docs_folder()
#     app.state.retriever = _create_retriever()
#
# This ensures the database schema exists and documents are persisted
# before the retriever initializes.
