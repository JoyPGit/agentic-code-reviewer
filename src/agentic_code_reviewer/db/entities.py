from datetime import datetime, timezone
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass

class RagDocumentEntity(Base):
    __tablename__ = "rag_documents"

    id: Mapped[str] = mapped_column(String(255), primary_key=True)
    title: Mapped[str] = mapped_column(Text, nullable=False, default="")
    content: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_: Mapped[dict[str, Any]] = mapped_column(
        "metadata", JSONB, nullable=False, default=dict
    )
    embedding: Mapped[list[float]] = mapped_column(Vector(1536), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class UploadedVisionFileEntity(Base):

    """
    Stores uploaded image batches and their generated blueprints.

    Supports:
    - Duplicate upload detection
    - Vision response caching
    - Blueprint retrieval
    - Chunk indexing tracking
    """
    __tablename__ = "uploaded_vision_files" # TODO : no hardcoding

    # SHA-256 of sorted image hashes + prompt context
    batch_hash: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
    )

    # Uploaded filenames
    filenames: Mapped[list[str]] = mapped_column(
        JSONB,
        nullable=False,
    )

    # Optional additional instructions
    prompt_context: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    # Generated ProjectBlueprint
    blueprint_json: Mapped[dict] = mapped_column(
        JSONB,
        nullable=False,
    )

    # Number of chunks indexed in pgvector
    chunks_indexed: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )



class IndexedDocFileEntity(Base):
    __tablename__ = "indexed_doc_files"

    file_path: Mapped[str] = mapped_column(Text, primary_key=True)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )