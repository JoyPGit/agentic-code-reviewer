from sqlalchemy import text

from agentic_code_reviewer.db.entities import Base  # ensures all mapped models register on Base.metadata
from agentic_code_reviewer.db.session import engine

# It can track entities because importing Base from agentic_code_reviewer.db.entities
# executes the entire entities.py file, which automatically registers every
# subclass onto Base.metadata.
def init_db_schema() -> None:
    """Create pgvector extension and application tables idempotently if they do not exist."""
    # Ensure pgvector is enabled before creating tables with Vector columns (e.g., rag_documents)
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

    # create_all is idempotent: creates missing tables and skips existing ones
    Base.metadata.create_all(bind=engine)