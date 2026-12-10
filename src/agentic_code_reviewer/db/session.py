from dotenv import load_dotenv

load_dotenv()

from collections.abc import Generator, Iterator
from contextlib import contextmanager
import os

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker


def _get_database_url() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError("DATABASE_URL environment variable is required.")
    return url


# pool_pre_ping=True detects stale/closed connections before executing queries
engine = create_engine(_get_database_url(), pool_pre_ping=True)

# expire_on_commit=False keeps attributes readable after db.commit()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

# TODO
def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency: yields one SQLAlchemy Session per request and always closes it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    """Context manager for non-request / worker / thread functions outside FastAPI DI."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()