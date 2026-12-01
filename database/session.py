from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from src.config import DATABASE_URL, HISTORY_RETENTION_DAYS

Base = declarative_base()

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    from database.models import CommentPrediction
    from database.migrations import run_migrations

    Base.metadata.create_all(bind=engine)
    run_migrations(engine)
    if HISTORY_RETENTION_DAYS > 0:
        purge_expired_predictions(SessionLocal(), HISTORY_RETENTION_DAYS)


def purge_expired_predictions(db, retention_days: int) -> int:
    """Delete records older than an explicitly configured age; zero disables cleanup."""
    if retention_days <= 0:
        return 0
    from database.models import CommentPrediction
    cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
    count = db.query(CommentPrediction).filter(CommentPrediction.created_at < cutoff).delete(synchronize_session=False)
    db.commit()
    return count


def get_db() -> Generator:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
