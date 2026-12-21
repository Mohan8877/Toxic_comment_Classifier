from __future__ import annotations

import datetime

from sqlalchemy import JSON, Column, DateTime, Float, Integer, String

from database.session import Base


class CommentPrediction(Base):
    __tablename__ = "comments"

    id = Column(Integer, primary_key=True, index=True)
    comment_text = Column(String, nullable=False)
    toxicity_score = Column(Float, nullable=False)
    categories = Column(JSON, nullable=False)
    moderation_status = Column(String, default="pending")
    created_at = Column(DateTime, default=lambda: datetime.datetime.now(datetime.timezone.utc))

    original_language = Column(String, nullable=True)
    language_code = Column(String, nullable=True)
    translated_comment = Column(String, nullable=True)
    translation_performed = Column(Integer, default=0, nullable=False)
    translation_provider = Column(String, nullable=True)
    session_id = Column(String(128), nullable=True, index=True)
