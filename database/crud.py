from __future__ import annotations

from sqlalchemy.orm import Session

from database.models import CommentPrediction


def create_prediction_record(
    db: Session,
    *,
    comment_text: str,
    toxicity_score: float,
    categories: dict[str, float],
    moderation_status: str,
    original_language: str | None = None,
    language_code: str | None = None,
    translated_comment: str | None = None,
    translation_performed: bool | None = None,
    translation_provider: str | None = None,
    session_id: str | None = None,
) -> CommentPrediction:
    record = CommentPrediction(
        comment_text=comment_text,
        toxicity_score=float(toxicity_score),
        categories=dict(categories),
        moderation_status=moderation_status,
        original_language=original_language,
        language_code=language_code,
        translated_comment=translated_comment,
        translation_performed=int(bool(translation_performed)) if translation_performed is not None else 0,
        translation_provider=translation_provider,
        session_id=session_id,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record
