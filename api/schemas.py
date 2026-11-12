from __future__ import annotations

from typing import Any, Dict

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str
    uptime_seconds: float
    model_loaded: bool


class PredictRequest(BaseModel):
    comment: str = Field(..., min_length=1, max_length=5000, description="Comment text to analyze")


class PredictResponse(BaseModel):
    is_toxic: bool
    toxicity_score: float
    categories: Dict[str, float]
    moderation_action: str
    model_version: str = "unknown"


class MultilingualPredictRequest(BaseModel):
    comment: str = Field(..., min_length=1, max_length=5000, description="Comment text in any supported language")
    language: str | None = Field(
        default=None,
        description="Optional source language hint, such as 'en', 'hi', 'te', or 'Hindi'. If omitted, the backend detects it automatically.",
    )


class MultilingualPredictResponse(BaseModel):
    original_comment: str
    detected_language: str
    detected_language_code: str
    language_confidence: float | None = None
    translated_comment: str
    translation_performed: bool
    translation_provider: str
    categories: Dict[str, float]
    toxicity_score: float
    is_toxic: bool
    moderation_action: str
    model_version: str = "distilbert_tuned_experimental"
