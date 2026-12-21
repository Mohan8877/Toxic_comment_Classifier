from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str
    uptime_seconds: float
    model_loaded: bool


class TranslationHealthResponse(BaseModel):
    status: Literal["ready", "unavailable", "not_configured", "test_only"]
    provider: str
    configured: bool
    reachable: bool
    supported_languages: List[str]
    mode: str = "translation"
    v3_enabled: bool = False
    model_id: str | None = None


class PredictRequest(BaseModel):
    comment: str = Field(..., min_length=1, max_length=5000, description="Comment text to analyze")


class PredictResponse(BaseModel):
    is_toxic: bool
    toxicity_score: float = Field(..., ge=0.0, le=1.0)
    categories: Dict[str, float]
    moderation_action: str
    model_version: str = "unknown"
    classified_at: datetime
    persistence_status: Literal["saved", "not_saved"]


class MultilingualPredictRequest(BaseModel):
    comment: str = Field(..., min_length=1, max_length=5000, description="Comment text in any supported language")
    language: str | None = Field(
        default=None,
        max_length=24,
        description="Optional source language hint, such as 'en', 'hi', 'te', or 'Hindi'. If omitted, the backend detects it automatically.",
    )


class MultilingualPredictResponse(BaseModel):
    original_comment: str
    detected_language: str
    detected_language_code: str
    language_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    translated_comment: str | None = None
    translation_performed: bool
    translation_provider: str
    translation_status: Literal["translated", "not_required"]
    processing_language: str = "en"
    categories: Dict[str, float]
    thresholds: Dict[str, float] | None = None
    activated_labels: List[str] | None = None
    toxicity_score: float = Field(..., ge=0.0, le=1.0)
    is_toxic: bool
    moderation_action: str
    decision_policy: str | None = None
    was_truncated: bool | None = None
    latency_ms: float | None = None
    selected_language: str | None = None
    model_version: str = "distilbert_tuned_experimental"
    classified_at: datetime
    persistence_status: Literal["saved", "not_saved"]


class RecentPrediction(BaseModel):
    id: int
    comment_text: str
    toxicity_score: float
    categories: Dict[str, float]
    moderation_status: str
    created_at: str
    language_code: str | None = None


class AnalyticsResponse(BaseModel):
    total_comments: int
    toxic_comments: int
    non_toxic_comments: int
    category_distribution: Dict[str, int]
    toxicity_score_distribution: Dict[str, int]
    activity_by_day: Dict[str, int]
    recent_activity: List[RecentPrediction]
    filtered_comments: int = 0


# ---------------------------------------------------------------------------
# Video Analysis Schemas
# ---------------------------------------------------------------------------


class VideoAnalyzeRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048, description="YouTube or Instagram video URL")
    max_comments: int = Field(default=200, ge=1, le=500, description="Maximum comments to retrieve and analyze")


class VideoMetadataSchema(BaseModel):
    platform: str
    url: str
    video_id: str
    title: Optional[str] = None
    channel: Optional[str] = None
    published_at: Optional[str] = None
    retrieval_status: str


class CommentResultSchema(BaseModel):
    comment_id: str
    text: str
    author: Optional[str] = None
    like_count: int = 0
    published_at: Optional[str] = None
    is_toxic: Optional[bool] = None
    toxicity_score: Optional[float] = None
    categories: Dict[str, float]
    moderation_action: str
    error: Optional[str] = None
    is_reply: bool = False
    detected_language_code: Optional[str] = None
    translated_text: Optional[str] = None
    translation_performed: bool = False
    status: str = "classified"


class VideoAnalyzeResponse(BaseModel):
    report_id: Optional[str] = None
    metadata: VideoMetadataSchema
    retrieval_status: str
    retrieval_error: Optional[str] = None
    total_retrieved: int
    total_analyzed: int
    total_failed: int
    toxic_count: int
    non_toxic_count: int
    toxicity_rate: float
    category_breakdown: Dict[str, int]
    top_toxic_comments: List[CommentResultSchema]
    all_comments: List[CommentResultSchema]
    generated_at: str
    translation_failures: int = 0
    unsupported_count: int = 0
    skipped_count: int = 0
    replies_count: int = 0
    language_distribution: Dict[str, int] = Field(default_factory=dict)


class VideoJobResponse(BaseModel):
    job_id: str
    status: Literal["pending", "running", "completed", "failed"]
    result: Optional[VideoAnalyzeResponse] = None
    error: Optional[str] = None


class VideoPdfReportRequest(BaseModel):
    report_id: str = Field(..., min_length=8, max_length=64, description="Server-issued report_id from /analyze/video")
