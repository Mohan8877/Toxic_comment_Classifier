"""Pydantic schemas for the isolated CLASSiFY v3.0 multilingual inference service."""

from __future__ import annotations

from typing import Dict, List, Literal

from pydantic import BaseModel, Field


class MultilingualServicePredictRequest(BaseModel):
    comment: str = Field(..., min_length=1, max_length=5000, description="Comment text in any language")
    language: str | None = Field(default=None, max_length=24, description="Optional language hint")


class MultilingualServiceBatchRequest(BaseModel):
    comments: List[str] = Field(..., min_length=1, max_length=64, description="Batch of comments")
    languages: List[str | None] | None = Field(default=None, description="Optional per-comment language hints")


class MultilingualServicePredictResponse(BaseModel):
    model_id: str
    detected_language: str | None = None
    probabilities: Dict[str, float]
    thresholds: Dict[str, float]
    activated_labels: List[str]
    is_toxic: bool
    decision_policy: str
    was_truncated: bool
    latency_ms: float
    classification_status: Literal["classified", "empty_input", "inference_failed"]


class MultilingualServiceBatchResponse(BaseModel):
    results: List[MultilingualServicePredictResponse]
    count: int


class ServiceHealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    model_id: str
    uptime_seconds: float
    model_loaded: bool


class ServiceReadyResponse(BaseModel):
    ready: bool
    status: Literal["ready", "unavailable"]
    model_id: str
    detail: str | None = None
