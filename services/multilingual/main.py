"""Isolated FastAPI microservice for CLASSiFY v3.0 native multilingual toxicity inference."""

from __future__ import annotations

import asyncio
import hmac
import logging
import os

from fastapi import Depends, FastAPI, Header, HTTPException, status

from services.multilingual.health import (
    check_artifacts_status,
    ensure_service_ready,
    get_uptime_seconds,
    is_model_loaded,
)
from services.multilingual.inference import get_service_predictor, get_service_timeout_seconds
from services.multilingual.schemas import (
    MultilingualServiceBatchRequest,
    MultilingualServiceBatchResponse,
    MultilingualServicePredictRequest,
    MultilingualServicePredictResponse,
    ServiceHealthResponse,
    ServiceReadyResponse,
)
from src.v3.thresholds import V3ModelUnavailableError

logger = logging.getLogger("classify.multilingual_service")

app = FastAPI(
    title="CLASSiFY v3.0 Multilingual Inference Service",
    version="3.0.0",
    description="Isolated local offline XLM-RoBERTa six-label multilingual toxicity inference service.",
)


def _configured_service_key() -> str:
    return (
        os.getenv("MULTILINGUAL_SERVICE_API_KEY")
        or os.getenv("V3_MULTILINGUAL_SERVICE_API_KEY")
        or ""
    ).strip()


def require_service_key(x_service_key: str | None = Header(default=None, alias="X-Service-Key")) -> None:
    expected = _configured_service_key()
    if not expected:
        return
    if not x_service_key or not hmac.compare_digest(x_service_key.strip(), expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing internal service key.",
        )


@app.get("/health", response_model=ServiceHealthResponse)
def health() -> ServiceHealthResponse:
    ok, model_id, _ = check_artifacts_status()
    loaded = is_model_loaded()
    return ServiceHealthResponse(
        status="ok" if ok else "degraded",
        service="classify_v3_multilingual_inference",
        model_id=model_id,
        uptime_seconds=get_uptime_seconds(),
        model_loaded=loaded,
    )


@app.get("/ready", response_model=ServiceReadyResponse)
def ready() -> ServiceReadyResponse:
    ok, model_id, detail = ensure_service_ready()
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail or "Multilingual model is not ready.",
        )
    return ServiceReadyResponse(
        ready=True,
        status="ready",
        model_id=model_id,
        detail=None,
    )


@app.post("/predict", response_model=MultilingualServicePredictResponse, dependencies=[Depends(require_service_key)])
async def predict_single(req: MultilingualServicePredictRequest) -> MultilingualServicePredictResponse:
    predictor = get_service_predictor()
    timeout_s = get_service_timeout_seconds()
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(predictor.predict_one_detailed, req.comment, req.language),
            timeout=timeout_s,
        )
        return MultilingualServicePredictResponse(**result)
    except asyncio.TimeoutError as exc:
        logger.warning("Multilingual single inference timed out after %.1fs", timeout_s)
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Multilingual inference timed out.",
        ) from exc
    except V3ModelUnavailableError as exc:
        logger.error("Multilingual model unavailable (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Multilingual model is unavailable.",
        ) from exc
    except Exception as exc:
        logger.error("Multilingual single inference failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Multilingual inference failed.",
        ) from exc


@app.post("/predict/batch", response_model=MultilingualServiceBatchResponse, dependencies=[Depends(require_service_key)])
async def predict_batch(req: MultilingualServiceBatchRequest) -> MultilingualServiceBatchResponse:
    predictor = get_service_predictor()
    timeout_s = get_service_timeout_seconds()
    if req.languages is not None and len(req.languages) != len(req.comments):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="languages length must match comments length.",
        )
    try:
        results = await asyncio.wait_for(
            asyncio.to_thread(predictor.predict_detailed_batch, req.comments, req.languages),
            timeout=timeout_s,
        )
        return MultilingualServiceBatchResponse(
            results=[MultilingualServicePredictResponse(**r) for r in results],
            count=len(results),
        )
    except asyncio.TimeoutError as exc:
        logger.warning("Multilingual batch inference timed out after %.1fs", timeout_s)
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Multilingual batch inference timed out.",
        ) from exc
    except V3ModelUnavailableError as exc:
        logger.error("Multilingual model unavailable (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Multilingual model is unavailable.",
        ) from exc
    except Exception as exc:
        logger.error("Multilingual batch inference failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Multilingual batch inference failed.",
        ) from exc
