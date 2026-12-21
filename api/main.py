from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from threading import Event, RLock
from time import monotonic

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from sqlalchemy.orm import Session

from api.dependencies import require_api_key
from api.rate_limit import enforce_prediction_rate_limit
from api.schemas import (
    HealthResponse,
    MultilingualPredictRequest,
    MultilingualPredictResponse,
    AnalyticsResponse,
    PredictRequest,
    PredictResponse,
    TranslationHealthResponse,
    VideoAnalyzeRequest,
    VideoAnalyzeResponse,
    VideoMetadataSchema,
    CommentResultSchema,
    VideoJobResponse,
    VideoPdfReportRequest,
)
from database.crud import create_prediction_record
from database.session import get_db, init_db
from src.config import ALLOWED_ORIGINS, DEFAULT_API_HOST, DEFAULT_API_PORT, LOG_LEVEL
from src.metrics import calculate_toxicity_score, determine_moderation_action, uptime_seconds
from src.predict import ModelUnavailableError, load_model, load_tokenizer, predict_comment
from src.multilingual_pipeline import predict_multilingual_comment
from src.v3.config import is_v3_model_enabled
from src.v3.predict import V3ModelDisabledError, V3ModelUnavailableError
from src.v3.router import (
    V3ServiceUnavailableError,
    check_v3_multilingual_readiness,
    classify_comment_v3_or_fallback,
)
from src.translation import TranslationError, provider_readiness
from database.models import CommentPrediction

init_db()

logging.basicConfig(level=getattr(logging, LOG_LEVEL.upper(), logging.INFO))
logger = logging.getLogger("toxic_api")


def _persist_prediction_record(db: Session, *, log_context: str, **record_values: object) -> str:
    try:
        create_prediction_record(db, **record_values)
    except Exception as exc:
        db.rollback()
        logger.warning("%s persistence failed (%s).", log_context, type(exc).__name__)
        return "not_saved"
    return "saved"


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        load_model()
        load_tokenizer()
        logger.info("API startup complete on %s:%s", DEFAULT_API_HOST, DEFAULT_API_PORT)
    except Exception as exc:
        logger.warning("Model not ready at startup: %s", exc)
    yield


app = FastAPI(
    title="Toxic Comment Classifier",
    version="2.0.0",
    description="Six-label toxic comment moderation with DistilBERT and configurable translation-based multilingual processing.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS or ["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key", "X-Idempotency-Key"],
)

SESSION_COOKIE_NAME = "classify_session"
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{32,128}$")
_SESSION_MAX_AGE_SECONDS = 60 * 60 * 24 * 30


def _is_secure_cookie(request: Request) -> bool:
    override = os.getenv("SESSION_COOKIE_SECURE", "auto").strip().lower()
    if override in {"1", "true", "yes", "on"}:
        return True
    if override in {"0", "false", "no", "off"}:
        return False
    forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return forwarded_proto == "https" or request.url.scheme == "https"


def _get_session_id(request: Request) -> str:
    session_id = getattr(request.state, "session_id", None)
    if isinstance(session_id, str) and _SESSION_ID_RE.match(session_id):
        return session_id
    candidate = request.cookies.get(SESSION_COOKIE_NAME)
    if isinstance(candidate, str) and _SESSION_ID_RE.match(candidate):
        request.state.session_id = candidate
        return candidate
    fresh = secrets.token_urlsafe(32)
    request.state.session_id = fresh
    request.state.issue_session_cookie = True
    return fresh


@app.middleware("http")
async def anonymous_session_middleware(request: Request, call_next):
    candidate = request.cookies.get(SESSION_COOKIE_NAME)
    if isinstance(candidate, str) and _SESSION_ID_RE.match(candidate):
        request.state.session_id = candidate
        request.state.issue_session_cookie = False
    else:
        request.state.session_id = secrets.token_urlsafe(32)
        request.state.issue_session_cookie = True
    response = await call_next(request)
    if getattr(request.state, "issue_session_cookie", False):
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=request.state.session_id,
            max_age=_SESSION_MAX_AGE_SECONDS,
            path="/",
            httponly=True,
            samesite="lax",
            secure=_is_secure_cookie(request),
        )
    return response

_IDEMPOTENCY_LOCK = RLock()
_IDEMPOTENCY_CACHE: OrderedDict[str, tuple[float, str, dict]] = OrderedDict()
_IDEMPOTENCY_INFLIGHT: dict[str, tuple[str, Event]] = {}
_IDEMPOTENCY_TTL_SECONDS = 120.0
_IDEMPOTENCY_MAX_SIZE = 512

_VIDEO_JOBS_LOCK = RLock()
_VIDEO_JOBS: OrderedDict[str, dict] = OrderedDict()
_VIDEO_JOBS_MAX = 64
_VIDEO_JOB_MAX_ACTIVE = 16
_VIDEO_JOB_TTL_SECONDS = 1800.0
_VIDEO_JOB_EXECUTOR = ThreadPoolExecutor(max_workers=2)


def _prune_expired_video_jobs(now: float) -> None:
    for jid in list(_VIDEO_JOBS.keys()):
        job = _VIDEO_JOBS[jid]
        if job.get("status") in {"completed", "failed"} and job.get("expires_at", float("inf")) <= now:
            _VIDEO_JOBS.pop(jid, None)


def _build_idempotency_scope(
    endpoint: str,
    key: str | None,
    session_id: str | None = None,
) -> str | None:
    if not key:
        return None
    if session_id:
        caller = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]
    else:
        caller = "anonymous"
    return f"{endpoint}:{caller}:{key}"


def _build_request_fingerprint(endpoint: str, payload: dict) -> str:
    canonical = json.dumps({"endpoint": endpoint, **payload}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _acquire_idempotency_slot(scoped_key: str | None, fingerprint: str) -> tuple[dict | None, Event | None]:
    if not scoped_key:
        return None, None
    while True:
        wait_event: Event | None = None
        with _IDEMPOTENCY_LOCK:
            now = monotonic()
            item = _IDEMPOTENCY_CACHE.get(scoped_key)
            if item is not None:
                expires_at, stored_fp, payload = item
                if now >= expires_at:
                    _IDEMPOTENCY_CACHE.pop(scoped_key, None)
                elif stored_fp != fingerprint:
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail="X-Idempotency-Key was already used with a different request payload.",
                    )
                else:
                    _IDEMPOTENCY_CACHE.move_to_end(scoped_key)
                    return payload, None

            inflight = _IDEMPOTENCY_INFLIGHT.get(scoped_key)
            if inflight is not None:
                inflight_fp, wait_event = inflight
                if inflight_fp != fingerprint:
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail="X-Idempotency-Key is already in progress with a different request payload.",
                    )
            else:
                ev = Event()
                _IDEMPOTENCY_INFLIGHT[scoped_key] = (fingerprint, ev)
                return None, ev

        if wait_event is not None:
            wait_event.wait(timeout=30.0)


def _release_idempotency_slot(
    scoped_key: str | None,
    fingerprint: str,
    payload: dict | None,
    ev: Event | None,
) -> None:
    if not scoped_key:
        return
    with _IDEMPOTENCY_LOCK:
        if payload is not None:
            expires_at = monotonic() + _IDEMPOTENCY_TTL_SECONDS
            _IDEMPOTENCY_CACHE[scoped_key] = (expires_at, fingerprint, payload)
            _IDEMPOTENCY_CACHE.move_to_end(scoped_key)
            while len(_IDEMPOTENCY_CACHE) > _IDEMPOTENCY_MAX_SIZE:
                _IDEMPOTENCY_CACHE.popitem(last=False)
        _IDEMPOTENCY_INFLIGHT.pop(scoped_key, None)
        if ev is not None:
            ev.set()


class ContentLengthLimitMiddleware:
    """Reject declared request bodies larger than 64 KiB before JSON parsing."""

    def __init__(self, application, maximum_bytes: int = 65536):
        self.application = application
        self.maximum_bytes = maximum_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            content_length = dict(scope.get("headers", [])).get(b"content-length")
            if content_length:
                try:
                    declared_length = int(content_length)
                    if declared_length < 0:
                        response = JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
                        await response(scope, receive, send)
                        return
                    if declared_length > self.maximum_bytes:
                        response = JSONResponse(status_code=413, content={"detail": "Request body exceeds the 64 KiB limit."})
                        await response(scope, receive, send)
                        return
                except ValueError:
                    response = JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
                    await response(scope, receive, send)
                    return
        await self.application(scope, receive, send)


app.add_middleware(ContentLengthLimitMiddleware)


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {"service": "toxic-comment-classifier", "status": "ok"}


@app.exception_handler(RequestValidationError)
async def safe_validation_error_handler(request, exc: RequestValidationError):
    """Return schema errors without echoing submitted comments or arbitrary values."""
    errors = [
        {"loc": list(error.get("loc", ())), "msg": error.get("msg", "Invalid request."), "type": error.get("type", "value_error")}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    try:
        model_loaded = load_model() is not None and load_tokenizer() is not None
    except Exception as exc:
        model_loaded = False
        logger.warning("Model readiness check failed (%s)", type(exc).__name__)
    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        service="toxic_comment_classifier_api",
        uptime_seconds=uptime_seconds(),
        model_loaded=model_loaded,
    )


@app.get("/health/translations", response_model=TranslationHealthResponse)
def translation_health_check() -> TranslationHealthResponse:
    return TranslationHealthResponse(**check_v3_multilingual_readiness())


@app.get("/analytics", response_model=AnalyticsResponse, dependencies=[Depends(require_api_key)])
def analytics(
    request: Request,
    limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0, le=100000),
    sort_by: str = Query("newest", pattern="^(newest|oldest|score_high|score_low)$"),
    search: str = Query("", max_length=200),
    moderation_status: str = Query("all", pattern="^(all|allow|flag|hide_and_flag)$"),
    db: Session = Depends(get_db),
) -> AnalyticsResponse:
    """Return aggregates and a bounded recent history page scoped to the caller's anonymous session."""
    session_id = _get_session_id(request)
    session_filter = CommentPrediction.session_id == session_id
    total = db.query(CommentPrediction).filter(session_filter).count()
    history_query = db.query(CommentPrediction).filter(session_filter)
    if search:
        history_query = history_query.filter(CommentPrediction.comment_text.contains(search, autoescape=True))
    if moderation_status != "all":
        history_query = history_query.filter(CommentPrediction.moderation_status == moderation_status)
    filtered = history_query.count()
    sort_columns = {
        "newest": (CommentPrediction.created_at.desc(), CommentPrediction.id.desc()),
        "oldest": (CommentPrediction.created_at.asc(), CommentPrediction.id.asc()),
        "score_high": (CommentPrediction.toxicity_score.desc(), CommentPrediction.id.desc()),
        "score_low": (CommentPrediction.toxicity_score.asc(), CommentPrediction.id.asc()),
    }[sort_by]
    rows = (history_query
            .order_by(*sort_columns)
            .offset(offset).limit(limit).all())
    aggregate_rows = db.query(
        CommentPrediction.created_at,
        CommentPrediction.categories,
        CommentPrediction.toxicity_score,
    ).filter(session_filter).yield_per(1000)
    category_distribution = {label: 0 for label in ("toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate")}
    score_distribution = {f"{start / 10:.1f}–{(start + 1) / 10:.1f}": 0 for start in range(10)}
    toxic_count = 0
    activity: dict[str, int] = {}
    for created, categories, score in aggregate_rows:
        values = categories if isinstance(categories, dict) else {}
        if max((float(values.get(label, 0.0)) for label in category_distribution), default=0.0) >= 0.5:
            toxic_count += 1
        for label in category_distribution:
            if float(values.get(label, 0.0)) >= 0.5:
                category_distribution[label] += 1
        day = created.date().isoformat() if created else "unknown"
        activity[day] = activity.get(day, 0) + 1
        bucket = min(int(max(0.0, min(float(score), 1.0)) * 10), 9)
        bucket_label = f"{bucket / 10:.1f}–{(bucket + 1) / 10:.1f}"
        score_distribution[bucket_label] += 1
    recent = []
    for row in rows:
        created = row.created_at
        recent.append({
            "id": row.id,
            "comment_text": row.comment_text,
            "toxicity_score": float(row.toxicity_score),
            "categories": row.categories or {},
            "moderation_status": row.moderation_status or "pending",
            "created_at": created.isoformat() if created else "",
            "language_code": row.language_code,
})
    return AnalyticsResponse(
        total_comments=total,
        toxic_comments=toxic_count,
        non_toxic_comments=total - toxic_count,
        category_distribution=category_distribution,
        toxicity_score_distribution=score_distribution,
        activity_by_day=dict(sorted(activity.items())),
        recent_activity=recent,
        filtered_comments=filtered,
    )


@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(require_api_key), Depends(enforce_prediction_rate_limit)])
def predict(
    req: PredictRequest,
    request: Request,
    db: Session = Depends(get_db),
    x_idempotency_key: str | None = Header(default=None, alias="X-Idempotency-Key"),
) -> PredictResponse:
    if not req.comment.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Comment text cannot be empty.")
    session_id = _get_session_id(request)
    scoped_key = _build_idempotency_scope("predict", x_idempotency_key, session_id=session_id)
    fingerprint = _build_request_fingerprint("predict", {"comment": req.comment})
    cached, inflight_ev = _acquire_idempotency_slot(scoped_key, fingerprint)
    if cached is not None:
        return PredictResponse(**cached)
    stored_payload: dict | None = None
    try:
        try:
            categories = predict_comment(req.comment)
        except (FileNotFoundError, ModelUnavailableError) as exc:
            logger.error("Model artifacts are unavailable (%s)", type(exc).__name__)
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Classification model is unavailable.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            logger.error("Prediction inference failed (%s)", type(exc).__name__)
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Inference failed. Check model availability and server logs.") from exc

        toxicity_score = calculate_toxicity_score(categories)
        moderation_action = determine_moderation_action(toxicity_score)
        is_toxic = toxicity_score >= 0.5

        persistence_status = _persist_prediction_record(
            db,
            log_context="Prediction",
            comment_text=req.comment,
            toxicity_score=toxicity_score,
            categories=categories,
            moderation_status=moderation_action,
            session_id=session_id,
        )

        resp = PredictResponse(
            is_toxic=is_toxic,
            toxicity_score=toxicity_score,
            categories=categories,
            moderation_action=moderation_action,
            model_version="distilbert_tuned_experimental",
            classified_at=datetime.now(timezone.utc),
            persistence_status=persistence_status,
        )
        stored_payload = resp.model_dump(mode="json")
        return resp
    finally:
        _release_idempotency_slot(scoped_key, fingerprint, stored_payload, inflight_ev)


@app.post(
    "/predict-multilingual",
    response_model=MultilingualPredictResponse,
    dependencies=[Depends(require_api_key), Depends(enforce_prediction_rate_limit)],
)
def predict_multilingual_legacy(
    req: MultilingualPredictRequest,
    request: Request,
    db: Session = Depends(get_db),
    x_idempotency_key: str | None = Header(default=None, alias="X-Idempotency-Key"),
) -> MultilingualPredictResponse:
    """Backward-compatible alias for the canonical multilingual endpoint."""
    return _predict_multilingual(req, db, x_idempotency_key=x_idempotency_key, request=request)


@app.post("/predict/multilingual", response_model=MultilingualPredictResponse, dependencies=[Depends(require_api_key), Depends(enforce_prediction_rate_limit)])
def predict_multilingual(
    req: MultilingualPredictRequest,
    request: Request,
    db: Session = Depends(get_db),
    x_idempotency_key: str | None = Header(default=None, alias="X-Idempotency-Key"),
) -> MultilingualPredictResponse:
    return _predict_multilingual(req, db, x_idempotency_key=x_idempotency_key, request=request)


def _predict_multilingual(
    req: MultilingualPredictRequest,
    db: Session,
    *,
    x_idempotency_key: str | None = None,
    request: Request | None = None,
) -> MultilingualPredictResponse:
    session_id = _get_session_id(request) if request is not None else None
    scoped_key = _build_idempotency_scope("multi", x_idempotency_key, session_id=session_id)
    fingerprint = _build_request_fingerprint("multi", {"comment": req.comment, "language": req.language})
    cached, inflight_ev = _acquire_idempotency_slot(scoped_key, fingerprint)
    if cached is not None:
        return MultilingualPredictResponse(**cached)
    stored_payload: dict | None = None
    try:
        try:
            if is_v3_model_enabled():
                result = classify_comment_v3_or_fallback(req.comment, req.language)
            else:
                result = predict_multilingual_comment(req.comment, req.language)
        except TranslationError as exc:
            logger.warning("Multilingual translation unavailable: %s", exc)
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Translation service is unavailable; no classification was produced.") from exc
        except (V3ServiceUnavailableError, V3ModelUnavailableError, V3ModelDisabledError) as exc:
            logger.warning("Multilingual v3 service unavailable (%s)", type(exc).__name__)
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Multilingual model service is unavailable; no classification was produced.") from exc
        except (FileNotFoundError, ModelUnavailableError) as exc:
            logger.error("Multilingual classification model is unavailable (%s)", type(exc).__name__)
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Classification model is unavailable; no classification was produced.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            logger.error("Multilingual inference failed (%s)", type(exc).__name__)
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Multilingual inference failed. Check model availability and server logs.") from exc

        persistence_status = _persist_prediction_record(
            db,
            log_context="Multilingual prediction",
            comment_text=req.comment,
            toxicity_score=result["toxicity_score"],
            categories=result["categories"],
            moderation_status=result["moderation_action"],
            original_language=result["detected_language"],
            language_code=result["detected_language_code"],
            translated_comment=result["translated_comment"],
            translation_performed=result["translation_performed"],
            translation_provider=result["translation_provider"],
            session_id=session_id,
        )

        resp = MultilingualPredictResponse(
            original_comment=result["original_comment"],
            detected_language=result["detected_language"],
            detected_language_code=result["detected_language_code"],
            language_confidence=result["language_confidence"],
            translated_comment=result.get("translated_comment"),
            translation_performed=result["translation_performed"],
            translation_provider=result["translation_provider"],
            translation_status=result.get("translation_status", "translated" if result["translation_performed"] else "not_required"),
            processing_language=result.get("processing_language", "en"),
            categories=result["categories"],
            thresholds=result.get("thresholds"),
            activated_labels=result.get("activated_labels"),
            toxicity_score=result["toxicity_score"],
            is_toxic=result["is_toxic"],
            moderation_action=result["moderation_action"],
            decision_policy=result.get("decision_policy"),
            was_truncated=result.get("was_truncated"),
            latency_ms=result.get("latency_ms"),
            selected_language=result.get("selected_language"),
            model_version=result.get("model_version", "distilbert_tuned_experimental"),
            classified_at=datetime.now(timezone.utc),
            persistence_status=persistence_status,
        )
        stored_payload = resp.model_dump(mode="json")
        return resp
    finally:
        _release_idempotency_slot(scoped_key, fingerprint, stored_payload, inflight_ev)


# ---------------------------------------------------------------------------
# Video Comment Analysis
# ---------------------------------------------------------------------------

def _instagram_disabled_response_if_applicable(url: str) -> JSONResponse | None:
    from src.config import is_instagram_analysis_enabled
    from src.video_analysis import detect_platform

    platform, _media_id = detect_platform(url)
    if platform == "instagram" and not is_instagram_analysis_enabled():
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "code": "INSTAGRAM_ANALYSIS_DISABLED",
                "status": "feature_disabled",
                "platform": "instagram",
                "title": "Instagram Analysis — Coming Soon",
                "detail": (
                    "We're working on Instagram comment analysis. "
                    "This feature will be available in a future update. "
                    "You can continue analyzing YouTube videos in the meantime."
                ),
            },
        )
    return None


@app.post(
    "/analyze/video",
    response_model=VideoAnalyzeResponse,
    dependencies=[Depends(require_api_key), Depends(enforce_prediction_rate_limit)],
    summary="Analyze toxicity of comments on a YouTube or Instagram video",
)
def analyze_video(req: VideoAnalyzeRequest, request: Request) -> VideoAnalyzeResponse | JSONResponse:
    session_id = _get_session_id(request)
    return _execute_video_analysis(req, session_id=session_id)


def _execute_video_analysis(req: VideoAnalyzeRequest, *, session_id: str | None = None) -> VideoAnalyzeResponse | JSONResponse:
    """
    Retrieve comments from the specified video URL and classify each one
    for toxicity using the existing DistilBERT model pipeline.
    Returns a comprehensive analysis report with per-comment results,
    aggregate statistics, and category breakdowns.
    """
    disabled_resp = _instagram_disabled_response_if_applicable(req.url)
    if disabled_resp is not None:
        return disabled_resp

    from src.video_analysis import analyze_video_url, detect_platform

    try:
        report = analyze_video_url(
            req.url,
            max_comments=req.max_comments,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.error("Video analysis failed (%s): %s", type(exc).__name__, exc)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Video analysis unexpected error (%s): %s", type(exc).__name__, exc)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Video analysis failed unexpectedly.") from exc

    retrieval_error = None
    if report.retrieval_status not in {"ok", "empty"}:
        retrieval_error = {
            "not_found": "Video or media not found, deleted, or inaccessible to the authenticated account.",
            "private": "This video is private or unlisted.",
            "comments_disabled": "Comments are disabled for this video.",
            "token_expired": "Instagram access token is invalid or expired. Refresh INSTAGRAM_ACCESS_TOKEN.",
            "permission_denied": "Missing Instagram permissions (instagram_business_basic / instagram_business_manage_comments).",
            "quota_exceeded": "Platform API quota or rate limit exceeded. Try again later.",
            "api_error": "Platform API returned an error.",
            "api_not_available": (
                "Instagram comment retrieval requires an approved Meta Business App with "
                "'instagram_business_manage_comments' permission and INSTAGRAM_ACCESS_TOKEN configured."
            ),
        }.get(report.retrieval_status, f"Retrieval issue: {report.retrieval_status}")

    def _to_schema(r) -> CommentResultSchema:
        return CommentResultSchema(
            comment_id=r.comment.comment_id,
            text=r.comment.text,
            author=r.comment.author,
            like_count=r.comment.like_count,
            published_at=r.comment.published_at,
            is_toxic=r.is_toxic,
            toxicity_score=r.toxicity_score,
            categories=r.categories,
            moderation_action=r.moderation_action,
            error=r.error,
            is_reply=getattr(r.comment, "is_reply", False),
            detected_language_code=getattr(r, "detected_language_code", None),
            translated_text=getattr(r, "translated_text", None),
            translation_performed=getattr(r, "translation_performed", False),
            status=getattr(r, "status", "classified"),
        )

    all_comments = [_to_schema(r) for r in report.comment_results]
    top_toxic = [_to_schema(r) for r in report.top_toxic_comments]

    from src.pdf_report import store_video_report

    response_obj = VideoAnalyzeResponse(
        metadata=VideoMetadataSchema(
            platform=report.metadata.platform,
            url=report.metadata.url,
            video_id=report.metadata.video_id,
            title=report.metadata.title,
            channel=report.metadata.channel,
            published_at=report.metadata.published_at,
            retrieval_status=report.metadata.retrieval_status,
        ),
        retrieval_status=report.retrieval_status,
        retrieval_error=retrieval_error,
        total_retrieved=report.total_retrieved,
        total_analyzed=report.total_analyzed,
        total_failed=report.total_failed,
        toxic_count=report.toxic_count,
        non_toxic_count=report.non_toxic_count,
        toxicity_rate=report.toxicity_rate,
        category_breakdown=report.category_breakdown,
        top_toxic_comments=top_toxic,
        all_comments=all_comments,
        generated_at=report.generated_at,
        translation_failures=getattr(report, "translation_failures", 0),
        unsupported_count=getattr(report, "unsupported_count", 0),
        skipped_count=getattr(report, "skipped_count", 0),
        replies_count=getattr(report, "replies_count", 0),
        language_distribution=getattr(report, "language_distribution", {}),
    )
    response_obj.report_id = store_video_report(response_obj.model_dump(), session_id=session_id)
    return response_obj


def _run_video_job(job_id: str, url: str, max_comments: int, session_id: str | None = None) -> None:
    with _VIDEO_JOBS_LOCK:
        if job_id in _VIDEO_JOBS:
            _VIDEO_JOBS[job_id]["status"] = "running"
    try:
        req = VideoAnalyzeRequest(url=url, max_comments=max_comments)
        res = _execute_video_analysis(req, session_id=session_id)
        with _VIDEO_JOBS_LOCK:
            if job_id in _VIDEO_JOBS:
                _VIDEO_JOBS[job_id]["status"] = "completed"
                _VIDEO_JOBS[job_id]["result"] = res
                _VIDEO_JOBS[job_id]["expires_at"] = monotonic() + _VIDEO_JOB_TTL_SECONDS
    except HTTPException as exc:
        with _VIDEO_JOBS_LOCK:
            if job_id in _VIDEO_JOBS:
                _VIDEO_JOBS[job_id]["status"] = "failed"
                _VIDEO_JOBS[job_id]["error"] = str(exc.detail)
                _VIDEO_JOBS[job_id]["expires_at"] = monotonic() + _VIDEO_JOB_TTL_SECONDS
    except Exception as exc:
        with _VIDEO_JOBS_LOCK:
            if job_id in _VIDEO_JOBS:
                _VIDEO_JOBS[job_id]["status"] = "failed"
                _VIDEO_JOBS[job_id]["error"] = f"Video analysis job failed ({type(exc).__name__})."
                _VIDEO_JOBS[job_id]["expires_at"] = monotonic() + _VIDEO_JOB_TTL_SECONDS


@app.post(
    "/analyze/video/jobs",
    response_model=VideoJobResponse,
    dependencies=[Depends(require_api_key), Depends(enforce_prediction_rate_limit)],
    summary="Start an asynchronous video comment analysis job",
)
def create_video_analysis_job(req: VideoAnalyzeRequest, request: Request) -> VideoJobResponse | JSONResponse:
    disabled_resp = _instagram_disabled_response_if_applicable(req.url)
    if disabled_resp is not None:
        return disabled_resp

    session_id = _get_session_id(request)
    job_id = uuid.uuid4().hex
    now = monotonic()
    with _VIDEO_JOBS_LOCK:
        _prune_expired_video_jobs(now)
        active_count = sum(1 for j in _VIDEO_JOBS.values() if j.get("status") in {"pending", "running"})
        if active_count >= _VIDEO_JOB_MAX_ACTIVE:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Video analysis queue is currently busy. Please retry in a few seconds.",
                headers={"Retry-After": "5"},
            )
        while len(_VIDEO_JOBS) >= _VIDEO_JOBS_MAX:
            evicted = False
            for existing_id in list(_VIDEO_JOBS.keys()):
                if _VIDEO_JOBS[existing_id].get("status") in {"completed", "failed"}:
                    _VIDEO_JOBS.pop(existing_id, None)
                    evicted = True
                    break
            if not evicted:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Video analysis job capacity is currently full. Please retry shortly.",
                    headers={"Retry-After": "5"},
                )
        _VIDEO_JOBS[job_id] = {
            "job_id": job_id,
            "session_id": session_id,
            "status": "pending",
            "result": None,
            "error": None,
            "expires_at": now + _VIDEO_JOB_TTL_SECONDS,
        }
        _VIDEO_JOBS.move_to_end(job_id)
    _VIDEO_JOB_EXECUTOR.submit(_run_video_job, job_id, req.url, req.max_comments, session_id)
    return VideoJobResponse(job_id=job_id, status="pending")


@app.get(
    "/analyze/video/jobs/{job_id}",
    response_model=VideoJobResponse,
    dependencies=[Depends(require_api_key)],
    summary="Poll status of an asynchronous video comment analysis job",
)
def get_video_analysis_job(job_id: str, request: Request) -> VideoJobResponse:
    session_id = _get_session_id(request)
    now = monotonic()
    with _VIDEO_JOBS_LOCK:
        _prune_expired_video_jobs(now)
        job = _VIDEO_JOBS.get(job_id)
    if job is None or job.get("session_id") != session_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video analysis job not found or expired.")
    return VideoJobResponse(
        job_id=job["job_id"],
        status=job["status"],
        result=job["result"],
        error=job["error"],
    )


@app.post(
    "/reports/video-analysis/pdf",
    dependencies=[Depends(require_api_key), Depends(enforce_prediction_rate_limit)],
    summary="Download a PDF moderation report for a completed video analysis",
    responses={200: {"content": {"application/pdf": {}}}},
)
def download_video_analysis_pdf(req: VideoPdfReportRequest, request: Request) -> Response:
    from src.pdf_report import build_video_analysis_pdf, get_video_report

    session_id = _get_session_id(request)
    report_data = get_video_report(req.report_id, session_id=session_id)
    if report_data is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Video analysis report not found or expired. Please run the video analysis again.",
        )

    try:
        pdf_bytes = build_video_analysis_pdf(report_data)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("PDF report generation failed (%s)", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate PDF report.",
        ) from exc

    meta = report_data.get("metadata") or {}
    platform = str(meta.get("platform") or "video").lower()
    raw_vid = str(meta.get("video_id") or "report")
    safe_vid = "".join(ch for ch in raw_vid if ch.isalnum() or ch in {"-", "_"})[:40] or "report"
    filename = f"classify_{platform}_{safe_vid}_report.pdf"

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=DEFAULT_API_HOST,
        port=DEFAULT_API_PORT,
        reload=os.getenv("API_RELOAD", "false").lower() == "true",
    )