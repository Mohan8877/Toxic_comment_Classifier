from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, HTTPException, Query, status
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
    VideoPdfReportRequest,
)
from database.crud import create_prediction_record
from database.session import get_db, init_db
from src.config import ALLOWED_ORIGINS, DEFAULT_API_HOST, DEFAULT_API_PORT, LOG_LEVEL
from src.metrics import calculate_toxicity_score, determine_moderation_action, uptime_seconds
from src.predict import ModelUnavailableError, load_model, load_tokenizer, predict_comment
from src.multilingual_pipeline import predict_multilingual_comment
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
    allow_headers=["Content-Type", "X-API-Key"],
)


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
    return TranslationHealthResponse(**provider_readiness())


@app.get("/analytics", response_model=AnalyticsResponse, dependencies=[Depends(require_api_key)])
def analytics(
    limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0, le=100000),
    sort_by: str = Query("newest", pattern="^(newest|oldest|score_high|score_low)$"),
    search: str = Query("", max_length=200),
    moderation_status: str = Query("all", pattern="^(all|allow|flag|hide_and_flag)$"),
    db: Session = Depends(get_db),
) -> AnalyticsResponse:
    """Return aggregates and a bounded recent history page from persisted predictions."""
    total = db.query(CommentPrediction).count()
    history_query = db.query(CommentPrediction)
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
    ).yield_per(1000)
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
def predict(req: PredictRequest, db: Session = Depends(get_db)) -> PredictResponse:
    if not req.comment.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Comment text cannot be empty.")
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
    )

    return PredictResponse(
        is_toxic=is_toxic,
        toxicity_score=toxicity_score,
        categories=categories,
        moderation_action=moderation_action,
        model_version="distilbert_tuned_experimental",
        classified_at=datetime.now(timezone.utc),
        persistence_status=persistence_status,
    )


@app.post(
    "/predict-multilingual",
    response_model=MultilingualPredictResponse,
    dependencies=[Depends(require_api_key), Depends(enforce_prediction_rate_limit)],
)
def predict_multilingual_legacy(
    req: MultilingualPredictRequest,
    db: Session = Depends(get_db),
) -> MultilingualPredictResponse:
    """Backward-compatible alias for the canonical multilingual endpoint."""
    return _predict_multilingual(req, db)


@app.post("/predict/multilingual", response_model=MultilingualPredictResponse, dependencies=[Depends(require_api_key), Depends(enforce_prediction_rate_limit)])
def predict_multilingual(
    req: MultilingualPredictRequest,
    db: Session = Depends(get_db),
) -> MultilingualPredictResponse:
    return _predict_multilingual(req, db)


def _predict_multilingual(req: MultilingualPredictRequest, db: Session) -> MultilingualPredictResponse:
    try:
        result = predict_multilingual_comment(req.comment, req.language)
    except TranslationError as exc:
        logger.warning("Multilingual translation unavailable: %s", exc)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Translation service is unavailable; no classification was produced.") from exc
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
    )

    return MultilingualPredictResponse(
        original_comment=result["original_comment"],
        detected_language=result["detected_language"],
        detected_language_code=result["detected_language_code"],
        language_confidence=result["language_confidence"],
        translated_comment=result["translated_comment"],
        translation_performed=result["translation_performed"],
        translation_provider=result["translation_provider"],
        translation_status="translated" if result["translation_performed"] else "not_required",
        processing_language="en",
        categories=result["categories"],
        toxicity_score=result["toxicity_score"],
        is_toxic=result["is_toxic"],
        moderation_action=result["moderation_action"],
        model_version=result["model_version"],
        classified_at=datetime.now(timezone.utc),
        persistence_status=persistence_status,
    )


# ---------------------------------------------------------------------------
# Video Comment Analysis
# ---------------------------------------------------------------------------

@app.post(
    "/analyze/video",
    response_model=VideoAnalyzeResponse,
    dependencies=[Depends(require_api_key), Depends(enforce_prediction_rate_limit)],
    summary="Analyze toxicity of comments on a YouTube or Instagram video",
)
def analyze_video(req: VideoAnalyzeRequest) -> VideoAnalyzeResponse:
    """
    Retrieve comments from the specified video URL and classify each one
    for toxicity using the existing DistilBERT model pipeline.
    Returns a comprehensive analysis report with per-comment results,
    aggregate statistics, and category breakdowns.
    """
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

    # Build fetch_result.retrieval_error (may not be on report directly)
    retrieval_error = None
    if report.retrieval_status not in {"ok", "empty"}:
        retrieval_error = {
            "not_found": "Video not found or has been deleted.",
            "private": "This video is private or unlisted.",
            "comments_disabled": "Comments are disabled for this video.",
            "api_error": "YouTube API returned an error.",
            "api_not_available": (
                "Instagram comment retrieval requires an approved Meta Business App. "
                "This feature requires YOUTUBE_API_KEY or Meta App credentials."
            ),
        }.get(report.retrieval_status, f"Retrieval issue: {report.retrieval_status}")

    all_comments = []
    for r in report.comment_results:
        all_comments.append(CommentResultSchema(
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
        ))

    top_toxic = []
    for r in report.top_toxic_comments:
        top_toxic.append(CommentResultSchema(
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
        ))

    from src.pdf_report import build_video_analysis_pdf, get_video_report, store_video_report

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
    )
    response_obj.report_id = store_video_report(response_obj.model_dump())
    return response_obj


@app.post(
    "/reports/video-analysis/pdf",
    dependencies=[Depends(require_api_key), Depends(enforce_prediction_rate_limit)],
    summary="Download a PDF moderation report for a completed video analysis",
    responses={200: {"content": {"application/pdf": {}}}},
)
def download_video_analysis_pdf(req: VideoPdfReportRequest) -> Response:
    from src.pdf_report import build_video_analysis_pdf, get_video_report

    report_data = get_video_report(req.report_id)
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