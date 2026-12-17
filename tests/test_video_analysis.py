"""Tests for the video analysis service (src/video_analysis.py)."""

from __future__ import annotations

import pytest
from unittest.mock import patch, MagicMock

from src.video_analysis import (
    detect_platform,
    InstagramCommentFetcher,
    VideoCommentFetchResult,
    VideoMetadata,
    RetrievedComment,
    build_report,
    CommentAnalysisResult,
    _CATEGORIES,
)


# ---------------------------------------------------------------------------
# Platform detection
# ---------------------------------------------------------------------------


class TestDetectPlatform:
    def test_youtube_standard_url(self):
        platform, vid_id = detect_platform("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        assert platform == "youtube"
        assert vid_id == "dQw4w9WgXcQ"

    def test_youtube_short_url(self):
        platform, vid_id = detect_platform("https://youtu.be/dQw4w9WgXcQ")
        assert platform == "youtube"
        assert vid_id == "dQw4w9WgXcQ"

    def test_youtube_shorts_url(self):
        platform, vid_id = detect_platform("https://www.youtube.com/shorts/dQw4w9WgXcQ")
        assert platform == "youtube"
        assert vid_id == "dQw4w9WgXcQ"

    def test_youtube_embed_url(self):
        platform, vid_id = detect_platform("https://www.youtube.com/embed/dQw4w9WgXcQ")
        assert platform == "youtube"
        assert vid_id == "dQw4w9WgXcQ"

    def test_instagram_post_url(self):
        platform, media_id = detect_platform("https://www.instagram.com/p/ABCDEFGHIJK/")
        assert platform == "instagram"
        assert media_id == "ABCDEFGHIJK"

    def test_instagram_reel_url(self):
        platform, media_id = detect_platform("https://www.instagram.com/reel/ABCDEFGHIJK/")
        assert platform == "instagram"
        assert media_id == "ABCDEFGHIJK"

    def test_unsupported_url(self):
        platform, media_id = detect_platform("https://www.twitter.com/status/123456")
        assert platform == "unsupported"
        assert media_id is None

    def test_empty_url(self):
        platform, media_id = detect_platform("")
        assert platform == "unsupported"
        assert media_id is None

    def test_malformed_url(self):
        platform, media_id = detect_platform("not-a-url-at-all")
        assert platform == "unsupported"
        assert media_id is None

    def test_non_string(self):
        platform, media_id = detect_platform(None)  # type: ignore
        assert platform == "unsupported"
        assert media_id is None


# ---------------------------------------------------------------------------
# Instagram fetcher — capability limitation
# ---------------------------------------------------------------------------


class TestInstagramFetcher:
    def test_returns_api_not_available(self):
        fetcher = InstagramCommentFetcher()
        result = fetcher.fetch("ABCDEFGHIJK", "https://www.instagram.com/p/ABCDEFGHIJK/")
        assert result.retrieval_status == "api_not_available"
        assert result.total_retrieved == 0
        assert result.retrieval_error is not None
        assert len(result.comments) == 0

    def test_metadata_has_correct_platform(self):
        fetcher = InstagramCommentFetcher()
        result = fetcher.fetch("TEST123", "https://www.instagram.com/p/TEST123/")
        assert result.metadata.platform == "instagram"
        assert result.metadata.video_id == "TEST123"


# ---------------------------------------------------------------------------
# build_report
# ---------------------------------------------------------------------------


def _make_comment(text: str = "test comment") -> RetrievedComment:
    return RetrievedComment(
        comment_id="c1",
        text=text,
        author="TestUser",
        like_count=0,
    )


def _make_analysis(toxic: bool, score: float, cats: dict | None = None) -> CommentAnalysisResult:
    if cats is None:
        cats = {c: score if c == "toxic" else 0.0 for c in _CATEGORIES}
    return CommentAnalysisResult(
        comment=_make_comment(),
        is_toxic=toxic,
        toxicity_score=score,
        categories=cats,
        moderation_action="flag" if toxic else "allow",
    )


class TestBuildReport:
    def test_empty_analysis(self):
        metadata = VideoMetadata(platform="youtube", url="http://yt.test", video_id="abc")
        fetch = VideoCommentFetchResult(metadata=metadata, comments=[], total_retrieved=0, retrieval_status="empty")
        report = build_report(fetch, [])
        assert report.total_analyzed == 0
        assert report.toxic_count == 0
        assert report.toxicity_rate == 0.0

    def test_toxic_rate_calculation(self):
        metadata = VideoMetadata(platform="youtube", url="http://yt.test", video_id="abc")
        comments = [_make_comment() for _ in range(4)]
        fetch = VideoCommentFetchResult(metadata=metadata, comments=comments, total_retrieved=4)
        analysis = [
            _make_analysis(True, 0.9),
            _make_analysis(True, 0.8),
            _make_analysis(False, 0.1),
            _make_analysis(False, 0.2),
        ]
        report = build_report(fetch, analysis)
        assert report.toxic_count == 2
        assert report.non_toxic_count == 2
        assert abs(report.toxicity_rate - 0.5) < 1e-6

    def test_failed_comments_excluded_from_analysis(self):
        metadata = VideoMetadata(platform="youtube", url="http://yt.test", video_id="abc")
        fetch = VideoCommentFetchResult(metadata=metadata, comments=[], total_retrieved=2)
        failed = CommentAnalysisResult(
            comment=_make_comment(),
            is_toxic=False,
            toxicity_score=0.0,
            categories={},
            moderation_action="unknown",
            error="Classification failed.",
        )
        ok = _make_analysis(True, 0.9)
        report = build_report(fetch, [failed, ok])
        assert report.total_failed == 1
        assert report.total_analyzed == 1
        assert report.toxic_count == 1

    def test_top_toxic_comments_sorted_by_score(self):
        metadata = VideoMetadata(platform="youtube", url="http://yt.test", video_id="abc")
        comments = [_make_comment() for _ in range(5)]
        fetch = VideoCommentFetchResult(metadata=metadata, comments=comments, total_retrieved=5)
        scores = [0.6, 0.9, 0.7, 0.8, 0.95]
        analysis = [_make_analysis(True, s) for s in scores]
        report = build_report(fetch, analysis)
        top_scores = [r.toxicity_score for r in report.top_toxic_comments]
        assert top_scores == sorted(top_scores, reverse=True)

    def test_category_breakdown_counts(self):
        metadata = VideoMetadata(platform="youtube", url="http://yt.test", video_id="abc")
        cats_toxic = {c: 0.9 if c in ("toxic", "insult") else 0.0 for c in _CATEGORIES}
        cats_clean = {c: 0.1 for c in _CATEGORIES}
        fetch = VideoCommentFetchResult(metadata=metadata, comments=[], total_retrieved=2)
        analysis = [
            _make_analysis(True, 0.9, cats_toxic),
            _make_analysis(False, 0.1, cats_clean),
        ]
        report = build_report(fetch, analysis)
        assert report.category_breakdown["toxic"] == 1
        assert report.category_breakdown["insult"] == 1
        assert report.category_breakdown["severe_toxic"] == 0


# ---------------------------------------------------------------------------
# analyze_video_url validation
# ---------------------------------------------------------------------------


class TestAnalyzeVideoUrlValidation:
    def test_empty_url_raises_value_error(self):
        from src.video_analysis import analyze_video_url
        with pytest.raises(ValueError, match="cannot be empty"):
            analyze_video_url("")

    def test_unsupported_url_raises_value_error(self):
        from src.video_analysis import analyze_video_url
        with pytest.raises(ValueError, match="Unsupported"):
            analyze_video_url("https://www.twitter.com/something")

    def test_missing_youtube_api_key_raises_value_error(self, monkeypatch):
        from src.video_analysis import analyze_video_url
        monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
        with pytest.raises(ValueError, match="YOUTUBE_API_KEY"):
            analyze_video_url(
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                youtube_api_key="",
            )

    def test_instagram_returns_api_not_available_report(self, monkeypatch):
        from src.video_analysis import analyze_video_url
        monkeypatch.setenv("INSTAGRAM_ANALYSIS_ENABLED", "true")
        report = analyze_video_url("https://www.instagram.com/p/ABCDEFGHIJK/")
        assert report.retrieval_status == "api_not_available"
        assert report.total_retrieved == 0


# ---------------------------------------------------------------------------
# FastAPI /analyze/video endpoint tests
# ---------------------------------------------------------------------------


class TestAnalyzeVideoEndpoint:
    def test_endpoint_rejects_unsupported_url(self):
        from fastapi.testclient import TestClient
        import api.dependencies as api_dependencies
        from api.main import app

        with TestClient(app) as client:
            resp = client.post("/analyze/video", json={"url": "https://example.com/video"})
        assert resp.status_code == 400
        assert "Unsupported" in resp.json()["detail"]

    def test_endpoint_instagram_returns_limitation_report(self, monkeypatch):
        from fastapi.testclient import TestClient
        from api.main import app

        monkeypatch.setenv("INSTAGRAM_ANALYSIS_ENABLED", "true")
        with TestClient(app) as client:
            resp = client.post(
                "/analyze/video",
                json={"url": "https://www.instagram.com/reel/ABCDEFGHIJK/"},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["metadata"]["platform"] == "instagram"
        assert data["retrieval_status"] == "api_not_available"
        assert data["total_retrieved"] == 0
        assert data["retrieval_error"] is not None

    def test_endpoint_youtube_success_with_mocked_fetcher(self, monkeypatch):
        from fastapi.testclient import TestClient
        from api.main import app
        import src.video_analysis as va
        import src.predict as predict_mod

        fake_meta = VideoMetadata(
            platform="youtube",
            url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            video_id="dQw4w9WgXcQ",
            title="Test Video",
            channel="Test Channel",
            retrieval_status="ok",
        )
        fake_comments = [
            RetrievedComment(comment_id="1", text="You are awesome!", author="Alice"),
            RetrievedComment(comment_id="2", text="You are an idiot!", author="Bob"),
        ]
        fake_fetch = VideoCommentFetchResult(
            metadata=fake_meta,
            comments=fake_comments,
            total_retrieved=2,
            retrieval_status="ok",
        )

        monkeypatch.setenv("YOUTUBE_API_KEY", "test-key")
        monkeypatch.setattr(va.YouTubeCommentFetcher, "fetch", lambda self, vid, url, max_comments=500: fake_fetch)
        monkeypatch.setattr(
            predict_mod,
            "predict_comment",
            lambda text: {
                "toxic": 0.9 if "idiot" in text.lower() else 0.02,
                "severe_toxic": 0.01,
                "obscene": 0.05,
                "threat": 0.0,
                "insult": 0.85 if "idiot" in text.lower() else 0.01,
                "identity_hate": 0.0,
            },
        )

        with TestClient(app) as client:
            resp = client.post(
                "/analyze/video",
                json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "max_comments": 50},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["metadata"]["title"] == "Test Video"
        assert data["total_retrieved"] == 2
        assert data["total_analyzed"] == 2
        assert data["toxic_count"] == 1
        assert data["non_toxic_count"] == 1
        assert abs(data["toxicity_rate"] - 0.5) < 1e-6
        assert data["category_breakdown"]["toxic"] == 1
        assert data["category_breakdown"]["insult"] == 1
        assert len(data["top_toxic_comments"]) == 1
        assert len(data["all_comments"]) == 2

