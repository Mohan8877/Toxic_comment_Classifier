"""Tests for temporarily disabling Instagram comment analysis via INSTAGRAM_ANALYSIS_ENABLED."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from src.config import is_instagram_analysis_enabled
from src.video_analysis import (
    InstagramFeatureDisabledError,
    RetrievedComment,
    VideoCommentFetchResult,
    VideoMetadata,
    analyze_video_url,
)


INSTAGRAM_URLS = [
    "https://www.instagram.com/reel/ABC123xyz/",
    "https://www.instagram.com/p/ABC123xyz/",
    "https://www.instagram.com/tv/ABC123xyz/",
    "https://www.instagram.com/reel/ABC123xyz/?igsh=12345&utm_source=ig_web_copy_link",
    "https://m.instagram.com/p/XYZ_789/?utm_medium=copy_link",
]


class TestInstagramFeatureFlagDefaults:
    def test_defaults_to_false_when_missing(self, monkeypatch):
        monkeypatch.delenv("INSTAGRAM_ANALYSIS_ENABLED", raising=False)
        assert is_instagram_analysis_enabled() is False

    def test_enabled_when_true(self, monkeypatch):
        monkeypatch.setenv("INSTAGRAM_ANALYSIS_ENABLED", "true")
        assert is_instagram_analysis_enabled() is True


class TestInstagramDisabledEnforcement:
    @pytest.fixture(autouse=True)
    def _disable_api_key(self, monkeypatch):
        monkeypatch.setattr("api.dependencies.API_KEY", None)

    @pytest.mark.parametrize("ig_url", INSTAGRAM_URLS)
    def test_sync_endpoint_returns_coming_soon_without_side_effects(self, ig_url: str, monkeypatch):
        monkeypatch.setenv("INSTAGRAM_ANALYSIS_ENABLED", "false")
        client = TestClient(api_main.app)

        with patch("src.video_analysis.InstagramCommentFetcher.fetch") as mock_ig_fetch, \
             patch("src.multilingual_pipeline.predict_multilingual_comment") as mock_ml, \
             patch("src.pdf_report.store_video_report") as mock_store:
            resp = client.post("/analyze/video", json={"url": ig_url, "max_comments": 50})
            assert resp.status_code == 503
            body = resp.json()
            assert body["code"] == "INSTAGRAM_ANALYSIS_DISABLED"
            assert body["status"] == "feature_disabled"
            assert body["platform"] == "instagram"
            assert body["title"] == "Instagram Analysis — Coming Soon"
            assert "You can continue analyzing YouTube videos in the meantime." in body["detail"]

            mock_ig_fetch.assert_not_called()
            mock_ml.assert_not_called()
            mock_store.assert_not_called()

    @pytest.mark.parametrize("ig_url", INSTAGRAM_URLS)
    def test_async_job_endpoint_rejects_without_creating_job(self, ig_url: str, monkeypatch):
        monkeypatch.setenv("INSTAGRAM_ANALYSIS_ENABLED", "false")
        api_main._VIDEO_JOBS.clear()
        client = TestClient(api_main.app)

        with patch("src.video_analysis.InstagramCommentFetcher.fetch") as mock_ig_fetch, \
             patch.object(api_main._VIDEO_JOB_EXECUTOR, "submit") as mock_submit:
            resp = client.post("/analyze/video/jobs", json={"url": ig_url, "max_comments": 200})
            assert resp.status_code == 503
            body = resp.json()
            assert body["code"] == "INSTAGRAM_ANALYSIS_DISABLED"
            assert body["title"] == "Instagram Analysis — Coming Soon"
            assert len(api_main._VIDEO_JOBS) == 0
            mock_submit.assert_not_called()
            mock_ig_fetch.assert_not_called()

    def test_analyze_video_url_raises_feature_disabled_when_disabled(self, monkeypatch):
        monkeypatch.setenv("INSTAGRAM_ANALYSIS_ENABLED", "false")
        with patch("src.video_analysis.InstagramCommentFetcher.fetch") as mock_ig_fetch:
            with pytest.raises(InstagramFeatureDisabledError):
                analyze_video_url("https://www.instagram.com/reel/ABC123xyz/")
            mock_ig_fetch.assert_not_called()

    def test_invalid_instagram_and_unsupported_urls_still_return_400(self, monkeypatch):
        monkeypatch.setenv("INSTAGRAM_ANALYSIS_ENABLED", "false")
        client = TestClient(api_main.app)
        for bad_url in [
            "https://www.instagram.com/accounts/login/",
            "https://twitter.com/user/status/12345",
        ]:
            resp = client.post("/analyze/video", json={"url": bad_url, "max_comments": 10})
            assert resp.status_code == 400

    def test_switching_from_instagram_to_youtube_works(self, monkeypatch):
        monkeypatch.setenv("INSTAGRAM_ANALYSIS_ENABLED", "false")
        monkeypatch.setenv("YOUTUBE_API_KEY", "test-yt-key")
        client = TestClient(api_main.app)

        ig_resp = client.post(
            "/analyze/video",
            json={"url": "https://www.instagram.com/reel/ABC123xyz/", "max_comments": 10},
        )
        assert ig_resp.status_code == 503
        assert ig_resp.json()["code"] == "INSTAGRAM_ANALYSIS_DISABLED"

        fake_yt = VideoCommentFetchResult(
            metadata=VideoMetadata(
                platform="youtube",
                url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                video_id="dQw4w9WgXcQ",
                title="Test YouTube Video",
                channel="Test Channel",
                retrieval_status="ok",
            ),
            comments=[RetrievedComment(comment_id="c1", author="u1", text="Great video!")],
            total_retrieved=1,
            retrieval_status="ok",
        )
        with patch("src.video_analysis.YouTubeCommentFetcher.fetch", return_value=fake_yt):
            yt_resp = client.post(
                "/analyze/video",
                json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "max_comments": 10},
            )
            assert yt_resp.status_code == 200
            assert yt_resp.json()["metadata"]["platform"] == "youtube"
            assert yt_resp.json()["total_analyzed"] == 1

    def test_enabled_flag_allows_instagram_pipeline_execution(self, monkeypatch):
        monkeypatch.setenv("INSTAGRAM_ANALYSIS_ENABLED", "true")
        monkeypatch.setenv("INSTAGRAM_ACCESS_TOKEN", "")
        client = TestClient(api_main.app)
        resp = client.post(
            "/analyze/video",
            json={"url": "https://www.instagram.com/reel/ABC123xyz/", "max_comments": 10},
        )
        assert resp.status_code == 200
        assert resp.json()["retrieval_status"] == "api_not_available"
