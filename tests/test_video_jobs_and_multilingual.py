"""Verification tests for async video analysis jobs, TTL pruning, and multilingual pipeline edge cases."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from src.config import SUPPORTED_LANGUAGES
from src.translation import MyMemoryTranslationAdapter, _split_utf8_chunks
from src.video_analysis import (
    CommentAnalysisResult,
    RetrievedComment,
    VideoCommentFetchResult,
    VideoMetadata,
    build_report,
)


def _make_fake_fetch_result(
    count: int,
    include_duplicates: bool = False,
    include_replies: bool = False,
    include_multilingual: bool = False,
) -> VideoCommentFetchResult:
    comments = []
    for i in range(count):
        is_reply = include_replies and (i % 5 == 4)
        cid = f"c_{i // 2}" if (include_duplicates and i % 10 == 9) else f"c_{i}"
        if include_multilingual and i % 7 == 3:
            text = "यह वीडियो बहुत अच्छा है"
        elif i % 4 == 0:
            text = "You are an idiot"
        else:
            text = "Great helpful video!"
        comments.append(
            RetrievedComment(
                comment_id=cid,
                author=f"user_{i}",
                text=text,
                is_reply=is_reply,
            )
        )
    return VideoCommentFetchResult(
        metadata=VideoMetadata(
            platform="youtube",
            video_id="dQw4w9WgXcQ",
            url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            title="Test Video",
            channel="Test Channel",
            retrieval_status="ok",
        ),
        comments=comments,
        total_retrieved=len(comments),
        retrieval_status="ok",
    )


class TestVideoAnalysisAsyncJobs:
    @pytest.mark.parametrize("comment_count", [10, 50, 100, 101, 500])
    def test_async_job_scales_for_comment_workloads(self, comment_count: int, monkeypatch):
        monkeypatch.setenv("YOUTUBE_API_KEY", "test-yt-key")
        api_main._VIDEO_JOBS.clear()
        fake_fetch = _make_fake_fetch_result(
            comment_count,
            include_duplicates=True,
            include_replies=True,
            include_multilingual=True,
        )

        def fake_ml_analyze(text: str, source_language: str | None = None, **_kwargs):
            if "यह वीडियो" in text:
                return {
                    "original_text": text,
                    "translated_text": "This video is very good",
                    "detected_language": "Hindi",
                    "detected_language_code": "hi",
                    "language_confidence": 0.99,
                    "translation_performed": True,
                    "translation_provider": "mymemory",
                    "translation_status": "translated",
                    "analyzed_text": "This video is very good",
                    "is_toxic": False,
                    "toxicity_score": 0.02,
                    "max_probability": 0.02,
                    "predicted_labels": [],
                    "probabilities": {
                        c: 0.02 for c in ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
                    },
                }
            is_tox = "idiot" in text.lower()
            return {
                "original_text": text,
                "translated_text": None,
                "detected_language": "English",
                "detected_language_code": "en",
                "language_confidence": 0.99,
                "translation_performed": False,
                "translation_provider": "none",
                "translation_status": "skipped_english",
                "analyzed_text": text,
                "is_toxic": is_tox,
                "toxicity_score": 0.91 if is_tox else 0.03,
                "max_probability": 0.91 if is_tox else 0.03,
                "predicted_labels": ["toxic", "insult"] if is_tox else [],
                "probabilities": {
                    "toxic": 0.91 if is_tox else 0.03,
                    "severe_toxic": 0.02,
                    "obscene": 0.04,
                    "threat": 0.01,
                    "insult": 0.85 if is_tox else 0.02,
                    "identity_hate": 0.01,
                },
            }

        from src.translation import TranslationResult
        client = TestClient(api_main.app)
        with patch("src.video_analysis.YouTubeCommentFetcher.fetch", return_value=fake_fetch), \
             patch("src.translation.translate_to_english", return_value=TranslationResult(
                 original_text="यह वीडियो बहुत अच्छा है",
                 translated_text="This video is very good",
                 source_language="hi",
                 target_language="en",
                 provider="mock",
                 performed=True,
             )):
            resp = client.post(
                "/analyze/video/jobs",
                json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "max_comments": min(comment_count, 500)},
            )
            assert resp.status_code == 200
            job_id = resp.json()["job_id"]

            final_data = None
            for _ in range(150):
                poll = client.get(f"/analyze/video/jobs/{job_id}")
                assert poll.status_code == 200
                data = poll.json()
                if data["status"] in ("completed", "failed"):
                    final_data = data
                    break
                time.sleep(0.02)

            assert final_data is not None
            assert final_data["status"] == "completed", f"Job failed: {final_data}"
            result = final_data["result"]
            assert result["total_retrieved"] == comment_count
            assert result["total_analyzed"] > 0
            assert result["replies_count"] > 0
            assert result["report_id"]

    def test_job_ttl_expiration_prunes_old_jobs(self):
        api_main._VIDEO_JOBS.clear()
        now = time.monotonic()
        api_main._VIDEO_JOBS["expired_job"] = {
            "job_id": "expired_job",
            "status": "completed",
            "result": None,
            "error": None,
            "expires_at": now - 10.0,
        }
        api_main._VIDEO_JOBS["active_job"] = {
            "job_id": "active_job",
            "status": "completed",
            "result": None,
            "error": None,
            "expires_at": now + 600.0,
        }
        client = TestClient(api_main.app)
        resp_expired = client.get("/analyze/video/jobs/expired_job")
        assert resp_expired.status_code == 404
        assert "expired_job" not in api_main._VIDEO_JOBS
        assert "active_job" in api_main._VIDEO_JOBS

    def test_job_failure_records_sanitized_error(self):
        api_main._VIDEO_JOBS.clear()
        client = TestClient(api_main.app)
        with patch("src.video_analysis.YouTubeCommentFetcher.fetch", side_effect=RuntimeError("upstream failure")):
            resp = client.post(
                "/analyze/video/jobs",
                json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "max_comments": 10},
            )
            assert resp.status_code == 200
            job_id = resp.json()["job_id"]
            final_data = None
            for _ in range(50):
                poll = client.get(f"/analyze/video/jobs/{job_id}")
                data = poll.json()
                if data["status"] in ("completed", "failed"):
                    final_data = data
                    break
                time.sleep(0.02)
            assert final_data is not None
            assert final_data["status"] == "failed"
            assert final_data["error"]

    def test_concurrent_job_submissions(self):
        from api.rate_limit import clear_rate_limit_state
        clear_rate_limit_state()
        api_main._VIDEO_JOBS.clear()
        fake_fetch = _make_fake_fetch_result(10)
        client = TestClient(api_main.app)

        def submit_one(_idx: int):
            return client.post(
                "/analyze/video/jobs",
                json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "max_comments": 10},
            )

        with patch("src.video_analysis.YouTubeCommentFetcher.fetch", return_value=fake_fetch), \
             patch("src.multilingual_pipeline.predict_multilingual_comment", return_value={
                 "original_text": "Great helpful video!",
                 "translated_text": None,
                 "detected_language": "English",
                 "detected_language_code": "en",
                 "language_confidence": 0.99,
                 "translation_performed": False,
                 "translation_provider": "none",
                 "translation_status": "skipped_english",
                 "analyzed_text": "Great helpful video!",
                 "is_toxic": False,
                 "toxicity_score": 0.02,
                 "max_probability": 0.02,
                 "predicted_labels": [],
                 "probabilities": {c: 0.02 for c in ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]},
             }):
            with ThreadPoolExecutor(max_workers=5) as pool:
                responses = list(pool.map(submit_one, range(5)))
            assert all(r.status_code == 200 for r in responses)
            job_ids = [r.json()["job_id"] for r in responses]
            assert len(set(job_ids)) == 5


class TestMultilingualCoverageAndChunking:
    def test_all_30_languages_configured(self):
        assert len(SUPPORTED_LANGUAGES) >= 30
        for code in ["en", "te", "hi", "ta", "kn", "ml", "bn", "mr", "ur", "es", "fr", "de", "ja", "ko", "zh", "ar"]:
            assert code in SUPPORTED_LANGUAGES

    def test_utf8_chunking_preserves_multibyte_indian_scripts(self):
        telugu_long = ("ఇది చాలా మంచి వీడియో కానీ కొందరు చెడు కామెంట్లు పెడుతున్నారు. " * 20).strip()
        chunks = _split_utf8_chunks(telugu_long, max_bytes=450)
        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.encode("utf-8")) <= 450
            chunk.encode("utf-8").decode("utf-8")

    def test_mymemory_de_and_optional_key_params(self):
        translator = MyMemoryTranslationAdapter(
            api_url="https://api.mymemory.translated.net/get",
            api_key="test-key-123",
            email="dev@example.com",
            timeout=5.0,
        )
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.reason = "OK"
        mock_resp.headers = {}
        mock_resp.json.return_value = {"responseStatus": 200, "responseData": {"translatedText": "Hello"}}
        with patch("requests.Session.get", return_value=mock_resp) as mock_get:
            res = translator._translate_chunk("नमस्ते", source_language="hi", target_language="en", deadline=time.monotonic() + 10.0)
            assert res == "Hello"
            called_url = mock_get.call_args[0][0]
            assert "de=dev%40example.com" in called_url
            assert "key=test-key-123" in called_url
            assert "langpair=hi%7Cen" in called_url

    def test_failed_translations_excluded_from_toxicity_percentage(self):
        meta = VideoMetadata(
            platform="youtube",
            video_id="dQw4w9WgXcQ",
            url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            title="Test",
            channel="Test",
            retrieval_status="ok",
        )
        fetch_res = VideoCommentFetchResult(
            metadata=meta,
            comments=[
                RetrievedComment(comment_id="1", author="a", text="good"),
                RetrievedComment(comment_id="2", author="b", text="bad"),
                RetrievedComment(comment_id="3", author="c", text="नमस्ते"),
            ],
            total_retrieved=3,
            retrieval_status="ok",
        )
        results = [
            CommentAnalysisResult(
                comment=fetch_res.comments[0],
                is_toxic=False,
                toxicity_score=0.02,
                categories={c: 0.02 for c in ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]},
                moderation_action="None",
                detected_language_code="en",
                status="classified",
            ),
            CommentAnalysisResult(
                comment=fetch_res.comments[1],
                is_toxic=True,
                toxicity_score=0.95,
                categories={c: 0.95 for c in ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]},
                moderation_action="Remove",
                detected_language_code="en",
                status="classified",
            ),
            CommentAnalysisResult(
                comment=fetch_res.comments[2],
                is_toxic=False,
                toxicity_score=0.0,
                categories={},
                moderation_action="Manual review",
                error="Translation failed",
                detected_language_code="hi",
                status="translation_failed",
            ),
        ]
        report = build_report(fetch_res, results)
        assert report.total_analyzed == 2
        assert report.toxic_count == 1
        assert report.non_toxic_count == 1
        assert report.toxicity_rate == 0.5
        assert report.translation_failures == 1


class TestInstagramFacebookLoginRouting:
    def test_eaa_token_uses_facebook_graph_and_resolves_ig_account(self):
        from src.video_analysis import InstagramCommentFetcher

        fetcher = InstagramCommentFetcher(access_token="EAATestToken123", api_version="v21.0")
        assert fetcher._is_fb_token is True
        assert fetcher._base_url == "https://graph.facebook.com/v21.0"

        with patch.object(
            fetcher,
            "_get",
            side_effect=[
                {"data": [{"id": "page_1", "instagram_business_account": {"id": "ig_999"}}]},
                {"data": [{"id": "media_1", "permalink": "https://www.instagram.com/p/ABC123/", "media_type": "IMAGE"}]},
                {"data": [{"id": "c1", "text": "Nice post", "like_count": 2}]},
            ],
        ):
            res = fetcher.fetch("ABC123", "https://www.instagram.com/p/ABC123/", max_comments=10)
            assert res.retrieval_status == "ok"
            assert res.total_retrieved == 1
            assert res.comments[0].text == "Nice post"
