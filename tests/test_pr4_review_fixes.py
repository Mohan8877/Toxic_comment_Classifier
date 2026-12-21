"""Regression tests for PR #4 review fixes:
1. Status-aware classification display (is_toxic/toxicity_score None for failed/skipped)
2. PDF & frontend statistics consistency
3. Idempotency request fingerprinting, 409 conflict, and concurrent dedup
4. Background video job non-eviction of active jobs and capacity exhaustion
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from api.rate_limit import clear_rate_limit_state
from database.models import CommentPrediction
from database.session import SessionLocal
from src.pdf_report import _flagged_comments, _is_classified_comment
from src.video_analysis import RetrievedComment, analyze_comments


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch):
    monkeypatch.setattr("api.dependencies.API_KEY", None)
    clear_rate_limit_state()
    with api_main._IDEMPOTENCY_LOCK:
        api_main._IDEMPOTENCY_CACHE.clear()
        api_main._IDEMPOTENCY_INFLIGHT.clear()
    with api_main._VIDEO_JOBS_LOCK:
        api_main._VIDEO_JOBS.clear()


class TestStatusAwareClassificationDisplay:
    def test_failed_and_skipped_comments_never_mark_non_toxic_or_zero_score(self):
        comments = [
            RetrievedComment(comment_id="c1", text="Great video!"),
            RetrievedComment(comment_id="c2", text="🔥🔥🔥"),
            RetrievedComment(comment_id="c3", text="नमस्ते दोस्त"),
        ]
        with patch("src.translation.translate_to_english", side_effect=RuntimeError("provider down")), \
             patch("src.predict.predict_comments_batch", return_value=[{
                 "toxic": 0.02, "severe_toxic": 0.01, "obscene": 0.01,
                 "threat": 0.01, "insult": 0.01, "identity_hate": 0.01,
             }]):
            results = analyze_comments(comments)

        assert results[0].status == "classified"
        assert results[0].is_toxic is False
        assert results[0].toxicity_score == pytest.approx(0.02)

        assert results[1].status == "skipped"
        assert results[1].is_toxic is None
        assert results[1].toxicity_score is None

        assert results[2].status == "translation_failed"
        assert results[2].is_toxic is None
        assert results[2].toxicity_score is None

    def test_pdf_helpers_exclude_unclassified_comments(self):
        all_comments = [
            {"comment_id": "1", "status": "classified", "is_toxic": True, "toxicity_score": 0.9, "moderation_action": "hide_and_flag", "error": None},
            {"comment_id": "2", "status": "skipped", "is_toxic": None, "toxicity_score": None, "moderation_action": "skip", "error": "Emoji-only"},
            {"comment_id": "3", "status": "translation_failed", "is_toxic": None, "toxicity_score": None, "moderation_action": "translation_failed", "error": "429"},
        ]
        classified = [c for c in all_comments if _is_classified_comment(c)]
        assert len(classified) == 1
        assert classified[0]["comment_id"] == "1"
        flagged = _flagged_comments(all_comments)
        assert len(flagged) == 1
        assert flagged[0]["comment_id"] == "1"


class TestIdempotencyFingerprintAndConcurrency:
    def test_same_key_with_different_payload_returns_409(self):
        client = TestClient(api_main.app)
        headers = {"X-Idempotency-Key": "idem-conflict-001"}
        r1 = client.post("/predict", json={"comment": "Thank you very much!"}, headers=headers)
        assert r1.status_code == 200

        r2 = client.post("/predict", json={"comment": "Different comment text!"}, headers=headers)
        assert r2.status_code == 409

    def test_multilingual_same_key_with_different_language_returns_409(self):
        client = TestClient(api_main.app)
        headers = {"X-Idempotency-Key": "idem-multi-conflict-001"}
        r1 = client.post("/predict/multilingual", json={"comment": "Hello friend", "language": "en"}, headers=headers)
        assert r1.status_code == 200

        r2 = client.post("/predict/multilingual", json={"comment": "Hello friend", "language": "es"}, headers=headers)
        assert r2.status_code == 409

    def test_concurrent_identical_submissions_create_single_db_record(self):
        db = SessionLocal()
        try:
            before = db.query(CommentPrediction).filter(CommentPrediction.comment_text == "Concurrent dedup probe 99123").count()
        finally:
            db.close()

        client = TestClient(api_main.app)
        client.get("/health")
        headers = {"X-Idempotency-Key": "idem-concurrent-99123"}

        def send_req(_):
            return client.post("/predict", json={"comment": "Concurrent dedup probe 99123"}, headers=headers)

        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(pool.map(send_req, range(4)))

        assert all(r.status_code == 200 for r in responses)
        timestamps = {r.json()["classified_at"] for r in responses}
        assert len(timestamps) == 1

        db = SessionLocal()
        try:
            after = db.query(CommentPrediction).filter(CommentPrediction.comment_text == "Concurrent dedup probe 99123").count()
        finally:
            db.close()
        assert after - before == 1


class TestBackgroundVideoJobLifecycle:
    def test_running_and_pending_jobs_survive_expiration_pruning(self):
        now = time.monotonic()
        api_main._VIDEO_JOBS["running_old"] = {
            "job_id": "running_old",
            "status": "running",
            "result": None,
            "error": None,
            "expires_at": now - 100.0,
        }
        api_main._VIDEO_JOBS["pending_old"] = {
            "job_id": "pending_old",
            "status": "pending",
            "result": None,
            "error": None,
            "expires_at": now - 100.0,
        }
        api_main._VIDEO_JOBS["completed_old"] = {
            "job_id": "completed_old",
            "status": "completed",
            "result": None,
            "error": None,
            "expires_at": now - 10.0,
        }
        api_main._prune_expired_video_jobs(now)
        assert "running_old" in api_main._VIDEO_JOBS
        assert "pending_old" in api_main._VIDEO_JOBS
        assert "completed_old" not in api_main._VIDEO_JOBS

    def test_capacity_exhaustion_returns_503_with_retry_after(self, monkeypatch):
        monkeypatch.setenv("YOUTUBE_API_KEY", "test-key")
        now = time.monotonic()
        for i in range(api_main._VIDEO_JOB_MAX_ACTIVE):
            api_main._VIDEO_JOBS[f"active_{i}"] = {
                "job_id": f"active_{i}",
                "status": "running" if i % 2 == 0 else "pending",
                "result": None,
                "error": None,
                "expires_at": now + 600.0,
            }

        client = TestClient(api_main.app)
        resp = client.post(
            "/analyze/video/jobs",
            json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "max_comments": 10},
        )
        assert resp.status_code == 503
        assert resp.headers.get("retry-after") == "5"
        assert "busy" in resp.json()["detail"].lower()
