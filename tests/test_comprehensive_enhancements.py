from __future__ import annotations

import io
import json
import time
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.rate_limit import clear_rate_limit_state
from src.config import LABELS, SUPPORTED_LANGUAGES
from src.language_detection import LANGUAGE_ALIASES
from src.pdf_report import build_video_analysis_pdf
from src.predict import predict_comment, predict_comments_batch
from src.translation import (
    MyMemoryTranslationAdapter,
    TranslationError,
    _split_utf8_chunks,
    clear_translation_cache,
    translate_to_english,
)
from src.video_analysis import (
    InstagramCommentFetcher,
    RetrievedComment,
    YouTubeCommentFetcher,
    analyze_comments,
    detect_platform,
)


def test_batch_prediction_matches_single_and_preserves_order():
    comments = [
        "Thank you for this clear and helpful explanation!",
        "You are a complete idiot and total garbage.",
        "The weather is mild today.",
    ]
    singles = [predict_comment(c) for c in comments]
    batched = predict_comments_batch(comments, batch_size=2)
    assert len(batched) == len(singles)
    for s, b in zip(singles, batched):
        assert list(b.keys()) == LABELS
        for lbl in LABELS:
            assert 0.0 <= b[lbl] <= 1.0
            assert abs(s[lbl] - b[lbl]) < 1e-4


def test_all_30_configured_languages_have_aliases():
    assert len(SUPPORTED_LANGUAGES) >= 30
    for code in SUPPORTED_LANGUAGES:
        assert code in LANGUAGE_ALIASES


def test_utf8_chunking_never_exceeds_500_bytes_or_splits_unicode():
    telugu_sentence = "నమస్కారం, ఇది చాలా మంచి సమాచారం మరియు ఉపయోగకరంగా ఉంది. "
    long_text = telugu_sentence * 12  # > 1800 UTF-8 bytes
    chunks = _split_utf8_chunks(long_text, max_bytes=450)
    assert len(chunks) > 1
    for ch in chunks:
        assert len(ch.encode("utf-8")) <= 450
        ch.encode("utf-8").decode("utf-8")  # valid UTF-8


def test_mymemory_sends_key_and_email_and_rejects_placeholders(monkeypatch):
    captured_urls: list[str] = []

    class FakeSessionResp:
        def __init__(self, payload: dict, status_code: int = 200):
            self._payload = payload
            self.status_code = status_code
            self.reason = "OK"
            self.headers = {}

        def json(self):
            return self._payload

    def fake_session_get(self, url, headers=None, timeout=20):
        captured_urls.append(url)
        return FakeSessionResp({"responseStatus": 200, "responseData": {"translatedText": "Hello friend"}})

    monkeypatch.setattr("requests.Session.get", fake_session_get)
    adapter = MyMemoryTranslationAdapter(api_key="real_key_123", email="dev@example.com")
    out = adapter.translate("नमस्ते दोस्त", source_language="hi", target_language="en")
    assert out == "Hello friend"
    assert "key=real_key_123" in captured_urls[0]
    assert "de=dev%40example.com" in captured_urls[0]

    captured_urls.clear()
    adapter_placeholder = MyMemoryTranslationAdapter(api_key="placeholder", email="not-an-email")
    adapter_placeholder.translate("नमस्ते", source_language="hi", target_language="en")
    assert "key=" not in captured_urls[0]
    assert "de=" not in captured_urls[0]


def test_mymemory_handles_json_403_and_http_403_without_retry(monkeypatch):
    calls = {"count": 0}

    class FakeSessionResp:
        def __init__(self, payload: dict, status_code: int = 200):
            self._payload = payload
            self.status_code = status_code
            self.reason = "Forbidden" if status_code == 403 else "OK"
            self.headers = {}

        def json(self):
            return self._payload

    def fake_json_403(self, url, headers=None, timeout=20):
        calls["count"] += 1
        return FakeSessionResp({"responseStatus": 403, "responseData": {"translatedText": ""}})

    monkeypatch.setattr("requests.Session.get", fake_json_403)
    adapter = MyMemoryTranslationAdapter()
    with pytest.raises(TranslationError, match="provider status 403"):
        adapter.translate("नमस्ते", source_language="hi", target_language="en")
    assert calls["count"] == 1  # Never retries 403

    calls["count"] = 0

    def fake_http_403(self, url, headers=None, timeout=20):
        calls["count"] += 1
        return FakeSessionResp({}, status_code=403)

    monkeypatch.setattr("requests.Session.get", fake_http_403)
    with pytest.raises(TranslationError, match="HTTP 403"):
        adapter.translate("नमस्ते", source_language="hi", target_language="en")
    assert calls["count"] == 1


def test_translation_ttl_cache_avoids_duplicate_requests(monkeypatch):
    clear_translation_cache()
    calls = {"count": 0}

    class FakeSessionResp:
        status_code = 200
        reason = "OK"
        headers = {}

        def json(self):
            return {"responseStatus": 200, "responseData": {"translatedText": "Hello"}}

    def fake_session_get(self, url, headers=None, timeout=20):
        calls["count"] += 1
        return FakeSessionResp()

    monkeypatch.setattr("requests.Session.get", fake_session_get)
    r1 = translate_to_english("नमस्ते", source_language="hi", provider_name="mymemory")
    r2 = translate_to_english("नमस्ते", source_language="hi", provider_name="mymemory")
    assert r1.translated_text == "Hello"
    assert r2.translated_text == "Hello"
    assert r2.provider_details["cache_hit"] is True
    assert calls["count"] == 1
    clear_translation_cache()


def test_strict_url_hostname_validation():
    assert detect_platform("https://evil.com/?youtube.com/watch?v=dQw4w9WgXcQ") == ("unsupported", None)
    assert detect_platform("https://m.youtube.com/watch?v=dQw4w9WgXcQ&feature=share") == ("youtube", "dQw4w9WgXcQ")
    assert detect_platform("https://www.instagram.com/reel/ABC123xyz/?igsh=1") == ("instagram", "ABC123xyz")


def test_youtube_replies_dedup_and_google_error_reasons(monkeypatch):
    fetcher = YouTubeCommentFetcher("fake-yt-key", include_replies=True)

    def fake_get(path, params):
        if path == "videos":
            return {"items": [{"snippet": {"title": "Test", "channelTitle": "Ch"}, "status": {"privacyStatus": "public"}}]}
        return {
            "items": [
                {
                    "snippet": {
                        "topLevelComment": {
                            "id": "c1",
                            "snippet": {"textOriginal": "Great video!", "authorDisplayName": "u1", "likeCount": 2},
                        }
                    },
                    "replies": {
                        "comments": [
                            {"id": "c1", "snippet": {"textOriginal": "Duplicate ID", "authorDisplayName": "u1"}},
                            {"id": "r1", "snippet": {"textOriginal": "Thanks!", "authorDisplayName": "u2", "likeCount": 1}},
                        ]
                    },
                }
            ]
        }

    monkeypatch.setattr(fetcher, "_get", fake_get)
    res = fetcher.fetch("dQw4w9WgXcQ", "https://youtu.be/dQw4w9WgXcQ", max_comments=10)
    assert res.total_retrieved == 2
    assert [c.comment_id for c in res.comments] == ["c1", "r1"]
    assert res.comments[1].is_reply is True


def test_video_multilingual_partial_failure_does_not_mark_non_toxic(monkeypatch):
    clear_translation_cache()
    comments = [
        RetrievedComment(comment_id="1", text="This is a very helpful tutorial!"),
        RetrievedComment(comment_id="2", text="नमस्ते"),
    ]

    def fake_translate(text, source_language=None, **kwargs):
        raise TranslationError("Provider quota exceeded")

    monkeypatch.setattr("src.translation.translate_to_english", fake_translate)
    results = analyze_comments(comments)
    assert results[0].status == "classified" and results[0].error is None
    assert results[1].status == "translation_failed"
    assert results[1].moderation_action == "translation_failed"
    assert results[1].error is not None


def test_instagram_authorized_media_and_error_states(monkeypatch):
    fetcher = InstagramCommentFetcher(access_token="valid-token")

    def fake_get(path_or_url, params=None):
        if path_or_url == "me/media":
            return {
                "data": [
                    {
                        "id": "1789001",
                        "caption": "My Reel",
                        "media_type": "VIDEO",
                        "permalink": "https://www.instagram.com/reel/REEL123/",
                    }
                ]
            }
        if path_or_url == "1789001/comments":
            return {
                "data": [
                    {
                        "id": "ig_c1",
                        "text": "Nice reel!",
                        "username": "fan1",
                        "like_count": 3,
                        "replies": {"data": [{"id": "ig_r1", "text": "Thank you!", "username": "creator"}]},
                    }
                ]
            }
        return {}

    monkeypatch.setattr(fetcher, "_get", fake_get)
    res = fetcher.fetch("REEL123", "https://www.instagram.com/reel/REEL123/", max_comments=10)
    assert res.retrieval_status == "ok"
    assert res.total_retrieved == 2
    assert res.comments[1].is_reply is True

    # Token expired error mapping
    def fake_expired(*args, **kwargs):
        raise RuntimeError("token_expired: OAuthException 190")

    monkeypatch.setattr(fetcher, "_get", fake_expired)
    expired_res = fetcher.fetch("REEL123", "https://www.instagram.com/reel/REEL123/")
    assert expired_res.retrieval_status == "token_expired"


def test_idempotency_key_and_async_video_job_endpoints(monkeypatch):
    monkeypatch.setenv("INSTAGRAM_ANALYSIS_ENABLED", "true")
    clear_rate_limit_state()
    client = TestClient(app)
    headers = {"X-Idempotency-Key": "idem-test-key-001"}
    r1 = client.post("/predict", json={"comment": "Thank you for sharing!"}, headers=headers)
    r2 = client.post("/predict", json={"comment": "Thank you for sharing!"}, headers=headers)
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["classified_at"] == r2.json()["classified_at"]

    job_resp = client.post("/analyze/video/jobs", json={"url": "https://www.instagram.com/reel/TEST123/", "max_comments": 10})
    assert job_resp.status_code == 200
    job_id = job_resp.json()["job_id"]
    for _ in range(20):
        poll = client.get(f"/analyze/video/jobs/{job_id}")
        assert poll.status_code == 200
        if poll.json()["status"] in {"completed", "failed"}:
            break
        time.sleep(0.1)
    assert poll.json()["status"] == "completed"
    assert poll.json()["result"]["retrieval_status"] == "api_not_available"


def test_pdf_report_handles_indian_unicode_scripts():
    payload = {
        "metadata": {"platform": "youtube", "video_id": "abc12345678", "url": "https://youtu.be/abc12345678", "title": "Test"},
        "retrieval_status": "ok",
        "total_retrieved": 1,
        "total_analyzed": 1,
        "total_failed": 0,
        "toxic_count": 1,
        "non_toxic_count": 0,
        "toxicity_rate": 1.0,
        "category_breakdown": {l: 0 for l in LABELS},
        "top_toxic_comments": [
            {
                "comment_id": "c1",
                "author": "user",
                "text": "तुम बहुत बेवकूफ हो | నువ్వు మూర్ఖుడివి",
                "is_toxic": True,
                "toxicity_score": 0.91,
                "categories": {l: (0.91 if l == "toxic" else 0.01) for l in LABELS},
                "moderation_action": "hide_and_flag",
            }
        ],
        "all_comments": [],
        "generated_at": "2026-12-17T00:00:00Z",
    }
    pdf_bytes = build_video_analysis_pdf(payload)
    assert pdf_bytes.startswith(b"%PDF")
