"""Comprehensive tests for CLASSiFY PDF report generation and API endpoint."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.pdf_report import build_video_analysis_pdf, get_video_report, store_video_report


def _sample_report(
    *,
    platform: str = "youtube",
    title: str | None = "Test Video Title",
    channel: str | None = "Test Channel",
    comments: list[dict] | None = None,
    retrieval_status: str = "ok",
    retrieval_error: str | None = None,
    total_failed: int = 0,
) -> dict:
    if comments is None:
        comments = [
            {
                "comment_id": "c1",
                "text": "You are a complete idiot and total garbage!",
                "author": "UserOne",
                "like_count": 3,
                "published_at": "2026-12-01T10:00:00Z",
                "is_toxic": True,
                "toxicity_score": 0.94,
                "categories": {
                    "toxic": 0.94,
                    "severe_toxic": 0.12,
                    "obscene": 0.65,
                    "threat": 0.02,
                    "insult": 0.91,
                    "identity_hate": 0.01,
                },
                "moderation_action": "hide_and_flag",
                "error": None,
            },
            {
                "comment_id": "c2",
                "text": "Great explanation, thank you!",
                "author": "UserTwo",
                "like_count": 10,
                "published_at": "2026-12-01T10:05:00Z",
                "is_toxic": False,
                "toxicity_score": 0.01,
                "categories": {
                    "toxic": 0.01,
                    "severe_toxic": 0.0,
                    "obscene": 0.0,
                    "threat": 0.0,
                    "insult": 0.0,
                    "identity_hate": 0.0,
                },
                "moderation_action": "allow",
                "error": None,
            },
        ]

    valid = [c for c in comments if not c.get("error")]
    toxic_cnt = sum(1 for c in valid if c.get("is_toxic"))
    non_toxic_cnt = len(valid) - toxic_cnt
    breakdown = {
        label: sum(1 for c in valid if float((c.get("categories") or {}).get(label, 0)) >= 0.5)
        for label in ("toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate")
    }
    return {
        "metadata": {
            "platform": platform,
            "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "video_id": "dQw4w9WgXcQ",
            "title": title,
            "channel": channel,
            "published_at": "2026-12-01T00:00:00Z",
            "retrieval_status": retrieval_status,
        },
        "retrieval_status": retrieval_status,
        "retrieval_error": retrieval_error,
        "total_retrieved": len(comments),
        "total_analyzed": len(valid),
        "total_failed": total_failed,
        "toxic_count": toxic_cnt,
        "non_toxic_count": non_toxic_cnt,
        "toxicity_rate": (toxic_cnt / len(valid)) if valid else 0.0,
        "category_breakdown": breakdown,
        "top_toxic_comments": [c for c in valid if c.get("is_toxic")][:10],
        "all_comments": comments,
        "generated_at": "2026-12-01T11:00:00+00:00",
    }


def test_pdf_youtube_with_toxic_comments():
    pdf = build_video_analysis_pdf(_sample_report())
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 2000


def test_pdf_youtube_no_flagged_comments():
    clean_comment = {
        "comment_id": "c_clean",
        "text": "Wonderful tutorial, very informative.",
        "author": "Viewer",
        "is_toxic": False,
        "toxicity_score": 0.01,
        "categories": {k: 0.01 for k in ("toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate")},
        "moderation_action": "allow",
        "error": None,
    }
    pdf = build_video_analysis_pdf(_sample_report(comments=[clean_comment]))
    assert pdf.startswith(b"%PDF-")


def test_pdf_instagram_analysis_report():
    pdf = build_video_analysis_pdf(
        _sample_report(
            platform="instagram",
            comments=[],
            retrieval_status="api_not_available",
            retrieval_error="Instagram comment retrieval requires an approved Meta Business App.",
        )
    )
    assert pdf.startswith(b"%PDF-")


def test_pdf_multiple_categories_long_unicode_and_xml_escaping():
    long_text = ("नमस्ते தமிழ் <script>alert('xss')</script> & toxic " * 25).strip()
    comment = {
        "comment_id": "c_multi",
        "text": long_text,
        "author": None,
        "is_toxic": True,
        "toxicity_score": 0.96,
        "categories": {
            "toxic": 0.96,
            "severe_toxic": 0.72,
            "obscene": 0.81,
            "threat": 0.63,
            "insult": 0.88,
            "identity_hate": 0.55,
        },
        "moderation_action": "hide_and_flag",
        "error": None,
    }
    pdf = build_video_analysis_pdf(
        _sample_report(title=None, channel=None, comments=[comment], total_failed=2)
    )
    assert pdf.startswith(b"%PDF-")


def test_pdf_large_multipage_dataset():
    many_comments = [
        {
            "comment_id": f"cid_{i}",
            "text": f"Flagged toxic comment number {i} with enough text to wrap across lines safely.",
            "author": f"User{i}",
            "is_toxic": True,
            "toxicity_score": 0.82,
            "categories": {
                "toxic": 0.82,
                "severe_toxic": 0.1,
                "obscene": 0.2,
                "threat": 0.0,
                "insult": 0.75,
                "identity_hate": 0.0,
            },
            "moderation_action": "hide_and_flag",
            "error": None,
        }
        for i in range(60)
    ]
    pdf = build_video_analysis_pdf(_sample_report(comments=many_comments))
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 5000


def test_pdf_rejects_invalid_payload():
    with pytest.raises(ValueError, match="Invalid video analysis report"):
        build_video_analysis_pdf({})


def test_pdf_endpoint_returns_404_for_unknown_report_id():
    from api.main import app

    with TestClient(app) as client:
        resp = client.post(
            "/reports/video-analysis/pdf",
            json={"report_id": "nonexistent-report-id-1234"},
        )
    assert resp.status_code == 404


def test_pdf_endpoint_end_to_end_after_video_analysis(monkeypatch):
    from api.main import app
    import src.video_analysis as va
    import src.predict as predict_mod

    fake_meta = va.VideoMetadata(
        platform="youtube",
        url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        video_id="dQw4w9WgXcQ",
        title="Mocked Video",
        channel="Mocked Channel",
        retrieval_status="ok",
    )
    fake_fetch = va.VideoCommentFetchResult(
        metadata=fake_meta,
        comments=[
            va.RetrievedComment(comment_id="1", text="You are an idiot!", author="Bob"),
            va.RetrievedComment(comment_id="2", text="Nice video!", author="Alice"),
        ],
        total_retrieved=2,
        retrieval_status="ok",
    )
    monkeypatch.setenv("YOUTUBE_API_KEY", "test-key")
    monkeypatch.setattr(va.YouTubeCommentFetcher, "fetch", lambda self, vid, url, max_comments=500: fake_fetch)
    monkeypatch.setattr(
        predict_mod,
        "predict_comment",
        lambda text: {
            "toxic": 0.91 if "idiot" in text.lower() else 0.02,
            "severe_toxic": 0.01,
            "obscene": 0.1,
            "threat": 0.0,
            "insult": 0.85 if "idiot" in text.lower() else 0.01,
            "identity_hate": 0.0,
        },
    )

    with TestClient(app) as client:
        analyze_resp = client.post(
            "/analyze/video",
            json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "max_comments": 10},
        )
        assert analyze_resp.status_code == 200
        report_id = analyze_resp.json()["report_id"]
        assert report_id

        pdf_resp = client.post(
            "/reports/video-analysis/pdf",
            json={"report_id": report_id},
        )
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"] == "application/pdf"
        assert "attachment;" in pdf_resp.headers.get("content-disposition", "")
        assert pdf_resp.content.startswith(b"%PDF-")
