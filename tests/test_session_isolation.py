from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

import api.main as api_main
from database.migrations import run_migrations
from database.models import CommentPrediction
from database.session import Base
from src.pdf_report import store_video_report


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    db_path = tmp_path / "session_isolation_test.db"
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    run_migrations(engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    api_main._VIDEO_JOBS.clear()
    api_main.app.dependency_overrides[api_main.require_api_key] = lambda: None
    api_main.app.dependency_overrides[api_main.enforce_prediction_rate_limit] = lambda: None
    api_main.app.dependency_overrides[api_main.get_db] = override_get_db
    try:
        yield TestingSessionLocal
    finally:
        api_main._VIDEO_JOBS.clear()
        api_main.app.dependency_overrides.clear()


def test_session_cookie_attributes_http_and_https(isolated_db):
    client = TestClient(api_main.app)
    resp_http = client.get("/health")
    assert resp_http.status_code == 200
    set_cookie_http = resp_http.headers.get("set-cookie", "")
    assert "classify_session=" in set_cookie_http
    assert "HttpOnly" in set_cookie_http
    assert "SameSite=lax" in set_cookie_http or "SameSite=Lax" in set_cookie_http
    assert "; Secure" not in set_cookie_http

    client_https = TestClient(api_main.app)
    resp_https = client_https.get("/health", headers={"X-Forwarded-Proto": "https"})
    assert resp_https.status_code == 200
    set_cookie_https = resp_https.headers.get("set-cookie", "")
    assert "classify_session=" in set_cookie_https
    assert "HttpOnly" in set_cookie_https
    assert "Secure" in set_cookie_https


def test_malformed_session_cookie_is_replaced(isolated_db):
    client = TestClient(api_main.app)
    resp = client.get("/analytics", headers={"Cookie": "classify_session=short-bad-id"})
    assert resp.status_code == 200
    set_cookie = resp.headers.get("set-cookie", "")
    assert "classify_session=" in set_cookie
    issued = client.cookies.get("classify_session")
    assert issued is not None
    assert issued != "short-bad-id"
    assert len(issued) >= 32


def test_analytics_and_legacy_null_records_are_isolated(isolated_db, monkeypatch):
    # Insert a legacy record with session_id=None
    db = isolated_db()
    legacy = CommentPrediction(
        comment_text="legacy historical comment",
        toxicity_score=0.91,
        categories={"toxic": 0.91, "severe_toxic": 0.1, "obscene": 0.1, "threat": 0.0, "insult": 0.2, "identity_hate": 0.0},
        moderation_status="hide_and_flag",
        session_id=None,
    )
    db.add(legacy)
    db.commit()
    db.close()

    monkeypatch.setattr(
        api_main,
        "predict_comment",
        lambda text: {"toxic": 0.85, "severe_toxic": 0.05, "obscene": 0.05, "threat": 0.0, "insult": 0.1, "identity_hate": 0.0},
    )

    client_a = TestClient(api_main.app)
    client_b = TestClient(api_main.app)

    r_a = client_a.post("/predict", json={"comment": "Session A toxic comment"})
    assert r_a.status_code == 200

    r_b = client_b.post("/predict", json={"comment": "Session B comment"})
    assert r_b.status_code == 200

    # Session A sees only its own record, not Session B's and not legacy NULL
    analytics_a = client_a.get("/analytics").json()
    assert analytics_a["total_comments"] == 1
    assert len(analytics_a["recent_activity"]) == 1
    assert analytics_a["recent_activity"][0]["comment_text"] == "Session A toxic comment"

    # Session B sees only its own record
    analytics_b = client_b.get("/analytics").json()
    assert analytics_b["total_comments"] == 1
    assert len(analytics_b["recent_activity"]) == 1
    assert analytics_b["recent_activity"][0]["comment_text"] == "Session B comment"

    # Fresh Session C sees 0 records (legacy NULL row is hidden)
    client_c = TestClient(api_main.app)
    analytics_c = client_c.get("/analytics").json()
    assert analytics_c["total_comments"] == 0
    assert analytics_c["recent_activity"] == []


def test_video_job_and_pdf_report_ownership(isolated_db, monkeypatch):
    client_a = TestClient(api_main.app)
    client_b = TestClient(api_main.app)

    # Establish sessions
    client_a.get("/health")
    client_b.get("/health")
    sess_a = client_a.cookies.get("classify_session")
    assert sess_a

    # Prevent background thread from actually hitting YouTube
    monkeypatch.setattr(api_main._VIDEO_JOB_EXECUTOR, "submit", lambda *args, **kwargs: None)
    job_resp = client_a.post(
        "/analyze/video/jobs",
        json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "max_comments": 25},
    )
    assert job_resp.status_code == 200
    job_id = job_resp.json()["job_id"]

    # Session A can poll its own job; Session B gets 404
    assert client_a.get(f"/analyze/video/jobs/{job_id}").status_code == 200
    assert client_b.get(f"/analyze/video/jobs/{job_id}").status_code == 404

    # Store a validated report owned by Session A
    report_id = store_video_report(
        {
            "metadata": {"platform": "youtube", "video_id": "dQw4w9WgXcQ", "title": "Test", "channel": "Test"},
            "retrieval_status": "ok",
            "total_retrieved": 1,
            "total_analyzed": 1,
            "total_failed": 0,
            "toxic_count": 0,
            "non_toxic_count": 1,
            "toxicity_rate": 0.0,
            "category_breakdown": {"toxic": 0, "severe_toxic": 0, "obscene": 0, "threat": 0, "insult": 0, "identity_hate": 0},
            "top_toxic_comments": [],
            "all_comments": [],
            "generated_at": "2026-12-21T00:00:00Z",
        },
        session_id=sess_a,
    )

    # Session B cannot download Session A's PDF report
    pdf_b = client_b.post("/reports/video-analysis/pdf", json={"report_id": report_id})
    assert pdf_b.status_code == 404

    # Session A can download its own PDF report
    pdf_a = client_a.post("/reports/video-analysis/pdf", json={"report_id": report_id})
    assert pdf_a.status_code == 200
    assert pdf_a.headers.get("content-type") == "application/pdf"


def test_idempotency_cache_is_scoped_per_session(isolated_db, monkeypatch):
    monkeypatch.setattr(
        api_main,
        "predict_comment",
        lambda text: {"toxic": 0.1 if "nice" in text else 0.9, "severe_toxic": 0.0, "obscene": 0.0, "threat": 0.0, "insult": 0.0, "identity_hate": 0.0},
    )

    client_a = TestClient(api_main.app)
    client_b = TestClient(api_main.app)

    r_a = client_a.post(
        "/predict",
        json={"comment": "nice day"},
        headers={"X-Idempotency-Key": "shared-client-key"},
    )
    r_b = client_b.post(
        "/predict",
        json={"comment": "bad day"},
        headers={"X-Idempotency-Key": "shared-client-key"},
    )
    assert r_a.status_code == 200
    assert r_b.status_code == 200
    assert r_a.json()["is_toxic"] is False
    assert r_b.json()["is_toxic"] is True


def test_backward_compatible_migration_preserves_existing_rows(tmp_path):
    legacy_db = tmp_path / "legacy_v2.db"
    engine = create_engine(f"sqlite:///{legacy_db}")
    with engine.begin() as conn:
        conn.exec_driver_sql(
            """
            CREATE TABLE comments (
                id INTEGER PRIMARY KEY,
                comment_text VARCHAR NOT NULL,
                toxicity_score FLOAT NOT NULL,
                categories JSON NOT NULL,
                moderation_status VARCHAR,
                created_at DATETIME
            )
            """
        )
        conn.exec_driver_sql(
            """
            INSERT INTO comments (id, comment_text, toxicity_score, categories, moderation_status)
            VALUES (1, 'existing row', 0.25, '{"toxic": 0.25}', 'allow')
            """
        )

    run_migrations(engine)
    # Re-running must be idempotent
    run_migrations(engine)

    with engine.begin() as conn:
        cols = {c["name"] for c in inspect(conn).get_columns("comments")}
        assert "session_id" in cols
        indexes = {idx["name"] for idx in inspect(conn).get_indexes("comments")}
        assert "ix_comments_session_id" in indexes
        row = conn.execute(text("SELECT comment_text, session_id FROM comments WHERE id = 1")).one()
        assert row[0] == "existing row"
        assert row[1] is None
        versions = {r[0] for r in conn.execute(text("SELECT version FROM schema_migrations")).all()}
        assert {1, 2}.issubset(versions)
