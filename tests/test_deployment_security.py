from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app
from api.rate_limit import clear_rate_limit_state


def test_all_expected_routes_registered():
    paths = {route.path for route in app.routes}
    expected = {
        "/",
        "/health",
        "/health/translations",
        "/predict",
        "/predict/multilingual",
        "/predict-multilingual",
        "/analytics",
        "/analyze/video",
        "/reports/video-analysis/pdf",
    }
    assert expected.issubset(paths)


def test_content_length_limit_and_malformed_header():
    client = TestClient(app)
    resp_large = client.post(
        "/predict",
        content=b"{}",
        headers={"Content-Type": "application/json", "Content-Length": "70000"},
    )
    assert resp_large.status_code == 413

    resp_bad = client.post(
        "/predict",
        content=b"{}",
        headers={"Content-Type": "application/json", "Content-Length": "-5"},
    )
    assert resp_bad.status_code == 400


def test_api_key_enforcement_when_configured():
    client = TestClient(app)
    with patch("api.dependencies.API_KEY", "test-secret-key"):
        unauth = client.get("/analytics")
        assert unauth.status_code == 401

        wrong = client.get("/analytics", headers={"X-API-Key": "wrong"})
        assert wrong.status_code == 401

        ok = client.get("/analytics", headers={"X-API-Key": "test-secret-key"})
        assert ok.status_code == 200


def test_rate_limit_enforced_with_retry_after():
    clear_rate_limit_state()
    client = TestClient(app)
    with patch("api.rate_limit.PREDICTION_RATE_LIMIT", 2), patch(
        "src.predict.predict_comment",
        return_value={
            "toxic": 0.01,
            "severe_toxic": 0.0,
            "obscene": 0.0,
            "threat": 0.0,
            "insult": 0.0,
            "identity_hate": 0.0,
        },
    ):
        r1 = client.post("/predict", json={"comment": "hello"})
        r2 = client.post("/predict", json={"comment": "hello again"})
        r3 = client.post("/predict", json={"comment": "one too many"})
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r3.status_code == 429
        assert "Retry-After" in r3.headers
    clear_rate_limit_state()


def test_pdf_report_unknown_id_returns_404():
    clear_rate_limit_state()
    client = TestClient(app)
    resp = client.post("/reports/video-analysis/pdf", json={"report_id": "nonexistent_report_123"})
    assert resp.status_code == 404


def test_env_example_has_no_populated_secrets():
    env_example = Path(__file__).resolve().parents[1] / ".env.example"
    text = env_example.read_text(encoding="utf-8")
    for key in ("API_KEY=", "YOUTUBE_API_KEY=", "TRANSLATION_API_KEY=", "MYMEMORY_API_KEY="):
        for line in text.splitlines():
            if line.startswith(key):
                assert line == key, f"Secret placeholder must be blank in .env.example: {line}"
