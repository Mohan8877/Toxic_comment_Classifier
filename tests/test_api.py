import pytest
from fastapi.testclient import TestClient
from api.main import app
from src.translation import TranslationError

TEST_CATEGORIES = {
    "toxic": 0.7,
    "severe_toxic": 0.1,
    "obscene": 0.2,
    "threat": 0.05,
    "insult": 0.6,
    "identity_hate": 0.0,
}


@pytest.fixture
def client(monkeypatch):
    import api.dependencies as api_dependencies
    import api.main as api_main
    import src.multilingual_pipeline as multilingual_pipeline

    monkeypatch.setattr(api_main, "load_model", lambda: object())
    monkeypatch.setattr(api_main, "load_tokenizer", lambda: object())
    monkeypatch.setattr(api_main, "predict_comment", lambda comment: dict(TEST_CATEGORIES))
    monkeypatch.setattr(multilingual_pipeline, "predict_comment", lambda comment: dict(TEST_CATEGORIES))
    monkeypatch.setattr(api_dependencies, "API_KEY", None)
    monkeypatch.setenv("TRANSLATION_PROVIDER", "mock")
    with TestClient(app) as test_client:
        yield test_client


def test_predict_endpoint(client):
    r = client.post('/predict', json={'comment': 'You are a great person'})
    assert r.status_code == 200
    data = r.json()
    assert 'is_toxic' in data
    assert 'categories' in data


def test_single_comment_endpoint_with_local_model(client, monkeypatch):
    import api.main as api_main
    from src.predict import predict_comment as real_predict_comment

    monkeypatch.setattr(api_main, "predict_comment", real_predict_comment)
    response = client.post('/predict', json={'comment': 'This is a respectful comment.'})
    assert response.status_code == 200
    data = response.json()
    assert set(data['categories']) == set(TEST_CATEGORIES)
    assert data['classified_at']


@pytest.mark.parametrize(
    ("comment", "language", "translated"),
    [
        ("नमस्ते", "hi", "Hello"),
        ("నేను మీకు మంచి మాటలు చెప్పాలి", "te", "I should tell you good words"),
        ("நான் மிகவும் மகிழ்ச்சியாக இருக்கிறேன்", "ta", "I am very happy"),
    ],
)
def test_multilingual_pipeline_with_local_model(client, monkeypatch, comment, language, translated):
    import src.multilingual_pipeline as multilingual_pipeline
    from src.predict import predict_comment as real_predict_comment

    monkeypatch.setenv("TRANSLATION_PROVIDER", "mock")
    monkeypatch.setattr(multilingual_pipeline, "predict_comment", real_predict_comment)
    response = client.post('/predict/multilingual', json={'comment': comment, 'language': language})
    assert response.status_code == 200
    data = response.json()
    assert data['original_comment'] == comment
    assert data['translated_comment'] == translated
    assert data['translation_status'] == 'translated'
    assert data['processing_language'] == 'en'
    assert len(data['categories']) == 6

def test_multilingual_predict_endpoint_accepts_non_english_comment(client):
    r = client.post('/predict/multilingual', json={'comment': 'नमस्ते', 'language': 'hi'})
    assert r.status_code == 200
    data = r.json()
    assert data['detected_language_code'] == 'hi'
    assert data['translation_performed'] is True
    assert 'categories' in data
    assert 'toxicity_score' in data


def test_multilingual_predict_legacy_alias_still_works(client):
    r = client.post('/predict-multilingual', json={'comment': 'This is a respectful comment.'})
    assert r.status_code == 200
    data = r.json()
    assert data['detected_language_code'] == 'en'
    assert data['translation_performed'] is False


def test_multilingual_predict_rejects_unsupported_language_hint(client):
    r = client.post('/predict/multilingual', json={'comment': 'नमस्ते', 'language': 'klingon'})
    assert r.status_code == 400
    assert 'Unsupported source language hint' in r.json()['detail']


def test_analytics_returns_database_aggregates(client):
    r = client.get('/analytics')
    assert r.status_code == 200
    data = r.json()
    assert data['total_comments'] >= 0
    assert data['toxic_comments'] + data['non_toxic_comments'] == data['total_comments']
    assert set(data['category_distribution']) == {
        'toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate'
    }


def test_declared_oversized_body_is_rejected(client):
    response = client.post('/predict', content=b'a' * 65537, headers={
        'Content-Type': 'application/json',
    })
    assert response.status_code == 413


def test_validation_error_does_not_echo_comment(client):
    submitted = "private-" + ("x" * 5000)
    response = client.post('/predict', json={'comment': submitted})
    assert response.status_code == 422
    assert submitted not in response.text


def test_prediction_response_discloses_persistence_failure(client, monkeypatch):
    import api.main as api_main

    def fail_persist(*args, **kwargs):
        raise RuntimeError("database failure")

    monkeypatch.setattr(api_main, "create_prediction_record", fail_persist)
    response = client.post('/predict', json={'comment': 'A respectful message.'})
    assert response.status_code == 200
    assert response.json()['persistence_status'] == 'not_saved'


def test_model_unavailable_is_a_service_error_without_filesystem_details(client, monkeypatch):
    import api.main as api_main
    from src.predict import ModelUnavailableError

    def fail_model(comment):
        raise ModelUnavailableError("/private/model/path")

    monkeypatch.setattr(api_main, "predict_comment", fail_model)
    response = client.post('/predict', json={'comment': 'A respectful message.'})
    assert response.status_code == 503
    assert "/private/model/path" not in response.text


def test_api_key_is_enforced_when_configured(client, monkeypatch):
    import api.dependencies as api_dependencies

    monkeypatch.setattr(api_dependencies, "API_KEY", "test-only-key")
    unauthorized = client.post('/predict', json={'comment': 'A respectful message.'})
    authorized = client.post(
        '/predict',
        json={'comment': 'A respectful message.'},
        headers={'X-API-Key': 'test-only-key'},
    )
    assert unauthorized.status_code == 401
    assert authorized.status_code == 200
    assert 'test-only-key' not in unauthorized.text


@pytest.mark.parametrize(("probability", "is_toxic"), [(0.4999, False), (0.5, True)])
def test_api_overall_decision_uses_existing_half_threshold(client, monkeypatch, probability, is_toxic):
    import api.main as api_main

    scores = {label: 0.0 for label in TEST_CATEGORIES}
    scores["toxic"] = probability
    monkeypatch.setattr(api_main, "predict_comment", lambda comment: scores)
    response = client.post('/predict', json={'comment': 'Threshold verification comment.'})
    assert response.status_code == 200
    assert response.json()['toxicity_score'] == probability
    assert response.json()['is_toxic'] is is_toxic


def test_orm_persists_sql_injection_text_as_data(client):
    attack_text = "'; DROP TABLE comments; --"
    response = client.post('/predict', json={'comment': attack_text})
    assert response.status_code == 200
    history = client.get('/analytics').json()['recent_activity']
    assert any(record['comment_text'] == attack_text for record in history)


def test_cors_configuration_is_local_and_non_credentialed():
    from fastapi.middleware.cors import CORSMiddleware

    cors = next(middleware for middleware in app.user_middleware if middleware.cls is CORSMiddleware)
    assert cors.kwargs['allow_credentials'] is False
    assert cors.kwargs['allow_methods'] == ['GET', 'POST', 'OPTIONS']
    assert '*' not in cors.kwargs['allow_origins']


def test_translation_failure_never_returns_classification(client, monkeypatch):
    def fail_translation(*args, **kwargs):
        raise TranslationError('provider offline')

    monkeypatch.setattr('api.main.predict_multilingual_comment', fail_translation)
    r = client.post('/predict/multilingual', json={'comment': 'नमस्ते', 'language': 'hi'})
    assert r.status_code == 503
    assert 'no classification' in r.json()['detail']
