from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_predict_endpoint():
    r = client.post('/predict', json={'comment': 'You are a great person'})
    assert r.status_code == 200
    data = r.json()
    assert 'is_toxic' in data
    assert 'categories' in data

def test_multilingual_predict_endpoint_accepts_non_english_comment():
    r = client.post('/predict/multilingual', json={'comment': 'नमस्ते', 'language': 'hi'})
    assert r.status_code == 200
    data = r.json()
    assert data['detected_language_code'] == 'hi'
    assert data['translation_performed'] is True
    assert 'categories' in data
    assert 'toxicity_score' in data


def test_multilingual_predict_legacy_alias_still_works():
    r = client.post('/predict-multilingual', json={'comment': 'This is a respectful comment.'})
    assert r.status_code == 200
    data = r.json()
    assert data['detected_language_code'] == 'en'
    assert data['translation_performed'] is False


def test_multilingual_predict_rejects_unsupported_language_hint():
    r = client.post('/predict/multilingual', json={'comment': 'नमस्ते', 'language': 'german'})
    assert r.status_code == 400
    assert 'Unsupported source language hint' in r.json()['detail']
