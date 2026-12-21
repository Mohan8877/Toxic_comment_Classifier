"""Tests for the isolated CLASSiFY v3.0 multilingual service and backend integration."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests
from fastapi.testclient import TestClient
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaForSequenceClassification

from api.main import app
from services.multilingual.inference import reset_service_predictor
from services.multilingual.main import app as service_app
from src.v3.config import LABELS


def _create_tiny_local_xlmr_dir(target_dir: Path) -> Path:
    import json

    target_dir.mkdir(parents=True, exist_ok=True)
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "hello": 4, "world": 5, "మీ": 6, "వీడియో": 7, "బాగుంది": 8, "🔥": 9}
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tok_backend, bos_token="<s>", pad_token="<pad>", eos_token="</s>", unk_token="<unk>")
    tok.save_pretrained(target_dir)
    cfg = XLMRobertaConfig(
        vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
        num_labels=len(LABELS), problem_type="multi_label_classification",
        id2label={i: lbl for i, lbl in enumerate(LABELS)}, label2id={lbl: i for i, lbl in enumerate(LABELS)},
    )
    XLMRobertaForSequenceClassification(cfg).save_pretrained(target_dir)
    (target_dir / "calibrated_thresholds.json").write_text(json.dumps({lbl: 0.75 for lbl in LABELS}), encoding="utf-8")
    return target_dir


@pytest.fixture(autouse=True)
def _reset_svc_singleton():
    reset_service_predictor()
    yield
    reset_service_predictor()


def test_multilingual_service_health_ready_predict_batch_and_auth(tmp_path, monkeypatch):
    model_dir = _create_tiny_local_xlmr_dir(tmp_path / "svc_xlmr")
    monkeypatch.setenv("V3_MODEL_PATH", str(model_dir))
    monkeypatch.setenv("MULTILINGUAL_SERVICE_API_KEY", "secret-svc-key")

    with TestClient(service_app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        r = client.get("/ready")
        assert r.status_code == 200
        assert r.json()["ready"] is True

        # Missing or invalid service key -> 401
        unauth = client.post("/predict", json={"comment": "hello world"})
        assert unauth.status_code == 401
        bad_auth = client.post("/predict", json={"comment": "hello world"}, headers={"X-Service-Key": "wrong"})
        assert bad_auth.status_code == 401

        # Valid service key -> 200
        ok_single = client.post(
            "/predict",
            json={"comment": "మీ వీడియో బాగుంది 🔥", "language": "te"},
            headers={"X-Service-Key": "secret-svc-key"},
        )
        assert ok_single.status_code == 200
        body = ok_single.json()
        assert body["classification_status"] == "classified"
        assert set(body["probabilities"].keys()) == set(LABELS)
        assert body["decision_policy"] == "toxic_head"

        # Batch inference
        ok_batch = client.post(
            "/predict/batch",
            json={"comments": ["hello world", "మీ వీడియో బాగుంది"], "languages": ["en", "te"]},
            headers={"X-Service-Key": "secret-svc-key"},
        )
        assert ok_batch.status_code == 200
        assert ok_batch.json()["count"] == 2

        # Concurrent requests
        def _call_one(_i: int):
            return client.post(
                "/predict",
                json={"comment": "hello world"},
                headers={"X-Service-Key": "secret-svc-key"},
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            resps = list(pool.map(_call_one, range(6)))
        assert all(resp.status_code == 200 for resp in resps)


def test_multilingual_service_handles_missing_model_and_empty_validation(tmp_path, monkeypatch):
    monkeypatch.setenv("V3_MODEL_PATH", str(tmp_path / "missing_dir"))
    monkeypatch.delenv("MULTILINGUAL_SERVICE_API_KEY", raising=False)

    with TestClient(service_app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "degraded"

        r = client.get("/ready")
        assert r.status_code == 503

        p = client.post("/predict", json={"comment": "hello"})
        assert p.status_code == 503

        empty = client.post("/predict", json={"comment": ""})
        assert empty.status_code == 422


def test_backend_service_mode_routing_503_and_isolation(tmp_path, monkeypatch):
    model_dir = _create_tiny_local_xlmr_dir(tmp_path / "svc_backend_test")
    monkeypatch.setenv("V3_MODEL_PATH", str(model_dir))
    monkeypatch.setenv("V3_MULTILINGUAL_MODEL_ENABLED", "true")
    monkeypatch.setenv("V3_MULTILINGUAL_MODE", "service")
    monkeypatch.setenv("V3_MULTILINGUAL_SERVICE_URL", "http://multilingual-svc:8001")
    monkeypatch.setenv("V3_MULTILINGUAL_SERVICE_API_KEY", "svc-key-123")
    monkeypatch.setenv("API_KEY", "")

    svc_client = TestClient(service_app)
    monkeypatch.setenv("MULTILINGUAL_SERVICE_API_KEY", "svc-key-123")

    def fake_requests_get(url, headers=None, timeout=5.0):
        assert url == "http://multilingual-svc:8001/health"
        r = svc_client.get("/health", headers=headers or {})
        m = MagicMock()
        m.status_code = r.status_code
        m.json.return_value = r.json()
        return m

    def fake_requests_post(url, json=None, headers=None, timeout=30.0):
        assert url == "http://multilingual-svc:8001/predict"
        r = svc_client.post("/predict", json=json, headers=headers or {})
        m = MagicMock()
        m.status_code = r.status_code
        m.json.return_value = r.json()
        return m

    with (
        patch("src.v3.router.requests.get", side_effect=fake_requests_get),
        patch("src.v3.router.requests.post", side_effect=fake_requests_post),
        patch("src.translation.translate_to_english", side_effect=AssertionError("Must not call translation API!")),
    ):
        with TestClient(app) as client:
            ht = client.get("/health/translations")
            assert ht.status_code == 200
            assert ht.json()["status"] == "ready"
            assert ht.json()["provider"] == "CLASSiFY XLM-RoBERTa"
            assert ht.json()["v3_enabled"] is True

            resp = client.post("/predict/multilingual", json={"comment": "మీ వీడియో బాగుంది 🔥", "language": "te"})
            assert resp.status_code == 200
            data = resp.json()
            assert data["translation_performed"] is False
            assert data["translated_comment"] is None
            assert data["translation_provider"] == "none"
            assert data["detected_language_code"] == "te"
            assert data["persistence_status"] == "saved"

            # Verify single-comment DistilBERT still works independently
            with patch("api.main.predict_comment", return_value={lbl: 0.01 for lbl in LABELS}) as mock_v2:
                s_resp = client.post("/predict", json={"comment": "Nice video!"})
                assert s_resp.status_code == 200
                mock_v2.assert_called_once()

    # Service unreachable -> 503 (never silently falls back to translation APIs), other features still work!
    with (
        patch("src.v3.router.requests.post", side_effect=requests.ConnectionError("refused")),
        patch("src.translation.translate_to_english", side_effect=AssertionError("Must not fall back to translation!")),
    ):
        with TestClient(app) as client:
            fail_resp = client.post("/predict/multilingual", json={"comment": "మీ వీడియో బాగుంది"})
            assert fail_resp.status_code == 503

            ig_resp = client.post("/analyze/video", json={"url": "https://www.instagram.com/reel/TEST123/"})
            assert ig_resp.status_code == 503


def test_onnx_int8_runtime_and_isolation_if_available(monkeypatch):
    from pathlib import Path
    from src.v3.compare_variants import compare_probability_matrices, evaluate_onnx_acceptance_criteria
    import numpy as np

    model_dir = Path(__file__).resolve().parents[2] / "models" / "multilingual_experiments" / "v3" / "classify_v3_xlmr"
    onnx_path = Path(__file__).resolve().parents[2] / "models" / "multilingual_experiments" / "v3" / "optimized" / "xlmr_int8.onnx"
    if not (model_dir.is_dir() and onnx_path.is_file()):
        pytest.skip("ONNX INT8 artifact not present")

    monkeypatch.setenv("V3_INFERENCE_RUNTIME", "onnx_int8")
    monkeypatch.setenv("V3_MODEL_PATH", str(model_dir))
    monkeypatch.setenv("V3_ONNX_MODEL_PATH", str(onnx_path))
    monkeypatch.setenv("MULTILINGUAL_SERVICE_API_KEY", "onnx-key")

    with TestClient(service_app) as client:
        r = client.get("/ready")
        assert r.status_code == 200
        assert r.json()["ready"] is True

        resp = client.post(
            "/predict",
            json={"comment": "మీ వీడియో చాలా బాగుంది", "language": "te"},
            headers={"X-Service-Key": "onnx-key"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["classification_status"] == "classified"
        assert set(data["probabilities"].keys()) == set(LABELS)
        assert data["decision_policy"] == "toxic_head"

        empty = client.post("/predict", json={"comment": "   "}, headers={"X-Service-Key": "onnx-key"})
        assert empty.status_code == 200
        assert empty.json()["classification_status"] == "empty_input"

    # Unit check compare_variants helpers
    p_a = np.array([[0.8, 0.1, 0.1, 0.1, 0.1, 0.1]], dtype=np.float32)
    p_b = np.array([[0.7, 0.1, 0.1, 0.1, 0.1, 0.1]], dtype=np.float32)
    cmp_res = compare_probability_matrices(p_a, p_b, thresholds={l: 0.75 for l in LABELS})
    assert cmp_res["toxic_head_disagreement_count"] == 1
    acc_smoke = evaluate_onnx_acceptance_criteria(
        {"micro_f1": 0.82, "macro_f1": 0.73, "language_macro_toxicity_f1": 0.78},
        {"micro_f1": 0.818, "macro_f1": 0.725, "language_macro_toxicity_f1": 0.775},
        int8_disk_mb=265.97,
        is_full_validation=False,
    )
    assert acc_smoke["recommendation"] == "NEEDS_FURTHER_EVALUATION"
    acc_full = evaluate_onnx_acceptance_criteria(
        {"micro_f1": 0.82, "macro_f1": 0.73, "language_macro_toxicity_f1": 0.78},
        {"micro_f1": 0.818, "macro_f1": 0.725, "language_macro_toxicity_f1": 0.775},
        int8_disk_mb=265.97,
        is_full_validation=True,
    )
    assert acc_full["recommendation"] == "ACCEPT_ONNX_INT8"


def test_v3_enabled_zero_translation_with_empty_and_invalid_credentials(tmp_path, monkeypatch):
    import uuid
    from fastapi.testclient import TestClient

    model_dir = _create_tiny_local_xlmr_dir(tmp_path / "zero_trans_v3")
    monkeypatch.setenv("V3_MODEL_PATH", str(model_dir))
    monkeypatch.setenv("V3_INFERENCE_RUNTIME", "pytorch")
    monkeypatch.setenv("V3_MULTILINGUAL_MODEL_ENABLED", "true")
    monkeypatch.setenv("V3_MULTILINGUAL_MODE", "service")
    monkeypatch.setenv("V3_MULTILINGUAL_SERVICE_URL", "http://multilingual-svc:8001")
    monkeypatch.setenv("V3_MULTILINGUAL_SERVICE_API_KEY", "svc-key-zero")
    monkeypatch.setenv("MULTILINGUAL_SERVICE_API_KEY", "svc-key-zero")
    monkeypatch.setenv("API_KEY", "")

    svc_client = TestClient(service_app)

    def fake_post(url, json=None, headers=None, timeout=30.0):
        assert url == "http://multilingual-svc:8001/predict"
        r = svc_client.post("/predict", json=json, headers=headers or {})
        m = MagicMock()
        m.status_code = r.status_code
        m.json.return_value = r.json()
        return m

    for env_case in [
        {"MYMEMORY_API_KEY": "", "MYMEMORY_EMAIL": "", "TRANSLATION_PROVIDER": "none", "TRANSLATION_API_KEY": ""},
        {"MYMEMORY_API_KEY": "bad_key_123", "MYMEMORY_EMAIL": "invalid", "TRANSLATION_PROVIDER": "mymemory", "TRANSLATION_API_KEY": "bad_key_123"},
    ]:
        for k, v in env_case.items():
            monkeypatch.setenv(k, v)

        unique_comment = f"మీ వీడియో చాలా బాగుంది {uuid.uuid4()}"
        with (
            patch("src.v3.router.requests.post", side_effect=fake_post),
            patch("src.translation.translate_to_english", side_effect=AssertionError("translate_to_english must not be called")),
            patch("src.translation.MyMemoryTranslationAdapter.translate", side_effect=AssertionError("MyMemory must not be called")),
            patch("src.multilingual_pipeline.predict_multilingual_comment", side_effect=AssertionError("v2 pipeline must not be called")),
            patch("requests.Session.get", side_effect=AssertionError("external GET must not be called")),
        ):
            with TestClient(app) as client:
                resp = client.post("/predict/multilingual", json={"comment": unique_comment})
                assert resp.status_code == 200
                body = resp.json()
                assert body["translation_performed"] is False
                assert body["translated_comment"] is None
                assert body["translation_provider"] == "none"
                assert body["translation_status"] == "not_required"
