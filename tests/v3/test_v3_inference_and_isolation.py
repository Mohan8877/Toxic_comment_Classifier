"""Regression and architectural isolation tests for CLASSiFY v3.0 local inference."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaForSequenceClassification

from src.v3.config import LABELS
from src.v3.predict import (
    V3ModelDisabledError,
    V3ModelUnavailableError,
    V3MultilingualPredictor,
    get_v3_predictor,
    load_and_validate_thresholds,
)
from src.v3.router import classify_comment_v3_or_fallback


def _create_tiny_local_xlmr_dir(target_dir: Path, thresholds: dict[str, float] | None = None) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    vocab = {
        "<s>": 0,
        "<pad>": 1,
        "</s>": 2,
        "<unk>": 3,
        "hello": 4,
        "world": 5,
        "మీ": 6,
        "వీడియో": 7,
        "బాగుంది": 8,
        "idiot": 9,
        "🔥": 10,
    }
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        bos_token="<s>",
        pad_token="<pad>",
        eos_token="</s>",
        unk_token="<unk>",
    )
    tok.save_pretrained(target_dir)

    id2label = {i: lbl for i, lbl in enumerate(LABELS)}
    label2id = {lbl: i for i, lbl in enumerate(LABELS)}
    cfg = XLMRobertaConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=len(LABELS),
        problem_type="multi_label_classification",
        id2label=id2label,
        label2id=label2id,
    )
    model = XLMRobertaForSequenceClassification(cfg)
    model.save_pretrained(target_dir)

    thresh = thresholds or {lbl: 0.75 for lbl in LABELS}
    (target_dir / "calibrated_thresholds.json").write_text(json.dumps(thresh), encoding="utf-8")
    return target_dir


def test_real_model_metadata_and_thresholds_if_present():
    real_dir = Path(__file__).resolve().parents[2] / "models" / "multilingual_experiments" / "v3" / "classify_v3_xlmr"
    if not real_dir.is_dir():
        pytest.skip("Real v3 model directory not present")
    thresholds = load_and_validate_thresholds(real_dir)
    assert list(thresholds.keys()) == LABELS
    cfg = json.loads((real_dir / "config.json").read_text(encoding="utf-8"))
    assert [cfg["id2label"][str(i)] for i in range(len(LABELS))] == LABELS


def test_invalid_paths_missing_artifacts_and_invalid_thresholds(tmp_path):
    p_missing = V3MultilingualPredictor(model_path=str(tmp_path / "does_not_exist"), require_enabled=False)
    with pytest.raises(V3ModelUnavailableError):
        p_missing.predict_one("hello")

    partial_dir = tmp_path / "partial"
    partial_dir.mkdir()
    (partial_dir / "config.json").write_text("{}", encoding="utf-8")
    p_partial = V3MultilingualPredictor(model_path=str(partial_dir), require_enabled=False)
    with pytest.raises(V3ModelUnavailableError):
        p_partial.predict_one("hello")

    bad_thresh_dir = _create_tiny_local_xlmr_dir(tmp_path / "bad_thresh", thresholds={"toxic": 1.5, **{l: 0.5 for l in LABELS[1:]}})
    p_bad = V3MultilingualPredictor(model_path=str(bad_thresh_dir), require_enabled=False)
    with pytest.raises(V3ModelUnavailableError):
        p_bad.predict_one("hello")

    missing_lbl_dir = _create_tiny_local_xlmr_dir(tmp_path / "missing_lbl")
    (missing_lbl_dir / "calibrated_thresholds.json").write_text(json.dumps({"toxic": 0.5}), encoding="utf-8")
    p_missing_lbl = V3MultilingualPredictor(model_path=str(missing_lbl_dir), require_enabled=False)
    with pytest.raises(V3ModelUnavailableError):
        p_missing_lbl.predict_one("hello")


def test_local_inference_unicode_empty_truncation_batch_and_determinism(tmp_path):
    model_dir = _create_tiny_local_xlmr_dir(tmp_path / "tiny_v3")
    pred = V3MultilingualPredictor(model_path=str(model_dir), max_length=6, batch_size=2, require_enabled=False)

    # Empty input handling
    empty_res = pred.predict_one_detailed("   \n\t ")
    assert empty_res["classification_status"] == "empty_input"
    assert empty_res["is_toxic"] is False
    assert empty_res["activated_labels"] == []

    # Unicode preservation & truncation reporting
    telugu_txt = "మీ వీడియో బాగుంది 🔥"
    long_txt = "hello world idiot " * 10
    res_single = pred.predict_one_detailed(telugu_txt, language="te")
    res_batch = pred.predict_detailed_batch([telugu_txt, long_txt], languages=["te", "en"])

    assert res_single["classification_status"] == "classified"
    assert res_single["original_comment"] == telugu_txt
    assert res_single["detected_language"] == "te"
    assert res_batch[0]["probabilities"] == res_single["probabilities"]
    assert res_batch[1]["was_truncated"] is True

    # Deterministic repeat
    res_repeat = pred.predict_one_detailed(telugu_txt, language="te")
    assert res_repeat["probabilities"] == res_single["probabilities"]


def test_concurrent_singleton_loading_and_failure_isolation(tmp_path):
    model_dir = _create_tiny_local_xlmr_dir(tmp_path / "concurrent_v3")
    pred = V3MultilingualPredictor(model_path=str(model_dir), require_enabled=False)

    with ThreadPoolExecutor(max_workers=4) as pool:
        outs = list(pool.map(lambda i: pred.predict_one_detailed("hello world"), range(8)))
    assert len(outs) == 8
    first_probs = outs[0]["probabilities"]
    assert all(o["probabilities"] == first_probs for o in outs)

    # Inference failure must raise, never silently return is_toxic=False
    with patch.object(pred._model, "forward", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="v3 local inference failed"):
            pred.predict_one_detailed("hello world")


def test_v3_disabled_by_default_and_singleton_identity(monkeypatch):
    monkeypatch.delenv("V3_MULTILINGUAL_MODEL_ENABLED", raising=False)
    assert get_v3_predictor() is get_v3_predictor()
    with pytest.raises(V3ModelDisabledError):
        get_v3_predictor().predict_one("hello")


def test_v3_multilingual_makes_zero_translation_calls_and_isolates_v2_features(tmp_path, monkeypatch):
    model_dir = _create_tiny_local_xlmr_dir(tmp_path / "router_v3")
    predictor = V3MultilingualPredictor(model_path=str(model_dir), require_enabled=True)

    monkeypatch.setenv("V3_MULTILINGUAL_MODEL_ENABLED", "true")
    monkeypatch.setenv("V3_MULTILINGUAL_MODE", "local")
    with (
        patch("src.v3.router.get_v3_predictor", return_value=predictor),
        patch("src.multilingual_pipeline.predict_multilingual_comment", side_effect=AssertionError("v2 translation should not run")),
        patch("src.translation.translate_to_english", side_effect=AssertionError("external translation should not run")),
    ):
        res = classify_comment_v3_or_fallback("మీ వీడియో బాగుంది", language="te")
        assert res["pipeline"] == "v3_native_multilingual"
        assert res["translation_performed"] is False
        assert res["translated_comment"] is None
        assert res["translation_provider"] == "none"

    # When v3 is unavailable, v2 single-comment & YouTube/Instagram endpoints remain unaffected
    monkeypatch.setenv("V3_MULTILINGUAL_MODEL_ENABLED", "false")
    monkeypatch.setenv("API_KEY", "")
    from fastapi.testclient import TestClient
    from api.main import app

    with TestClient(app) as client:
        with patch("api.main.predict_comment", return_value={lbl: 0.01 for lbl in LABELS}) as mock_v2_single:
            r_single = client.post("/predict", json={"comment": "Nice video!"})
            assert r_single.status_code == 200
            mock_v2_single.assert_called_once()

        r_ig = client.post("/analyze/video", json={"url": "https://www.instagram.com/reel/TEST123/"})
        assert r_ig.status_code == 503
        assert "Instagram" in str(r_ig.json())


def test_threshold_boundary_and_rounding_never_flips_decision(tmp_path):
    model_dir = _create_tiny_local_xlmr_dir(
        tmp_path / "boundary_v3",
        thresholds={
            "toxic": 0.75,
            "severe_toxic": 0.80,
            "obscene": 0.80,
            "threat": 0.80,
            "insult": 0.80,
            "identity_hate": 0.75,
        },
    )
    pred = V3MultilingualPredictor(model_path=str(model_dir), require_enabled=False, decision_policy="toxic_head")
    pred._ensure_loaded()

    import math

    # Verify exact boundary 0.749999, 0.750000, 0.750001 and 0.7499996 (rounds to 0.750000!)
    # logit(p) = log(p / (1 - p))
    for prob_val, expected_toxic in [
        (0.749999, False),
        (0.7499996, False),
        (0.750000, True),
        (0.750001, True),
    ]:
        logit_val = math.log(prob_val / (1.0 - prob_val))
        fake_logits = torch.tensor([[logit_val, -5.0, -5.0, -5.0, -5.0, -5.0]], dtype=torch.float32)

        class _FakeOut:
            logits = fake_logits

        with patch.object(pred._model, "forward", return_value=_FakeOut()):
            res = pred.predict_one_detailed("hello world")
            assert res["is_toxic"] is expected_toxic, f"Failed boundary for p={prob_val}"

    # Verify all 6 label thresholds independently for activated_labels
    for idx, lbl in enumerate(LABELS):
        t_val = pred._thresholds[lbl]
        for delta, should_activate in [(-1e-6, False), (1e-6, True)]:
            p_target = t_val + delta
            l_val = math.log(p_target / (1.0 - p_target))
            logits_vec = [-5.0] * len(LABELS)
            logits_vec[idx] = l_val

            class _FakeOut2:
                logits = torch.tensor([logits_vec], dtype=torch.float32)

            with patch.object(pred._model, "forward", return_value=_FakeOut2()):
                res = pred.predict_one_detailed("hello world")
                assert (lbl in res["activated_labels"]) is should_activate
