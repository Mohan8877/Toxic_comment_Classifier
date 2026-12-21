"""Tests for CLASSiFY v3.0 pipeline scaffolding, dataset normalization, training helpers, and routing."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.v3.config import LABELS, is_v3_model_enabled, load_v3_config
from src.v3.dataset import (
    compute_dataset_stats,
    harmonize_dataframe,
    normalize_multilingual_text,
    stratified_multilingual_split,
)
from src.v3.evaluate import calibrate_per_label_thresholds, evaluate_multilabel_predictions
from src.v3.predict import V3ModelDisabledError, V3MultilingualPredictor
from src.v3.router import classify_comment_v3_or_fallback
from src.v3.training import compute_pos_weights, masked_bce_with_logits_loss


def test_indic_zwnj_and_zwj_preserved_and_pii_normalized():
    txt = "ఆర్చర్\u200c సూపర్ 🔥 test@example.com https://youtu.be/abc @user1"
    cleaned = normalize_multilingual_text(txt)
    assert "\u200c" in cleaned  # Telugu ZWNJ preserved
    assert "🔥" in cleaned
    assert "[EMAIL]" in cleaned
    assert "[URL]" in cleaned
    assert "@user" in cleaned


def test_masked_bce_zero_gradient_for_unknown_labels():
    import torch

    logits = torch.tensor([[1.5, -0.5, 0.8, 0.2, -1.1, 2.0]], requires_grad=True)
    targets = torch.tensor([[1.0, 0.0, 1.0, 0.0, 1.0, 0.0]])
    # Only index 0 (toxic) is known; indices 1..5 are unknown (mask=0)
    mask = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    loss = masked_bce_with_logits_loss(logits, targets, mask)
    loss.backward()
    grads = logits.grad[0].tolist()
    assert grads[0] != 0.0
    assert all(g == 0.0 for g in grads[1:])


def test_compute_masked_pos_weights_ignores_unknown_rows():
    y = np.array([[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]])
    mask = np.array([[1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]])
    w = compute_pos_weights(y, mask)
    assert w[0] == 1.0  # 1 pos, 1 neg among known rows
    assert w[1] == 1.0  # 0 known rows -> safe 1.0 fallback (no div by zero)


def test_tiny_transformer_cpu_smoke_training():
    import torch
    from transformers import BertConfig, BertForSequenceClassification

    cfg = BertConfig(vocab_size=128, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64, num_labels=len(LABELS))
    tiny = BertForSequenceClassification(cfg)
    input_ids = torch.randint(0, 128, (2, 12))
    attn = torch.ones_like(input_ids)
    targets = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    masks = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
    out = tiny(input_ids=input_ids, attention_mask=attn)
    loss = masked_bce_with_logits_loss(out.logits, targets, masks)
    loss.backward()
    assert float(loss.item()) > 0.0


def test_v3_disabled_by_default_and_config_loads(monkeypatch):
    monkeypatch.delenv("V3_MULTILINGUAL_MODEL_ENABLED", raising=False)
    assert is_v3_model_enabled() is False
    cfg = load_v3_config()
    assert cfg["labels"] == LABELS
    assert len(cfg["candidate_models"]) >= 3


def test_normalize_and_harmonize_multilingual_dataset():
    raw = pd.DataFrame(
        {
            "comment_text": [
                "Great\u200b   video!  ",
                "Great video!",  # duplicate after NFC + zero-width strip
                "यह वीडियो बहुत अच्छा है",
                "   ",
            ],
            "language": ["en", "en", "hi", "en"],
            "toxic": [0, 0, 0, 0],
            "severe_toxic": [0, 0, 0, 0],
            "obscene": [0, 0, 0, 0],
            "threat": [0, 0, 0, 0],
            "insult": [0, 0, 0, 0],
            "identity_hate": [0, 0, 0, 0],
        }
    )
    harm = harmonize_dataframe(raw)
    assert len(harm) == 2
    assert harm.iloc[0]["text"] == "Great video!"
    stats = compute_dataset_stats(harm)
    assert stats.unique_rows == 2
    assert stats.languages == {"en": 1, "hi": 1}


def test_stratified_split_preserves_disjoint_sets():
    rows = []
    for i in range(20):
        rows.append(
            {
                "text": f"comment_{i}",
                "language": "en" if i < 10 else "hi",
                "source": "test",
                "toxic": 1 if i % 4 == 0 else 0,
                "severe_toxic": 0,
                "obscene": 0,
                "threat": 0,
                "insult": 0,
                "identity_hate": 0,
            }
        )
    df = pd.DataFrame(rows)
    tr, va, te = stratified_multilingual_split(df, val_ratio=0.15, test_ratio=0.15, seed=42)
    assert len(tr) + len(va) + len(te) == len(df)
    assert set(tr["text"]).isdisjoint(set(va["text"]))
    assert set(tr["text"]).isdisjoint(set(te["text"]))


def test_compute_pos_weights_and_evaluation():
    y_true = np.array(
        [
            [1, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
        ]
    )
    weights = compute_pos_weights(y_true)
    assert len(weights) == len(LABELS)
    assert weights[0] == 1.0  # 2 pos, 2 neg -> 1.0
    assert weights[1] == 3.0  # 1 pos, 3 neg -> 3.0

    y_prob = np.array(
        [
            [0.9, 0.1, 0.1, 0.1, 0.8, 0.1],
            [0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
            [0.2, 0.1, 0.1, 0.1, 0.1, 0.1],
            [0.8, 0.7, 0.1, 0.1, 0.2, 0.1],
        ]
    )
    metrics = evaluate_multilabel_predictions(y_true, y_prob, languages=["en", "en", "hi", "hi"])
    assert metrics["micro_f1"] == 1.0
    assert "en" in metrics["per_language"] and "hi" in metrics["per_language"]
    calibrated = calibrate_per_label_thresholds(y_true, y_prob)
    assert set(calibrated.keys()) == set(LABELS)


def test_v3_predictor_raises_when_disabled_and_router_falls_back_to_v2(monkeypatch):
    monkeypatch.delenv("V3_MULTILINGUAL_MODEL_ENABLED", raising=False)
    pred = V3MultilingualPredictor()
    with pytest.raises(V3ModelDisabledError):
        pred.predict_one("Hello world")

    with patch("src.v3.router.predict_multilingual_comment", return_value={
        "original_comment": "Hello",
        "detected_language": "English",
        "detected_language_code": "en",
        "language_confidence": 0.99,
        "translated_comment": "Hello",
        "translation_performed": False,
        "translation_provider": "none",
        "categories": {lbl: 0.01 for lbl in LABELS},
        "toxicity_score": 0.01,
        "is_toxic": False,
        "moderation_action": "allow",
        "model_version": "distilbert_tuned_experimental",
    }) as mock_v2:
        res = classify_comment_v3_or_fallback("Hello", language="en")
        assert res["pipeline"] == "v2_translation_distilbert"
        mock_v2.assert_called_once()


def test_dynamic_padding_collate_fn_pads_to_batch_max():
    import torch
    from src.v3.training import dynamic_padding_collate_fn

    class DummyTokenizer:
        pad_token_id = 1

    collate = dynamic_padding_collate_fn(DummyTokenizer())
    batch = [
        {
            "input_ids": torch.tensor([0, 10, 20, 2]),
            "attention_mask": torch.tensor([1, 1, 1, 1]),
            "labels": torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            "label_mask": torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        },
        {
            "input_ids": torch.tensor([0, 15, 2]),
            "attention_mask": torch.tensor([1, 1, 1]),
            "labels": torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            "label_mask": torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
        },
    ]
    out = collate(batch)
    assert out["input_ids"].shape == (2, 4)
    assert out["input_ids"][1, 3].item() == 1
    assert out["attention_mask"][1, 3].item() == 0
    assert out["labels"].shape == (2, 6)
    assert out["label_mask"].shape == (2, 6)


def test_masked_evaluation_handles_undefined_metrics_and_subsets():
    y_true = np.array(
        [
            [1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    # Only toxic is masked in for all 4 rows; other 5 labels are masked out (0)
    masks = np.array(
        [
            [1, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    y_prob = np.array(
        [
            [0.9, 0.2, 0.2, 0.2, 0.2, 0.2],
            [0.1, 0.2, 0.2, 0.2, 0.2, 0.2],
            [0.8, 0.2, 0.2, 0.2, 0.2, 0.2],
            [0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
        ],
        dtype=np.float32,
    )
    res = evaluate_multilabel_predictions(
        y_true,
        y_prob,
        masks=masks,
        languages=["te", "te", "ur-roman", "en"],
        is_code_mixed=[False, True, False, False],
    )
    assert res["per_label"]["toxic"]["f1"] == 1.0
    assert res["per_label"]["severe_toxic"]["f1"] == "N/A"
    assert res["per_label"]["severe_toxic"]["roc_auc"] == "N/A"
    assert res["language_macro_toxicity_f1"] == 1.0
    assert "telugu" in res["subsets"]
    assert "romanized" in res["subsets"]
    assert "code_mixed" in res["subsets"]


def test_tiny_xlmr_checkpoint_save_and_reload_consistency(tmp_path):
    import torch
    from transformers import AutoModelForSequenceClassification, XLMRobertaConfig, XLMRobertaForSequenceClassification
    from src.v3.training import masked_bce_with_logits_loss

    cfg = XLMRobertaConfig(
        vocab_size=64,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=len(LABELS),
        problem_type="multi_label_classification",
    )
    model = XLMRobertaForSequenceClassification(cfg)
    input_ids = torch.tensor([[0, 5, 6, 2], [0, 7, 8, 2]], dtype=torch.long)
    attention_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 1]], dtype=torch.long)
    targets = torch.tensor([[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=torch.float32)
    mask = torch.tensor([[1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.float32)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    loss = masked_bce_with_logits_loss(logits, targets, mask)
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()

    save_dir = tmp_path / "tiny_xlmr_ckpt"
    model.save_pretrained(save_dir)
    reloaded = AutoModelForSequenceClassification.from_pretrained(save_dir)

    model.eval()
    reloaded.eval()
    with torch.no_grad():
        orig_out = model(input_ids=input_ids, attention_mask=attention_mask).logits
        reload_out = reloaded(input_ids=input_ids, attention_mask=attention_mask).logits
    assert torch.allclose(orig_out, reload_out, atol=1e-6)


def test_processed_dataset_label_audit_invariants():
    from pathlib import Path
    import pandas as pd

    val_path = Path(__file__).resolve().parents[2] / "data" / "v3" / "processed" / "validation.parquet"
    if not val_path.exists():
        pytest.skip("Processed validation.parquet not present")
    df = pd.read_parquet(val_path)

    # Roman Urdu, Telugu, Bengali, and TextDetox must only mask toxic=1 and others=0
    proxy_sources = {
        "roman_urdu_hatespeech",
        "telugu_hatespeech",
        "bengali_hatespeech",
        "textdetox_multilingual",
    }
    sub = df[df["source_dataset"].isin(proxy_sources)]
    assert len(sub) > 0
    assert (sub["mask_toxic"] == 1).all()
    for col in ["mask_severe_toxic", "mask_obscene", "mask_threat", "mask_insult", "mask_identity_hate"]:
        assert (sub[col] == 0).all(), f"{col} must be masked 0 for proxy/binary sources"

    # Dravidian OffensEval masks toxic=1, never has not-in-language (5), and masks severe_toxic/obscene/threat=0
    drav = df[df["source_dataset"] == "offenseval_dravidian"]
    if len(drav) > 0:
        assert (drav["mask_toxic"] == 1).all()
        assert not drav["original_label"].astype(str).str.contains("dravidian_label=5").any()
        for col in ["mask_severe_toxic", "mask_obscene", "mask_threat"]:
            assert (drav[col] == 0).all()

    # Jigsaw must have all 6 masks = 1
    jigsaw = df[df["source_dataset"] == "jigsaw_toxic_comment"]
    if len(jigsaw) > 0:
        for col in ["mask_toxic", "mask_severe_toxic", "mask_obscene", "mask_threat", "mask_insult", "mask_identity_hate"]:
            assert (jigsaw[col] == 1).all()

    # No not-in-language Dravidian records remain
    assert not df["language"].astype(str).str.startswith("not-").any()


def test_kaggle_notebook_structure_and_ast():
    from pathlib import Path
    import ast
    import json

    nb_path = Path(__file__).resolve().parents[2] / "notebooks" / "v3" / "04_xlmr_baseline_training.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb["cells"]
    md_headers = ["".join(c["source"]).strip() for c in cells if c["cell_type"] == "markdown" and "".join(c["source"]).startswith("## ")]
    assert len(md_headers) == 19
    for idx, header in enumerate(md_headers, start=1):
        assert header.startswith(f"## {idx}. "), f"Unexpected section order at {idx}: {header}"
    for c in cells:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))


def test_roman_urdu_nan_and_invalid_labels_remain_masked_unknown():
    import pandas as pd
    from scripts.v3.prepare_multilingual_corpus import map_roman_urdu_labels

    s = pd.Series([0, 1, None, float("nan"), "", "invalid", 99])
    tox, mask_tox, orig = map_roman_urdu_labels(s)
    assert tox.tolist() == [1, 0, 0, 0, 0, 0, 0]
    assert mask_tox.tolist() == [1, 1, 0, 0, 0, 0, 0]
    assert orig[0].startswith("coarse_label=0")
    assert orig[1].startswith("coarse_label=1")
    assert all(o == "coarse_label=UNKNOWN" for o in orig[2:])

