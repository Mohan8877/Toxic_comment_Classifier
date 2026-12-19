"""Integration scaffolding routing between v3 native multilingual inference and v2 fallback."""

from __future__ import annotations

from typing import Any

from src.metrics import calculate_toxicity_score, determine_moderation_action
from src.multilingual_pipeline import predict_multilingual_comment
from src.v3.config import is_v3_model_enabled
from src.v3.predict import get_v3_predictor


def classify_comment_v3_or_fallback(comment: str, language: str | None = None) -> dict[str, Any]:
    """
    Use the native v3 multilingual transformer ONLY for multilingual comment analysis
    when V3_MULTILINGUAL_MODEL_ENABLED=true; otherwise preserve existing v2
    translation + DistilBERT pipeline behavior.
    """
    if is_v3_model_enabled():
        detailed = get_v3_predictor().predict_one_detailed(comment, language=language)
        categories = detailed["probabilities"]
        score = calculate_toxicity_score(categories)
        return {
            "pipeline": "v3_native_multilingual",
            "original_comment": detailed["original_comment"],
            "detected_language_code": language or "multilingual",
            "translated_comment": None,
            "translation_performed": False,
            "translation_provider": "none",
            "categories": categories,
            "thresholds": detailed["thresholds"],
            "activated_labels": detailed["activated_labels"],
            "toxicity_score": score,
            "is_toxic": detailed["is_toxic"],
            "moderation_action": determine_moderation_action(score),
            "was_truncated": detailed["was_truncated"],
            "latency_ms": detailed["latency_ms"],
            "classification_status": detailed["classification_status"],
            "model_id": detailed["model_id"],
        }

    v2_res = predict_multilingual_comment(comment, language=language)
    return {
        "pipeline": "v2_translation_distilbert",
        **v2_res,
    }
