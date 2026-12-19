from __future__ import annotations

from typing import Any

from src.config import LABELS, SUPPORTED_LANGUAGES
from src.language_detection import LANGUAGE_ALIASES, detect_language
from src.metrics import calculate_toxicity_score, determine_moderation_action
from src.predict import predict_comment
from src.translation import TranslationError, translate_to_english


_NAME_TO_CODE = {
    name.lower(): code
    for code, name in LANGUAGE_ALIASES.items()
    if code != "und"
}


def _normalize_source_language(language: str | None) -> str | None:
    if language is None:
        return None
    value = str(language).strip()
    if not value:
        return None
    lowered = value.lower()
    if lowered in _NAME_TO_CODE:
        return _NAME_TO_CODE[lowered]
    if len(lowered) == 2:
        return lowered
    return lowered


def prepare_multilingual_comment(comment: str, language: str | None = None) -> dict[str, Any]:
    if not isinstance(comment, str):
        raise TypeError("Comment must be a string.")

    text = comment.strip()
    if not text:
        raise ValueError("Comment text cannot be empty.")

    detected = detect_language(text)
    source_language_hint = _normalize_source_language(language)
    if source_language_hint is not None and source_language_hint not in SUPPORTED_LANGUAGES:
        raise ValueError("Unsupported source language hint.")

    if source_language_hint is None and detected.confidence is not None and detected.confidence < 0.55:
        raise ValueError("Language detection is ambiguous. Select the comment language and retry.")
    detected_language_code = detected.language_code if detected.language_code != "und" else (source_language_hint or "und")
    if source_language_hint is not None:
        detected_language_code = source_language_hint

    if detected_language_code == "en":
        return {
            "original_comment": text,
            "detected_language": "English" if source_language_hint == "en" else detected.language_name,
            "detected_language_code": "en",
            "language_confidence": 1.0 if source_language_hint == "en" else detected.confidence,
            "translated_comment": text,
            "translation_performed": False,
            "translation_provider": "none",
        }

    if detected_language_code == "und":
        raise ValueError("Unable to reliably detect the language of the submitted comment.")
    if detected_language_code not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Detected language '{detected_language_code}' is not currently supported.")

    # Provider failures propagate distinctly so the API returns 503 without a
    # classification instead of falling back to untranslated input.
    translation = translate_to_english(text, source_language=detected_language_code, skip_if_english=False)
    if translation.translated_text.strip().casefold() == text.casefold():
        raise TranslationError("Translation provider returned the original text without translating it.")

    return {
        "original_comment": text,
        "detected_language": detected.language_name if detected.language_code != "und" else _normalize_language_name(detected_language_code),
        "detected_language_code": detected_language_code,
        "language_confidence": detected.confidence if detected.language_code != "und" else 0.0,
        "translated_comment": translation.translated_text,
        "translation_performed": True,
        "translation_provider": translation.provider,
    }


def _normalize_language_name(code: str) -> str:
    return LANGUAGE_ALIASES.get(code.lower(), code.title())


def predict_multilingual_comment(comment: str, language: str | None = None) -> dict[str, Any]:
    prepared = prepare_multilingual_comment(comment, language)
    english_text = prepared["translated_comment"]
    categories = predict_comment(english_text)
    toxicity_score = calculate_toxicity_score(categories)
    moderation_action = determine_moderation_action(toxicity_score)
    is_toxic = toxicity_score >= 0.5

    ordered_categories = {}
    for label in LABELS:
        if label not in categories:
            raise RuntimeError(f"Model output is missing expected label '{label}'.")
        ordered_categories[label] = float(categories[label])

    return {
        "original_comment": prepared["original_comment"],
        "detected_language": prepared["detected_language"],
        "detected_language_code": prepared["detected_language_code"],
        "language_confidence": prepared["language_confidence"],
        "translated_comment": english_text,
        "translation_performed": prepared["translation_performed"],
        "translation_provider": prepared["translation_provider"],
        "categories": ordered_categories,
        "toxicity_score": toxicity_score,
        "is_toxic": is_toxic,
        "moderation_action": moderation_action,
        "model_version": "distilbert_tuned_experimental",
    }
