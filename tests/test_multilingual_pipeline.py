import pytest
from types import SimpleNamespace

import src.multilingual_pipeline as pipeline
from src.translation import TranslationError


@pytest.mark.parametrize(
    ("comment", "language", "expected"),
    [
        ("This is respectful.", "en", "This is respectful."),
        ("नमस्ते", "hi", "Hello"),
        ("నేను మీకు మంచి మాటలు చెప్పాలి", "te", "I should tell you good words"),
        ("நான் மிகவும் மகிழ்ச்சியாக இருக்கிறேன்", "ta", "I am very happy"),
    ],
)
def test_supported_language_processing(monkeypatch, comment, language, expected):
    monkeypatch.setenv("TRANSLATION_PROVIDER", "mock")
    prepared = pipeline.prepare_multilingual_comment(comment, language)
    assert prepared["original_comment"] == comment
    assert prepared["translated_comment"] == expected
    assert prepared["translation_performed"] is (language != "en")


def test_mixed_script_text_requires_explicit_language():
    with pytest.raises(ValueError, match="Unable to reliably detect|ambiguous"):
        pipeline.prepare_multilingual_comment("This is a test and मैं यहाँ हूँ")


def test_translation_failure_does_not_create_classification(monkeypatch):
    monkeypatch.setenv("TRANSLATION_PROVIDER", "none")
    with pytest.raises(TranslationError):
        pipeline.predict_multilingual_comment("नमस्ते", "hi")


def test_untranslated_provider_response_fails_closed(monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "translate_to_english",
        lambda text, **kwargs: SimpleNamespace(translated_text=text, provider="test"),
    )
    with pytest.raises(TranslationError, match="without translating"):
        pipeline.prepare_multilingual_comment("नमस्ते", "hi")


def test_pipeline_preserves_original_and_classifies_translation(monkeypatch):
    monkeypatch.setenv("TRANSLATION_PROVIDER", "mock")
    categories = {
        "toxic": 0.1,
        "severe_toxic": 0.0,
        "obscene": 0.0,
        "threat": 0.0,
        "insult": 0.0,
        "identity_hate": 0.0,
    }
    seen = []
    monkeypatch.setattr(pipeline, "predict_comment", lambda text: seen.append(text) or categories)
    result = pipeline.predict_multilingual_comment("नमस्ते", "hi")
    assert result["original_comment"] == "नमस्ते"
    assert result["translated_comment"] == "Hello"
    assert seen == ["Hello"]
    assert list(result["categories"]) == list(categories)
