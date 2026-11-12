import pytest

from src.translation import (
    MockTranslationProvider,
    TranslationError,
    build_translation_provider,
    translate_to_english,
)


def test_mock_translation_provider_translates_hindi():
    provider = MockTranslationProvider()
    translated = provider.translate("नमस्ते", source_language="hi", target_language="en")
    assert translated == "Hello"


def test_mock_translation_provider_skips_english():
    provider = MockTranslationProvider()
    translated = provider.translate("hello world", source_language="en", target_language="en")
    assert translated == "hello world"


def test_translate_to_english_skips_when_input_is_english():
    result = translate_to_english("This is an English sentence.", source_language="en")
    assert result.performed is False
    assert result.translated_text == "This is an English sentence."


def test_translate_to_english_uses_provider_for_non_english():
    result = translate_to_english("नमस्ते", source_language="hi", provider_name="mock")
    assert result.performed is True
    assert result.translated_text == "Hello"


def test_build_provider_returns_mock():
    provider = build_translation_provider("mock")
    assert provider.provider_name == "mock"


def test_build_provider_rejects_unknown_provider():
    with pytest.raises(TranslationError):
        build_translation_provider("unknown-provider")


def test_translate_to_english_rejects_empty_text():
    with pytest.raises(ValueError):
        translate_to_english("   ", source_language="hi", provider_name="mock")


def test_mock_provider_rejects_empty_text():
    provider = MockTranslationProvider()
    with pytest.raises(TranslationError):
        provider.translate("   ", source_language="hi", target_language="en")
