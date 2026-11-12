from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any
from urllib import error, request


class TranslationError(RuntimeError):
    pass


@dataclass(frozen=True)
class TranslationResult:
    original_text: str
    translated_text: str
    performed: bool
    source_language: str | None
    target_language: str
    provider: str
    provider_details: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "original_text": self.original_text,
            "translated_text": self.translated_text,
            "translation_performed": self.performed,
            "source_language": self.source_language,
            "target_language": self.target_language,
            "provider": self.provider,
            "provider_details": self.provider_details,
        }


class BaseTranslationProvider(ABC):
    provider_name: str = "base"

    @abstractmethod
    def translate(self, text: str, source_language: str | None = None, target_language: str = "en") -> str:
        raise NotImplementedError


class NoTranslationProvider(BaseTranslationProvider):
    provider_name = "none"

    def translate(self, text: str, source_language: str | None = None, target_language: str = "en") -> str:
        raise TranslationError(
            "No translation provider is configured. Set TRANSLATION_PROVIDER and the required provider settings before attempting multilingual translation."
        )


class MockTranslationProvider(BaseTranslationProvider):
    provider_name = "mock"

    def __init__(self, mapping: dict[str, str] | None = None):
        self.mapping = mapping or {
            "नमस्ते": "Hello",
            "నేను మీకు మంచి మాటలు చెప్పాలి": "I should tell you good words",
            "நான் மிகவும் மகிழ்ச்சியாக இருக்கிறேன்": "I am very happy",
            "これはテストです": "This is a test",
        }

    def translate(self, text: str, source_language: str | None = None, target_language: str = "en") -> str:
        text = text.strip()
        if not text:
            raise TranslationError("Text cannot be empty for translation.")
        if text in self.mapping:
            return self.mapping[text]
        if source_language == "en":
            return text
        if target_language != "en":
            raise TranslationError("Only English target translation is supported by the current adapter.")
        return f"Translated to English: {text}"


class LibreTranslateAdapter(BaseTranslationProvider):
    provider_name = "libretranslate"

    def __init__(self, api_url: str | None = None, api_key: str | None = None, timeout: float = 20.0):
        self.api_url = (api_url or os.getenv("TRANSLATION_API_URL") or "").rstrip("/")
        self.api_key = api_key or os.getenv("TRANSLATION_API_KEY")
        self.timeout = float(timeout or os.getenv("TRANSLATION_TIMEOUT", "20"))

    def translate(self, text: str, source_language: str | None = None, target_language: str = "en") -> str:
        if not self.api_url:
            raise TranslationError(
                "TRANSLATION_API_URL is not configured. Set it to your LibreTranslate endpoint before using the libretranslate provider."
            )
        text = text.strip()
        if not text:
            raise TranslationError("Text cannot be empty for translation.")

        payload = {
            "q": text,
            "source": source_language or "auto",
            "target": target_language,
            "format": "text",
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        data = json.dumps(payload).encode("utf-8")
        req = request.Request(self.api_url + "/translate", data=data, headers=headers, method="POST")

        try:
            with request.urlopen(req, timeout=self.timeout) as response:
                payload_response = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise TranslationError(f"Translation API request failed: {body}") from exc
        except Exception as exc:  # pragma: no cover - network path
            raise TranslationError(f"Translation request failed: {exc}") from exc

        translated = payload_response.get("translatedText") or payload_response.get("data", {}).get("translatedText")
        if not translated:
            raise TranslationError("Translation provider returned an empty translation result.")
        return str(translated)


class GoogleTranslateAdapter(BaseTranslationProvider):
    provider_name = "google"

    def __init__(self, api_url: str | None = None, api_key: str | None = None, timeout: float = 20.0):
        self.api_url = (api_url or os.getenv("TRANSLATION_API_URL") or "").rstrip("/")
        self.api_key = api_key or os.getenv("TRANSLATION_API_KEY")
        self.timeout = float(timeout or os.getenv("TRANSLATION_TIMEOUT", "20"))

    def translate(self, text: str, source_language: str | None = None, target_language: str = "en") -> str:
        if not self.api_url:
            raise TranslationError(
                "TRANSLATION_API_URL is not configured. Provide the endpoint for the Google-compatible translation service."
            )
        if target_language != "en":
            raise TranslationError("This adapter only supports English target translation.")
        return LibreTranslateAdapter(self.api_url, self.api_key, self.timeout).translate(
            text,
            source_language=source_language,
            target_language=target_language,
        )


def get_provider_name() -> str:
    provider = os.getenv("TRANSLATION_PROVIDER")
    if provider is None or not str(provider).strip():
        return "mock"
    return str(provider).strip().lower() or "mock"


def build_translation_provider(provider_name: str | None = None) -> BaseTranslationProvider:
    name = (provider_name or get_provider_name()).strip().lower()
    if name in {"", "none", "disabled"}:
        return NoTranslationProvider()
    if name == "mock":
        return MockTranslationProvider()
    if name == "libretranslate":
        return LibreTranslateAdapter()
    if name in {"google", "google-translate"}:
        return GoogleTranslateAdapter()
    raise TranslationError(
        f"Unsupported TRANSLATION_PROVIDER '{name}'. Supported values are: none, mock, libretranslate, google."
    )


def translate_to_english(
    text: str,
    source_language: str | None = None,
    provider_name: str | None = None,
    *,
    skip_if_english: bool = True,
) -> TranslationResult:
    if not isinstance(text, str):
        raise TypeError("Translation input must be a string.")
    original = text.strip()
    if not original:
        raise ValueError("Comment text cannot be empty for translation.")

    resolved_provider_name = (provider_name or get_provider_name()).strip().lower()
    if skip_if_english and (source_language is None or source_language.lower() == "en"):
        return TranslationResult(
            original_text=original,
            translated_text=original,
            performed=False,
            source_language=source_language or "en",
            target_language="en",
            provider=resolved_provider_name or "none",
            provider_details={"reason": "English input skipped translation."},
        )

    provider = build_translation_provider(resolved_provider_name)
    translated = provider.translate(original, source_language=source_language, target_language="en")
    return TranslationResult(
        original_text=original,
        translated_text=translated,
        performed=True,
        source_language=source_language,
        target_language="en",
        provider=provider.provider_name,
        provider_details={"configured_provider": provider.provider_name},
    )
