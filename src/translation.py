from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any
from urllib import error, parse, request as urllib_request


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
        raise TranslationError("No test translation is registered for this input.")


class LibreTranslateAdapter(BaseTranslationProvider):
    provider_name = "libretranslate"

    def __init__(self, api_url: str | None = None, api_key: str | None = None, timeout: float = 20.0):
        self.api_url = (api_url or os.getenv("TRANSLATION_API_URL") or "").rstrip("/")
        self.api_key = api_key or os.getenv("TRANSLATION_API_KEY")
        self.timeout = min(max(float(timeout or os.getenv("TRANSLATION_TIMEOUT", "20")), 0.1), 60.0)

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
        req = urllib_request.Request(self.api_url + "/translate", data=data, headers=headers, method="POST")

        payload_response = None
        for attempt in range(3):
            try:
                with urllib_request.urlopen(req, timeout=self.timeout) as response:
                    payload_response = json.loads(response.read().decode("utf-8"))
                break
            except error.HTTPError as exc:
                # Retry only transient upstream failures; never log echoed text.
                if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                    raise TranslationError(f"Translation service returned HTTP {exc.code}.") from exc
            except error.URLError as exc:
                if attempt == 2:
                    raise TranslationError("Translation service is unavailable or timed out.") from exc
            except Exception as exc:  # pragma: no cover - malformed provider/network response
                raise TranslationError("Translation request failed.") from exc
            time.sleep(0.2 * (2 ** attempt))

        translated = payload_response.get("translatedText") or payload_response.get("data", {}).get("translatedText")
        if not isinstance(translated, str) or not translated.strip():
            raise TranslationError("Translation provider returned an empty translation result.")
        if len(translated) > 20000:
            raise TranslationError("Translation provider returned a response that exceeds the supported size.")
        return translated.strip()


class GoogleTranslateAdapter(BaseTranslationProvider):
    provider_name = "google"

    def __init__(self, api_url: str | None = None, api_key: str | None = None, timeout: float = 20.0):
        self.api_url = (api_url or os.getenv("TRANSLATION_API_URL") or "").rstrip("/")
        self.api_key = api_key or os.getenv("TRANSLATION_API_KEY")
        self.timeout = min(max(float(timeout or os.getenv("TRANSLATION_TIMEOUT", "20")), 0.1), 60.0)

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


class BhashiniTranslationAdapter(BaseTranslationProvider):
    """Adapter for the Bhashini Dhruva pipeline translation API."""

    provider_name = "bhashini"
    DEFAULT_API_URL = "https://dhruva-api.bhashini.gov.in/services/inference/pipeline"

    def __init__(
        self,
        api_url: str | None = None,
        api_key: str | None = None,
        service_id: str | None = None,
        timeout: float = 20.0,
    ):
        env_url = (os.getenv("TRANSLATION_API_URL") or "").strip()
        resolved_url = api_url or (env_url if ("bhashini" in env_url.lower() or "dhruva" in env_url.lower()) else self.DEFAULT_API_URL)
        self.api_url = resolved_url.strip()
        self.api_key = (api_key if api_key is not None else (os.getenv("TRANSLATION_API_KEY") or "")).strip()
        self.service_id = (service_id if service_id is not None else (os.getenv("BHASHINI_SERVICE_ID") or "")).strip()
        self.timeout = min(max(float(timeout or os.getenv("TRANSLATION_TIMEOUT", "20")), 0.1), 60.0)

    def translate(self, text: str, source_language: str | None = None, target_language: str = "en") -> str:
        if not self.api_key:
            raise TranslationError(
                "TRANSLATION_API_KEY is not configured for Bhashini. Set your Dhruva inference API key in .env."
            )
        text = text.strip()
        if not text:
            raise TranslationError("Text cannot be empty for translation.")
        if not source_language or source_language == "auto":
            raise TranslationError("Source language code is required for Bhashini translation.")

        config: dict[str, Any] = {
            "language": {
                "sourceLanguage": source_language,
                "targetLanguage": target_language,
            }
        }
        if self.service_id:
            config["serviceId"] = self.service_id

        payload = {
            "pipelineTasks": [
                {
                    "taskType": "translation",
                    "config": config,
                }
            ],
            "inputData": {
                "input": [{"source": text}],
            },
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": self.api_key,
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib_request.Request(self.api_url, data=data, headers=headers, method="POST")

        payload_response = None
        for attempt in range(3):
            try:
                with urllib_request.urlopen(req, timeout=self.timeout) as response:
                    payload_response = json.loads(response.read().decode("utf-8"))
                break
            except error.HTTPError as exc:
                if exc.code in {401, 403}:
                    raise TranslationError(
                        f"Bhashini authentication failed (HTTP {exc.code}). Verify TRANSLATION_API_KEY is a valid Dhruva inference token."
                    ) from exc
                if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                    raise TranslationError(f"Bhashini service returned HTTP {exc.code}.") from exc
            except error.URLError as exc:
                if attempt == 2:
                    raise TranslationError("Bhashini translation service is unavailable or timed out.") from exc
            except json.JSONDecodeError as exc:
                raise TranslationError("Bhashini translation service returned invalid JSON.") from exc
            except Exception as exc:  # pragma: no cover - defensive wrapper
                raise TranslationError("Bhashini translation request failed.") from exc
            time.sleep(0.2 * (2 ** attempt))

        try:
            translated = payload_response["pipelineResponse"][0]["output"][0]["target"]
        except (KeyError, IndexError, TypeError) as exc:
            raise TranslationError("Bhashini translation provider returned an unexpected response format.") from exc

        if not isinstance(translated, str) or not translated.strip():
            raise TranslationError("Bhashini translation provider returned an empty translation result.")
        if len(translated) > 20000:
            raise TranslationError("Bhashini translation provider returned a response exceeding the supported size.")
        return translated.strip()


class MyMemoryTranslationAdapter(BaseTranslationProvider):
    """Adapter for the free MyMemory Translation API (no API key required for basic usage)."""

    provider_name = "mymemory"
    DEFAULT_API_URL = "https://api.mymemory.translated.net/get"

    def __init__(self, api_url: str | None = None, api_key: str | None = None, timeout: float = 20.0):
        env_url = (os.getenv("TRANSLATION_API_URL") or "").strip()
        resolved_url = api_url or (env_url if "mymemory" in env_url.lower() else self.DEFAULT_API_URL)
        self.api_url = resolved_url.strip()
        self.api_key = (api_key if api_key is not None else (os.getenv("MYMEMORY_API_KEY") or "")).strip()
        self.timeout = min(max(float(timeout or os.getenv("TRANSLATION_TIMEOUT", "20")), 0.1), 60.0)

    def translate(self, text: str, source_language: str | None = None, target_language: str = "en") -> str:
        text = text.strip()
        if not text:
            raise TranslationError("Text cannot be empty for translation.")
        if not source_language or source_language == "auto":
            raise TranslationError("Source language code is required for MyMemory translation.")
        if source_language.lower() == target_language.lower():
            return text

        params: dict[str, str] = {
            "q": text,
            "langpair": f"{source_language.lower()}|{target_language.lower()}",
        }
        if self.api_key:
            params["key"] = self.api_key

        url = f"{self.api_url}?{parse.urlencode(params)}"
        req = urllib_request.Request(url, headers={"Accept": "application/json"}, method="GET")

        payload_response = None
        for attempt in range(3):
            try:
                with urllib_request.urlopen(req, timeout=self.timeout) as response:
                    payload_response = json.loads(response.read().decode("utf-8"))
                break
            except error.HTTPError as exc:
                if exc.code in {401, 403}:
                    raise TranslationError(f"MyMemory authentication/access denied (HTTP {exc.code}).") from exc
                if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                    raise TranslationError(f"MyMemory service returned HTTP {exc.code}.") from exc
            except error.URLError as exc:
                if attempt == 2:
                    raise TranslationError("MyMemory translation service is unavailable or timed out.") from exc
            except json.JSONDecodeError as exc:
                raise TranslationError("MyMemory translation service returned invalid JSON.") from exc
            except Exception as exc:  # pragma: no cover - defensive wrapper
                raise TranslationError("MyMemory translation request failed.") from exc
            time.sleep(0.25 * (2 ** attempt))

        if not isinstance(payload_response, dict):
            raise TranslationError("MyMemory translation provider returned an unexpected response.")

        resp_status = payload_response.get("responseStatus", 200)
        try:
            resp_status_int = int(resp_status)
        except (TypeError, ValueError):
            resp_status_int = 500

        if resp_status_int == 429:
            raise TranslationError("MyMemory translation daily quota exceeded (HTTP 429). Try again later.")
        if resp_status_int != 200:
            raise TranslationError(f"MyMemory translation failed with provider status {resp_status_int}.")

        translated = (payload_response.get("responseData") or {}).get("translatedText")
        if not isinstance(translated, str) or not translated.strip():
            raise TranslationError("MyMemory translation provider returned an empty translation result.")
        if len(translated) > 20000:
            raise TranslationError("MyMemory translation provider returned a response exceeding the supported size.")
        return translated.strip()


def get_provider_name() -> str:
    provider = os.getenv("TRANSLATION_PROVIDER")
    if provider is None or not str(provider).strip():
        return "none"
    return str(provider).strip().lower() or "mock"


def provider_readiness() -> dict[str, Any]:
    """Return sanitized provider readiness; remote checks are short and never expose secrets."""
    name = get_provider_name()
    if name in {"", "none", "disabled"}:
        return {"status": "not_configured", "provider": "none", "configured": False,
                "reachable": False, "supported_languages": []}
    if name == "mock":
        return {"status": "test_only", "provider": "mock", "configured": True,
                "reachable": False, "supported_languages": []}
    if name == "mymemory":
        langs = sorted(
            code.strip().lower()
            for code in os.getenv("SUPPORTED_LANGUAGES", "en,hi,te,ta,kn,ml,bn,es,fr").split(",")
            if code.strip()
        )
        return {
            "status": "ready",
            "provider": "mymemory",
            "configured": True,
            "reachable": True,
            "supported_languages": langs,
        }
    if name == "bhashini":
        has_key = bool((os.getenv("TRANSLATION_API_KEY") or "").strip())
        langs = sorted(
            code.strip().lower()
            for code in os.getenv("SUPPORTED_LANGUAGES", "en,hi,te,ta,kn,ml,bn").split(",")
            if code.strip()
        )
        return {
            "status": "ready" if has_key else "not_configured",
            "provider": "bhashini",
            "configured": has_key,
            "reachable": has_key,
            "supported_languages": langs if has_key else [],
        }
    base_url = os.getenv("TRANSLATION_API_URL", "").rstrip("/")
    if not base_url or name not in {"libretranslate", "google", "google-translate"}:
        return {"status": "unavailable", "provider": name, "configured": bool(base_url),
                "reachable": False, "supported_languages": []}
    headers = {}
    api_key = os.getenv("TRANSLATION_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib_request.Request(base_url + "/languages", headers=headers)
    try:
        with urllib_request.urlopen(req, timeout=min(max(float(os.getenv("TRANSLATION_TIMEOUT", "20")), 0.1), 2.0)) as response:
            languages = json.loads(response.read(256_000).decode("utf-8"))
        if not isinstance(languages, list):
            raise ValueError("invalid languages response")
        capabilities = {}
        for item in languages:
            if isinstance(item, dict) and isinstance(item.get("code"), str):
                targets = item.get("targets")
                capabilities[item["code"].lower()] = [v.lower() for v in targets if isinstance(v, str)] if isinstance(targets, list) else []
        ready = "en" in capabilities and any(code in capabilities and "en" in capabilities[code]
                                               for code in ("hi", "te", "ta"))
        supported = sorted(code for code in ("en", "hi", "te", "ta")
                           if code == "en" and code in capabilities or code in capabilities and "en" in capabilities[code])
        return {"status": "ready" if ready else "unavailable", "provider": name,
                "configured": True, "reachable": True, "supported_languages": supported}
    except Exception:
        return {"status": "unavailable", "provider": name, "configured": True,
                "reachable": False, "supported_languages": []}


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
    if name == "bhashini":
        return BhashiniTranslationAdapter()
    if name == "mymemory":
        return MyMemoryTranslationAdapter()
    raise TranslationError(
        f"Unsupported TRANSLATION_PROVIDER '{name}'. Supported values are: none, mock, libretranslate, google, bhashini, mymemory."
    )


def get_fallback_provider_name() -> str | None:
    fallback = os.getenv("TRANSLATION_FALLBACK_PROVIDER", "").strip().lower()
    if not fallback or fallback in {"none", "disabled"}:
        return None
    return fallback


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
    try:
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
    except TranslationError as primary_exc:
        fallback_name = None if provider_name else get_fallback_provider_name()
        if not fallback_name or fallback_name == resolved_provider_name:
            raise
        fallback_provider = build_translation_provider(fallback_name)
        translated = fallback_provider.translate(original, source_language=source_language, target_language="en")
        return TranslationResult(
            original_text=original,
            translated_text=translated,
            performed=True,
            source_language=source_language,
            target_language="en",
            provider=fallback_provider.provider_name,
            provider_details={
                "configured_provider": resolved_provider_name,
                "fallback_provider": fallback_provider.provider_name,
                "primary_error": str(primary_exc),
            },
        )
