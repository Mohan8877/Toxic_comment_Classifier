from __future__ import annotations

import json
import os
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from typing import Any
from urllib import error, parse, request as urllib_request

import requests
from requests.adapters import HTTPAdapter

_HTTP_SESSION_LOCAL = threading.local()


def _get_keepalive_session() -> requests.Session:
    sess = getattr(_HTTP_SESSION_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=8, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _HTTP_SESSION_LOCAL.session = sess
    return sess

from src.config import (
    SUPPORTED_LANGUAGES,
    TRANSLATION_CACHE_MAX_SIZE,
    TRANSLATION_CACHE_TTL_SECONDS,
)


class TranslationError(RuntimeError):
    pass


_PLACEHOLDER_VALUES = {
    "",
    "none",
    "null",
    "your-key",
    "your_key",
    "your-api-key",
    "your_api_key",
    "changeme",
    "placeholder",
    "replace-me",
    "example",
}

_TRANSIENT_HTTP_CODES = {429, 500, 502, 503, 504}
_NON_RETRYABLE_HTTP_CODES = {400, 401, 403}


def _is_valid_credential(value: str | None) -> bool:
    if not value:
        return False
    cleaned = value.strip()
    if not cleaned:
        return False
    return cleaned.lower() not in _PLACEHOLDER_VALUES


def _is_valid_email(value: str | None) -> bool:
    if not _is_valid_credential(value):
        return False
    cleaned = value.strip()
    return bool(re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", cleaned))


def _parse_retry_after(headers: Any) -> float | None:
    if not headers:
        return None
    raw = None
    try:
        raw = headers.get("Retry-After")
    except Exception:
        return None
    if not raw:
        return None
    try:
        val = float(str(raw).strip())
        return max(0.0, min(val, 15.0))
    except (TypeError, ValueError):
        return None


def _sleep_with_deadline(delay: float, deadline: float) -> bool:
    remaining = deadline - time.monotonic()
    if remaining <= 0.05:
        return False
    time.sleep(min(delay, max(0.0, remaining - 0.02)))
    return True


def _split_utf8_chunks(text: str, max_bytes: int = 450) -> list[str]:
    """
    Split text into segments whose UTF-8 encoded length is <= max_bytes.
    Prefers sentence boundaries, then word boundaries, and finally codepoint boundaries
    without ever splitting a multi-byte UTF-8 character.
    """
    text = text.strip()
    if not text:
        return []
    if len(text.encode("utf-8")) <= max_bytes:
        return [text]

    # Split into sentence-like pieces preserving separators
    sentences = re.split(r"(?<=[.!?\n।])\s+", text)
    chunks: list[str] = []
    current = ""

    def _flush_current():
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    def _append_piece(piece: str):
        nonlocal current
        candidate = f"{current} {piece}".strip() if current else piece
        if len(candidate.encode("utf-8")) <= max_bytes:
            current = candidate
            return
        _flush_current()
        if len(piece.encode("utf-8")) <= max_bytes:
            current = piece
            return
        # Split oversized sentence by words
        words = piece.split()
        if len(words) > 1:
            for word in words:
                _append_word(word)
        else:
            _append_word(piece)

    def _append_word(word: str):
        nonlocal current
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate.encode("utf-8")) <= max_bytes:
            current = candidate
            return
        _flush_current()
        if len(word.encode("utf-8")) <= max_bytes:
            current = word
            return
        # Hard split by Unicode codepoints so multi-byte chars are never broken
        buf = ""
        for ch in word:
            if len((buf + ch).encode("utf-8")) <= max_bytes:
                buf += ch
            else:
                if buf:
                    chunks.append(buf)
                buf = ch
        if buf:
            current = buf

    for sent in sentences:
        if sent:
            _append_piece(sent)
    _flush_current()
    return chunks


class _TranslationTTLCache:
    def __init__(self, max_size: int = TRANSLATION_CACHE_MAX_SIZE, ttl_seconds: int = TRANSLATION_CACHE_TTL_SECONDS):
        self._max_size = max(1, max_size)
        self._ttl = max(0, ttl_seconds)
        self._store: OrderedDict[tuple[str, str, str, str], tuple[float, str]] = OrderedDict()
        self._lock = RLock()

    def get(self, provider: str, src: str, tgt: str, text: str) -> str | None:
        if self._ttl <= 0:
            return None
        key = (provider, src, tgt, text)
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, val = entry
            if now >= expires_at:
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return val

    def set(self, provider: str, src: str, tgt: str, text: str, translated: str) -> None:
        if self._ttl <= 0:
            return
        key = (provider, src, tgt, text)
        expires_at = time.monotonic() + self._ttl
        with self._lock:
            self._store[key] = (expires_at, translated)
            self._store.move_to_end(key)
            while len(self._store) > self._max_size:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


_translation_cache = _TranslationTTLCache()


def clear_translation_cache() -> None:
    """Clear the in-memory translation TTL cache (useful in tests)."""
    _translation_cache.clear()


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
        raw_key = api_key if api_key is not None else os.getenv("TRANSLATION_API_KEY")
        self.api_key = raw_key.strip() if _is_valid_credential(raw_key) else None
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
        deadline = time.monotonic() + self.timeout

        payload_response = None
        for attempt in range(3):
            remaining = max(0.1, deadline - time.monotonic())
            try:
                with urllib_request.urlopen(req, timeout=min(self.timeout, remaining)) as response:
                    payload_response = json.loads(response.read().decode("utf-8"))
                break
            except error.HTTPError as exc:
                if exc.code in _NON_RETRYABLE_HTTP_CODES:
                    raise TranslationError(f"Translation service returned HTTP {exc.code}.") from exc
                if exc.code not in _TRANSIENT_HTTP_CODES or attempt == 2:
                    raise TranslationError(f"Translation service returned HTTP {exc.code}.") from exc
                delay = _parse_retry_after(getattr(exc, "headers", None)) or (0.2 * (2 ** attempt) + random.uniform(0, 0.1))
                if not _sleep_with_deadline(delay, deadline):
                    raise TranslationError("Translation request exceeded deadline.") from exc
            except error.URLError as exc:
                if attempt == 2:
                    raise TranslationError("Translation service is unavailable or timed out.") from exc
                delay = 0.2 * (2 ** attempt) + random.uniform(0, 0.1)
                if not _sleep_with_deadline(delay, deadline):
                    raise TranslationError("Translation service is unavailable or timed out.") from exc
            except Exception as exc:  # pragma: no cover - malformed provider/network response
                raise TranslationError("Translation request failed.") from exc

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
        raw_key = api_key if api_key is not None else os.getenv("TRANSLATION_API_KEY")
        self.api_key = raw_key.strip() if _is_valid_credential(raw_key) else None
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
        raw_key = api_key if api_key is not None else os.getenv("TRANSLATION_API_KEY")
        self.api_key = raw_key.strip() if _is_valid_credential(raw_key) else ""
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
        deadline = time.monotonic() + self.timeout

        payload_response = None
        for attempt in range(3):
            remaining = max(0.1, deadline - time.monotonic())
            try:
                with urllib_request.urlopen(req, timeout=min(self.timeout, remaining)) as response:
                    payload_response = json.loads(response.read().decode("utf-8"))
                break
            except error.HTTPError as exc:
                if exc.code in _NON_RETRYABLE_HTTP_CODES:
                    raise TranslationError(
                        f"Bhashini authentication failed (HTTP {exc.code}). Verify TRANSLATION_API_KEY is a valid Dhruva inference token."
                    ) from exc
                if exc.code not in _TRANSIENT_HTTP_CODES or attempt == 2:
                    raise TranslationError(f"Bhashini service returned HTTP {exc.code}.") from exc
                delay = _parse_retry_after(getattr(exc, "headers", None)) or (0.2 * (2 ** attempt) + random.uniform(0, 0.1))
                if not _sleep_with_deadline(delay, deadline):
                    raise TranslationError("Bhashini translation request exceeded deadline.") from exc
            except error.URLError as exc:
                if attempt == 2:
                    raise TranslationError("Bhashini translation service is unavailable or timed out.") from exc
                delay = 0.2 * (2 ** attempt) + random.uniform(0, 0.1)
                if not _sleep_with_deadline(delay, deadline):
                    raise TranslationError("Bhashini translation service is unavailable or timed out.") from exc
            except json.JSONDecodeError as exc:
                raise TranslationError("Bhashini translation service returned invalid JSON.") from exc
            except Exception as exc:  # pragma: no cover - defensive wrapper
                raise TranslationError("Bhashini translation request failed.") from exc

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
    """Adapter for the MyMemory Translation API with UTF-8 chunking and optional email/key."""

    provider_name = "mymemory"
    DEFAULT_API_URL = "https://api.mymemory.translated.net/get"
    MAX_UTF8_BYTES_PER_CHUNK = 450

    def __init__(
        self,
        api_url: str | None = None,
        api_key: str | None = None,
        email: str | None = None,
        timeout: float = 20.0,
    ):
        env_url = (os.getenv("TRANSLATION_API_URL") or "").strip()
        resolved_url = api_url or (env_url if "mymemory" in env_url.lower() else self.DEFAULT_API_URL)
        self.api_url = resolved_url.strip()
        raw_key = api_key if api_key is not None else os.getenv("MYMEMORY_API_KEY")
        self.api_key = raw_key.strip() if _is_valid_credential(raw_key) else ""
        raw_email = email if email is not None else os.getenv("MYMEMORY_EMAIL")
        self.email = raw_email.strip() if _is_valid_email(raw_email) else ""
        self.timeout = min(max(float(timeout or os.getenv("TRANSLATION_TIMEOUT", "20")), 0.1), 60.0)

    def _translate_chunk(
        self,
        chunk: str,
        source_language: str,
        target_language: str,
        deadline: float,
    ) -> str:
        params: dict[str, str] = {
            "q": chunk,
            "langpair": f"{source_language.lower()}|{target_language.lower()}",
        }
        if self.api_key:
            params["key"] = self.api_key
        if self.email:
            params["de"] = self.email

        url = f"{self.api_url}?{parse.urlencode(params)}"

        payload_response = None
        for attempt in range(3):
            remaining = max(0.1, deadline - time.monotonic())
            try:
                resp = _get_keepalive_session().get(
                    url,
                    headers={"Accept": "application/json"},
                    timeout=min(self.timeout, remaining),
                )
                if resp.status_code >= 400:
                    raise error.HTTPError(
                        url,
                        resp.status_code,
                        resp.reason or "HTTP Error",
                        resp.headers,
                        None,
                    )
                payload_response = resp.json()
                break
            except error.HTTPError as exc:
                if exc.code in {401, 403}:
                    raise TranslationError(f"MyMemory authentication/access denied (HTTP {exc.code}).") from exc
                if exc.code == 400:
                    raise TranslationError("MyMemory rejected the translation request (HTTP 400).") from exc
                if exc.code not in _TRANSIENT_HTTP_CODES or attempt == 2:
                    raise TranslationError(f"MyMemory service returned HTTP {exc.code}.") from exc
                delay = _parse_retry_after(getattr(exc, "headers", None)) or (0.25 * (2 ** attempt) + random.uniform(0, 0.15))
                if not _sleep_with_deadline(delay, deadline):
                    raise TranslationError("MyMemory translation request exceeded deadline.") from exc
            except (error.URLError, requests.RequestException) as exc:
                if attempt == 2:
                    raise TranslationError("MyMemory translation service is unavailable or timed out.") from exc
                delay = 0.25 * (2 ** attempt) + random.uniform(0, 0.15)
                if not _sleep_with_deadline(delay, deadline):
                    raise TranslationError("MyMemory translation service is unavailable or timed out.") from exc
            except (json.JSONDecodeError, ValueError) as exc:
                raise TranslationError("MyMemory translation service returned invalid JSON.") from exc
            except Exception as exc:  # pragma: no cover - defensive wrapper
                raise TranslationError("MyMemory translation request failed.") from exc

        if not isinstance(payload_response, dict):
            raise TranslationError("MyMemory translation provider returned an unexpected response.")

        resp_status = payload_response.get("responseStatus", 200)
        try:
            resp_status_int = int(resp_status)
        except (TypeError, ValueError):
            resp_status_int = 500

        if resp_status_int == 429:
            raise TranslationError("MyMemory translation daily quota exceeded (HTTP 429). Try again later.")
        if resp_status_int in {401, 403}:
            raise TranslationError(
                f"MyMemory rejected the request (provider status {resp_status_int}). Verify MYMEMORY_API_KEY/MYMEMORY_EMAIL or quota."
            )
        if resp_status_int != 200:
            raise TranslationError(f"MyMemory translation failed with provider status {resp_status_int}.")

        translated = (payload_response.get("responseData") or {}).get("translatedText")
        if not isinstance(translated, str) or not translated.strip():
            raise TranslationError("MyMemory translation provider returned an empty translation result.")
        if len(translated) > 20000:
            raise TranslationError("MyMemory translation provider returned a response exceeding the supported size.")
        return translated.strip()

    def translate(self, text: str, source_language: str | None = None, target_language: str = "en") -> str:
        text = text.strip()
        if not text:
            raise TranslationError("Text cannot be empty for translation.")
        if not source_language or source_language == "auto":
            raise TranslationError("Source language code is required for MyMemory translation.")
        if source_language.lower() == target_language.lower():
            return text

        chunks = _split_utf8_chunks(text, max_bytes=self.MAX_UTF8_BYTES_PER_CHUNK)
        deadline = time.monotonic() + self.timeout
        translated_parts: list[str] = []
        for chunk in chunks:
            translated_parts.append(self._translate_chunk(chunk, source_language, target_language, deadline))
        return " ".join(translated_parts).strip()


def get_provider_name() -> str:
    provider = os.getenv("TRANSLATION_PROVIDER")
    if provider is None or not str(provider).strip():
        return "none"
    return str(provider).strip().lower() or "none"


def provider_readiness() -> dict[str, Any]:
    """Return sanitized provider readiness without sending paid translation probes."""
    name = get_provider_name()
    configured_langs = sorted(
        code.strip().lower()
        for code in os.getenv("SUPPORTED_LANGUAGES", ",".join(sorted(SUPPORTED_LANGUAGES))).split(",")
        if code.strip()
    )
    if name in {"", "none", "disabled"}:
        return {
            "status": "not_configured",
            "provider": "none",
            "configured": False,
            "reachable": False,
            "supported_languages": [],
        }
    if name == "mock":
        return {
            "status": "test_only",
            "provider": "mock",
            "configured": True,
            "reachable": False,
            "supported_languages": [],
        }
    if name == "mymemory":
        return {
            "status": "ready",
            "provider": "mymemory",
            "configured": True,
            "reachable": True,
            "supported_languages": configured_langs,
        }
    if name == "bhashini":
        has_key = _is_valid_credential(os.getenv("TRANSLATION_API_KEY"))
        return {
            "status": "ready" if has_key else "not_configured",
            "provider": "bhashini",
            "configured": has_key,
            "reachable": has_key,
            "supported_languages": configured_langs if has_key else [],
        }
    base_url = os.getenv("TRANSLATION_API_URL", "").rstrip("/")
    if not base_url or name not in {"libretranslate", "google", "google-translate"}:
        return {
            "status": "unavailable",
            "provider": name,
            "configured": bool(base_url),
            "reachable": False,
            "supported_languages": [],
        }
    headers = {}
    api_key = os.getenv("TRANSLATION_API_KEY")
    if _is_valid_credential(api_key):
        headers["Authorization"] = f"Bearer {api_key.strip()}"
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
        ready = "en" in capabilities and any(code in capabilities and "en" in capabilities[code] for code in ("hi", "te", "ta"))
        supported = sorted(
            code for code in ("en", "hi", "te", "ta")
            if (code == "en" and code in capabilities) or (code in capabilities and "en" in capabilities[code])
        )
        return {
            "status": "ready" if ready else "unavailable",
            "provider": name,
            "configured": True,
            "reachable": True,
            "supported_languages": supported,
        }
    except Exception:
        return {
            "status": "unavailable",
            "provider": name,
            "configured": True,
            "reachable": False,
            "supported_languages": [],
        }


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

    src_key = (source_language or "auto").lower()
    cached = _translation_cache.get(resolved_provider_name, src_key, "en", original)
    if cached is not None:
        return TranslationResult(
            original_text=original,
            translated_text=cached,
            performed=True,
            source_language=source_language,
            target_language="en",
            provider=resolved_provider_name,
            provider_details={"configured_provider": resolved_provider_name, "cache_hit": True},
        )

    provider = build_translation_provider(resolved_provider_name)
    try:
        translated = provider.translate(original, source_language=source_language, target_language="en")
        _translation_cache.set(resolved_provider_name, src_key, "en", original, translated)
        return TranslationResult(
            original_text=original,
            translated_text=translated,
            performed=True,
            source_language=source_language,
            target_language="en",
            provider=provider.provider_name,
            provider_details={"configured_provider": provider.provider_name, "cache_hit": False},
        )
    except TranslationError as primary_exc:
        fallback_name = None if provider_name else get_fallback_provider_name()
        if not fallback_name or fallback_name == resolved_provider_name:
            raise
        fallback_provider = build_translation_provider(fallback_name)
        translated = fallback_provider.translate(original, source_language=source_language, target_language="en")
        _translation_cache.set(fallback_provider.provider_name, src_key, "en", original, translated)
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
                "cache_hit": False,
            },
        )
