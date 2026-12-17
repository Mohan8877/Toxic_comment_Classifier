import io
from urllib.error import HTTPError, URLError

import pytest

from src.translation import (
    BhashiniTranslationAdapter,
    MockTranslationProvider,
    MyMemoryTranslationAdapter,
    TranslationError,
    build_translation_provider,
    translate_to_english,
    LibreTranslateAdapter,
    provider_readiness,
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


def test_libretranslate_adapter_validates_provider_response(monkeypatch):
    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(
        "src.translation.urllib_request.urlopen",
        lambda request, timeout: Response(b'{"translatedText":"Hello"}'),
    )
    adapter = LibreTranslateAdapter(api_url="http://translation.test")
    assert adapter.translate("नमस्ते", source_language="hi") == "Hello"


def test_libretranslate_retries_transient_failure(monkeypatch):
    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    attempts = 0

    def upstream(request, timeout):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise URLError("temporary")
        return Response(b'{"translatedText":"Hello"}')

    monkeypatch.setattr("src.translation.urllib_request.urlopen", upstream)
    monkeypatch.setattr("src.translation.time.sleep", lambda seconds: None)
    adapter = LibreTranslateAdapter(api_url="http://translation.test")
    assert adapter.translate("नमस्ते", source_language="hi") == "Hello"
    assert attempts == 2


def test_libretranslate_does_not_expose_provider_error_body(monkeypatch):
    def failed(request, timeout):
        raise HTTPError(request.full_url, 400, "bad request", {}, io.BytesIO(b"submitted comment echoed"))

    monkeypatch.setattr("src.translation.urllib_request.urlopen", failed)
    adapter = LibreTranslateAdapter(api_url="http://translation.test")
    with pytest.raises(TranslationError, match="HTTP 400") as exc:
        adapter.translate("private comment", source_language="hi")
    assert "private comment" not in str(exc.value)
    assert "echoed" not in str(exc.value)


def test_bhashini_adapter_translates_and_sends_raw_auth_header(monkeypatch):
    import json

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    captured = {}

    def fake_urlopen(req, timeout):
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return Response(
            b'{"pipelineResponse":[{"taskType":"translation","output":[{"source":"\xe0\xa4\xa8\xe0\xa4\xae\xe0\xa4\xb8\xe0\xa5\x8d\xe0\xa4\xa4\xe0\xa5\x87","target":"Hello"}]}]}'
        )

    monkeypatch.setattr("src.translation.urllib_request.urlopen", fake_urlopen)
    adapter = BhashiniTranslationAdapter(api_key="bhashini-test-key")
    result = adapter.translate("नमस्ते", source_language="hi", target_language="en")
    assert result == "Hello"
    assert captured["auth"] == "bhashini-test-key"
    assert captured["body"]["pipelineTasks"][0]["config"]["language"] == {
        "sourceLanguage": "hi",
        "targetLanguage": "en",
    }


def test_bhashini_adapter_requires_api_key(monkeypatch):
    monkeypatch.delenv("TRANSLATION_API_KEY", raising=False)
    adapter = BhashiniTranslationAdapter(api_key="")
    with pytest.raises(TranslationError, match="TRANSLATION_API_KEY"):
        adapter.translate("नमस्ते", source_language="hi")


def test_bhashini_provider_readiness(monkeypatch):
    monkeypatch.setenv("TRANSLATION_PROVIDER", "bhashini")
    monkeypatch.setenv("TRANSLATION_API_KEY", "test-key")
    status = provider_readiness()
    assert status["status"] == "ready"
    assert status["provider"] == "bhashini"
    assert status["configured"] is True


def test_bhashini_401_raises_clear_error_without_exposing_secret(monkeypatch):
    def unauthorized(req, timeout):
        raise HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b"secret-key-leaked"))

    monkeypatch.setattr("src.translation.urllib_request.urlopen", unauthorized)
    adapter = BhashiniTranslationAdapter(api_key="super-secret-token")
    with pytest.raises(TranslationError, match="HTTP 401") as exc:
        adapter.translate("नमस्ते", source_language="hi")
    assert "super-secret-token" not in str(exc.value)
    assert "secret-key-leaked" not in str(exc.value)


def test_mymemory_adapter_translates_hindi(monkeypatch):
    class FakeResp:
        status_code = 200
        reason = "OK"
        headers = {}

        def json(self):
            return {"responseStatus": 200, "responseData": {"translatedText": "You are foolish"}}

    monkeypatch.setattr("requests.Session.get", lambda self, url, headers=None, timeout=20: FakeResp())
    adapter = MyMemoryTranslationAdapter()
    assert adapter.translate("तुम मूर्ख हो", source_language="hi") == "You are foolish"


def test_mymemory_handles_invalid_json_and_empty_translation(monkeypatch):
    class BadJsonResp:
        status_code = 200
        reason = "OK"
        headers = {}

        def json(self):
            raise ValueError("not-json")

    monkeypatch.setattr("requests.Session.get", lambda self, url, headers=None, timeout=20: BadJsonResp())
    adapter = MyMemoryTranslationAdapter()
    with pytest.raises(TranslationError, match="invalid JSON"):
        adapter.translate("नमस्ते", source_language="hi")

    class EmptyResp:
        status_code = 200
        reason = "OK"
        headers = {}

        def json(self):
            return {"responseStatus": 200, "responseData": {"translatedText": "   "}}

    monkeypatch.setattr("requests.Session.get", lambda self, url, headers=None, timeout=20: EmptyResp())
    with pytest.raises(TranslationError, match="empty translation"):
        adapter.translate("नमस्ते", source_language="hi")


def test_mymemory_handles_timeout_and_quota_429(monkeypatch):
    import requests as req_lib

    monkeypatch.setattr("src.translation.time.sleep", lambda s: None)
    monkeypatch.setattr(
        "requests.Session.get",
        lambda self, url, headers=None, timeout=20: (_ for _ in ()).throw(req_lib.Timeout("timed out")),
    )
    adapter = MyMemoryTranslationAdapter()
    with pytest.raises(TranslationError, match="unavailable or timed out"):
        adapter.translate("नमस्ते", source_language="hi")

    class QuotaResp:
        status_code = 200
        reason = "OK"
        headers = {}

        def json(self):
            return {"responseStatus": 429, "responseData": {"translatedText": ""}}

    monkeypatch.setattr("requests.Session.get", lambda self, url, headers=None, timeout=20: QuotaResp())
    with pytest.raises(TranslationError, match="429"):
        adapter.translate("नमस्ते", source_language="hi")


def test_mymemory_provider_readiness(monkeypatch):
    monkeypatch.setenv("TRANSLATION_PROVIDER", "mymemory")
    status = provider_readiness()
    assert status["status"] == "ready"
    assert status["provider"] == "mymemory"
    assert "hi" in status["supported_languages"]


def test_controlled_fallback_from_bhashini_401_to_mymemory(monkeypatch):
    class FakeResp:
        status_code = 200
        reason = "OK"
        headers = {}

        def json(self):
            return {"responseStatus": 200, "responseData": {"translatedText": "Hello"}}

    def bhashini_401(req, timeout):
        raise HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b""))

    monkeypatch.setenv("TRANSLATION_PROVIDER", "bhashini")
    monkeypatch.setenv("TRANSLATION_API_KEY", "bad-token")
    monkeypatch.setenv("TRANSLATION_FALLBACK_PROVIDER", "mymemory")
    monkeypatch.setattr("src.translation.urllib_request.urlopen", bhashini_401)
    monkeypatch.setattr("requests.Session.get", lambda self, url, headers=None, timeout=20: FakeResp())

    res = translate_to_english("नमस्ते", source_language="hi")
    assert res.performed is True
    assert res.provider == "mymemory"
    assert res.translated_text == "Hello"
    assert res.provider_details["fallback_provider"] == "mymemory"
