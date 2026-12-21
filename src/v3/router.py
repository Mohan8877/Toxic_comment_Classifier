"""Integration routing between v3 native multilingual inference (service or local) and v2 fallback."""

from __future__ import annotations

import logging
from typing import Any

import requests

from src.language_detection import SUPPORTED_LANGUAGES, detect_language
from src.metrics import calculate_toxicity_score, determine_moderation_action
from src.multilingual_pipeline import predict_multilingual_comment
from src.translation import provider_readiness
from src.v3.config import (
    get_v3_mode,
    get_v3_service_api_key,
    get_v3_service_url,
    get_v3_timeout,
    is_v3_model_enabled,
)
from src.v3.predict import REQUIRED_ARTIFACT_FILES, V3ModelUnavailableError, get_v3_predictor

logger = logging.getLogger("classify.v3.router")


class V3ServiceUnavailableError(RuntimeError):
    """Raised when v3 multilingual inference service or model is unreachable or degraded."""


def _detect_language_metadata(comment: str, language: str | None) -> tuple[str, str, float | None]:
    if language and language.strip():
        hint = language.strip().lower()
        return language.strip(), hint, 1.0
    try:
        det = detect_language(comment)
        if det.language_code and det.language_code != "und":
            return det.language_name, det.language_code, det.confidence
    except Exception:
        pass
    return "Multilingual", "multilingual", None


def check_v3_multilingual_readiness() -> dict[str, Any]:
    """Return readiness payload for GET /health/translations respecting v3 toggle."""
    if not is_v3_model_enabled():
        return provider_readiness()

    mode = get_v3_mode()
    supported = sorted(SUPPORTED_LANGUAGES)
    if mode == "service":
        url = get_v3_service_url()
        if not url:
            return {
                "status": "not_configured",
                "provider": "CLASSiFY XLM-RoBERTa",
                "configured": False,
                "reachable": False,
                "supported_languages": supported,
                "mode": "v3_native_service",
                "v3_enabled": True,
                "model_id": "classify_v3_xlmr",
            }
        headers = {}
        key = get_v3_service_api_key()
        if key:
            headers["X-Service-Key"] = key
        try:
            resp = requests.get(f"{url}/health", headers=headers, timeout=min(5.0, get_v3_timeout()))
            if resp.status_code == 200:
                data = resp.json()
                ok = data.get("status") == "ok"
                return {
                    "status": "ready" if ok else "unavailable",
                    "provider": "CLASSiFY XLM-RoBERTa",
                    "configured": True,
                    "reachable": ok,
                    "supported_languages": supported,
                    "mode": "v3_native_service",
                    "v3_enabled": True,
                    "model_id": data.get("model_id", "classify_v3_xlmr"),
                }
        except Exception as exc:
            logger.warning("v3 multilingual service health check failed (%s)", type(exc).__name__)
        return {
            "status": "unavailable",
            "provider": "CLASSiFY XLM-RoBERTa",
            "configured": True,
            "reachable": False,
            "supported_languages": supported,
            "mode": "v3_native_service",
            "v3_enabled": True,
            "model_id": "classify_v3_xlmr",
        }

    # Local mode readiness check (without forcing model weights into memory on health probe)
    from pathlib import Path

    predictor = get_v3_predictor()
    model_dir = Path(predictor.model_path)
    ok = model_dir.is_dir() and all((model_dir / f).is_file() for f in REQUIRED_ARTIFACT_FILES)
    return {
        "status": "ready" if ok else "unavailable",
        "provider": "CLASSiFY XLM-RoBERTa",
        "configured": True,
        "reachable": ok,
        "supported_languages": supported,
        "mode": "v3_native_local",
        "v3_enabled": True,
        "model_id": model_dir.name,
    }


def _call_multilingual_service(comment: str, language_code: str | None) -> dict[str, Any]:
    url = get_v3_service_url()
    if not url:
        raise V3ServiceUnavailableError("V3_MULTILINGUAL_SERVICE_URL is not configured.")
    headers = {"Content-Type": "application/json"}
    key = get_v3_service_api_key()
    if key:
        headers["X-Service-Key"] = key
    timeout_s = get_v3_timeout()
    try:
        resp = requests.post(
            f"{url}/predict",
            json={"comment": comment, "language": language_code},
            headers=headers,
            timeout=timeout_s,
        )
    except requests.Timeout as exc:
        raise V3ServiceUnavailableError("Multilingual inference service timed out.") from exc
    except requests.RequestException as exc:
        raise V3ServiceUnavailableError(f"Multilingual inference service unreachable ({type(exc).__name__}).") from exc

    if resp.status_code == 200:
        return resp.json()
    if resp.status_code == 401:
        raise V3ServiceUnavailableError("Multilingual inference service rejected internal credentials.")
    if resp.status_code in {400, 422}:
        raise ValueError("Invalid comment payload for multilingual inference service.")
    raise V3ServiceUnavailableError(f"Multilingual inference service returned HTTP {resp.status_code}.")


def classify_comment_v3_or_fallback(comment: str, language: str | None = None) -> dict[str, Any]:
    """
    Use the native v3 multilingual XLM-RoBERTa model ONLY for multilingual comment
    analysis when V3_MULTILINGUAL_MODEL_ENABLED=true; otherwise preserve existing
    v2 translation + DistilBERT pipeline behavior.
    """
    if is_v3_model_enabled():
        lang_name, lang_code, lang_conf = _detect_language_metadata(comment, language)
        mode = get_v3_mode()
        if mode == "service":
            detailed = _call_multilingual_service(comment, lang_code)
        else:
            detailed = get_v3_predictor().predict_one_detailed(comment, language=lang_code)

        if detailed.get("classification_status") == "empty_input":
            raise ValueError("Comment cannot be empty or whitespace only.")
        if detailed.get("classification_status") == "inference_failed":
            raise V3ModelUnavailableError("Multilingual model inference failed.")

        categories = detailed["probabilities"]
        score = calculate_toxicity_score(categories)
        return {
            "pipeline": "v3_native_multilingual",
            "original_comment": comment.strip(),
            "detected_language": lang_name,
            "detected_language_code": lang_code,
            "language_confidence": lang_conf,
            "translated_comment": None,
            "translation_performed": False,
            "translation_provider": "none",
            "translation_status": "not_required",
            "processing_language": lang_code,
            "categories": categories,
            "thresholds": detailed.get("thresholds"),
            "activated_labels": detailed.get("activated_labels"),
            "toxicity_score": score,
            "is_toxic": bool(detailed.get("is_toxic")),
            "moderation_action": determine_moderation_action(score),
            "decision_policy": detailed.get("decision_policy"),
            "was_truncated": detailed.get("was_truncated"),
            "latency_ms": detailed.get("latency_ms"),
            "selected_language": language.strip() if language and language.strip() else None,
            "classification_status": detailed.get("classification_status"),
            "model_version": detailed.get("model_id", "classify_v3_xlmr"),
        }

    v2_res = predict_multilingual_comment(comment, language=language)
    return {
        "pipeline": "v2_translation_distilbert",
        **v2_res,
    }
