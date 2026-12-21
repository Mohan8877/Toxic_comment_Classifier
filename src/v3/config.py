"""Configuration for CLASSiFY v3.0 native multilingual toxicity models."""

from __future__ import annotations

import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
V3_CONFIG_PATH = BASE_DIR / "configs" / "v3" / "multilingual_v3.json"
V3_MODELS_DIR = BASE_DIR / "models" / "multilingual_experiments"
V3_DATA_DIR = BASE_DIR / "data" / "v3"

LABELS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]

V3_MODEL_PATH = os.getenv("V3_MODEL_PATH", str(V3_MODELS_DIR / "v3" / "classify_v3_xlmr"))
V3_MAX_LENGTH = int(os.getenv("V3_MAX_LENGTH", "192"))
V3_BATCH_SIZE = max(1, int(os.getenv("V3_BATCH_SIZE", "16")))
V3_MAX_CONCURRENCY = max(1, int(os.getenv("V3_MAX_CONCURRENCY", "2")))
V3_TOXICITY_POLICY = os.getenv("V3_TOXICITY_POLICY", "toxic_head").strip().lower()


def is_v3_model_enabled() -> bool:
    """Return True only when V3_MULTILINGUAL_MODEL_ENABLED is explicitly enabled."""
    return os.getenv("V3_MULTILINGUAL_MODEL_ENABLED", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def get_v3_mode() -> str:
    """Return 'service' (default) or 'local' for v3 multilingual inference."""
    mode = os.getenv("V3_MULTILINGUAL_MODE", "service").strip().lower()
    return mode if mode in {"service", "local"} else "service"


def get_v3_service_url() -> str:
    return os.getenv("V3_MULTILINGUAL_SERVICE_URL", "").strip().rstrip("/")


def get_v3_service_api_key() -> str:
    return os.getenv("V3_MULTILINGUAL_SERVICE_API_KEY", "").strip()


def get_v3_timeout() -> float:
    return max(1.0, float(os.getenv("V3_MULTILINGUAL_TIMEOUT", "30")))


def load_v3_config() -> dict:
    """Load the declarative v3.0 experiment configuration."""
    if not V3_CONFIG_PATH.exists():
        return {}
    return json.loads(V3_CONFIG_PATH.read_text(encoding="utf-8"))
