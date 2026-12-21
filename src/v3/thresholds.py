"""Shared threshold validation and exception types for CLASSiFY v3.0 (framework-free)."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from pathlib import Path

from src.v3.config import LABELS

_STRIP_FORMAT_RE = re.compile(r"[\u200b\u200e\u200f\u202a-\u202e\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_.\-]+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\-\s]{7,}\d)(?!\w)")


def normalize_multilingual_text(text: str) -> str:
    """Multilingual-safe NFC normalization preserving Indic ZWJ/ZWNJ, emojis, and casing."""
    if not isinstance(text, str):
        return ""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = _STRIP_FORMAT_RE.sub("", cleaned)
    cleaned = _EMAIL_RE.sub("[EMAIL]", cleaned)
    cleaned = _URL_RE.sub("[URL]", cleaned)
    cleaned = _MENTION_RE.sub("@user", cleaned)
    cleaned = _PHONE_RE.sub("[PHONE]", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned

REQUIRED_ARTIFACT_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "calibrated_thresholds.json",
)


class V3ModelDisabledError(RuntimeError):
    """Raised when v3 inference is invoked while V3_MULTILINGUAL_MODEL_ENABLED=false."""


class V3ModelUnavailableError(RuntimeError):
    """Raised when v3 model artifacts are missing, unreadable, or invalid."""


def load_and_validate_thresholds(model_path: str | Path) -> dict[str, float]:
    """Load calibrated thresholds from JSON and validate label ordering and bounds."""
    thresh_path = Path(model_path) / "calibrated_thresholds.json"
    if not thresh_path.is_file():
        raise V3ModelUnavailableError(f"Missing calibrated_thresholds.json in '{model_path}'.")
    try:
        raw = json.loads(thresh_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise V3ModelUnavailableError(f"Invalid calibrated_thresholds.json in '{model_path}': {exc}") from exc

    if not isinstance(raw, dict):
        raise V3ModelUnavailableError("calibrated_thresholds.json must be a JSON object.")

    missing = [lbl for lbl in LABELS if lbl not in raw]
    if missing:
        raise V3ModelUnavailableError(f"calibrated_thresholds.json missing labels: {missing}")

    validated: dict[str, float] = {}
    for lbl in LABELS:
        val = raw[lbl]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise V3ModelUnavailableError(f"Invalid threshold value for '{lbl}': {val!r}")
        fval = float(val)
        if not (0.0 < fval < 1.0):
            raise V3ModelUnavailableError(f"Threshold for '{lbl}' out of (0, 1) bounds: {fval}")
        validated[lbl] = fval
    return validated
