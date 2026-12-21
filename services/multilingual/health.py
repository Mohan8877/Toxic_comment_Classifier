"""Readiness and health checks for the isolated multilingual inference service."""

from __future__ import annotations

import time
from pathlib import Path

from services.multilingual.inference import get_inference_runtime, get_service_predictor
from src.v3.thresholds import REQUIRED_ARTIFACT_FILES, V3ModelUnavailableError

_STARTED_AT = time.monotonic()


def get_uptime_seconds() -> float:
    return round(time.monotonic() - _STARTED_AT, 2)


def check_artifacts_status() -> tuple[bool, str, str | None]:
    predictor = get_service_predictor()
    model_dir = Path(predictor.model_path)
    model_id = getattr(predictor, "_model_id", model_dir.name)
    if not model_dir.is_dir():
        return False, model_id, f"Model directory missing: {model_dir}"

    if get_inference_runtime() == "onnx_int8":
        onnx_path = Path(getattr(predictor, "onnx_path", model_dir / "xlmr_int8.onnx"))
        if not onnx_path.is_file():
            return False, model_id, f"Missing ONNX model file: {onnx_path}"
        req = ("config.json", "tokenizer.json", "calibrated_thresholds.json")
        missing = [f for f in req if not (model_dir / f).is_file()]
    else:
        missing = [f for f in REQUIRED_ARTIFACT_FILES if not (model_dir / f).is_file()]

    if missing:
        return False, model_id, f"Missing required model artifacts: {missing}"
    return True, model_id, None


def ensure_service_ready() -> tuple[bool, str, str | None]:
    ok, model_id, detail = check_artifacts_status()
    if not ok:
        return False, model_id, detail
    predictor = get_service_predictor()
    try:
        predictor._ensure_loaded()
        return True, model_id, None
    except V3ModelUnavailableError as exc:
        return False, model_id, str(exc)
    except Exception as exc:
        return False, model_id, f"Model initialization failed ({type(exc).__name__})"


def is_model_loaded() -> bool:
    predictor = get_service_predictor()
    has_engine = getattr(predictor, "_model", None) is not None or getattr(predictor, "_session", None) is not None
    return has_engine and predictor._tokenizer is not None and predictor._thresholds is not None
