"""Thread-safe inference wrapper for the isolated multilingual service (PyTorch default or experimental ONNX INT8)."""

from __future__ import annotations

import os
from pathlib import Path
from threading import RLock
from typing import Any

from src.v3.config import V3_MAX_LENGTH, V3_MODEL_PATH, V3_TOXICITY_POLICY

_SERVICE_LOCK = RLock()
_SERVICE_PREDICTOR: Any = None


def get_inference_runtime() -> str:
    runtime = os.getenv("V3_INFERENCE_RUNTIME", "pytorch").strip().lower()
    return runtime if runtime in {"pytorch", "onnx_int8"} else "pytorch"


def get_service_batch_size() -> int:
    return max(1, min(64, int(os.getenv("MULTILINGUAL_SERVICE_MAX_BATCH_SIZE", "16"))))


def get_service_timeout_seconds() -> float:
    return max(1.0, float(os.getenv("MULTILINGUAL_SERVICE_TIMEOUT", os.getenv("V3_MULTILINGUAL_TIMEOUT", "30"))))


def get_service_predictor() -> Any:
    """Return the process-wide lazy singleton predictor for the configured runtime."""
    global _SERVICE_PREDICTOR
    if _SERVICE_PREDICTOR is not None:
        return _SERVICE_PREDICTOR
    with _SERVICE_LOCK:
        if _SERVICE_PREDICTOR is None:
            runtime = get_inference_runtime()
            model_path = os.getenv("V3_MODEL_PATH", V3_MODEL_PATH)
            max_len = int(os.getenv("V3_MAX_LENGTH", str(V3_MAX_LENGTH)))
            bs = get_service_batch_size()
            policy = os.getenv("V3_TOXICITY_POLICY", V3_TOXICITY_POLICY)

            if runtime == "onnx_int8":
                from src.v3.onnx_predict import V3OnnxMultilingualPredictor

                default_onnx = str(Path(model_path) / "xlmr_int8.onnx")
                if not Path(default_onnx).is_file():
                    alt_onnx = Path(model_path).parent / "optimized" / "xlmr_int8.onnx"
                    if alt_onnx.is_file():
                        default_onnx = str(alt_onnx)
                onnx_path = os.getenv("V3_ONNX_MODEL_PATH", default_onnx)
                _SERVICE_PREDICTOR = V3OnnxMultilingualPredictor(
                    model_path=model_path,
                    onnx_path=onnx_path,
                    max_length=max_len,
                    batch_size=bs,
                    decision_policy=policy,
                )
            else:
                from src.v3.predict import V3MultilingualPredictor

                _SERVICE_PREDICTOR = V3MultilingualPredictor(
                    model_path=model_path,
                    max_length=max_len,
                    batch_size=bs,
                    decision_policy=policy,
                    require_enabled=False,
                )
        return _SERVICE_PREDICTOR


def reset_service_predictor() -> None:
    """Reset the cached predictor (intended for unit tests only)."""
    global _SERVICE_PREDICTOR
    with _SERVICE_LOCK:
        _SERVICE_PREDICTOR = None
