"""Independently selectable v3.0 native multilingual predictor (isolated from v2 exp_v1_tuned)."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from threading import RLock, Semaphore
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.v3.config import (
    LABELS,
    V3_BATCH_SIZE,
    V3_MAX_CONCURRENCY,
    V3_MAX_LENGTH,
    V3_MODEL_PATH,
    V3_TOXICITY_POLICY,
    is_v3_model_enabled,
)
from src.v3.dataset import normalize_multilingual_text


class V3ModelDisabledError(RuntimeError):
    """Raised when v3 inference is invoked while V3_MULTILINGUAL_MODEL_ENABLED=false."""


class V3ModelUnavailableError(RuntimeError):
    """Raised when v3 model artifacts are missing, unreadable, or invalid."""


REQUIRED_ARTIFACT_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "calibrated_thresholds.json",
)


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


class V3MultilingualPredictor:
    """Thread-safe lazy loader and batched local-only CPU/GPU predictor for CLASSiFY v3.0."""

    def __init__(
        self,
        model_path: str | None = None,
        max_length: int = V3_MAX_LENGTH,
        batch_size: int = V3_BATCH_SIZE,
        decision_policy: str = V3_TOXICITY_POLICY,
        require_enabled: bool = True,
    ):
        self.model_path = str(model_path or V3_MODEL_PATH)
        self.max_length = max_length
        self.batch_size = max(1, int(batch_size))
        self.decision_policy = decision_policy if decision_policy in {"toxic_head", "any_category"} else "toxic_head"
        self.require_enabled = require_enabled
        self._lock = RLock()
        self._tok_lock = RLock()
        self._sem = Semaphore(V3_MAX_CONCURRENCY)
        self._model: Any = None
        self._tokenizer: Any = None
        self._thresholds: dict[str, float] | None = None
        self._model_id = Path(self.model_path).name

    def _validate_artifacts_present(self) -> None:
        if not os.path.isdir(self.model_path):
            raise V3ModelUnavailableError(
                f"v3 model artifacts directory not found at '{self.model_path}'."
            )
        missing = [f for f in REQUIRED_ARTIFACT_FILES if not os.path.isfile(os.path.join(self.model_path, f))]
        if missing:
            raise V3ModelUnavailableError(
                f"v3 model directory '{self.model_path}' is missing required files: {missing}"
            )

    def _ensure_loaded(self) -> tuple[Any, Any, dict[str, float]]:
        if self.require_enabled and not is_v3_model_enabled():
            raise V3ModelDisabledError(
                "CLASSiFY v3.0 native multilingual model is disabled (set V3_MULTILINGUAL_MODEL_ENABLED=true)."
            )
        if self._model is not None and self._tokenizer is not None and self._thresholds is not None:
            return self._model, self._tokenizer, self._thresholds

        with self._lock:
            if self._model is not None and self._tokenizer is not None and self._thresholds is not None:
                return self._model, self._tokenizer, self._thresholds

            self._validate_artifacts_present()
            thresholds = load_and_validate_thresholds(self.model_path)

            try:
                tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
                model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_path, local_files_only=True
                )
            except Exception as exc:
                raise V3ModelUnavailableError(
                    f"Failed to load local v3 model/tokenizer from '{self.model_path}': {exc}"
                ) from exc

            if getattr(model.config, "num_labels", None) != len(LABELS):
                raise V3ModelUnavailableError(
                    f"Model num_labels ({getattr(model.config, 'num_labels', None)}) != {len(LABELS)}"
                )
            id2label = getattr(model.config, "id2label", {}) or {}
            ordered = [id2label.get(i, id2label.get(str(i))) for i in range(len(LABELS))]
            if ordered != LABELS:
                raise V3ModelUnavailableError(
                    f"Model id2label ordering {ordered} does not match expected {LABELS}"
                )

            model.eval()
            self._thresholds = thresholds
            self._tokenizer = tokenizer
            self._model = model
            return self._model, self._tokenizer, self._thresholds

    def _decide_toxic(self, probs: dict[str, float], thresholds: dict[str, float]) -> tuple[bool, list[str]]:
        activated = [lbl for lbl in LABELS if probs[lbl] >= thresholds[lbl]]
        if self.decision_policy == "toxic_head":
            return probs["toxic"] >= thresholds["toxic"], activated
        return len(activated) > 0, activated

    def predict_detailed_batch(
        self,
        comments: list[str],
        languages: list[str | None] | None = None,
        batch_size: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run local batched inference and return structured per-comment results."""
        if not comments:
            return []

        model, tokenizer, thresholds = self._ensure_loaded()
        eff_batch = max(1, int(batch_size or self.batch_size))

        normalized: list[str] = []
        valid_indices: list[int] = []
        for idx, raw in enumerate(comments):
            norm = normalize_multilingual_text(raw if isinstance(raw, str) else "")
            normalized.append(norm)
            if norm:
                valid_indices.append(idx)

        results: list[dict[str, Any] | None] = [None] * len(comments)
        for idx, raw in enumerate(comments):
            if not normalized[idx]:
                lang = languages[idx] if languages and idx < len(languages) else None
                results[idx] = {
                    "original_comment": raw if isinstance(raw, str) else "",
                    "model_id": self._model_id,
                    "detected_language": lang,
                    "probabilities": {lbl: 0.0 for lbl in LABELS},
                    "thresholds": dict(thresholds),
                    "activated_labels": [],
                    "is_toxic": False,
                    "decision_policy": self.decision_policy,
                    "was_truncated": False,
                    "latency_ms": 0.0,
                    "classification_status": "empty_input",
                }

        if not valid_indices:
            return [r for r in results if r is not None]

        with self._sem:
            for start in range(0, len(valid_indices), eff_batch):
                chunk_indices = valid_indices[start : start + eff_batch]
                chunk_texts = [normalized[i] for i in chunk_indices]
                t0 = time.perf_counter()
                try:
                    with self._tok_lock:
                        probe_enc = tokenizer(
                            chunk_texts,
                            truncation=True,
                            max_length=self.max_length + 1,
                            add_special_tokens=True,
                        )
                        was_truncated_list = [len(ids) > self.max_length for ids in probe_enc["input_ids"]]
                        enc = tokenizer(
                            chunk_texts,
                            truncation=True,
                            max_length=self.max_length,
                            padding=True,
                            return_tensors="pt",
                        )
                    with torch.inference_mode():
                        logits = model(**enc).logits
                        probs_batch = torch.sigmoid(logits).cpu().tolist()
                except Exception as exc:
                    raise RuntimeError(f"v3 local inference failed: {exc}") from exc

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                per_item_ms = round(elapsed_ms / max(1, len(chunk_indices)), 3)

                for pos, orig_idx in enumerate(chunk_indices):
                    row = probs_batch[pos]
                    prob_dict = {lbl: round(float(row[i]), 6) for i, lbl in enumerate(LABELS)}
                    is_tox, activated = self._decide_toxic(prob_dict, thresholds)
                    lang = languages[orig_idx] if languages and orig_idx < len(languages) else None
                    results[orig_idx] = {
                        "original_comment": comments[orig_idx],
                        "model_id": self._model_id,
                        "detected_language": lang,
                        "probabilities": prob_dict,
                        "thresholds": dict(thresholds),
                        "activated_labels": activated,
                        "is_toxic": is_tox,
                        "decision_policy": self.decision_policy,
                        "was_truncated": bool(was_truncated_list[pos]),
                        "latency_ms": per_item_ms,
                        "classification_status": "classified",
                    }

        return [r for r in results if r is not None]

    def predict_one_detailed(self, comment: str, language: str | None = None) -> dict[str, Any]:
        return self.predict_detailed_batch([comment], languages=[language])[0]

    def predict_batch(self, comments: list[str]) -> list[dict[str, float]]:
        return [item["probabilities"] for item in self.predict_detailed_batch(comments)]

    def predict_one(self, comment: str) -> dict[str, float]:
        return self.predict_batch([comment])[0]


_DEFAULT_V3_PREDICTOR = V3MultilingualPredictor()


def get_v3_predictor() -> V3MultilingualPredictor:
    """Return the process-wide lazy singleton V3MultilingualPredictor."""
    return _DEFAULT_V3_PREDICTOR


def predict_comment_v3(comment: str) -> dict[str, float]:
    return _DEFAULT_V3_PREDICTOR.predict_one(comment)
