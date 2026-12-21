"""Pure ONNX Runtime multilingual predictor (zero PyTorch/Transformers dependency)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from threading import RLock, Semaphore
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from src.v3.config import (
    LABELS,
    V3_BATCH_SIZE,
    V3_MAX_CONCURRENCY,
    V3_MAX_LENGTH,
    V3_TOXICITY_POLICY,
)
from src.v3.thresholds import (
    V3ModelUnavailableError,
    load_and_validate_thresholds,
    normalize_multilingual_text,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


class V3OnnxMultilingualPredictor:
    """Thread-safe lazy singleton ONNX Runtime predictor without PyTorch."""

    def __init__(
        self,
        model_path: str,
        onnx_path: str | None = None,
        max_length: int = V3_MAX_LENGTH,
        batch_size: int = V3_BATCH_SIZE,
        decision_policy: str = V3_TOXICITY_POLICY,
        num_threads: int | None = None,
    ):
        self.model_path = str(model_path)
        self.onnx_path = str(onnx_path or (Path(self.model_path) / "xlmr_int8.onnx"))
        self.max_length = max_length
        self.batch_size = max(1, int(batch_size))
        self.decision_policy = decision_policy if decision_policy in {"toxic_head", "any_category"} else "toxic_head"
        self.num_threads = num_threads or max(1, int(os.getenv("V3_ONNX_NUM_THREADS", "4")))
        self._lock = RLock()
        self._tok_lock = RLock()
        self._sem = Semaphore(V3_MAX_CONCURRENCY)
        self._session: ort.InferenceSession | None = None
        self._tokenizer: Tokenizer | None = None
        self._thresholds: dict[str, float] | None = None
        self._pad_id: int = 1
        self._model_id = f"{Path(self.onnx_path).stem}"

    def _validate_artifacts_present(self) -> None:
        model_dir = Path(self.model_path)
        if not model_dir.is_dir():
            raise V3ModelUnavailableError(f"ONNX model directory not found: '{self.model_path}'.")
        if not Path(self.onnx_path).is_file():
            raise V3ModelUnavailableError(f"ONNX model file not found: '{self.onnx_path}'.")
        for fname in ("config.json", "tokenizer.json", "calibrated_thresholds.json"):
            if not (model_dir / fname).is_file():
                raise V3ModelUnavailableError(f"Missing '{fname}' in '{self.model_path}'.")

    def _ensure_loaded(self) -> tuple[ort.InferenceSession, Tokenizer, dict[str, float]]:
        if self._session is not None and self._tokenizer is not None and self._thresholds is not None:
            return self._session, self._tokenizer, self._thresholds

        with self._lock:
            if self._session is not None and self._tokenizer is not None and self._thresholds is not None:
                return self._session, self._tokenizer, self._thresholds

            self._validate_artifacts_present()
            thresholds = load_and_validate_thresholds(self.model_path)

            cfg = json.loads((Path(self.model_path) / "config.json").read_text(encoding="utf-8"))
            id2label = cfg.get("id2label", {})
            ordered = [id2label.get(i, id2label.get(str(i))) for i in range(len(LABELS))]
            if ordered != LABELS:
                raise V3ModelUnavailableError(f"ONNX config id2label mismatch: {ordered} != {LABELS}")
            self._pad_id = int(cfg.get("pad_token_id", 1))

            try:
                tok = Tokenizer.from_file(str(Path(self.model_path) / "tokenizer.json"))
                tok.enable_truncation(max_length=self.max_length)
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = self.num_threads
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess = ort.InferenceSession(self.onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
            except Exception as exc:
                raise V3ModelUnavailableError(f"Failed to load ONNX Runtime session: {exc}") from exc

            self._thresholds = thresholds
            self._tokenizer = tok
            self._session = sess
            return self._session, self._tokenizer, self._thresholds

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
        if not comments:
            return []

        sess, tok, thresholds = self._ensure_loaded()
        eff_batch = max(1, int(batch_size or self.batch_size))

        normalized = [normalize_multilingual_text(c if isinstance(c, str) else "") for c in comments]
        valid_indices = [i for i, n in enumerate(normalized) if n]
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
                        tok.no_truncation()
                        raw_encs = tok.encode_batch(chunk_texts)
                        was_truncated_list = [len(e.ids) > self.max_length for e in raw_encs]
                        tok.enable_truncation(max_length=self.max_length)
                        encs = tok.encode_batch(chunk_texts)

                    max_seq = max(len(e.ids) for e in encs)
                    input_ids = np.full((len(encs), max_seq), self._pad_id, dtype=np.int64)
                    attn_mask = np.zeros((len(encs), max_seq), dtype=np.int64)
                    for r_i, enc in enumerate(encs):
                        seq_len = len(enc.ids)
                        input_ids[r_i, :seq_len] = enc.ids
                        attn_mask[r_i, :seq_len] = enc.attention_mask

                    logits = sess.run(None, {"input_ids": input_ids, "attention_mask": attn_mask})[0]
                    probs_batch = _sigmoid(logits)
                except Exception as exc:
                    raise RuntimeError(f"v3 ONNX inference failed: {exc}") from exc

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                per_item_ms = round(elapsed_ms / max(1, len(chunk_indices)), 3)

                for pos, orig_idx in enumerate(chunk_indices):
                    row = probs_batch[pos]
                    raw_probs = {lbl: float(row[i]) for i, lbl in enumerate(LABELS)}
                    is_tox, activated = self._decide_toxic(raw_probs, thresholds)
                    prob_dict = {lbl: round(raw_probs[lbl], 6) for lbl in LABELS}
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
