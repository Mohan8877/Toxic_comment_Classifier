from __future__ import annotations

import os
from threading import RLock, Semaphore
from typing import Any

import torch
from transformers import AutoTokenizer, DistilBertForSequenceClassification

from src.config import (
    INFERENCE_BATCH_SIZE,
    INFERENCE_MAX_CONCURRENCY,
    LABELS,
    MODEL_INPUT_LENGTH,
    MODEL_PATH,
    TOKENIZER_PATH,
)
from src.preprocessing import preprocess_text

_model = None
_tokenizer = None
_model_lock = RLock()
_tokenizer_lock = RLock()
_inference_sem = Semaphore(INFERENCE_MAX_CONCURRENCY)


class ModelUnavailableError(RuntimeError):
    """Configured model or tokenizer artifacts could not be loaded."""


class InvalidCommentError(ValueError):
    """Comment input does not meet the inference contract."""


def load_model() -> Any:
    global _model
    if not os.path.isdir(MODEL_PATH):
        raise FileNotFoundError(
            f"Model artifacts are missing at '{MODEL_PATH}'. Expected a versioned DistilBERT checkpoint directory."
        )
    if not os.path.isdir(TOKENIZER_PATH):
        raise FileNotFoundError(
            f"Tokenizer artifacts are missing at '{TOKENIZER_PATH}'. Expected the tokenizer directory for the same checkpoint."
        )

    if _model is None:
        with _model_lock:
            if _model is None:
                try:
                    _model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
                    _model.eval()
                except Exception as exc:  # pragma: no cover - defensive wrapper for real runtime errors
                    raise ModelUnavailableError(
                        f"Unable to load model from '{MODEL_PATH}'. Confirm the directory contains a compatible DistilBERT checkpoint."
                    ) from exc
    return _model


def load_tokenizer() -> Any:
    global _tokenizer
    if _tokenizer is None:
        with _tokenizer_lock:
            if _tokenizer is None:
                try:
                    _tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
                except Exception as exc:  # pragma: no cover - defensive wrapper for real runtime errors
                    raise ModelUnavailableError(
                        f"Unable to load tokenizer from '{TOKENIZER_PATH}'. Confirm the tokenizer files match the model checkpoint."
                    ) from exc
    return _tokenizer


def _validate_comment(comment: str) -> str:
    if not isinstance(comment, str):
        raise TypeError("Comment must be a string.")
    text = comment.strip()
    if not text:
        raise InvalidCommentError("Comment text cannot be empty.")
    if len(text) > 5000:
        raise InvalidCommentError("Comment text exceeds the maximum supported length of 5000 characters.")
    return text


def _encode_comment(comment: str):
    text = preprocess_text(_validate_comment(comment))
    tokenizer = load_tokenizer()
    return tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=MODEL_INPUT_LENGTH,
        return_tensors="pt",
        return_token_type_ids=False,
    )


def predict_comment(comment: str) -> dict[str, float]:
    model = load_model()
    model.eval()
    encodings = _encode_comment(comment)
    with _inference_sem:
        with torch.inference_mode():
            logits = model(**encodings).logits[0]
    probs = torch.sigmoid(logits)

    if probs.numel() != len(LABELS):
        raise RuntimeError(f"Expected {len(LABELS)} probabilities but received {probs.numel()}.")
    if not torch.isfinite(probs).all():
        raise RuntimeError("Model produced non-finite probabilities; inference failed.")

    values = probs.detach().cpu().tolist()
    return {label: float(prob) for label, prob in zip(LABELS, values)}


def predict_comments_batch(
    comments: list[str],
    batch_size: int | None = None,
) -> list[dict[str, float]]:
    """
    Run batched DistilBERT inference preserving exact input order and
    producing results equivalent to predict_comment().
    """
    if not comments:
        return []

    cleaned = [preprocess_text(_validate_comment(c)) for c in comments]
    model = load_model()
    model.eval()
    tokenizer = load_tokenizer()
    bs = max(1, int(batch_size or INFERENCE_BATCH_SIZE))

    results: list[dict[str, float]] = []
    for start in range(0, len(cleaned), bs):
        chunk = cleaned[start : start + bs]
        encodings = tokenizer(
            chunk,
            truncation=True,
            padding=True,
            max_length=MODEL_INPUT_LENGTH,
            return_tensors="pt",
            return_token_type_ids=False,
        )
        with _inference_sem:
            with torch.inference_mode():
                logits = model(**encodings).logits
        probs = torch.sigmoid(logits)
        if probs.ndim != 2 or probs.shape[1] != len(LABELS):
            raise RuntimeError(
                f"Expected batch output shape (*, {len(LABELS)}), got {tuple(probs.shape)}."
            )
        if not torch.isfinite(probs).all():
            raise RuntimeError("Model produced non-finite probabilities during batch inference.")
        rows = probs.detach().cpu().tolist()
        for row in rows:
            results.append({label: float(prob) for label, prob in zip(LABELS, row)})

    return results
