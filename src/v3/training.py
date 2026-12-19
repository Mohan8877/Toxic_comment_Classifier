"""Modular training pipeline with masked BCEWithLogitsLoss for CLASSiFY v3.0."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from src.v3.config import LABELS


def compute_pos_weights(
    y: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    max_weight: float = 25.0,
) -> list[float]:
    """Compute bounded positive-class weights (neg / pos) using ONLY known training labels (mask == 1)."""
    if y.ndim != 2 or y.shape[1] != len(LABELS):
        raise ValueError(f"Expected (N, {len(LABELS)}) label matrix, got {y.shape}")
    if mask is not None and mask.shape != y.shape:
        raise ValueError(f"Mask shape {mask.shape} does not match labels {y.shape}")

    weights: list[float] = []
    for idx in range(len(LABELS)):
        if mask is not None:
            known = mask[:, idx] > 0
            col = y[known, idx]
        else:
            col = y[:, idx]
        total = float(len(col))
        if total <= 0.0:
            weights.append(1.0)
            continue
        pos = float(np.sum(col > 0))
        if pos <= 0.0:
            weights.append(1.0)
        else:
            neg = max(0.0, total - pos)
            weights.append(round(min(max_weight, max(1.0, neg / pos)), 4))
    return weights


def masked_bce_with_logits_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Compute BCEWithLogitsLoss averaged over known labels (mask > 0).
    Unknown labels (mask == 0) contribute strictly zero loss and zero gradient.
    """
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=pos_weight.to(logits.device) if pos_weight is not None else None,
        reduction="none",
    )
    masked = bce * mask
    denom = mask.sum().clamp(min=1.0)
    return masked.sum() / denom


class MultilabelToxicityDataset(Dataset):
    """PyTorch dataset for tokenized multi-label toxicity classification with dynamic padding support."""

    def __init__(
        self,
        texts: list[str],
        labels: np.ndarray,
        tokenizer,
        max_length: int = 192,
        masks: np.ndarray | None = None,
    ):
        self.texts = texts
        self.labels = labels.astype(np.float32)
        self.masks = masks.astype(np.float32) if masks is not None else np.ones_like(self.labels, dtype=np.float32)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        item["label_mask"] = torch.tensor(self.masks[idx], dtype=torch.float32)
        return item


def dynamic_padding_collate_fn(tokenizer):
    """Collate function that pads each batch to the longest sequence in that batch."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    def _collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_len = max(item["input_ids"].size(0) for item in batch)
        input_ids, attn_masks, labels, label_masks = [], [], [], []
        for item in batch:
            pad_len = max_len - item["input_ids"].size(0)
            if pad_len > 0:
                input_ids.append(torch.cat([item["input_ids"], torch.full((pad_len,), pad_id, dtype=torch.long)]))
                attn_masks.append(torch.cat([item["attention_mask"], torch.zeros(pad_len, dtype=torch.long)]))
            else:
                input_ids.append(item["input_ids"])
                attn_masks.append(item["attention_mask"])
            labels.append(item["labels"])
            label_masks.append(item["label_mask"])
        return {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attn_masks),
            "labels": torch.stack(labels),
            "label_mask": torch.stack(label_masks),
        }

    return _collate
