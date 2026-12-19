"""Multilingual-safe cleaning, label-masking harmonization, and leakage-resistant splitting for CLASSiFY v3.0."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from src.v3.config import LABELS

MASK_COLUMNS = [f"mask_{lbl}" for lbl in LABELS]

# Strip directional/BOM formatting marks ONLY; preserve \u200c (ZWNJ) & \u200d (ZWJ) for Indic scripts!
_STRIP_FORMAT_RE = re.compile(r"[\u200b\u200e\u200f\u202a-\u202e\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_.\-]+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\-\s]{7,}\d)(?!\w)")
_NEAR_DUP_RE = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_multilingual_text(text: str) -> str:
    """
    Multilingual-safe normalization:
    - Unicode NFC normalization
    - Preserves Indic ZWJ/ZWNJ (U+200C, U+200D), emojis, regional slang, and casing
    - Normalizes URLs -> [URL], @mentions -> @user, emails -> [EMAIL], phones -> [PHONE]
    """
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


def detect_script_and_codemix(text: str) -> tuple[str, bool]:
    """Identify primary Unicode script and whether text mixes Latin with a non-Latin script."""
    counts: dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            k = "Devanagari"
        elif 0x0C00 <= cp <= 0x0C7F:
            k = "Telugu"
        elif 0x0B80 <= cp <= 0x0BFF:
            k = "Tamil"
        elif 0x0C80 <= cp <= 0x0CFF:
            k = "Kannada"
        elif 0x0D00 <= cp <= 0x0D7F:
            k = "Malayalam"
        elif 0x0980 <= cp <= 0x09FF:
            k = "Bengali"
        elif 0x0600 <= cp <= 0x06FF:
            k = "Arabic"
        elif 0x0400 <= cp <= 0x04FF:
            k = "Cyrillic"
        elif 0x3040 <= cp <= 0x30FF:
            k = "Japanese"
        elif 0xAC00 <= cp <= 0xD7AF:
            k = "Hangul"
        elif 0x4E00 <= cp <= 0x9FFF:
            k = "CJK"
        elif ch.isalpha() and cp < 0x0250:
            k = "Latin"
        elif ch.isalpha():
            k = "Other"
        else:
            continue
        counts[k] = counts.get(k, 0) + 1
    if not counts:
        return "NonAlphabetic", False
    primary = max(counts, key=counts.get)
    non_latin_alpha = sum(v for k, v in counts.items() if k != "Latin")
    latin_alpha = counts.get("Latin", 0)
    is_mixed = latin_alpha >= 3 and non_latin_alpha >= 3
    return primary, is_mixed


def near_duplicate_key(text: str) -> str:
    """Canonical grouping key for near-duplicate texts (prevents train/val/test leakage)."""
    lowered = _NEAR_DUP_RE.sub(" ", text.lower())
    collapsed = _WHITESPACE_RE.sub(" ", lowered).strip()
    return hashlib.sha1(collapsed.encode("utf-8")).hexdigest()[:16]


def stable_sample_id(source: str, language: str, text: str) -> str:
    return hashlib.sha1(f"{source}::{language}::{text}".encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class DatasetStats:
    total_rows: int
    unique_rows: int
    languages: dict[str, int]
    toxic_rate: float
    label_counts: dict[str, int]
    known_label_counts: dict[str, int]


def harmonize_dataframe(
    df: pd.DataFrame,
    *,
    text_col: str = "comment_text",
    lang_col: str | None = "language",
    default_language: str = "en",
    source_name: str = "jigsaw",
    mask_missing_labels: bool = True,
) -> pd.DataFrame:
    """Normalize a 6-label dataframe into the canonical masked v3 schema."""
    if text_col not in df.columns:
        raise ValueError(f"Expected text column '{text_col}' in dataframe.")

    out = pd.DataFrame()
    out["text"] = df[text_col].astype(str).map(normalize_multilingual_text)
    if lang_col and lang_col in df.columns:
        out["language"] = df[lang_col].fillna(default_language).astype(str).str.strip().str.lower()
    else:
        out["language"] = default_language
    out["source_dataset"] = source_name
    out["provenance"] = source_name
    out["original_label"] = "multilabel_6"

    for label in LABELS:
        if label in df.columns:
            out[label] = pd.to_numeric(df[label], errors="coerce").fillna(0).clip(0, 1).astype(int)
            out[f"mask_{label}"] = 1
        else:
            out[label] = 0
            out[f"mask_{label}"] = 0 if mask_missing_labels else 1

    out = out[out["text"].str.len() > 0].copy()
    scripts_mixed = [detect_script_and_codemix(t) for t in out["text"]]
    out["script"] = [s for s, _ in scripts_mixed]
    out["is_code_mixed"] = [m for _, m in scripts_mixed]
    out["near_dup_group"] = [near_duplicate_key(t) for t in out["text"]]
    out["sample_id"] = [
        stable_sample_id(src, lang, txt)
        for src, lang, txt in zip(out["source_dataset"], out["language"], out["text"])
    ]
    out = out.drop_duplicates(subset=["language", "text"]).reset_index(drop=True)
    return out


def compute_dataset_stats(df: pd.DataFrame) -> DatasetStats:
    total = len(df)
    lang_counts = {str(k): int(v) for k, v in df["language"].value_counts().to_dict().items()} if total else {}
    label_counts = {lbl: int(df[lbl].sum()) for lbl in LABELS} if total else {lbl: 0 for lbl in LABELS}
    known_counts = {
        lbl: int(df[f"mask_{lbl}"].sum()) if f"mask_{lbl}" in df.columns else total
        for lbl in LABELS
    }
    any_toxic = (df[LABELS].max(axis=1) > 0).mean() if total else 0.0
    return DatasetStats(
        total_rows=total,
        unique_rows=total,
        languages=lang_counts,
        toxic_rate=round(float(any_toxic), 4),
        label_counts=label_counts,
        known_label_counts=known_counts,
    )


def stratified_multilingual_split(
    df: pd.DataFrame,
    *,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Leakage-resistant group-aware stratified split:
    - Groups by near_dup_group (when present) so exact/near duplicates never cross splits.
    - Stratifies by (language, rare_label_bucket) so rare labels (threat, severe_toxic, identity_hate)
      are represented across train/validation/test.
    """
    if df.empty:
        return df.copy(), df.copy(), df.copy()

    work = df.copy()
    if "near_dup_group" not in work.columns:
        work["near_dup_group"] = [near_duplicate_key(t) for t in work["text"]]

    # Assign each row a multilabel-aware priority bucket (rarest positive label first)
    priority_order = ["threat", "severe_toxic", "identity_hate", "insult", "obscene", "toxic"]
    buckets = np.full(len(work), "clean", dtype=object)
    for lbl in priority_order:
        if lbl in work.columns:
            mask = (work[lbl].to_numpy() > 0) & (buckets == "clean")
            buckets[mask] = lbl
    work["_stratum"] = work["language"].astype(str) + "_" + buckets

    # Group-level assignment to prevent near-duplicate leakage across splits
    group_meta = (
        work.groupby("near_dup_group", sort=True)
        .agg(stratum=("_stratum", "first"))
        .reset_index()
    )

    train_groups, val_groups, test_groups = set(), set(), set()
    for _stratum, grp in group_meta.groupby("stratum", sort=True):
        shuffled = grp.sample(frac=1.0, random_state=seed)["near_dup_group"].tolist()
        n = len(shuffled)
        if n < 5:
            train_groups.update(shuffled)
            continue
        n_test = max(1, int(round(n * test_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_test + n_val >= n:
            train_groups.update(shuffled)
            continue
        test_groups.update(shuffled[:n_test])
        val_groups.update(shuffled[n_test : n_test + n_val])
        train_groups.update(shuffled[n_test + n_val :])

    work = work.drop(columns=["_stratum"])
    train_df = work[work["near_dup_group"].isin(train_groups)].reset_index(drop=True)
    val_df = work[work["near_dup_group"].isin(val_groups)].reset_index(drop=True)
    test_df = work[work["near_dup_group"].isin(test_groups)].reset_index(drop=True)
    return train_df, val_df, test_df
