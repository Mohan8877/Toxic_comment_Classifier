"""Compare Hugging Face tokenizers (XLM-R, MuRIL, mDistilBERT) on real v3 validation samples."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
VAL_PQ = ROOT / "data" / "v3" / "processed" / "validation.parquet"
OUT_JSON = ROOT / "reports" / "v3" / "tokenizer_comparison.json"

MODELS = [
    ("FacebookAI/xlm-roberta-base", "MIT"),
    ("google/muril-base-cased", "Apache-2.0"),
    ("distilbert/distilbert-base-multilingual-cased", "Apache-2.0"),
]


def main() -> None:
    df = pd.read_parquet(VAL_PQ)
    # Sample up to 150 comments per key language/group for fast, fair CPU comparison
    target_langs = ["en", "te", "hi", "ta", "kn", "ml", "bn", "hin", "ur-roman", "es", "fr", "ar", "ja", "zh"]
    parts = []
    for lang in target_langs:
        sub = df[df["language"] == lang]
        if not sub.empty:
            parts.append(sub.sample(n=min(150, len(sub)), random_state=42))
    sample_df = pd.concat(parts, ignore_index=True)
    texts = sample_df["text"].tolist()
    langs = sample_df["language"].tolist()

    report = {"sample_size": len(texts), "languages_sampled": sorted(set(langs)), "models": {}}
    for model_id, lic in MODELS:
        tok = AutoTokenizer.from_pretrained(model_id)
        unk_id = tok.unk_token_id
        enc = tok(texts, truncation=False, add_special_tokens=True)
        lengths = [len(ids) for ids in enc["input_ids"]]
        word_counts = [max(1, len(t.split())) for t in texts]
        unk_counts = [sum(1 for tid in ids if unk_id is not None and tid == unk_id) for ids in enc["input_ids"]]
        total_toks = sum(lengths)

        indic_langs = {"te", "hi", "ta", "kn", "ml", "bn"}
        indic_lens = [l for l, lg in zip(lengths, langs) if lg in indic_langs]
        indic_words = [w for w, lg in zip(word_counts, langs) if lg in indic_langs]
        rom_langs = {"hin", "ur-roman"}
        rom_lens = [l for l, lg in zip(lengths, langs) if lg in rom_langs]

        report["models"][model_id] = {
            "license": lic,
            "avg_tokens_per_comment": round(float(np.mean(lengths)), 2),
            "avg_tokens_per_word": round(float(total_toks / sum(word_counts)), 2),
            "unknown_token_rate_pct": round(100.0 * sum(unk_counts) / max(1, total_toks), 4),
            "p50_tokens": int(np.percentile(lengths, 50)),
            "p95_tokens": int(np.percentile(lengths, 95)),
            "p99_tokens": int(np.percentile(lengths, 99)),
            "truncation_at_128_pct": round(100.0 * sum(1 for l in lengths if l > 128) / len(lengths), 2),
            "truncation_at_256_pct": round(100.0 * sum(1 for l in lengths if l > 256) / len(lengths), 2),
            "indic_avg_tokens_per_word": round(float(sum(indic_lens) / max(1, sum(indic_words))), 2),
            "romanized_avg_tokens": round(float(np.mean(rom_lens)), 2) if rom_lens else 0.0,
        }

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
