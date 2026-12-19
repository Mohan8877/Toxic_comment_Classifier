# CLASSiFY v3.0 — Native Multilingual Toxicity Architecture

## Overview

CLASSiFY v3.0 introduces an independently selectable **native multilingual transformer pipeline** (`src/v3/`) designed to classify English, Indian, and international comments directly without external translation latency or MyMemory quota bottlenecks, while keeping the v2.2.0 `exp_v1_tuned` DistilBERT + MyMemory pipeline completely intact and operational.

## Feature Flag & Isolation

- **Feature Flag**: `V3_MULTILINGUAL_MODEL_ENABLED=false` (default `false`).
- **Router**: `src/v3/router.py::classify_comment_v3_or_fallback()` routes to `V3MultilingualPredictor` only when enabled; otherwise it preserves `src/multilingual_pipeline.py::predict_multilingual_comment()`.
- **Model Storage**: `models/multilingual_experiments/xlmr_v3_tuned/` (ignored by Git; untouched `models/distilbert_experiments/exp_v1_tuned/`).

## Candidate Model Comparison

| Model | Params | Languages | Strengths | Role |
|---|---|---|---|---|
| `xlm-roberta-base` | 278M | 100 | Strong cross-lingual zero-shot & native Indic/international scripts | **Primary candidate** |
| `distilbert-base-multilingual-cased` | 135M | 104 | Fastest CPU inference & smallest memory footprint | Latency baseline |
| `google/muril-base-cased` | 237M | 17 | Trained on Indian languages + Romanized transliteration | Indic specialist |

## Kaggle Training Workflow

1. Upload `notebooks/v3/classify_v3_kaggle_training.ipynb` to Kaggle with GPU (`T4 x2` or `P100`).
2. Attach Jigsaw Toxic Comment Classification + Jigsaw Multilingual / Indic toxicity datasets.
3. Run the notebook to harmonize into the 6-label schema, compute `pos_weight`, train `xlm-roberta-base`, calibrate per-label thresholds, and export `model.safetensors`, `tokenizer.json`, and `tuning_results.json`.
4. Download the artifact bundle into `models/multilingual_experiments/xlmr_v3_tuned/` and verify evaluation metrics before setting `V3_MULTILINGUAL_MODEL_ENABLED=true`.
