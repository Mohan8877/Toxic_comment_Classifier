# CLASSiFY v3.0 — Phase 6 Baseline Evaluation & Feasibility Report (`exp_v3_baseline`)

## 1. Model Artifact Verification
- **Model Directory**: `models/multilingual_experiments/v3/classify_v3_xlmr/`
- **Architecture**: `XLMRobertaForSequenceClassification` (`FacebookAI/xlm-roberta-base`, 6 sigmoid outputs, `278,048,262` parameters).
- **Ordering & Thresholds**: `id2label` and `label2id` match `["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]`.
  - Calibrated thresholds: `toxic: 0.75`, `severe_toxic: 0.80`, `obscene: 0.80`, `threat: 0.80`, `insult: 0.80`, `identity_hate: 0.75`.
- **ZIP Integrity**: `classify_v3_xlmr.zip` (`sha256: 0e4c1d88267be4b74c3b29e9eaf41b3e5b99ed1c0d8f8301cd84d9f688e1590f`) passes `testzip()` with 7/7 files matching extracted byte sizes.
- **Permissions & Ignore Findings**:
  - `model.safetensors` (`1,112,217,312` bytes) has file mode `0o600` (not world-readable); future non-root Docker builds must use `COPY --chown` or `chmod 0644`.
  - `.gitignore` and `.dockerignore` do not yet explicitly list `models/multilingual_experiments/`.
- Full artifact checksums and metadata are recorded in `model_integrity.json`.

## 2. Local Inference & Decision Policy
- Implemented `V3MultilingualPredictor` in `src/v3/predict.py` (`local_files_only=True`, zero translation APIs, thread-safe lazy singleton with `_tok_lock` for Rust fast-tokenizer safety, dynamic padding, truncation reporting, explicit `empty_input` and error handling).
- **Decision Policy Comparison** (on 1,200 stratified held-out test comments):
  - `toxic_head`: Accuracy `90.42%`, Precision `74.65%`, Recall `83.14%`, F1 **`78.66%`** (`TP=212, FP=72, TN=873, FN=43`) — **selected as default (`V3_TOXICITY_POLICY=toxic_head`)**.
  - `any_category`: Accuracy `85.50%`, Precision `61.10%`, Recall `87.45%`, F1 `71.94%` (`TP=223, FP=142, TN=803, FN=32`).
- **Real-World Synthetic Diagnostic Inference** (`local_inference_results.csv`, 308 synthetic comments — **not** an independent benchmark):
  - Overall diagnostic agreement: `263/308` (`85.39%`). Native `te`: `34/40` (`85.0%`), `hi`: `19/19` (`100.0%`), `ml`: `17/17` (`100.0%`), `kn`: `16/17` (`94.1%`), `ta`: `15/17` (`88.2%`), `code-mixed`: `13/14` (`92.9%`), `te-roman`: `19/34` (`55.9%`), `hin`: `12/19` (`63.2%`).

## 3. Independent Held-Out Test Evaluation (`heldout_test_metrics.json`)
- **Evaluation Scope**: `stratified_sample_1200_of_34969` from `data/v3/processed/test.parquet` (`0` near-duplicate overlap with `train`/`validation`; full 34,969-row CPU run would require ~3+ hours at ~2.9 comments/sec).
- **Note**: Dravidian OffensEval (`ta`, `ml`, `kn`) has `0` rows in `test.parquet` because the upstream HuggingFace dataset provides `train` and `validation` splits only.
- **Overall Masked Metrics**: Micro Accuracy `95.40%`, Micro Precision `72.78%`, Micro Recall `84.52%`, Micro F1 `78.21%`, Macro F1 `70.21%`, Language Macro Toxicity F1 `75.58%`.
- **Subsets**: `telugu` (`n=198`): F1 `46.15%` (`P=75.0%, R=33.33%`); `romanized` (`n=94`): F1 `36.00%`; `code_mixed` (`n=33`): F1 `57.14%`.
- Per-label and per-language breakdowns are saved in `per_label_metrics.csv` and `per_language_metrics.csv`.

## 4. Regional Language Error Analysis & Threshold Sensitivity (`validation_error_analysis.csv`, `threshold_sensitivity.csv`)
- **Root Causes (Telugu `28.00%` val F1 & Malayalam `34.33%` val F1)**:
  1. **Severe Class Imbalance**: `telugu_hatespeech` has only `1.05%` positives (`367/34,767`, ~`31` positives in `3,476` validation rows) and `ml` has `3.90%` positives (`457/11,729`). Telugu `ROC-AUC` is `0.8988` (Kaggle full val), proving strong ranking despite low `PR-AUC` (`0.2384`) and low F1 at the global `0.75` threshold.
  2. **Global Threshold Mismatch**: On the stratified validation slice, lowering the threshold from `0.75` improved F1 for `te` (`0.3590 -> 0.6122` @ `0.05`), `ml` (`0.5610 -> 0.6875` @ `0.05`), `ta` (`0.7481 -> 0.8571` @ `0.35`), and `kn` (`0.7481 -> 0.8144` @ `0.10`), whereas `ur-roman` (`0.8366` @ `0.75` vs `0.8428` @ `0.60`) was already well-calibrated.
  3. **Code-Mixing & Romanization**: `ml` has `16.8%` code-mixed comments (`1,965/11,729`), and `te-roman` has zero direct training supervision, explaining the `55.9%` synthetic diagnostic agreement on `te-roman`.
- **Recommendations for Experiment 2**: Add Romanized Telugu/Malayalam data, apply language-aware or focal-loss / class-balanced sampling for `te` and `ml`, and validate language-specific thresholds on held-out validation folds with sufficient positive support (`>= 100` positives).

## 5. CPU Performance, Memory Profile & Optimization Feasibility
- **Hardware**: `x86_64`, `4` CPU cores, `7.43 GB` RAM, PyTorch `2.6.0+cpu`, Transformers `4.47.1`.
- **XLM-RoBERTa CPU Latency**: Cold load `5.559 s`; Warm single-comment mean `161.05 ms` (`P50=159.90 ms`, `P95=183.79 ms`, `P99=185.34 ms`, `6.21 comments/sec`).
- **DistilBERT (`exp_v1_tuned`) CPU Latency**: Cold load `0.130 s`; Warm single-comment mean `103.64 ms` (`P95=201.57 ms`, `9.65 comments/sec`).
- **Memory Footprint (`memory_profile.json`)**:
  - Idle Python process: `471.69 MB`
  - After loading XLM-RoBERTa: `1,082.05 MB` (`+610.36 MB`)
  - Peak XLM-RoBERTa inference RSS (1,000-comment sweep): `1,898.06 MB`
  - Combined DistilBERT + XLM-RoBERTa loaded simultaneously: **`2,136.07 MB`**
- **INT8 Dynamic Quantization (`optimization_comparison.json`)**:
  - Model size: `816.10 MB` state dict vs `1,060.69 MB` FP32 `model.safetensors`.
  - Speedup on 200 validation samples: **`1.55x`** (`100.15 s` vs `154.98 s`).
  - Quality trade-off: Micro F1 `0.7820` vs `0.8227` (`-4.07` pts); Language Macro Toxicity F1 `0.7440` vs `0.7668` (`-2.28` pts).
  - ONNX Runtime is installed (`onnxruntime_installed: true`), while `onnx` exporter is not installed (`onnx_installed: false`).
- **Deployment Feasibility**: Running both DistilBERT and XLM-RoBERTa in one backend container (`~2.14 GB` RSS) exceeds Render 512 MB / 2 GB plans; production deployment requires >= 4 GB RAM or an isolated v3 multilingual service (with optional INT8/ONNX optimization after full-validation accuracy verification).

## 6. Architectural Isolation & Existing Integrity
- `V3_MULTILINGUAL_MODEL_ENABLED` remains `false`.
- Single-comment (`POST /predict`) and YouTube video analysis remain strictly on v2 (`exp_v1_tuned`); Instagram remains disabled (`INSTAGRAM_ANALYSIS_ENABLED=false`).
- `exp_v1_tuned` SHA-256 checksums verified unchanged:
  - `exp_v1_tuned.tar.gz`: `bad4afd958e51beb1fff4ff42ae9ac1cc9196ad2c73fa7befd6132ed7025715e`
  - `models/distilbert_experiments/exp_v1_tuned/model.safetensors`: `5c0ab49b1a93f34a4bd5e9d9fb0a4c1527de6c6ea301c5008bae8a022e68f642`
