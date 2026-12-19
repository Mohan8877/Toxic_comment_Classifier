# CLASSiFY — Complete Technical Project Documentation

> **Document Purpose**: Comprehensive developer handover and architectural reference for **CLASSiFY**, verified directly against the repository source code, configuration files, model artifacts, and test suite.

---

## Technical Summary (Quick Read for New Developers)

**CLASSiFY** is a full-stack AI content moderation platform built with a **React 18 + Vite 6** frontend (`frontend/src/`) and a **FastAPI + PyTorch + Hugging Face Transformers** backend (`api/`, `src/`, `database/`). Incoming English comments—or non-English comments translated via a **Translate → Tokenize → Label (TTL)** pipeline—are evaluated by a fine-tuned **DistilBERT** (`DistilBertForSequenceClassification`, `distilbert-base-uncased`) multi-label classifier across six toxicity categories (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`). Results are scored (`max` probability), mapped to moderation actions (`allow`, `flag`, `hide_and_flag`), persisted in **SQLite/SQLAlchemy** (`comments` table), and surfaced through single-comment, multilingual, YouTube video-comment, PDF reporting, analytics, and history workflows.

---

## 1. Project Overview

- **Project Name**: CLASSiFY
- **Full Project Title**: CLASSiFY — Multi-Label Toxic Comment Classification & Multilingual Moderation Platform
- **Problem Statement**: Online platforms, video creators, and community moderators receive high volumes of user comments in multiple languages, making manual review slow and inconsistent.
- **Purpose & Objectives**:
  - Classify comments into six granular toxicity dimensions using a fine-tuned Transformer model.
  - Support multilingual moderation across 30 Indian and international languages via fail-closed translation before inference.
  - Audit YouTube video comment threads via the official YouTube Data API v3 and generate downloadable PDF moderation reports.
  - Persist classification history and serve aggregated analytics without exposing raw ML internals or provider credentials to the browser.
- **Target Users**: Content moderators, trust-and-safety analysts, digital creators, and developers integrating comment-moderation APIs.
- **Main Capabilities**: Single-comment classification, multilingual TTL classification, YouTube comment batch analysis, Instagram capability notice, ReportLab PDF report generation, interactive analytics charts, searchable/filterable prediction history, and runtime configuration inspection.

---

## 2. Complete Feature Inventory

| Feature | Status | Frontend (`frontend/src/`) | Backend Route / Service | DB / External Integration |
| --- | --- | --- | --- | --- |
| **Landing Page & Cinematic Entry** | Fully Implemented | `LandingPage.jsx`, `ClassifyWordmark.jsx`, `App.jsx` | None | Uses `sessionStorage` (`classify_entered`) |
| **Workspace Dashboard** | Fully Implemented | `Dashboard.jsx`, `MediaShowcaseCard.jsx`, `AnalyticsCharts.jsx` | `GET /analytics` | Reads `comments` table |
| **Single Comment Analysis** | Fully Implemented | `SingleComment.jsx`, `ClassificationResult.jsx`, `CircularGauge.jsx` | `POST /predict` -> `src/predict.py` | Writes to `comments` table |
| **Six-Category Toxicity Prediction** | Fully Implemented | `ClassificationResult.jsx` | `src/predict.py`, `src/metrics.py` | Local DistilBERT checkpoint |
| **Multilingual TTL Analysis** | Fully Implemented | `MultilingualAnalysis.jsx` | `POST /predict/multilingual` (alias `/predict-multilingual`), `src/multilingual_pipeline.py`, `src/language_detection.py`, `src/translation.py` | Writes metadata to `comments`; calls configured translation provider |
| **Translation Provider Health** | Fully Implemented | `MultilingualAnalysis.jsx`, `Settings.jsx` | `GET /health/translations` -> `provider_readiness()` | Probes provider reachability / config |
| **YouTube Video Comment Analysis** | Fully Implemented (requires `YOUTUBE_API_KEY`) | `VideoAnalysis.jsx` | `POST /analyze/video` -> `src/video_analysis.py` | Calls YouTube Data API v3; caches report in memory |
| **Instagram Comment Analysis** | Intentionally Stubbed (Capability Notice) | `VideoAnalysis.jsx` | `InstagramCommentFetcher` in `src/video_analysis.py` | Returns `api_not_available` (no scraping/bypass) |
| **PDF Moderation Reports** | Fully Implemented | `VideoAnalysis.jsx` | `POST /reports/video-analysis/pdf` -> `src/pdf_report.py` | Reads in-memory report cache (`_REPORT_STORE`) |
| **Flagged Comments & Moderation Recommendations** | Fully Implemented | `VideoAnalysis.jsx`, `ClassificationResult.jsx` | `determine_moderation_action()` (`allow`, `flag`, `hide_and_flag`), `src/pdf_report.py` | Advisory only; never auto-deletes remote comments |
| **Analytics & Visualizations** | Fully Implemented | `Analytics.jsx`, `AnalyticsCharts.jsx` | `GET /analytics` | Aggregates persisted `comments` rows |
| **Prediction History** | Fully Implemented | `HistoryPage.jsx` | `GET /analytics` (`limit`, `offset`, `sort_by`, `search`, `moderation_status`) | Reads `comments` table |
| **Settings & Runtime Status** | Fully Implemented (Read-Only View) | `Settings.jsx` | `GET /health`, `GET /health/translations` | Displays runtime status; env edited server-side |
| **Legacy Streamlit UI** | Present (Secondary/Legacy) | `frontend/app.py` | Calls same FastAPI endpoints | Tested by `tests/test_frontend_app.py` |
| **User Accounts / Session Auth** | Not Implemented | None | Optional shared `X-API-Key` (`api/dependencies.py`) | No user table |

---

## 3. Complete Technology Stack

### Frontend (`frontend/package.json`)
- **Framework & Runtime**: React `^18.3.1`, React DOM `^18.3.1`, React Router DOM `^7.1.1`
- **Build Tool**: Vite `^6.0.5` with `@vitejs/plugin-react` `^4.3.4`
- **HTTP Client**: Axios `^1.7.9` (`frontend/src/services/api.js`)
- **Visualizations**: Recharts `^2.15.0` (`frontend/src/components/charts/AnalyticsCharts.jsx`)
- **Animations & Icons**: Framer Motion `^11.15.0`, Lucide React `^0.468.0`
- **Styling**: Custom CSS variables & modules (`variables.css`, `global.css`, `neumorphism.css`, `components.css`)
- **Production Static Server**: Nginx `1.27-alpine` (`frontend/nginx.conf`)
- **Legacy Secondary Frontend**: Streamlit (`frontend/app.py`, `requirements-frontend.txt`)

### Backend (`requirements-backend.txt`)
- **Language**: Python `3.10+` (verified on `3.12` locally; `python:3.10-slim` in `Dockerfile`)
- **Web Framework & ASGI**: FastAPI `0.115.12`, Uvicorn (`uvicorn[standard]==0.34.0`)
- **Validation**: Pydantic v2 (bundled with FastAPI)
- **Database ORM**: SQLAlchemy `2.0.36` (`sqlite` default; `psycopg2-binary` in `requirements.txt`)
- **PDF Generation**: ReportLab `>=4.0.0` (`src/pdf_report.py`)
- **Configuration**: `python-dotenv==1.0.1` (`src/config.py`)

### Machine Learning (`requirements-backend.txt`, `src/train.py`)
- **Deep Learning**: PyTorch `2.6.0` (CPU wheel in `Dockerfile`), Hugging Face `transformers==4.47.1`, `sentencepiece==0.2.0`
- **Data & Metrics**: `numpy==1.26.4`, `pandas`, `scikit-learn` (training/evaluation in `src/train.py`)
- **Language Detection**: `langdetect` (optional library with built-in Unicode script + lexical heuristic fallback in `src/language_detection.py`)

### Integrations & Infrastructure
- **Translation**: MyMemory REST API (default in `.env.example`), Bhashini Dhruva Inference API, LibreTranslate, Google-compatible adapter, Mock adapter (`src/translation.py`)
- **Video Comments**: YouTube Data API v3 (`googleapis.com/youtube/v3` via `urllib.request` in `src/video_analysis.py`)
- **Containers**: Multi-stage `Dockerfile` (`backend-base`, `frontend-builder`, `frontend-react`, `frontend-base`) and `compose.yaml`

---

## 4. Machine Learning Model — Complete Explanation

### Model Identity (`models/distilbert_experiments/exp_v1_tuned/config.json`)
- **Base Pretrained Model**: `distilbert-base-uncased`
- **Architecture**: `DistilBertForSequenceClassification` (`distilbert`: 6 layers, 12 attention heads, hidden dim 768, FFN dim 3072, GELU activation, vocab size 30,522, max position embeddings 512)
- **Problem Type**: `multi_label_classification` (`6` independent sigmoid outputs)
- **Reported Model Version Tag**: `"distilbert_tuned_experimental"` (`api/main.py`, `src/multilingual_pipeline.py`)

### Classification Labels (`src/config.py`, `config.json`)
1. `0` — `toxic`
2. `1` — `severe_toxic`
3. `2` — `obscene`
4. `3` — `threat`
5. `4` — `insult`
6. `5` — `identity_hate`

### Dataset Information (`data/processed/validation_report.json`)
- **Source**: `data/raw/train.csv` (Jigsaw Toxic Comment Classification format, text column `comment_text`)
- **Total Records**: `159,571` (0 missing text, 0 empty text, 0 duplicates, 0 very long flagged in validation report)
- **Label Prevalence**:
  - `toxic`: `15,294` positives (`9.58%`)
  - `severe_toxic`: `1,595` positives (`1.00%`)
  - `obscene`: `8,449` positives (`5.29%`)
  - `threat`: `478` positives (`0.30%`)
  - `insult`: `7,877` positives (`4.94%`)
  - `identity_hate`: `1,405` positives (`0.88%`)
- **Dataset Splits**:
  - Train (`data/processed/train.csv`): `127,656` rows
  - Validation (`data/processed/val.csv`): `15,957` rows
  - Test (`data/processed/test.csv`): `15,958` rows

### Training Configuration & Evaluation (`exp_v1_tuned/tuning_results.json` vs `src/train.py`)
- **Active Tuned Checkpoint (`exp_v1_tuned/tuning_results.json`)**:
  - Epochs: `2`, Batch size: `8`, Learning rate: `2e-5`, Weight decay: `0.01`, Max length: `128`, Seed: `42`, Threshold: `0.5`
  - Loss (`src/train.py`): `BCEWithLogitsLoss` (via Hugging Face `multi_label_classification`)
  - **Recorded Validation Metrics (15,957 validation rows)**:
    - Macro F1: `0.6742` | Micro F1: `0.7891` | Macro Precision: `0.7148` | Macro Recall: `0.6413`
    - Per-Label F1: `toxic`: `0.8431`, `severe_toxic`: `0.4580`, `obscene`: `0.8231`, `threat`: `0.6190`, `insult`: `0.7456`, `identity_hate`: `0.5560`
- **Note on Inference Length**: `src/config.py` sets `MODEL_INPUT_LENGTH = 200` for runtime tokenization in `src/predict.py`.

### Inference Workflow (`src/predict.py`, `src/preprocessing.py`, `src/metrics.py`)
1. `_validate_comment()` checks string type, strips whitespace, enforces `1 <= len <= 5000`.
2. `preprocess_text()` -> `clean_text()` applies Unicode `NFKD` normalization, lowercasing, URL removal, non-alphanumeric filtering (preserving `.,!?'"-`), and whitespace collapse.
3. `load_tokenizer()` & `load_model()` use thread-safe double-checked locking (`RLock`) to load from `TOKENIZER_PATH` / `MODEL_PATH` once per process.
4. Tokenizer encodes with `truncation=True, padding="max_length", max_length=200, return_tensors="pt"`.
5. `torch.no_grad()` runs `DistilBertForSequenceClassification`, applies `torch.sigmoid(logits)`, verifies 6 finite probabilities, and maps `{label: prob}`.
6. `calculate_toxicity_score()` computes `max(categories.values())`; `is_toxic = toxicity_score >= 0.5`; `determine_moderation_action()` returns `"allow"` (`< 0.3`), `"flag"` (`0.3 <= s < 0.75`), or `"hide_and_flag"` (`>= 0.75`).

### Model Artifacts (`models/distilbert_experiments/exp_v1_tuned/`)
- Required files: `config.json` (923 B), `model.safetensors` (256 MB), `tokenizer.json` (695 KB), `tokenizer_config.json` (351 B). Total: ~257 MB.

---

## 5. Complete Backend Architecture

- `api/main.py`: FastAPI app, `lifespan` model warm-loader, `CORSMiddleware`, `ContentLengthLimitMiddleware` (64 KiB cap), `RequestValidationError` handler (never echoes submitted comment text), and all HTTP routes.
- `api/schemas.py`: Pydantic v2 request/response models.
- `api/dependencies.py`: `require_api_key` using `hmac.compare_digest` against `API_KEY` (`X-API-Key` header).
- `api/rate_limit.py`: Thread-safe per-process sliding-window rate limiter (`PREDICTION_RATE_LIMIT` / `PREDICTION_RATE_WINDOW_SECONDS`).
- `src/config.py`: Loads `.env`, resolves `MODEL_PATH`, `TOKENIZER_PATH`, `DATABASE_URL`, `ALLOWED_ORIGINS`, `LABELS`, and provider settings.
- `src/predict.py`: Thread-safe DistilBERT model/tokenizer loader and inference function.
- `src/preprocessing.py`: Text normalization (`preprocess_text`, `clean_text`).
- `src/metrics.py`: `calculate_toxicity_score`, `determine_moderation_action`, `uptime_seconds`.
- `src/language_detection.py`: Unicode script + `langdetect` + lexical heuristics for 30 languages.
- `src/translation.py`: Provider abstraction (`MyMemoryAdapter`, `BhashiniAdapter`, `LibreTranslateAdapter`, `GoogleTranslateAdapter`, `MockTranslationProvider`, `NoTranslationProvider`) + fallback support.
- `src/multilingual_pipeline.py`: `prepare_multilingual_comment` and `predict_multilingual_comment` (fail-closed on translation failure).
- `src/video_analysis.py`: `CommentFetcher` interface, `YouTubeCommentFetcher` (Data API v3), `InstagramCommentFetcher` (capability notice), `analyze_video_url`.
- `src/pdf_report.py`: In-memory LRU report store (`_REPORT_STORE`, max 64 reports) and ReportLab PDF builder (`build_video_analysis_pdf`).
- `database/session.py`, `models.py`, `crud.py`, `migrations.py`: SQLAlchemy engine, `CommentPrediction` model, CRUD helper, and additive migration runner.

---

## 6. Complete FastAPI Documentation

- **API Base URL**: `http://127.0.0.1:8000` (proxied at `/api` in Vite dev & Nginx)
- **OpenAPI / Docs**: `/openapi.json`, `/docs` (Swagger UI), `/redoc` (ReDoc)
- **Auth**: Optional `X-API-Key` header when `API_KEY` is non-empty.
- **CORS**: `allow_credentials=False`, `allow_methods=["GET", "POST", "OPTIONS"]`, `allow_headers=["Content-Type", "X-API-Key"]`.

| Method | Endpoint | Purpose | Request | Response | Auth / Rate Limit | Errors | Frontend Usage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `GET` | `/` | Liveness root | None | `{"service":"toxic-comment-classifier","status":"ok"}` | Public | — | — |
| `GET` | `/health` | Model/tokenizer readiness | None | `HealthResponse` | Public | — | `App.jsx` / `Sidebar.jsx` |
| `GET` | `/health/translations` | Translation readiness | None | `TranslationHealthResponse` | Public | — | `MultilingualAnalysis.jsx`, `Settings.jsx` |
| `POST` | `/predict` | Single-comment classification | `PredictRequest` | `PredictResponse` | `API_KEY` + Rate Limit | 400, 401, 413, 422, 429, 500, 503 | `SingleComment.jsx` |
| `POST` | `/predict/multilingual` | Multilingual TTL classification | `MultilingualPredictRequest` | `MultilingualPredictResponse` | `API_KEY` + Rate Limit | 400, 401, 413, 422, 429, 500, 503 | `MultilingualAnalysis.jsx` |
| `POST` | `/predict-multilingual` | Legacy alias | `MultilingualPredictRequest` | `MultilingualPredictResponse` | `API_KEY` + Rate Limit | Same as above | Legacy |
| `GET` | `/analytics` | Aggregated metrics & history | Query params (`limit`, `offset`, `sort_by`, `search`, `moderation_status`) | `AnalyticsResponse` | `API_KEY` | 401, 422 | `Dashboard.jsx`, `Analytics.jsx`, `HistoryPage.jsx` |
| `POST` | `/analyze/video` | Video comment audit | `VideoAnalyzeRequest` | `VideoAnalyzeResponse` | `API_KEY` + Rate Limit | 400, 401, 413, 422, 429, 500, 503 | `VideoAnalysis.jsx` |
| `POST` | `/reports/video-analysis/pdf` | Download PDF report | `VideoPdfReportRequest` (`report_id`) | `application/pdf` stream | `API_KEY` + Rate Limit | 400, 401, 404, 413, 422, 429, 500 | `VideoAnalysis.jsx` |

---

## 7. Backend Processing Flows

1. **Single-Comment**: Frontend `POST /predict` -> `ContentLengthLimitMiddleware` -> `require_api_key` -> `enforce_prediction_rate_limit` -> `predict_comment()` -> `calculate_toxicity_score()` & `determine_moderation_action()` -> `_persist_prediction_record()` -> `PredictResponse`.
2. **Multilingual TTL**:
   - Succeeds: `detect_language()` -> `translate_to_english()` -> `predict_comment(english_text)` -> DB persist with language metadata -> `MultilingualPredictResponse`.
   - English input: Skips translation (`translation_performed: false`, `translation_status: "not_required"`).
   - Timeout / HTTP 401 / Unavailable / Unchanged text: Raises `TranslationError` -> API returns `HTTP 503` without returning any classification (fail-closed).
3. **Social Media Video Analysis**: `POST /analyze/video` -> `detect_platform()` -> `YouTubeCommentFetcher` (paginates `commentThreads` up to `max_comments` 1–500) or `InstagramCommentFetcher` (`api_not_available`) -> per-comment `predict_comment()` -> `build_report()` -> `store_video_report()` caches report & returns `report_id`.
4. **PDF Reporting**: `POST /reports/video-analysis/pdf` looks up `report_id` in `_REPORT_STORE` -> `build_video_analysis_pdf()` renders A4 PDF with metadata, executive summary, ReportLab bar chart, top flagged comments, and actionable moderation recommendations (`Hide & Flag` vs `Flag` vs `Allow`). CLASSiFY **never** deletes comments from YouTube or Instagram automatically.

---

## 8. Frontend Architecture and User Flow

- **Entry**: `frontend/src/main.jsx` -> `frontend/src/App.jsx` (`BrowserRouter`, `ErrorBoundary`, `Sidebar`, 7 routes).
- **Pages**:
  - `LandingPage.jsx` -> `Get Started` triggers cinematic overlay transition (`sessionStorage.setItem('classify_entered', '1')`) into Workspace.
  - `/` (`Dashboard.jsx`): Hero motion banner, asymmetric bento workflow cards, Live Telemetry KPIs, and Recharts charts.
  - `/single` (`SingleComment.jsx`): Textarea (`maxLength=5000`) -> `ClassificationResult.jsx` (`CircularGauge.jsx`, 6-label bars, moderation action).
  - `/multilingual` (`MultilingualAnalysis.jsx`): Provider status banner, 30-language selector (Indian + International), TTL side-by-side comparison.
  - `/video` (`VideoAnalysis.jsx`): URL input, `maxComments` slider (10–500), platform showcase, 3 charts, `Download PDF Report`, JSON/CSV export, filterable comments table.
  - `/analytics` (`Analytics.jsx`): Monochrome KPI strip with strategic red/green/white ambient lighting + 4 asymmetric Recharts visualizations.
  - `/history` (`HistoryPage.jsx`): Server-side search, `moderation_status` filter, sort selector, pagination.
  - `/settings` (`Settings.jsx`): Live `/health` and `/health/translations` status inspection.

---

## 9. Database Architecture

- **Engine**: SQLite (`sqlite:///./toxicity.db` by default) via SQLAlchemy 2.0 (`database/session.py`). Supports PostgreSQL via `DATABASE_URL`.
- **Tables**:
  - `comments` (`CommentPrediction` in `database/models.py`): `id` (PK), `comment_text`, `toxicity_score`, `categories` (JSON), `moderation_status`, `created_at`, `original_language`, `language_code`, `translated_comment`, `translation_performed`, `translation_provider`.
  - `schema_migrations` (`database/migrations.py`): `version` (PK), `name`, `applied_at`.

```mermaid
erDiagram
    comments {
        INTEGER id PK
        STRING comment_text
        FLOAT toxicity_score
        JSON categories
        STRING moderation_status
        DATETIME created_at
        STRING original_language
        STRING language_code
        STRING translated_comment
        INTEGER translation_performed
        STRING translation_provider
    }
    schema_migrations {
        INTEGER version PK
        VARCHAR name
        VARCHAR applied_at
    }
```

- **Migrations & Persistence**: `init_db()` runs `Base.metadata.create_all()` + `run_migrations(engine)` non-destructively at startup; if `HISTORY_RETENTION_DAYS > 0`, purges expired rows.

---

## 10. Core Logic and Algorithms

- **Multi-Label Probabilities**: $p_i = \sigma(\text{logit}_i) = \frac{1}{1 + e^{-\text{logit}_i}}$ for $i \in \{0..5\}$.
- **Toxicity Score**: $\text{score} = \max_{i} p_i$.
- **Binary Flag**: `is_toxic = (score >= 0.5)`.
- **Moderation Action**: `allow` if $\text{score} < 0.30$; `flag` if $0.30 \le \text{score} < 0.75$; `hide_and_flag` if $\text{score} \ge 0.75$.
- **Concurrency Protection**: Double-checked `RLock` in `load_model()` and `load_tokenizer()`; `RLock` in `_REPORT_STORE` (max 64 reports); `Lock` in `api/rate_limit.py`.

---

## 11. Complete Request and Response Lifecycle

```mermaid
sequenceDiagram
    participant U as Browser (React/Vite)
    participant N as Nginx / Vite Proxy (/api)
    participant F as FastAPI (api/main.py)
    participant T as Translation Service
    participant M as DistilBERT (src/predict.py)
    participant D as SQLite/SQLAlchemy

    U->>N: POST /api/predict/multilingual
    N->>F: POST /predict/multilingual (X-API-Key)
    F->>F: Validate body <= 64 KiB, API key, rate limit
    F->>T: Detect language & translate to English
    alt Translation fails
        T-->>F: TranslationError
        F-->>U: HTTP 503 (no classification)
    else Translation succeeds
        T-->>F: English text
        F->>M: Clean, tokenize (max_len=200), forward pass + sigmoid
        M-->>F: 6 category probabilities
        F->>D: INSERT into comments table
        F-->>U: HTTP 200 MultilingualPredictResponse
    end
```

---

## 12. Environment Variables and Configuration

| Variable | Side | Required | Default | Purpose |
| --- | --- | --- | --- | --- |
| `DATABASE_URL` | Backend | Optional | `sqlite:///./toxicity.db` | SQLAlchemy DB connection string |
| `API_HOST` / `API_PORT` | Backend | Optional | `0.0.0.0` / `8000` | Uvicorn bind host and port |
| `ALLOWED_ORIGINS` | Backend | Prod Required | Local Vite & Streamlit URLs | Comma-separated CORS origins |
| `API_KEY` | Backend | Prod Recommended | Unset | Optional `X-API-Key` secret |
| `PREDICTION_RATE_LIMIT` / `_WINDOW_SECONDS` | Backend | Optional | `30` / `60` | Sliding-window rate limit per IP |
| `LOG_LEVEL` | Backend | Optional | `INFO` | Python logging level |
| `MODEL_PATH` / `TOKENIZER_PATH` | Backend | Required | `models/distilbert_experiments/exp_v1_tuned` | Local DistilBERT checkpoint paths |
| `TRANSLATION_PROVIDER` | Backend | For Multilingual | `none` (`.env.example`: `mymemory`) | `mymemory`, `bhashini`, `libretranslate`, `google`, `mock`, `none` |
| `TRANSLATION_FALLBACK_PROVIDER` | Backend | Optional | Unset | Secondary translation provider |
| `TRANSLATION_API_URL` / `_API_KEY` | Backend | Provider-dependent | Provider default | Endpoint URL & auth credential |
| `MYMEMORY_API_KEY` / `BHASHINI_SERVICE_ID` | Backend | Optional | Unset | Provider-specific optional params |
| `TRANSLATION_TIMEOUT` | Backend | Optional | `20` | Bounded HTTP timeout (0.1–60s) |
| `SUPPORTED_LANGUAGES` | Backend | Optional | 30-language CSV | Permitted ISO-639-1 codes |
| `YOUTUBE_API_KEY` | Backend | For YouTube | Unset | Google Cloud YouTube Data API v3 key |
| `HISTORY_RETENTION_DAYS` | Backend | Optional | `0` (`.env.example`: `90`) | Auto-purge age in days (`0` disables) |
| `VITE_API_URL` / `VITE_API_KEY` | Frontend | Build/Dev | `/api` / `""` | Frontend Axios base URL & optional key |

---

## 13. Complete Installation and Local Setup

See [README.md](README.md) for the exact step-by-step backend, frontend, and test commands.

---

## 14. Production Deployment Guide

See [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) for Docker Compose, Nginx + Uvicorn bare-metal setup, model permissions, database persistence, and troubleshooting.

---

## 15. Security and Production Considerations

- **Implemented**: Constant-time `X-API-Key` check (`hmac.compare_digest`), 64 KiB `ContentLengthLimitMiddleware`, in-memory sliding-window rate limiter, non-echoing `RequestValidationError` handler, restricted CORS methods/headers (`allow_credentials=False`), parameterized SQLAlchemy queries, XML escaping in ReportLab PDFs (`xml.sax.saxutils.escape`), fail-closed multilingual translation.
- **Not Yet Implemented (Recommendations)**: User-level accounts/RBAC, distributed Redis rate limiting & report storage (for multi-worker scaling), reverse-proxy TLS termination, automated DB backups.

---

## 16. Testing and Quality Assurance

- **Framework**: `pytest` (`pytest.ini`), covering unit, API, DB migration, model inference, language detection, translation, multilingual pipeline, video analysis, PDF generation, and legacy frontend tests.
- **Verified Command**: `python -m pytest tests/ -v --tb=short --ignore=tests/__pycache__` -> **105 passed, 2 warnings in 54.90s**.
- **Frontend Build**: `cd frontend && npm run build` -> **2,438 modules transformed, built cleanly in 21.84s**.

---

## 17. Repository Structure

```text
TOXIC_DL/
├── api/                        # FastAPI app, schemas, auth dependency, rate limiter
├── database/                   # SQLAlchemy models, session, CRUD, additive migrations
├── src/                        # ML inference, preprocessing, TTL, video analysis, PDF report
├── frontend/
│   ├── public/media/           # Local real-world photos & .webm motion assets
│   ├── src/                    # React 18 + Vite application (pages, components, charts, styles)
│   ├── nginx.conf              # Production SPA + /api proxy config
│   ├── package.json            # Frontend dependencies & Vite scripts
│   └── app.py                  # Legacy Streamlit UI
├── models/
│   └── distilbert_experiments/
│       └── exp_v1_tuned/       # Active fine-tuned DistilBERT checkpoint & tokenizer (257 MB)
├── data/processed/             # Validated train/val/test splits & validation_report.json
├── tests/                      # 12 pytest modules (105 passing tests)
├── Dockerfile                  # Multi-stage backend-base, frontend-react, frontend-base
├── compose.yaml                # Docker Compose stack (backend + React Nginx frontend)
├── .dockerignore               # Excludes node_modules, raw data, PDFs, old model backups
├── .env.example                # Safe environment template
├── requirements-backend.txt    # Lean backend production dependencies
└── CLASSIFY_COMPLETE_TECHNICAL_DOCUMENTATION.md
```

---

## 18. Developer Handover

- **Fully Working**: Single-comment classification, multilingual TTL classification (with MyMemory/Bhashini/LibreTranslate/mock), analytics & history persistence, PDF report generation, React UI, Docker Compose stack.
- **Partially Working / External-Dependent**: YouTube video analysis requires `YOUTUBE_API_KEY`; Instagram comment retrieval returns an explicit capability notice pending Meta App Review (`instagram_manage_comments`).
- **Safe Areas to Extend**: Adding new `CommentFetcher` platform adapters in `src/video_analysis.py`, adding new translation adapters in `src/translation.py`, or adding UI views in `frontend/src/pages/`.
- **Do Not Modify Without Care**: `LABELS` order in `src/config.py` (coupled to `exp_v1_tuned/config.json` `id2label`), `comments` table column types in `database/models.py`, and fail-closed `TranslationError` propagation in `src/multilingual_pipeline.py`.
