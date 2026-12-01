# V2 Architecture, Testing, and Security Report

## Architecture discovered

- **Frontend:** Streamlit app at `frontend/app.py`; HTTP client calls FastAPI rather than loading the model in the UI.
- **API:** FastAPI routes in `api/main.py`, schemas in `api/schemas.py`. Existing `/predict` and `/predict-multilingual` contracts remain, with `/predict/multilingual` as the canonical path.
- **Model:** DistilBERT multi-label inference in `src/predict.py`, preserving preprocessing, tokenizer, six output labels, sigmoid scores, and the existing 0.5 decision threshold. Local tuned artifacts are at `models/distilbert_experiments/exp_v1_tuned/`.
- **Multilingual path:** Detection and language normalization in `src/language_detection.py` and `src/multilingual_pipeline.py`; provider adapters in `src/translation.py`; translation to English then reuse of the same classifier.
- **Persistence:** SQLAlchemy in `database/`; SQLite by default. The live local database lacked multilingual metadata columns, so migration version 1 was added and applied without dropping/recreating rows.
- **Deployment:** Dockerfile and Compose setup. Compose CORS defaults to the local Streamlit origins and remains configurable.

## Implemented

- Streamlit shell with Dashboard, Single Comment Analysis, Multilingual Analysis, URL Coming Soon, Classification History, and Model Information views.
- Live dashboard totals, category counts, score distribution, activity by day, and bounded recent history derived from stored classifications.
- Search, status filter, and offset pagination for history.
- Language selector and automatic detection. Configurable source codes default to English, Hindi, Telugu, and Tamil; mixed-script and uncertain inputs require explicit language selection.
- Translation adapter timeouts, transient retry, response size validation, sanitized provider errors, and 503 handling without false classifications.
- Original text is preserved; the English processing text is shown separately in the multilingual result.
- Request schema limits, declared 64 KiB request-body limit, explicit CORS methods/headers, non-credentialed CORS, bounded analytics pagination, and reduced error detail.
- `.env` loading, safe `.env.example`, and setup/API/security documentation in `README.md`.
- Migration version 1 adds only missing multilingual history columns and records its version in `schema_migrations`; it is idempotent and preserves the existing `comments` rows.
- Regression tests used a temporary SQLite database under `/tmp`; the local app database was not used by the test suite. The restarted API now serves analytics successfully from the migrated local database.
- Live localhost verification: `/health` returned `model_loaded: true`; `/analytics` returned HTTP 200 with 128 stored records and 5 recent rows; Streamlit returned HTTP 200. OpenAPI 3.1 lists the health, prediction, both multilingual, and analytics routes. No comment contents were printed during this check.

## Exact verification performed

Command:

```bash
USE_TF=0 USE_FLAX=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TRANSLATION_PROVIDER=none DATABASE_URL=sqlite:////tmp/toxic_dl_release_suite.db .venv/bin/pytest -q
```

Result: **63 passed, 0 failed, 0 skipped**. Three dependency deprecation warnings were emitted (Starlette/AnyIO and protobuf).

The suite includes:

- API regression checks using isolated test inference, including analytics, translation failure, request-size rejection, API-key enforcement, SQL-injection-shaped data, persistence status, safe errors, CORS settings, and legacy route behavior.
- Real checkpoint inference and model/tokenizer loading tests.
- Real-model API single-comment inference and Hindi, Telugu, and Tamil translation-pipeline journeys using the fixed test translation adapter.
- Translation adapter response validation, transient retry, and provider error sanitization tests with mocked HTTP responses.
- Versioned database migration test verifies existing comment values survive and repeated migration is safe.
- Language detection, multilingual pipeline preservation, frontend helper, Streamlit dashboard empty/backend-unavailable rendering, and URL Coming Soon navigation tests.

Also executed:

```bash
.venv/bin/python -m compileall -q api database frontend src tests
git diff --check
docker compose config --quiet
```

All completed successfully.

## Feature status

| Feature | Status | Notes |
| --- | --- | --- |
| Existing six-label English inference | COMPLETED | Local checkpoint is used by inference regression and API tests. |
| Dashboard and history | COMPLETED | Values are read from SQLAlchemy records; no hardcoded statistics. |
| Translation-based multilingual API/UI | PARTIALLY COMPLETED | Full route-to-model flow verified for Hindi, Telugu, Tamil using test mappings. Live LibreTranslate/provider availability and language quality were not verified. |
| URL analysis | COMPLETED | Explicit disabled Coming Soon view; no scraping. |
| Database compatibility | COMPLETED | Additive migration applied; existing rows preserved; no table reset. |
| Security review | PARTIALLY COMPLETED | Input bounds, CORS, error/log hygiene, translation handling, and persistence paths reviewed; no external dependency vulnerability scan was run. |
| Docker deployment | NOT VERIFIED | Docker build and runtime were not exercised. |
| Browser end-to-end journeys | PARTIALLY COMPLETED | Streamlit AppTest and API tests ran; no separate browser automation or production provider was used. |

## Remaining risks and limitations

- `API_KEY` remains optional for backward compatibility. Set it in shared deployments; no user-level authorization or built-in rate limiter exists.
- The 64 KiB application check uses `Content-Length`. Configure a request-body limit at a reverse proxy too, especially for chunked requests.
- Comments and translations are stored in the existing database. There is no retention/deletion policy; operators must define one and restrict database access.
- The live translation provider is deployment-configured and was not contacted during tests. Provider language support, translation quality, and context loss remain operational/model risks.
- Model probabilities are not calibrated confidence values. The model is experimental and should not be treated as a sole moderation decision source.
- Dependency vulnerability scanning, Docker verification, and real-browser E2E tests remain outstanding.
