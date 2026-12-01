# Toxic Comment Classification System — V2

Python application for six-label comment moderation. FastAPI owns inference and persistence; the Streamlit app calls the API and presents dashboard, analysis, history, and model information views.

## Architecture report

- **Frontend:** Streamlit in `frontend/app.py`; one responsive navigation shell with dashboard, single-comment analysis, multilingual analysis, URL Coming Soon, recent history, and model information.
- **Backend/API:** FastAPI in `api/main.py`; Pydantic request/response schemas in `api/schemas.py`; `/predict` and both multilingual paths remain available.
- **Inference:** `src/predict.py` loads the local DistilBERT sequence classifier and tokenizer once per process, preprocesses using `src/preprocessing.py`, computes sigmoid probabilities, and returns the existing six labels.
- **Multilingual processing:** `src/multilingual_pipeline.py` detects or accepts a language hint, translates supported non-English input to English through an adapter in `src/translation.py`, and calls the same classifier. Supported language codes default to `en,hi,te,ta` and can be configured.
- **Persistence:** SQLAlchemy models and CRUD in `database/`; SQLite by default. A versioned, additive migration fills in missing multilingual history columns on older `comments` tables while preserving existing rows. `create_all` remains non-destructive.
- **Configuration/deployment:** `.env.example`, Dockerfile, and Compose configuration. Model artifacts are local/ignored files and are not changed by this implementation.
- **Tests:** pytest suite in `tests/`. The local model integration tests require the checkpoint directories to be present.

## Setup and launch

Use Python 3.10+ and the existing model checkpoint at `models/distilbert_experiments/exp_v1_tuned/`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

In a second terminal:

```bash
source .venv/bin/activate
streamlit run frontend/app.py --server.port 8501
```

The UI is served at `http://localhost:8501`; the API is at `http://localhost:8000`. Set `API_URL` for the frontend when the API runs elsewhere.

## Environment

| Variable | Purpose | Default |
| --- | --- | --- |
| `DATABASE_URL` | SQLAlchemy connection string | `sqlite:///./toxicity.db` |
| `MODEL_PATH`, `TOKENIZER_PATH` | Matching local artifact directories | `models/distilbert_experiments/exp_v1_tuned` |
| `API_KEY` | Optional `X-API-Key` protection for prediction and analytics routes | unset (no authentication) |
| `ALLOWED_ORIGINS` | Comma-separated browser origins | Local Streamlit origins in `.env.example` |
| `API_URL` | Streamlit-to-FastAPI address | `http://localhost:8000` |
| `TRANSLATION_PROVIDER` | `mymemory`, `bhashini`, `libretranslate`, compatible `google`, `mock`, or `none` | `none` in code; `.env.example` selects `mymemory` |
| `TRANSLATION_FALLBACK_PROVIDER` | Optional fallback provider when primary fails | unset |
| `TRANSLATION_API_URL` | Backend translation service base URL | Provider default |
| `TRANSLATION_API_KEY` | Optional backend-only provider credential (Bhashini Dhruva key / LibreTranslate key) | unset |
| `MYMEMORY_API_KEY` | Optional MyMemory key for higher daily quota | unset (free anonymous quota) |
| `BHASHINI_SERVICE_ID` | Optional Bhashini `serviceId` override | unset |
| `TRANSLATION_TIMEOUT` | Translation HTTP timeout in seconds | `20` |
| `SUPPORTED_LANGUAGES` | Permitted source language codes | `en,hi,te,ta,kn,ml,bn,es,fr` |

`.env` is ignored by Git. `API_KEY` is optional for compatibility; configure it for shared or exposed deployments and set the same value in the Streamlit server environment. Do not put provider credentials in browser code.

## API

Comment text is limited to 5,000 characters. Requests declaring a body over 64 KiB receive HTTP 413; configure a body-size limit at the reverse proxy as well, since chunked requests may omit `Content-Length`.

### `GET /health`

Reports API status, uptime, and whether model artifacts load.

### `POST /predict`

Request:

```json
{"comment":"You are a terrible person."}
```

Response includes `is_toxic`, `toxicity_score`, all six `categories`, `moderation_action`, `model_version`, `classified_at`, and `persistence_status`. Persistence status tells the caller whether the result was recorded in history. Per-category scores are sigmoid probabilities, not calibrated confidence values. The overall score is the maximum category probability; `is_toxic` uses the existing 0.5 threshold.

### `POST /predict/multilingual` (alias: `POST /predict-multilingual`)

Request:

```json
{"comment":"आप कैसे हैं?","language":"hi"}
```

`language` may be omitted for automatic detection. A response preserves `original_comment` and returns detected language metadata, translation status/provider, the processing language, the English text used internally, and the standard six-label result. Ambiguous/unsupported input returns a client error. Provider failure returns HTTP 503 and no classification. The translation adapter is configurable; the application does not claim that every provider supports every configured code.

### `GET /analytics?limit=20`

Returns counts derived from persisted predictions, per-category positive counts, activity by stored date, and up to 100 recent records. Empty databases return zero counts and empty activity. The history endpoint contains original comment text and therefore should only be exposed to authorized users.

## Database and privacy

Predictions are saved to the existing `comments` table, including original text and (for translated inputs) translation metadata. Migration version 1 adds only missing `original_language`, `language_code`, `translated_comment`, `translation_performed` (default 0), and `translation_provider` columns. It creates a `schema_migrations` version table, does not drop/recreate data tables, and leaves existing prediction values intact. No account or identity fields are added. The application currently has no retention/deletion policy; operators should restrict database access and define retention for their deployment. Analytics aggregate existing records without inventing values.

## Security notes and limitations

- CORS methods and headers are restricted and credentials are not enabled. Set explicit origins; `*` should not be used for a public deployment.
- API-key enforcement is optional for backward compatibility. There is no built-in rate limiter or user-level authorization; place the service behind an authenticated reverse proxy/rate limiter before public exposure.
- Input text length, declared request size, provider timeouts/retries, and external error details are bounded. Translation errors do not fall back to classifying untranslated text. Logs avoid recording comment text.
- This is a moderation aid, not a fully secure or calibrated safety decision system. The English-trained model's behavior on translated language can be affected by translation quality and context loss.
- URL scanning is explicitly unavailable. The URL page does not fetch or scan external sites.

## Tests

```bash
pytest -q
```

Tests use the configured local checkpoint for real inference. No paid translation service is required by the unit suite; provider integrations should be tested with mocked HTTP responses. Use a temporary `DATABASE_URL` for test runs to keep an existing local database unchanged.

See [API_ENDPOINTS.md](API_ENDPOINTS.md) for the full endpoint inventory, request/response examples, auth rules, frontend mapping, and credential setup.

## Translation Providers & Troubleshooting

- **MyMemory (`TRANSLATION_PROVIDER=mymemory`)**: Free public REST API (`https://api.mymemory.translated.net/get`). No API key is required for basic usage (anonymous daily character limit applies; set optional `MYMEMORY_API_KEY` for higher quota). Supports `en`, `hi`, `te`, `ta`, `kn`, `ml`, `bn`, `es`, `fr`.
- **Bhashini (`TRANSLATION_PROVIDER=bhashini`)**: Targets `https://dhruva-api.bhashini.gov.in/services/inference/pipeline`. Requires a valid **Dhruva Inference API key** in `TRANSLATION_API_KEY` (generated via Bhashini ULCA/Udyat `getModelsPipeline`, not a raw profile key alone).
- **LibreTranslate (`TRANSLATION_PROVIDER=libretranslate`)**: Open-source, self-hostable translation server (`docker run -ti --rm -p 5000:5000 libretranslate/libretranslate`) with no external API quota when self-hosted.
- **Controlled Fallback**: Optionally set `TRANSLATION_FALLBACK_PROVIDER=mymemory` so a primary provider failure safely falls back once without silently classifying untranslated text.
- **Troubleshooting HTTP 401**: Verify `TRANSLATION_API_KEY` matches the active `TRANSLATION_PROVIDER` (for Bhashini, ensure it is a Dhruva inference token, not a ULCA profile key).
- **Troubleshooting HTTP 503**: Returned when the translation provider is unreachable, rate-limited, misconfigured, or returns empty/untranslated text. Run `python -m pytest tests/test_translation.py tests/test_multilingual_pipeline.py -v` to verify with mocked HTTP responses.

## Docker

`Dockerfile` has backend and frontend targets; `compose.yaml` describes local multi-service startup. Review its volume paths, set an API key, and configure explicit allowed origins before deployment. Docker build and deployment were not verified as part of the code changes described here.
