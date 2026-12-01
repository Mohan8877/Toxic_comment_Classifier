# Backend API and Frontend Integration Map

The API is served by FastAPI (`api/main.py`). The local base URL is `http://127.0.0.1:8000`. FastAPI also generates OpenAPI JSON at `/openapi.json`, Swagger UI at `/docs`, and ReDoc at `/redoc`.

When `API_KEY` is non-empty, the prediction and analytics endpoints require `X-API-Key: <API_KEY>`. If `API_KEY` is unset, those endpoints remain open for backward-compatible local use. `/` and `/health` are public. There is no account or user-session authentication in this application.

| Feature | Method | Endpoint | Purpose | Request | Response | Authentication | Status / frontend integration |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Service root | GET | `/` | Simple process status | None | `{"service":"toxic-comment-classifier","status":"ok"}` | None | Implemented; no dedicated UI action |
| Runtime health | GET | `/health` | Reports API status, uptime, and model/tokenizer readiness | None | `status` (`ok`/`degraded`), `service`, `uptime_seconds`, `model_loaded` (both artifacts ready) | None | Implemented; Streamlit sidebar uses it for service status |
| English comment classification | POST | `/predict` | Runs the existing DistilBERT six-label inference pipeline and stores the record | `{"comment":"..."}`; 1–5,000 characters | `is_toxic`, `toxicity_score`, six `categories`, `moderation_action`, `model_version`, `classified_at`, `persistence_status` | Conditional API key | Implemented; Single Comment Analysis page |
| Multilingual classification | POST | `/predict/multilingual` | Detects/accepts source language, translates to English as needed, runs the same model, and stores language metadata | `{"comment":"...","language":"hi"}`; `language` optional | Original and translated text, detected/processing language, translation status/provider, six categories, overall score/action, timestamp, persistence status | Conditional API key | Implemented; Multilingual Analysis page |
| Legacy multilingual alias | POST | `/predict-multilingual` | Backward-compatible alias for the canonical multilingual route | Same as `/predict/multilingual` | Same as `/predict/multilingual` | Conditional API key | Implemented; kept for existing clients |
| Dashboard and recent history | GET | `/analytics?limit=20&offset=0` | Returns database-derived totals, per-label counts, score buckets, activity dates, and a recent page of records | Optional `limit` (clamped to 1–100) and `offset` (clamped to 0–100,000) | Counts, `category_distribution`, `toxicity_score_distribution`, `activity_by_day`, `recent_activity` | Conditional API key | Implemented; Dashboard and Classification History pages |
| URL analysis | — | No endpoint | URL scanning is not implemented | None | None | N/A | Coming Soon UI is disabled and does not fetch websites |
| Model information | — | No endpoint | Displays verified static model/task facts | None | None | N/A | Implemented as a static informational page; no invented benchmark figures |

## Request and response examples

### Single comment

```http
POST /predict HTTP/1.1
Content-Type: application/json
X-API-Key: configured-key

{"comment":"This is a respectful comment."}
```

Response shape (probability values shown illustratively):

```json
{
  "is_toxic": false,
  "toxicity_score": 0.12,
  "categories": {
    "toxic": 0.12,
    "severe_toxic": 0.01,
    "obscene": 0.02,
    "threat": 0.01,
    "insult": 0.05,
    "identity_hate": 0.01
  },
  "moderation_action": "allow",
  "model_version": "distilbert_tuned_experimental",
  "classified_at": "2026-11-26T12:00:00Z",
  "persistence_status": "saved"
}
```

The example values are illustrative; they are not a claimed model result. Real responses contain the model's sigmoid probabilities. The aggregate score is the maximum label probability.

### Multilingual comment

```json
{"comment":"नमस्ते","language":"hi"}
```

The response preserves `original_comment`; `translated_comment` is the English text actually passed to the classifier. English input has `translation_performed: false` and `translation_status: "not_required"`. A translation provider failure returns HTTP 503 and does not return any category scores.

## Error behavior

| Status | Meaning |
| --- | --- |
| 400 | Invalid comment/language input, unsupported language hint, or ambiguous automatic detection |
| 401 | Missing or incorrect `X-API-Key` when API key enforcement is configured |
| 413 | Declared request body exceeds 64 KiB |
| 422 | Request schema validation error; submitted values are omitted from validation details |
| 500 | Unexpected inference or server failure; internal exception text is not returned |
| 503 | Model artifacts or translation service are unavailable; no false classification is returned |

For chunked requests without `Content-Length`, enforce a body-size limit at the reverse proxy as well.

## Configuration and external credentials

| Variable | Service / purpose | Required when |
| --- | --- | --- |
| `API_KEY` | Application's optional shared API key, sent as `X-API-Key` by the Streamlit server | Required only when enabling API-key protection; configure the same value for API and frontend processes |
| `TRANSLATION_PROVIDER` | Selects `none`, `libretranslate`, compatible `google`, or fixed-mapping `mock` test adapter | Use `libretranslate`/compatible adapter to classify non-English production comments |
| `TRANSLATION_API_URL` | Backend URL of the chosen translation service | Required for LibreTranslate/compatible provider |
| `TRANSLATION_API_KEY` | Provider credential, if that service requires one | Only for providers requiring credentials; never put it in browser code |
| `TRANSLATION_TIMEOUT` | Provider timeout, bounded by the adapter to 0.1–60 seconds | Optional; defaults to 20 seconds |
| `DATABASE_URL` | SQLAlchemy database URL | Optional for local SQLite; set for another database |
| `MODEL_PATH`, `TOKENIZER_PATH` | Local model and tokenizer artifact paths | The configured checkpoint files must exist; no model API credential is used |

Copy `.env.example` to `.env`, fill only credentials for services you operate, and keep `.env` out of version control. `.env.example` contains placeholders/configuration only. The local LibreTranslate URL in that example assumes a translation service is separately available on port 5000; Compose does not launch that service.

## Integration ownership

The Streamlit API calls are centralized in `frontend/app.py`: `call_prediction_api`, `call_multilingual_prediction_api`, `call_analytics_api`, and `backend_status`. The API routes call `src.predict` or `src.multilingual_pipeline`; persistence goes through `database.crud.create_prediction_record` and the existing SQLAlchemy table. No frontend code loads model files or holds translation provider credentials.
