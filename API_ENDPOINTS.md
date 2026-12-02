# Backend API and Frontend Integration Map

The API is served by FastAPI (`api/main.py`). The local base URL is `http://127.0.0.1:8000` (proxied at `/api` in Vite dev and Nginx production). FastAPI generates OpenAPI JSON at `/openapi.json`, Swagger UI at `/docs`, and ReDoc at `/redoc`.

When `API_KEY` is non-empty, protected endpoints require `X-API-Key: <API_KEY>`. If `API_KEY` is unset, those endpoints remain open for local/backward-compatible use. `/`, `/health`, and `/health/translations` are public. There is no user-account or session authentication.

| Feature | Method | Endpoint | Purpose | Request | Response | Auth | Frontend Integration |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Service root | GET | `/` | Simple process liveness check | None | `{"service":"toxic-comment-classifier","status":"ok"}` | None | None |
| Runtime health | GET | `/health` | Reports API status, uptime, and model/tokenizer readiness | None | `status` (`ok`/`degraded`), `service`, `uptime_seconds`, `model_loaded` | None | `Sidebar.jsx` / `App.jsx` (`getHealth`) |
| Translation health | GET | `/health/translations` | Reports active translation provider readiness and supported codes | None | `status`, `provider`, `configured`, `reachable`, `supported_languages` | None | `MultilingualAnalysis.jsx`, `Settings.jsx` |
| Single comment prediction | POST | `/predict` | Classifies English comment across 6 toxicity labels and persists record | `{"comment":"..."}` (1–5,000 chars) | `is_toxic`, `toxicity_score`, `categories`, `moderation_action`, `model_version`, `classified_at`, `persistence_status` | Conditional `X-API-Key` + rate limit | `SingleComment.jsx` (`predictSingleComment`) |
| Multilingual classification | POST | `/predict/multilingual` | Detects/uses language hint, translates to English if needed, classifies, and persists metadata | `{"comment":"...","language":"hi"}` (`language` optional) | Original & translated text, detected language/code/confidence, translation status/provider, 6 categories, score, action, timestamp, persistence status | Conditional `X-API-Key` + rate limit | `MultilingualAnalysis.jsx` (`predictMultilingualComment`) |
| Legacy multilingual alias | POST | `/predict-multilingual` | Backward-compatible alias for `/predict/multilingual` | Same as `/predict/multilingual` | Same as `/predict/multilingual` | Conditional `X-API-Key` + rate limit | Legacy clients |
| Analytics & history | GET | `/analytics` | Returns DB aggregates, distributions, daily activity, and paginated/filtered records | Query: `limit` (1–100), `offset` (0–100,000), `sort_by` (`newest`/`oldest`/`score_high`/`score_low`), `search`, `moderation_status` (`all`/`allow`/`flag`/`hide_and_flag`) | `total_comments`, `toxic_comments`, `non_toxic_comments`, `category_distribution`, `toxicity_score_distribution`, `activity_by_day`, `recent_activity`, `filtered_comments` | Conditional `X-API-Key` | `Dashboard.jsx`, `Analytics.jsx`, `HistoryPage.jsx` |
| Video comment analysis | POST | `/analyze/video` | Retrieves YouTube (Data API v3) or Instagram (capability notice) comments, classifies each, and caches report | `{"url":"...","max_comments":200}` (`max_comments` 1–500) | `report_id`, `metadata`, `retrieval_status`, `retrieval_error`, counts, `toxicity_rate`, `category_breakdown`, `top_toxic_comments`, `all_comments`, `generated_at` | Conditional `X-API-Key` + rate limit | `VideoAnalysis.jsx` (`analyzeVideoUrl`) |
| PDF moderation report | POST | `/reports/video-analysis/pdf` | Generates and streams a ReportLab PDF report for a cached `report_id` | `{"report_id":"..."}` (8–64 chars) | `application/pdf` binary stream with `Content-Disposition: attachment` | Conditional `X-API-Key` + rate limit | `VideoAnalysis.jsx` (`downloadVideoPdfReport`) |

## Request and response examples

### Single comment

```http
POST /predict HTTP/1.1
Content-Type: application/json
X-API-Key: configured-key

{"comment":"This is a respectful comment."}
```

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
  "classified_at": "2026-12-01T12:00:00Z",
  "persistence_status": "saved"
}
```

### Multilingual comment

```json
{"comment":"नमस्ते","language":"hi"}
```

English input returns `translation_performed: false` and `translation_status: "not_required"`. Translation provider failure returns HTTP `503` without returning category scores.

## Error codes

| Status | Meaning |
| --- | --- |
| `400` | Invalid comment/language/URL input, unsupported language hint, or ambiguous automatic detection |
| `401` | Missing or incorrect `X-API-Key` when `API_KEY` is configured |
| `404` | `report_id` not found or expired on `/reports/video-analysis/pdf` |
| `413` | Declared request body exceeds `64 KiB` (`65,536` bytes) |
| `422` | Pydantic request schema validation error (submitted text omitted from details) |
| `429` | In-memory sliding-window rate limit exceeded (`PREDICTION_RATE_LIMIT` per `PREDICTION_RATE_WINDOW_SECONDS`) |
| `500` | Unexpected inference, PDF generation, or server error |
| `503` | Model artifacts, translation service, or external video API unavailable |
