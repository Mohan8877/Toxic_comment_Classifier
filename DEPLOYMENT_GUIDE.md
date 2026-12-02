# CLASSiFY — Production Deployment Guide

This guide provides platform-independent instructions for deploying the **CLASSiFY** Toxic Comment Classification platform (FastAPI backend + DistilBERT model + React/Vite frontend).

---

## 1. Deployment Architecture

CLASSiFY consists of two deployable units:

1. **Backend Service (`api.main:app`)**:
   - Python 3.10+ FastAPI + Uvicorn ASGI server (`port 8000` by default).
   - Loads the local fine-tuned DistilBERT checkpoint (`MODEL_PATH` / `TOKENIZER_PATH`, ~257 MB) into memory at startup.
   - Connects to SQLite (`sqlite:///./toxicity.db` by default) or PostgreSQL via `DATABASE_URL`.
   - Calls external translation providers (MyMemory, Bhashini, LibreTranslate, or Google-compatible) and YouTube Data API v3 over HTTPS.
2. **Frontend Service (`frontend/dist/`)**:
   - React 18 + Vite 6 single-page application (SPA) built to static assets (`npm run build`).
   - Served by Nginx (`frontend/nginx.conf`, Docker target `frontend-react`) or any static CDN/host.
   - Proxies `/api/*` requests to the FastAPI backend (or targets `VITE_API_URL` directly when hosted on a separate domain).

---

## 2. Prerequisites & Resource Requirements

- **Backend**:
  - Python `3.10+` (verified on Python `3.12` locally; `Dockerfile` uses `python:3.10-slim` with PyTorch `2.6.0` CPU).
  - **RAM**: Minimum **2 GB** (4 GB recommended) for PyTorch + DistilBERT (`256 MB` `model.safetensors` + runtime tensors).
  - **Disk**: ~1.5–2.5 GB for Python ML dependencies + `257 MB` model checkpoint (`models/distilbert_experiments/exp_v1_tuned/`).
- **Frontend**:
  - Node.js `20+` and `npm` for building `frontend/dist/`.

---

## 3. Model Artifact Provisioning

The active inference checkpoint is **not** committed to standard small Git repos if size limits apply (~257 MB). Before starting the backend, ensure the following directory exists and is readable:

```text
models/distilbert_experiments/exp_v1_tuned/
├── config.json
├── model.safetensors       (256 MB)
├── tokenizer.json          (695 KB)
└── tokenizer_config.json
```

If bind-mounting into Docker (`compose.yaml`), ensure world-read permissions so the non-root container user (`appuser`) can read `model.safetensors`:

```bash
chmod -R a+rX models/distilbert_experiments/exp_v1_tuned
```

---

## 4. Environment Configuration

Copy `.env.example` to `.env` and configure production values:

```bash
cp .env.example .env
```

Key variables to set for production:

| Variable | Production Recommendation |
| --- | --- |
| `API_KEY` | Strong random secret (enables `X-API-Key` header enforcement on `/predict`, `/predict/multilingual`, `/analytics`, `/analyze/video`, `/reports/video-analysis/pdf`) |
| `ALLOWED_ORIGINS` | Exact comma-separated frontend origins (e.g. `https://classify.example.com`). Never use `*` in production. |
| `DATABASE_URL` | Persistent SQLite path (e.g. `sqlite:////app/data/toxicity.db`) or PostgreSQL URL (`postgresql+psycopg2://...`) |
| `MODEL_PATH` / `TOKENIZER_PATH` | Path to `exp_v1_tuned` directory |
| `TRANSLATION_PROVIDER` | `mymemory`, `bhashini`, `libretranslate`, or `google` (defaults to `none` in code if unset) |
| `TRANSLATION_API_KEY` | Required for Bhashini (Dhruva inference key) or paid LibreTranslate/Google endpoints |
| `YOUTUBE_API_KEY` | Google Cloud YouTube Data API v3 key (required for YouTube video comment analysis) |
| `VITE_API_URL` | `/api` when behind Nginx/Vite proxy, or `https://api.classify.example.com` for standalone frontend hosting |
| `VITE_API_KEY` | Only needed if `API_KEY` is enforced and browser calls backend directly; note any `VITE_*` value is embedded in client JS. For stricter security, inject `X-API-Key` at your reverse proxy. |

---

## 5. Option A: Docker Compose Deployment (Recommended)

The repository includes a multi-stage [Dockerfile](Dockerfile) (`backend-base` and `frontend-react`) and [compose.yaml](compose.yaml):

```bash
# 1. Prepare environment & database file
cp .env.example .env
touch toxicity.db

# 2. Build and start backend + React Nginx frontend
docker compose up --build -d

# 3. Verify health
curl http://127.0.0.1:8000/health
```

- **Frontend**: `http://127.0.0.1:5173` (Nginx serving `frontend/dist` and proxying `/api/*` to `backend:8000`).
- **Backend**: `http://127.0.0.1:8000` (FastAPI + Uvicorn).

---

## 6. Option B: Manual / Bare-Metal Production Deployment

### Backend

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
pip install -r requirements-backend.txt

# Start FastAPI (single worker recommended per container when using SQLite & in-memory rate limiter)
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

> **Note on workers**: `api/rate_limit.py` and `src/pdf_report.py` (cached PDF reports) use in-process memory, and SQLite is single-writer. Run 1 Uvicorn worker per instance unless migrating rate limiting, report caching, and DB to Redis/PostgreSQL.

### Frontend

```bash
cd frontend
npm ci
VITE_API_URL=/api npm run build
```

Serve `frontend/dist/` via Nginx (using `frontend/nginx.conf` as a reference) or any static host.

---

## 7. Database Initialization & Migrations

- No manual migration CLI is needed: `init_db()` in `database/session.py` runs automatically on backend import/startup.
- `Base.metadata.create_all(bind=engine)` creates missing tables non-destructively.
- `run_migrations(engine)` in `database/migrations.py` applies idempotent additive migrations recorded in `schema_migrations`.
- **Backup**: Before upgrading, back up `toxicity.db` (or take a PostgreSQL snapshot).

---

## 8. Health Checks, Reverse Proxy & Troubleshooting

- **Health Endpoint**: `GET /health` returns HTTP `200` with `{"status": "ok", "model_loaded": true}` when both model and tokenizer are loaded (`"status": "degraded"` if missing).
- **Translation Readiness**: `GET /health/translations` reports active provider status (`ready`, `unavailable`, `not_configured`, `test_only`).
- **Body Size Limit**: Backend enforces a `64 KiB` limit via `ContentLengthLimitMiddleware`; configure `client_max_body_size 128k;` at Nginx to catch chunked requests.
- **Common Issues**:
  - `503 Classification model is unavailable`: Verify `MODEL_PATH` and `TOKENIZER_PATH` exist and are readable.
  - `503 Translation service is unavailable`: Check `TRANSLATION_PROVIDER`, `TRANSLATION_API_URL`, `TRANSLATION_API_KEY`, and outbound HTTPS connectivity.
  - `401 Invalid or missing API key`: Ensure `X-API-Key` matches backend `API_KEY`.
