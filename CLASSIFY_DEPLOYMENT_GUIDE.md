# CLASSiFY — Deployment Readiness & Step-by-Step Deployment Guide

---

## 1. Prerequisites & Required Versions

- **Backend**: Python `3.10+` (verified locally on Python `3.12.3`; Docker uses `python:3.10-slim`), `2 GB` RAM minimum (`4 GB` recommended; measured peak RSS `~1.0 GB` on CPU), `~2.5 GB` disk space.
- **Frontend**: Node.js `20+` and `npm` (verified on `v20.19.4` / `npm 10.8.2`) for building static assets.
- **Container Stack (Optional/Recommended)**: Docker & Docker Compose v2 (`docker compose config -q` verified).

---

## 2. Required vs. Optional Files & Dependencies

### Required for Production Runtime
- **Backend**: `api/`, `database/`, `src/`, `requirements-backend.txt` (`fastapi`, `uvicorn[standard]`, `transformers`, `sentencepiece`, `sqlalchemy`, `python-dotenv`, `numpy`, `reportlab`) + `torch==2.6.0` (CPU wheel).
- **ML Model & Tokenizer (`257 MB`)**: `models/distilbert_experiments/exp_v1_tuned/` containing `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`.
- **Frontend**: `frontend/package.json`, `frontend/package-lock.json`, `frontend/vite.config.js`, `frontend/index.html`, `frontend/src/`, `frontend/public/media/`, and `frontend/nginx.conf` (for Nginx static serving).
- **Container & Env**: `Dockerfile`, `compose.yaml`, `.dockerignore`, `.env.example`.

### Optional / Development / Training Only (Excluded from Docker Image via `.dockerignore`)
- **Training & Datasets**: `data/` (`67 MB` processed CSVs + raw CSV), `notebooks/`, `scripts/`, `models/backups/`, `models/distilbert_experiments/exp_v0/`, `models/distilbert_model/`, `models/toxic_model.keras`.
- **Testing & Docs**: `tests/`, `*.pdf`, `R220325/`.
- **Legacy UI**: `frontend/app.py`, `requirements-frontend.txt` (Streamlit fallback; not used by `frontend-react`).
- **Optional External Keys**: `YOUTUBE_API_KEY` (YouTube analysis), `TRANSLATION_API_KEY` / `MYMEMORY_API_KEY` / `BHASHINI_SERVICE_ID` (translation providers), `API_KEY` (`X-API-Key` protection).

---

## 3. Frontend Deployment Steps

```bash
cd frontend
npm ci
VITE_API_URL=/api npm run build
```

- Outputs static SPA to `frontend/dist/` (`index.html`, `assets/*.js`, `assets/*.css`, `media/*`).
- Serve `frontend/dist/` with Nginx (`frontend/nginx.conf`) or any static CDN/host.
- **SPA Routing & Proxy**: `frontend/nginx.conf` routes unknown paths to `/index.html` and proxies `/api/` to `http://backend:8000/` with `client_max_body_size 128k;`. For separate-origin static hosting, set `VITE_API_URL=https://api.your-domain.com` at build time and add that origin to backend `ALLOWED_ORIGINS`.

---

## 4. Backend Deployment Steps

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
pip install -r requirements-backend.txt
cp .env.example .env
# Edit .env: set API_KEY, ALLOWED_ORIGINS, TRANSLATION_PROVIDER, YOUTUBE_API_KEY

uvicorn api.main:app --host 0.0.0.0 --port 8000
```

- **Workers**: Use **1 worker** per container when using SQLite (`toxicity.db`), in-memory rate limiting (`api/rate_limit.py`), and in-memory PDF report cache (`src/pdf_report.py`).
- **Health Checks**: `GET /health` (`200`, `model_loaded: true`) and `GET /health/translations` (`200`).

---

## 5. ML Model & Tokenizer Setup

1. Ensure `models/distilbert_experiments/exp_v1_tuned/` is present on disk (not committed to standard Git due to `.gitignore`).
2. Set `MODEL_PATH` and `TOKENIZER_PATH` to that directory (relative or absolute).
3. If bind-mounting into Docker, ensure read permissions for `appuser`:
   ```bash
   chmod -R a+rX models/distilbert_experiments/exp_v1_tuned
   ```
4. If artifacts are missing, `/health` reports `"status": "degraded"` (`model_loaded: false`) and `/predict` returns HTTP `503`.

---

## 6. Combined Docker Compose Deployment (Local vs. Cloud)

```bash
cp .env.example .env
touch toxicity.db
docker compose up --build -d
```

- **Services**: `backend` (`127.0.0.1:8000`, healthchecked on `/health`, mounts `./toxicity.db` and `./models/distilbert_experiments/exp_v1_tuned:ro`) + `frontend` (`127.0.0.1:5173:80`, Nginx serving `frontend/dist` and proxying `/api/`).
- **Local vs. Cloud**: `compose.yaml` binds `127.0.0.1` ports for local/reverse-proxied hosts. For cloud deployment, place a TLS reverse proxy (Caddy/Nginx/Cloud LB) in front of port `80`/`443`, set `ALLOWED_ORIGINS` to your HTTPS domain, and set a strong `API_KEY`.

---

## 7. Database Persistence, Updates & Rollback

- **Migrations**: `init_db()` runs `Base.metadata.create_all()` and additive `run_migrations()` automatically on startup (`schema_migrations` table).
- **Backup before update**: `cp toxicity.db toxicity.db.backup.$(date +%Y%m%d-%H%M%S)`
- **Restart / Update**: `docker compose pull && docker compose up --build -d`
- **Rollback**: Stop containers (`docker compose down`), restore the backed-up `toxicity.db`, check out the previous Git commit, and run `docker compose up -d`.
