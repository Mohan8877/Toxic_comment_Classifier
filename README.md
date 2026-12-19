# CLASSiFY — AI Toxic Comment Classification & Moderation Platform

**CLASSiFY** is a full-stack deep-learning comment moderation platform powered by a fine-tuned **DistilBERT** six-label sequence classifier (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`), a **Translate → Tokenize → Label (TTL)** multilingual pipeline supporting 30 Indian and international languages, **YouTube Data API v3** video comment auditing with **ReportLab PDF** moderation report generation, **SQLite/SQLAlchemy** persistence, and a **React 18 + Vite** workspace UI.

---

## Key Documentation

- **[Complete Technical Documentation](CLASSIFY_COMPLETE_TECHNICAL_DOCUMENTATION.md)** — Full 18-section architecture, ML model & dataset analysis, API specs, database ER diagram, sequence diagrams, and developer handover.
- **[Production Deployment Guide](DEPLOYMENT_GUIDE.md)** — Docker Compose, Nginx/Vite static serving, model artifact provisioning, environment variables, and troubleshooting.
- **[API Endpoints Reference](API_ENDPOINTS.md)** — Complete FastAPI endpoint inventory, schemas, and frontend integration map.

---

## Quick Start (Local Development)

### 1. Backend (FastAPI + DistilBERT)

Requires Python `3.10+` and the tuned model checkpoint at `models/distilbert_experiments/exp_v1_tuned/`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
pip install -r requirements-backend.txt
cp .env.example .env

uvicorn api.main:app --host 0.0.0.0 --port 8000
```

- API Base: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`

### 2. Frontend (React + Vite)

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

- Web UI: `http://localhost:5173` (Vite proxies `/api/*` to `http://127.0.0.1:8000`).

### 3. Docker Compose (Production-Style Stack)

```bash
cp .env.example .env
docker compose up --build -d
```

---

## Running Tests

```bash
source .venv/bin/activate
python -m pytest tests/ -v --ignore=tests/__pycache__
```

---

## Security & Operational Notes

- Configure `API_KEY` and explicit `ALLOWED_ORIGINS` in `.env` before exposing the API beyond localhost.
- Keep `.env` out of version control; use `.env.example` as the safe template.
- Never deploy without verifying `models/distilbert_experiments/exp_v1_tuned/` is present and readable.
