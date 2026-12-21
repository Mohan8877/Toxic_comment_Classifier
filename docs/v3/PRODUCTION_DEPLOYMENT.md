# CLASSiFY v3.0.0-rc1 — Production Deployment & Rollback Guide

## 1. Deployment Architecture
CLASSiFY v3.0 separates English/YouTube moderation from native multilingual inference:
1. **`classify-frontend`** (`nginx:1.27-alpine`): Serves the React/Vite static bundle, injects `X-API-Key` server-side on `/api/` proxy calls, and routes `/api/*` to `BACKEND_URL`.
2. **`classify-backend`** (`Dockerfile.backend`): FastAPI + `exp_v1_tuned` DistilBERT (`256 MB` model). Handles `POST /predict` (single English), `/analyze/video*` (YouTube v2 + PDF + Instagram Coming Soon), `/analytics`, `/health`, and proxies `POST /predict/multilingual` to `classify-multilingual` when `V3_MULTILINGUAL_MODEL_ENABLED=true`.
3. **`classify-multilingual`** (`Dockerfile.multilingual`): Isolated FastAPI + `classify_v3_xlmr` XLM-RoBERTa FP32 (`1,060.69 MB` model). Runs `V3_INFERENCE_RUNTIME=pytorch` offline with `--workers 1`, calibrated thresholds, `toxic_head` policy, and `X-Service-Key` internal authentication.

## 2. Minimum Hosting Requirements (Measured)
- **Multilingual Service**: **2 GB RAM minimum** (4 GB recommended; measured ~`1,082 MB` loaded RSS, ~`1,898 MB` peak under batched inference).
- **Main Backend**: **1 GB RAM minimum** (PostgreSQL recommended; SQLite on ephemeral container disk loses history on redeploy/restart).
- **Frontend**: **256–512 MB RAM**.

## 3. Environment Variables (Sanitized)
See [`.env.production.example`](file:///home/mohan-r220325/Desktop/TOXIC_DL/.env.production.example) for the complete template across all 3 services:
- Use **separate** secrets for `API_KEY` (frontend -> backend) and `V3_MULTILINGUAL_SERVICE_API_KEY` / `MULTILINGUAL_SERVICE_API_KEY` (backend -> multilingual service).
- Keep `V3_MULTILINGUAL_MODEL_ENABLED=false` in repository defaults; enable it explicitly in production backend environment variables (`V3_MULTILINGUAL_MODEL_ENABLED=true`, `V3_MULTILINGUAL_MODE=service`).
- **Database Note**: Render/container local disks are ephemeral. Production deployments **must** use managed PostgreSQL (`DATABASE_URL=postgresql://...`) rather than SQLite, and take a `pg_dump` snapshot before upgrading.

## 4. Exact Git, Docker Build & GHCR Publication Commands
```bash
# 1. Verify clean branch and commit authorized source changes (never commit .env, models/, data/)
git status
git add <reviewed-files>
git commit -m "release: CLASSiFY v3.0.0-rc1 isolated multilingual service and production packaging"
git push origin v3-multilingual-development

# 2. Authenticate with GHCR (using PAT with write:packages)
echo "$GHCR_TOKEN" | docker login ghcr.io -u Mohan8877 --password-stdin

# 3. Build linux/amd64 images and tag v3.0.0-rc1 (do NOT overwrite :latest)
docker compose -f docker-compose.v3-production.yml build
docker tag classify-multilingual:v3.0.0-rc1 ghcr.io/mohan8877/classify-multilingual:v3.0.0-rc1
docker tag classify-backend:v3.0.0-rc1 ghcr.io/mohan8877/classify-backend:v3.0.0-rc1
docker tag classify-frontend:v3.0.0-rc1 ghcr.io/mohan8877/classify-frontend:v3.0.0-rc1

# 4. Push versioned images and record immutable digests
docker push ghcr.io/mohan8877/classify-multilingual:v3.0.0-rc1
docker push ghcr.io/mohan8877/classify-backend:v3.0.0-rc1
docker push ghcr.io/mohan8877/classify-frontend:v3.0.0-rc1
```

## 5. Render Deployment Sequence
1. **Multilingual Inference Service** (`classify-multilingual`, Private Service or Web Service):
   - Image: `ghcr.io/mohan8877/classify-multilingual:v3.0.0-rc1`
   - Env: `V3_INFERENCE_RUNTIME=pytorch`, `MULTILINGUAL_SERVICE_API_KEY=<internal-key>`, `PORT=8001`
   - Health check: `GET /health` -> wait for `status: "ok"`; optionally verify `GET /ready`.
2. **Main Backend** (`classify-backend`):
   - Image: `ghcr.io/mohan8877/classify-backend:v3.0.0-rc1`
   - Env: `DATABASE_URL=<postgres-url>`, `API_KEY=<frontend-key>`, `V3_MULTILINGUAL_MODEL_ENABLED=true`, `V3_MULTILINGUAL_MODE=service`, `V3_MULTILINGUAL_SERVICE_URL=http://<internal-multilingual-host>:8001`, `V3_MULTILINGUAL_SERVICE_API_KEY=<internal-key>`, `INSTAGRAM_ANALYSIS_ENABLED=false`
   - Health check: `GET /health` and `GET /health/translations` (`provider: "CLASSiFY XLM-RoBERTa"`, `v3_enabled: true`).
3. **Frontend** (`classify-frontend`):
   - Image: `ghcr.io/mohan8877/classify-frontend:v3.0.0-rc1`
   - Env: `BACKEND_URL=https://<backend-host>`, `API_KEY=<frontend-key>`, `PORT=80`
4. **Production Verification**:
   - Confirm `GET /api/health/translations` returns `status: "ready"`, `provider: "CLASSiFY XLM-RoBERTa"`.
   - Test Single Comment (`POST /api/predict` -> `distilbert_tuned_experimental`), Multilingual Telugu (`POST /api/predict/multilingual` -> `classify_v3_xlmr`, `translation_performed: false`), and Instagram Coming Soon (`503`).

## 6. Database Backup, Migration & Rollback
- **Backward-Compatible Migrations**: `database/migrations.py` applies additive, idempotent migrations (`v1` multilingual metadata, `v2` `session_id VARCHAR(128)` + `ix_comments_session_id` index) on both SQLite and PostgreSQL without rewriting existing rows. Historical rows with `session_id IS NULL` are preserved and never exposed to new anonymous sessions.
- **Pre-Deploy Backup**:
  - PostgreSQL: `pg_dump "$DATABASE_URL" -Fc -f classify_pre_v3_$(date +%Y%m%d).dump`
  - SQLite: `sqlite3 toxicity.db ".backup 'toxicity_pre_v3.db'"`
- **Database Rollback**:
  - PostgreSQL: `pg_restore --clean --if-exists -d "$DATABASE_URL" classify_pre_v3_<date>.dump`
  - SQLite: Stop API, restore `cp toxicity_pre_v3.db toxicity.db`, restart API.

## 7. Anonymous Session Isolation
- `api/main.py` issues a 256-bit `HttpOnly`, `SameSite=Lax` (`Secure` on HTTPS / `X-Forwarded-Proto: https`) `classify_session` cookie.
- `/analytics`, `/predict`, `/predict/multilingual`, `/analyze/video`, `/analyze/video/jobs/{job_id}`, `/reports/video-analysis/pdf`, and `X-Idempotency-Key` caches are scoped strictly to `classify_session`.

## 8. Rollback Procedure
- **Instant Feature Rollback (no redeploy)**: Set `V3_MULTILINGUAL_MODEL_ENABLED=false` on `classify-backend` to revert `POST /predict/multilingual` to the v2 pipeline immediately.
- **Full Image Rollback**: Repoint Render services to the previous `v2.2.0-rc1` (or `:latest`) immutable digests and restore PostgreSQL from the pre-release `pg_dump`.

## 9. Troubleshooting
- **503 on `/predict/multilingual`**: Check `V3_MULTILINGUAL_SERVICE_URL`, matching `V3_MULTILINGUAL_SERVICE_API_KEY` vs `MULTILINGUAL_SERVICE_API_KEY`, and `/ready` on the multilingual service.
- **OOM / 502 on Multilingual Service**: Confirm host has `>= 2 GB` RAM (`--workers 1`) and `MULTILINGUAL_SERVICE_MAX_BATCH_SIZE <= 16`.
