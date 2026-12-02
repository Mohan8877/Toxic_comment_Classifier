FROM python:3.12-slim AS backend-base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=5 \
    MODEL_PATH=/app/models/distilbert_experiments/exp_v1_tuned \
    TOKENIZER_PATH=/app/models/distilbert_experiments/exp_v1_tuned \
    DATABASE_URL=sqlite:////app/data/toxicity.db

WORKDIR /app

COPY requirements-backend.txt ./
RUN python -m pip install --upgrade pip setuptools wheel && \
    python -m pip install --index-url https://download.pytorch.org/whl/cpu --timeout 180 --retries 5 --no-cache-dir torch==2.6.0 && \
    python -m pip install --timeout 180 --retries 5 --no-cache-dir -r requirements-backend.txt langdetect==1.0.9

COPY api ./api
COPY database ./database
COPY src ./src
COPY models/distilbert_experiments/exp_v1_tuned ./models/distilbert_experiments/exp_v1_tuned

RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/data && \
    chmod -R a+rX /app/models/distilbert_experiments/exp_v1_tuned && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=20s --timeout=10s --start-period=45s --retries=5 \
    CMD python -c "import os, urllib.request; port = os.getenv('PORT') or os.getenv('API_PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5).read()" || exit 1

CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-${API_PORT:-8000}}"]

# React + Vite Production Builder
FROM node:20-alpine AS frontend-builder

WORKDIR /app/frontend

ARG VITE_API_URL=/api
ENV VITE_API_URL=$VITE_API_URL

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build

# React + Vite Production Static Server (Nginx + env-driven /api proxy)
FROM nginx:1.27-alpine AS frontend-react

ENV PORT=80 \
    BACKEND_URL=http://classify-backend:8000 \
    NGINX_ENVSUBST_FILTER=PORT|BACKEND_URL

COPY --from=frontend-builder /app/frontend/dist /usr/share/nginx/html
COPY frontend/nginx.conf.template /etc/nginx/templates/default.conf.template

EXPOSE 80

HEALTHCHECK --interval=20s --timeout=5s --start-period=10s --retries=3 \
    CMD wget -q -O /dev/null "http://127.0.0.1:${PORT:-80}/" || exit 1

CMD ["nginx", "-g", "daemon off;"]
