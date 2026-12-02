# CLASSiFY — Security Audit Report

**Audit Scope**: Backend (`api/`, `database/`, `src/`), Frontend (`frontend/src/`, `frontend/dist/`), Environment & Secrets (`.env.example`, `.gitignore`), Dependencies (`requirements-backend.txt`, `frontend/package.json`), and Container Configuration (`Dockerfile`, `compose.yaml`, `frontend/nginx.conf`).

---

## 1. Security Findings Summary

| ID | Severity | Finding | Evidence | Impact | Remediation / Status |
| --- | --- | --- | --- | --- | --- |
| **SEC-01** | **High (Operational)** | `toxicity.db` and `toxicity.db.backup.20261104-152617` are tracked in Git history despite `.gitignore` | `git ls-files` listed both SQLite files | Historical comment text in local DB files could be exposed if pushed to a shared remote | **Open (Operational)**: Remove from git index (`git rm --cached`) before pushing to a public remote; `.gitignore` updated for `*.db.backup.*` |
| **SEC-02** | **Medium** | Optional `API_KEY` defaults to disabled (fail-open) when unset | `api/dependencies.py` (`if not API_KEY: return`) | Unauthenticated access to `/predict`, `/analytics`, `/analyze/video`, `/reports/video-analysis/pdf` if deployed without `API_KEY` | **Documented**: Intended for local backward compatibility; production deployments **must** set a strong `API_KEY` |
| **SEC-03** | **Medium** | Per-IP rate limiter uses `request.client.host` directly | `api/rate_limit.py` | Behind Nginx (`compose.yaml`), all clients share the proxy IP bucket unless Uvicorn `--proxy-headers` or proxy-level rate limiting is configured | **Open (Known Limitation)**: Configure rate limiting at Nginx/edge reverse proxy for multi-user deployments |
| **SEC-04** | **Medium** | `VITE_API_KEY` (if set) is compiled into client-side JS | `frontend/src/services/api.js` | Any key embedded via `VITE_API_KEY` is visible in browser network/bundle inspection | **Documented**: Keep `VITE_API_KEY` empty and inject `X-API-Key` at the reverse proxy, or gate behind proxy auth |
| **SEC-05** | **Low** | `api/main.py` `__main__` block previously hardcoded `reload=True` | `api/main.py` (fixed) | Running `python api/main.py` directly enabled dev auto-reloader | **Fixed & Verified**: Moved to end of file with `API_RELOAD` env gate (`false` default) |
| **SEC-06** | **Low** | `model.safetensors` has `0600` host permissions | `ls -lh models/distilbert_experiments/exp_v1_tuned/` | Non-root container `appuser` cannot read bind-mounted weights if UID differs | **Documented**: Run `chmod -R a+rX models/distilbert_experiments/exp_v1_tuned` before Docker bind-mounting |
| **SEC-07** | **Info** | `RequestsDependencyWarning` in Python `.venv` | `urllib3 2.8.0` with `requests 2.31.0` | Non-fatal startup warning in local `.venv` | **Observed**: Core backend HTTP calls use stdlib `urllib.request`; monitor if `requests` is used |

---

## 2. Verified Security Controls

- **Secrets & Build Output**: `.env` is ignored by `.gitignore` and `.dockerignore`. `.env.example` contains only blank secret placeholders (verified by `test_env_example_has_no_populated_secrets`). `frontend/dist/assets/` contains no `.map` source maps or secrets.
- **API Key Comparison**: `api/dependencies.py` uses constant-time `hmac.compare_digest`.
- **Input & Payload Bounds**: `PredictRequest` / `MultilingualPredictRequest` enforce `1 <= len <= 5000`; `ContentLengthLimitMiddleware` rejects `Content-Length > 65536` (`413`) and negative/invalid headers (`400`, verified by `test_content_length_limit_and_malformed_header`); Nginx sets `client_max_body_size 128k;`.
- **Validation & Error Sanitization**: `RequestValidationError` handler strips echoed comment text; `500` handlers omit stack traces; `YouTubeCommentFetcher` omits API key from raised `RuntimeError` messages.
- **Injection & Deserialization**: Zero occurrences of `dangerouslySetInnerHTML`, `eval()`, `exec()`, `shell=True`, `pickle.loads`, or `yaml.load(`. SQLite/SQLAlchemy queries use parameterized ORM calls (`autoescape=True` on `contains()`). ReportLab PDF generation escapes text via `xml.sax.saxutils.escape`.
- **CORS**: Wildcard `*` is rejected by `src/config.py`; `allow_credentials=False`; methods limited to `GET, POST, OPTIONS`.
- **Container Least Privilege**: `Dockerfile` `backend-base` runs as non-root `appuser`.

---

## 3. Dependency Scan Results & Limitations

- **Frontend (`npm audit`)**: **0 vulnerabilities** across 189 dependencies (`v20.19.4` / `npm 10.8.2`).
- **Backend (`pip-audit`)**: Not executed because `pip-audit` is not installed in `.venv`.
- **Unverified Runtime Areas**: Live cloud TLS termination, edge WAF/rate-limiting rules, and multi-worker PostgreSQL concurrency behavior.
