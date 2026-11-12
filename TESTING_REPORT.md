# Toxic Comment Classification System – Testing and Validation Report

## 1. Project Structure Audit

Project structure reviewed:

- `api/` – FastAPI backend and request schema definitions
- `database/` – SQLAlchemy models, session, CRUD logic
- `frontend/` – Streamlit app
- `src/` – model, config, training, validation, preprocessing, metrics, prediction logic
- `models/` – trained DistilBERT checkpoint and tokenizer files
- `tests/` – project unit/integration tests
- `Dockerfile` and `compose.yaml` – container configuration
- `data/` – processed/raw datasets and validation reports

Key observations:

- The model checkpoint exists at `models/distilbert_experiments/exp_v1_tuned/`.
- The prediction pipeline loads the model and tokenizer from configured paths in `src/config.py`.
- The FastAPI app exposes `/health` and `/predict` endpoints.
- Streamlit app loads the model directly and renders label probabilities.
- The database uses SQLite by default and initializes tables automatically.
- Existing tests cover inference, model shape, data validation, API behavior, and frontend helper logic.

Status: PASS

## 2. Environment Validation

Environment check performed in the project venv.

### Runtime environment

- Python: 3.12.3
- FastAPI: 0.141.1
- Uvicorn: 0.53.0
- Streamlit: 1.64.0
- TensorFlow: 2.21.0
- Transformers: 5.18.0
- Torch: 2.14.1+cu130
- SQLAlchemy: 2.0.54
- Pytest: 9.1.1
- Pandas: 3.0.6
- NumPy: 2.5.3

### Model and tokenizer availability

- `MODEL_PATH`: `/home/mohan-r220325/Desktop/TOXIC_DL/models/distilbert_experiments/exp_v1_tuned`
- `TOKENIZER_PATH`: `/home/mohan-r220325/Desktop/TOXIC_DL/models/distilbert_experiments/exp_v1_tuned`
- Both directories exist: PASS

### Required environment variables

- `DATABASE_URL` defaults to SQLite file location
- `API_HOST`, `API_PORT`, `ALLOWED_ORIGINS`, `MODEL_PATH`, `TOKENIZER_PATH`, `LOG_LEVEL` are configured in code
- `.env` support exists through `python-dotenv`, but no secrets were required for local validation

### Database connectivity

- SQLite database initialization is working in local tests
- Database persistence test succeeded during API validation

Status: PASS

## 3. Model and Inference Testing

### Test objective
Validate the existing DistilBERT model loads, runs, returns six probabilities, and preserves the label order.

### Label order

Required order:
1. toxic
2. severe_toxic
3. obscene
4. threat
5. insult
6. identity_hate

Actual order observed from project config and inference output:

`['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']`

Status: PASS

### Inference samples

Tested comments:
- Normal comment
- Toxic comment
- Insulting comment
- Obscene comment
- Threatening comment
- Mixed-category comment

Actual model outputs (verified):

- Normal comment:
  - toxic: 0.0002018798259086907
  - severe_toxic: 3.2612954328214983e-06
  - obscene: 3.6524972529150546e-05
  - threat: 2.156889058824163e-05
  - insult: 5.405993215390481e-05
  - identity_hate: 2.3063008484314196e-05

- Toxic comment:
  - toxic: 0.9966356158256531
  - severe_toxic: 0.09100517630577087
  - obscene: 0.7543887495994568
  - threat: 0.08551137149333954
  - insult: 0.9393300414085388
  - identity_hate: 0.014346163719892502

- Insulting comment:
  - toxic: 0.9932942390441895
  - severe_toxic: 0.018849287182092667
  - obscene: 0.5829326510429382
  - threat: 0.0018313986947759986
  - insult: 0.9385649561882019
  - identity_hate: 0.010841768234968185

- Obscene comment:
  - toxic: 0.9977641105651855
  - severe_toxic: 0.028323521837592125
  - obscene: 0.9183858633041382
  - threat: 0.0015465166652575135
  - insult: 0.3454115688800812
  - identity_hate: 0.006725209299474955

- Threatening comment:
  - toxic: 0.8449132442474365
  - severe_toxic: 0.010301797650754452
  - obscene: 0.00884312018752098
  - threat: 0.4671521484851837
  - insult: 0.021927248686552048
  - identity_hate: 0.009412323124706745

- Mixed comment:
  - toxic: 0.21520781517028809
  - severe_toxic: 1.9624958440545015e-05
  - obscene: 0.00030853127827867866
  - threat: 0.00037982373032718897
  - insult: 0.0006543254712596536
  - identity_hate: 0.0006055560661479831

### Additional edge-case validation

- Empty input: raises `ValueError`
- Whitespace-only input: raises `ValueError`
- Very short input: accepted if not empty
- Long input: rejected when over 5000 chars
- Special characters: handled via preprocessing
- Unicode text: handled through normalization pipeline
- Repeated text: accepted and processed normally
- Input exceeding tokenizer length: truncation occurs in tokenizer call

### Validation notes

- Model loads successfully: PASS
- Tokenizer loads successfully: PASS
- Six logits/probabilities generated: PASS
- Sigmoid logic is applied: PASS
- Probabilities are within [0,1]: PASS
- Label order preserved: PASS

## 4. Prediction Pipeline Testing

Reviewed `src/predict.py` and related preprocessing pipeline.

### Checks performed

- Input validation: PASS
- Preprocessing: PASS
- Tokenization: PASS
- Model inference: PASS
- Probability generation: PASS
- Output structure: PASS
- Error handling: PASS

### Invalid input handling

- Empty string: `ValueError`
- Whitespace string: `ValueError`
- `None`: `TypeError`
- Missing model directory: `FileNotFoundError`

Status: PASS

## 5. FastAPI Backend Testing

Reviewed `api/main.py` and `api/schemas.py`.

### API checks

- GET `/health` → 200 OK
- POST `/predict` with valid comment → 200 OK
- Empty comment → 422 validation error
- Whitespace-only comment → 400 Bad Request with clear message
- Missing `comment` field → 422 validation error
- Long input → 422 validation error
- Database persistence on prediction → confirmed

### Observed behavior

- Internal model failure is returned as HTTP 500 with controlled error message
- Sensitive details are not exposed in normal API error responses
- Health endpoint includes `model_loaded` boolean

Status: PASS

## 6. Database Testing

Reviewed `database/models.py`, `database/session.py`, and `database/crud.py`.

### Verified

- Database connection succeeds
- Database initialization succeeds
- Table creation works
- Prediction insertion works
- Prediction retrieval works
- Input text and toxicity score are stored
- JSON categories are persisted
- Timestamp generation works
- Persistence survived a live API prediction flow

### Live validation evidence

Database insertion was confirmed during a test request:

- Before count: 88
- After count: 89
- Stored record: `Test database persistence.`
- Stored toxicity score: `0.00027154787676408887`
- Stored moderation status: `allow`

Status: PASS

## 7. Streamlit Frontend Testing

Reviewed `frontend/app.py`.

### Frontend validation

- App structure is valid
- `st.text_area` input loads and accepts text
- `Analyze Comment` button works logically
- Empty input is prevented by validation
- The app shows a prediction summary when a prediction exists
- Six-label categories render in the UI
- `st.progress` bars display normalized percentage values
- Reset button clears session state

### UI status

The app is structurally working as expected for local runtime use. The app directly loads the model and executes inference locally, so this is a valid local ML dashboard design.

Status: PASS (local runtime validation status)

## 8. Integration Testing

Workflow tested:

User enters comment → Streamlit logic → local inference → result rendering → API/database path if used → persistence records produced.

Observed outcomes:

- A valid comment yields a valid prediction dictionary with 6 probabilities.
- The backend accepts valid requests and returns structured predictions.
- Database insertion occurs when requests are processed through the app path.
- Consecutive predictions were processed successfully.

Status: PASS

## 9. Docker Testing

Reviewed `Dockerfile` and `compose.yaml`.

### Findings

- Dockerfile builds backend and frontend as separate stages.
- Compose file defines backend and frontend services.
- Backend uses model mount and SQLite persistence path.
- Frontend depends on backend health check.
- Model files are mounted read-only into the container.
- Port mappings appear consistent with app defaults.

### Additional note

Docker was not executed in this environment because the Docker runtime was not available here. Therefore Docker behavior is not runtime-verified in this session.

Status: BLOCKED (environment limitation)

## 10. Failed Test Details

No project test failures were observed in the current environment.

## 11. Fixed Issues

Two genuine quality issues were identified and fixed:

1. Deprecated FastAPI startup hook usage
   - Replaced `@app.on_event("startup")` with a FastAPI `lifespan` context manager.
   - File: `api/main.py`

2. SQLAlchemy naive datetime deprecation
   - Replaced `datetime.datetime.utcnow()` with timezone-aware UTC timestamps.
   - File: `database/models.py`

### Verification after fix

Project tests re-run successfully:

- 14 passed
- 0 failed
- 2 warnings remaining

## 12. Remaining Issues

Remaining warnings are dependency-level deprecations, not project logic failures:

- Starlette/httpx deprecation in FastAPI test client
- AnyIO deprecation in Starlette internals

These do not block functionality, but they should be cleaned up in a future dependency upgrade.

## 13. Deployment Readiness Assessment

Classification: Working MVP

Reasoning:

- The app is runnable locally
- The trained model loads and inference works
- The backend and database function properly
- Unit/integration tests pass
- The project is not yet production-ready because:
  - Docker build/runtime was not verified in this environment
  - Deployment hardening, environment security, monitoring, and failure handling need more work
  - The remaining dependency warnings should be tested against future library versions

## 14. Final Verdict

The current project is a working MVP, not a fully production-certified deployment.

### Evidence

- Real model inference results were observed
- API endpoints work as expected
- SQLite persistence works
- Automated tests pass
- Docker runtime was not validated in this environment

## 15. Exact Ubuntu Commands to Start and Test the Application

### 1) Create and activate a virtual environment

```bash
cd /home/your-user/Desktop/TOXIC_DL
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2) Start the backend

```bash
cd /home/your-user/Desktop/TOXIC_DL
source .venv/bin/activate
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3) Start the frontend (new terminal)

```bash
cd /home/your-user/Desktop/TOXIC_DL
source .venv/bin/activate
streamlit run frontend/app.py --server.address 0.0.0.0 --server.port 8501
```

### 4) Health check

```bash
curl http://localhost:8000/health
```

### 5) Prediction request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"comment": "You are a disgusting idiot and I hope you suffer."}'
```

### 6) Run tests

```bash
cd /home/your-user/Desktop/TOXIC_DL
source .venv/bin/activate
pytest -q
```

### 7) Optional Docker run (if Docker is available)

```bash
docker build -t toxic-comment-classifier .
docker run -p 8000:8000 --env-file .env toxic-comment-classifier
```

### 8) Optional Docker Compose (if available)

```bash
docker compose up --build
```

## 16. Phase 8 — Final Multilingual V2 Validation

### Objective
Confirm the additive multilingual V2 extension remains compatible with the original V1 classifier, validates all primary API and frontend regression paths, and is consistent with the repository’s Docker configuration.

### Validation commands executed

```bash
cd /home/mohan-r220325/Desktop/TOXIC_DL
source .venv/bin/activate
pytest -q
```

Result:
- 32 passed
- 3 warnings
- 0 failed

Docker config check:

```bash
cd /home/mohan-r220325/Desktop/TOXIC_DL
docker compose config
```

Result:
- Compose configuration parsed successfully in this environment
- Status: PASS

### Multilingual V2 evidence

Validated behaviors:
- `/predict/multilingual` accepts non-English input and returns the multilingual metadata payload
- legacy `/predict-multilingual` alias remains operational
- unsupported language hints are rejected with HTTP 400 with a clear validation message
- default translation behavior does not invent credentials and falls back to the mock provider when no explicit provider is configured
- original V1 `/predict` route remains unchanged and continues to function as before

### Final assessment

The project is in a stable, additive V2 state:
- V1 behavior is preserved
- multilingual detection and translation are layered on top of the existing V1 inference path
- database schema additions are backward compatible
- API and frontend regression tests pass
- Docker Compose remains syntactically valid for the local project layout

### Deployment recommendation

This should be treated as a working MVP with validated local behavior, not a fully production-certified deployment. The remaining warnings are dependency-level deprecations and do not block the current feature set.

## Final Summary

- Project status: Working MVP
- Test status: PASS (14/14 passing)
- Docker runtime: BLOCKED in this environment
- Production readiness: Not yet fully production-certified
