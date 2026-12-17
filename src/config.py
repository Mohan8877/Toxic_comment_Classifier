import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")
MODELS_DIR = BASE_DIR / "models"
MODEL_EXPERIMENTS_DIR = BASE_DIR / "models" / "distilbert_experiments"

DEFAULT_EXPERIMENT_DIR = MODEL_EXPERIMENTS_DIR / "exp_v1_tuned"
MODEL_PATH = os.getenv("MODEL_PATH", str(DEFAULT_EXPERIMENT_DIR))
TOKENIZER_PATH = os.getenv("TOKENIZER_PATH", str(DEFAULT_EXPERIMENT_DIR))

PREPROCESSING_VERSION = "preprocess_v1"
PREPROCESSING_DESCRIPTION = (
    "Current preprocessing preserves text content and punctuation while normalizing whitespace; "
    "no aggressive cleaning is applied before tokenization."
)

DEFAULT_API_HOST = os.getenv("API_HOST", "0.0.0.0")
DEFAULT_API_PORT = int(os.getenv("API_PORT", "8000"))
DEFAULT_FRONTEND_PORT = int(os.getenv("FRONTEND_PORT", "8501"))
_raw_database_url = os.getenv("DATABASE_URL", "sqlite:///./toxicity.db")
if _raw_database_url.startswith("postgres://"):
    DATABASE_URL = "postgresql://" + _raw_database_url[len("postgres://"):]
else:
    DATABASE_URL = _raw_database_url
_configured_origins = os.getenv("ALLOWED_ORIGINS") or os.getenv("CORS_ORIGINS")
_local_origins = [
    "http://localhost:8501",
    "http://127.0.0.1:8501",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
_allowed_origins = [origin.strip() for origin in (_configured_origins or "").split(",") if origin.strip()]
ALLOWED_ORIGINS = _allowed_origins if _allowed_origins and "*" not in _allowed_origins else _local_origins
API_KEY = os.getenv("API_KEY")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

TRANSLATION_PROVIDER = os.getenv("TRANSLATION_PROVIDER", "none")
TRANSLATION_API_URL = os.getenv("TRANSLATION_API_URL")
TRANSLATION_API_KEY = os.getenv("TRANSLATION_API_KEY")
TRANSLATION_TIMEOUT = float(os.getenv("TRANSLATION_TIMEOUT", "20"))
_DEFAULT_SUPPORTED_LANGUAGES = (
    "en,hi,te,ta,kn,ml,bn,mr,gu,pa,or,ur,as,ne,"
    "es,fr,de,it,pt,ru,ja,ko,zh,ar,tr,nl,pl,vi,th,id"
)
SUPPORTED_LANGUAGES = {
    code.strip().lower()
    for code in os.getenv("SUPPORTED_LANGUAGES", _DEFAULT_SUPPORTED_LANGUAGES).split(",")
    if code.strip()
}
PREDICTION_RATE_LIMIT = max(1, int(os.getenv("PREDICTION_RATE_LIMIT", "30")))
PREDICTION_RATE_WINDOW_SECONDS = max(1, int(os.getenv("PREDICTION_RATE_WINDOW_SECONDS", "60")))
HISTORY_RETENTION_DAYS = max(0, int(os.getenv("HISTORY_RETENTION_DAYS", "0")))
INFERENCE_BATCH_SIZE = max(1, int(os.getenv("INFERENCE_BATCH_SIZE", "16")))
INFERENCE_MAX_CONCURRENCY = max(1, int(os.getenv("INFERENCE_MAX_CONCURRENCY", "2")))
TRANSLATION_CACHE_TTL_SECONDS = max(0, int(os.getenv("TRANSLATION_CACHE_TTL_SECONDS", "3600")))
TRANSLATION_CACHE_MAX_SIZE = max(1, int(os.getenv("TRANSLATION_CACHE_MAX_SIZE", "2048")))
TRANSLATION_CONCURRENCY = max(1, int(os.getenv("TRANSLATION_CONCURRENCY", "4")))
MYMEMORY_EMAIL = os.getenv("MYMEMORY_EMAIL", "")
META_GRAPH_API_VERSION = os.getenv("META_GRAPH_API_VERSION", "v21.0")
INSTAGRAM_ACCESS_TOKEN = os.getenv("INSTAGRAM_ACCESS_TOKEN", "")
INSTAGRAM_ANALYSIS_ENABLED = os.getenv("INSTAGRAM_ANALYSIS_ENABLED", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def is_instagram_analysis_enabled() -> bool:
    """Return True only when INSTAGRAM_ANALYSIS_ENABLED is explicitly enabled."""
    return os.getenv("INSTAGRAM_ANALYSIS_ENABLED", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
TRUSTED_PROXY_HOSTS = {
    h.strip()
    for h in os.getenv("TRUSTED_PROXY_HOSTS", "").split(",")
    if h.strip()
}

LABELS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]
MODEL_INPUT_LENGTH = 200

MODELS_DIR.mkdir(parents=True, exist_ok=True)
