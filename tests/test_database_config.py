from __future__ import annotations

import importlib

import src.config as config_module


def _reload_config_with_db_url(monkeypatch, value: str | None) -> str:
    if value is None:
        monkeypatch.delenv("DATABASE_URL", raising=False)
    else:
        monkeypatch.setenv("DATABASE_URL", value)
    reloaded = importlib.reload(config_module)
    return reloaded.DATABASE_URL


def test_sqlite_url_remains_unchanged(monkeypatch):
    sqlite_url = "sqlite:///./custom_local.db"
    try:
        assert _reload_config_with_db_url(monkeypatch, sqlite_url) == sqlite_url
    finally:
        monkeypatch.undo()
        importlib.reload(config_module)


def test_postgres_scheme_normalized_to_postgresql(monkeypatch):
    raw_url = "postgres://user:pass@dpg-host.oregon-postgres.render.com:5432/classify_db?sslmode=require"
    expected = "postgresql://user:pass@dpg-host.oregon-postgres.render.com:5432/classify_db?sslmode=require"
    try:
        assert _reload_config_with_db_url(monkeypatch, raw_url) == expected
    finally:
        monkeypatch.undo()
        importlib.reload(config_module)


def test_postgresql_url_remains_unchanged(monkeypatch):
    pg_url = "postgresql://user:pass@localhost:5432/classify_db"
    try:
        assert _reload_config_with_db_url(monkeypatch, pg_url) == pg_url
    finally:
        monkeypatch.undo()
        importlib.reload(config_module)


def test_env_database_url_overrides_default(monkeypatch):
    override_url = "postgresql://override_user:secret@db.internal:5432/prod_db"
    try:
        with monkeypatch.context() as m:
            m.setattr(config_module, "load_dotenv", lambda *args, **kwargs: False)
            assert _reload_config_with_db_url(m, None) == "sqlite:///./toxicity.db"
            assert _reload_config_with_db_url(m, override_url) == override_url
    finally:
        importlib.reload(config_module)
