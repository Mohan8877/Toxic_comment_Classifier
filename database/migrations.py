from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine


def _add_multilingual_prediction_columns(connection) -> None:
    """Add nullable multilingual metadata without rewriting existing prediction rows."""
    existing = {column["name"] for column in inspect(connection).get_columns("comments")}
    definitions = {
        "original_language": "VARCHAR(64)",
        "language_code": "VARCHAR(16)",
        "translated_comment": "TEXT",
        "translation_performed": "INTEGER NOT NULL DEFAULT 0",
        "translation_provider": "VARCHAR(64)",
    }
    for name, sql_type in definitions.items():
        if name not in existing:
            connection.exec_driver_sql(f'ALTER TABLE "comments" ADD COLUMN "{name}" {sql_type}')


def _add_session_id_column(connection) -> None:
    """Add nullable session_id column and index for anonymous session isolation."""
    existing = {column["name"] for column in inspect(connection).get_columns("comments")}
    if "session_id" not in existing:
        connection.exec_driver_sql('ALTER TABLE "comments" ADD COLUMN "session_id" VARCHAR(128)')
    connection.exec_driver_sql('CREATE INDEX IF NOT EXISTS "ix_comments_session_id" ON "comments" ("session_id")')


_MIGRATIONS = (
    (1, "multilingual_prediction_metadata", _add_multilingual_prediction_columns),
    (2, "anonymous_session_isolation", _add_session_id_column),
)


def run_migrations(engine: Engine) -> None:
    """Apply idempotent, additive database migrations and record applied versions."""
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE IF NOT EXISTS schema_migrations "
            "(version INTEGER PRIMARY KEY, name VARCHAR(128) NOT NULL, applied_at VARCHAR(40) NOT NULL)"
        )
        applied_versions = {
            row[0]
            for row in connection.execute(text("SELECT version FROM schema_migrations")).all()
        }
        for version, name, migration in _MIGRATIONS:
            if version in applied_versions:
                continue
            migration(connection)
            connection.execute(
                text("INSERT INTO schema_migrations (version, name, applied_at) VALUES (:version, :name, :applied_at)"),
                {
                    "version": version,
                    "name": name,
                    "applied_at": datetime.now(timezone.utc).isoformat(),
                },
            )
