from sqlalchemy import create_engine, inspect, text

from database.migrations import run_migrations


def test_multilingual_migration_preserves_existing_rows_and_is_repeatable():
    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE comments ("
            "id INTEGER PRIMARY KEY, comment_text VARCHAR NOT NULL, toxicity_score FLOAT NOT NULL, "
            "categories JSON NOT NULL, moderation_status VARCHAR, created_at DATETIME)"
        )
        connection.execute(
            text("INSERT INTO comments (id, comment_text, toxicity_score, categories, moderation_status) "
                 "VALUES (1, :comment, 0.2, :categories, 'allow')"),
            {"comment": "existing comment", "categories": '{"toxic":0.2}'},
        )

    run_migrations(engine)
    run_migrations(engine)

    with engine.connect() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("comments")}
        row = connection.execute(text("SELECT * FROM comments WHERE id = 1")).mappings().one()
        migration_count = connection.execute(text("SELECT count(*) FROM schema_migrations")).scalar_one()

    assert {"original_language", "language_code", "translated_comment", "translation_performed", "translation_provider", "session_id"} <= columns
    assert row["comment_text"] == "existing comment"
    assert row["toxicity_score"] == 0.2
    assert row["translation_performed"] == 0
    assert migration_count == 2
    engine.dispose()
