from pathlib import Path
from unittest.mock import MagicMock

from scripts.db import bootstrap
from src.persistence.errors import DocumentDeletedError


def test_bootstrap_refuses_a_different_connected_database(monkeypatch):
    connection = MagicMock()
    database = connection.__enter__.return_value
    cursor = database.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = ("other_db",)
    monkeypatch.setattr(bootstrap.psycopg, "connect", lambda *a, **kw: connection)

    assert bootstrap.run_bootstrap("postgresql://localhost/dev_db", "dev_db") == 1
    cursor.execute.assert_called_once_with("SELECT current_database();")


def test_bootstrap_sql_aligns_with_prisma_document_lifecycle_columns():
    sql = (
        Path(__file__).resolve().parents[2] / "scripts" / "db" / "bootstrap_dev_db.sql"
    ).read_text(encoding="utf-8")
    assert "processing_generation UUID NULL" in sql
    assert "chunk_count INTEGER NOT NULL DEFAULT 0" in sql
    assert "deleted_at TIMESTAMPTZ" in sql
    assert issubclass(DocumentDeletedError, Exception)
