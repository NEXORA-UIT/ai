from __future__ import annotations

from typing import Any

import pytest

from scripts.db.seed_board_tables import (
    ALLOW_TEST_SEED_ENV,
    CONFIRM_TEST_DB_ENV,
    FIXTURE_DESCRIPTION_SIGNATURE,
    seed_test_board,
)


class MockCursor:
    def __init__(
        self,
        current_db: str = "testdb",
        current_schema: str = "public",
        existing_desc: str | None = None,
    ) -> None:
        self.current_db = current_db
        self.current_schema = current_schema
        self.existing_desc = existing_desc
        self.queries: list[str] = []

    def __enter__(self) -> MockCursor:
        return self

    def __exit__(self, *args: Any) -> None:
        pass

    def execute(self, query: str, params: Any = None) -> MockCursor:
        self.queries.append(query)
        return self

    def fetchone(self) -> Any:
        last_query = self.queries[-1] if self.queries else ""
        if "current_database()" in last_query:
            return (self.current_db, self.current_schema)
        if "description" in last_query:
            if self.existing_desc is not None:
                return (self.existing_desc,)
            return None
        return None


class MockConnection:
    def __init__(self, cursor_instance: MockCursor) -> None:
        self.cursor_instance = cursor_instance

    def __enter__(self) -> MockConnection:
        return self

    def __exit__(self, *args: Any) -> None:
        pass

    def cursor(self) -> MockCursor:
        return self.cursor_instance


def test_seed_aborted_when_env_not_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ALLOW_TEST_SEED_ENV, raising=False)
    with pytest.raises(RuntimeError, match="ALLOW_TEST_SEED=1 is required"):
        seed_test_board("postgresql://dummy:5432/testdb", expected_db="testdb")


def test_seed_aborted_when_target_db_not_confirmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ALLOW_TEST_SEED_ENV, "1")
    monkeypatch.delenv(CONFIRM_TEST_DB_ENV, raising=False)
    with pytest.raises(
        RuntimeError, match="Target test database confirmation is required"
    ):
        seed_test_board("postgresql://dummy:5432/testdb")


def test_seed_aborted_when_url_db_mismatches_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ALLOW_TEST_SEED_ENV, "1")
    with pytest.raises(RuntimeError, match="Target database mismatch"):
        seed_test_board(
            "postgresql://dummy:5432/proddb",
            expected_db="testdb",
        )


def test_seed_aborted_when_connected_db_mismatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ALLOW_TEST_SEED_ENV, "1")
    cursor = MockCursor(current_db="different_db")
    conn = MockConnection(cursor)
    monkeypatch.setattr(
        "scripts.db.seed_board_tables.psycopg.connect",
        lambda *args, **kwargs: conn,
    )
    with pytest.raises(RuntimeError, match="Connected database mismatch"):
        seed_test_board(
            "postgresql://dummy:5432/testdb",
            expected_db="testdb",
        )
    # Assert DDL was NEVER executed
    assert not any("CREATE TABLE" in q for q in cursor.queries)


def test_seed_aborted_when_connected_schema_mismatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ALLOW_TEST_SEED_ENV, "1")
    cursor = MockCursor(current_schema="private_schema")
    conn = MockConnection(cursor)
    monkeypatch.setattr(
        "scripts.db.seed_board_tables.psycopg.connect",
        lambda *args, **kwargs: conn,
    )
    with pytest.raises(RuntimeError, match="Connected schema mismatch"):
        seed_test_board(
            "postgresql://dummy:5432/testdb",
            expected_db="testdb",
            expected_schema="public",
        )
    # Assert DDL was NEVER executed
    assert not any("CREATE TABLE" in q for q in cursor.queries)


def test_cleanup_refuses_when_existing_board_signature_mismatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ALLOW_TEST_SEED_ENV, "1")
    cursor = MockCursor(
        current_db="testdb",
        existing_desc="Important User Production Board",
    )
    conn = MockConnection(cursor)
    monkeypatch.setattr(
        "scripts.db.seed_board_tables.psycopg.connect",
        lambda *args, **kwargs: conn,
    )

    with pytest.raises(RuntimeError, match="does not match fixture signature"):
        seed_test_board("postgresql://dummy:5432/testdb", expected_db="testdb")

    # Assert DELETE was NEVER executed
    assert not any("DELETE FROM" in q for q in cursor.queries)


def test_seed_succeeds_when_all_guards_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ALLOW_TEST_SEED_ENV, "1")
    cursor = MockCursor(
        current_db="testdb",
        current_schema="public",
        existing_desc=FIXTURE_DESCRIPTION_SIGNATURE,
    )
    conn = MockConnection(cursor)
    monkeypatch.setattr(
        "scripts.db.seed_board_tables.psycopg.connect",
        lambda *args, **kwargs: conn,
    )

    seed_test_board(
        "postgresql://dummy:5432/testdb",
        expected_db="testdb",
        expected_schema="public",
    )

    # Assert target verification, DDL, ownership check, DELETE and INSERT ran
    assert any("SELECT current_database()" in q for q in cursor.queries)
    assert any("CREATE TABLE" in q for q in cursor.queries)
    assert any('SELECT "description" FROM "Board"' in q for q in cursor.queries)
    assert any('DELETE FROM "Card"' in q for q in cursor.queries)
    assert any('INSERT INTO "Board"' in q for q in cursor.queries)
