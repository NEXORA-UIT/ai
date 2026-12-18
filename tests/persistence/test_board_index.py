"""Unit contracts for board advisory locks; live Prisma tests are separate."""

import importlib
import importlib.util
from collections import deque
from functools import partial
from uuid import UUID

import psycopg
import pytest

BOARD = UUID("11111111-1111-4111-8111-111111111111")


class Connection:
    def __init__(self, rows=((True,), (False, False))):
        self.rows = deque(rows)
        self.statements = []
        self.closed = False

    def cursor(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def execute(self, sql, params=None):
        self.statements.append((sql, params))

    def fetchone(self):
        return self.rows.popleft()

    def close(self):
        self.closed = True


def module():
    assert importlib.util.find_spec("src.persistence.board_index") is not None
    return importlib.import_module("src.persistence.board_index")


def test_shared_lock_is_reentrant_and_closed_after_use(monkeypatch):
    guard = module()
    connection = Connection()
    monkeypatch.setattr(guard, "_connect_index", lambda storage: connection)
    with guard.board_kb_session(BOARD):
        with guard.board_kb_session(BOARD):
            assert not connection.closed
    assert connection.closed
    assert (
        sum("pg_try_advisory_lock_shared" in sql for sql, _ in connection.statements)
        == 1
    )
    assert "pg_advisory_unlock_shared" in connection.statements[-1][0]


def test_lock_conflict_stops_before_readiness_or_work(monkeypatch):
    guard = module()
    connection = Connection([(False,)])
    monkeypatch.setattr(guard, "_connect_index", lambda storage: connection)
    with pytest.raises(guard.BoardIndexBusyError):
        with guard.board_kb_session(BOARD):
            pytest.fail("A locked board must not enter the operation")
    assert connection.closed
    assert len(connection.statements) == 1


@pytest.mark.parametrize(
    "flags,error_name",
    [
        ((True, False), "BoardIndexBusyError"),
        ((False, True), "BoardIndexRebuildRequiredError"),
    ],
)
def test_pending_marker_or_legacy_index_blocks_reads(monkeypatch, flags, error_name):
    guard = module()
    connection = Connection([(True,), flags])
    monkeypatch.setattr(guard, "_connect_index", lambda storage: connection)
    with pytest.raises(getattr(guard, error_name)):
        with guard.board_kb_session(BOARD):
            pytest.fail("Incomplete indexes must not be queried")
    assert connection.closed
    assert "pg_advisory_unlock_shared" in connection.statements[-1][0]


def test_exclusive_session_allows_internal_reads_and_always_releases(monkeypatch):
    guard = module()
    connection = Connection([(True,)])
    monkeypatch.setattr(guard, "_connect_index", lambda storage: connection)
    with pytest.raises(RuntimeError, match="processing failed"):
        with guard.board_kb_session(BOARD, mode="reindex"):
            with guard.board_kb_session(BOARD):
                raise RuntimeError("processing failed")
    assert "pg_try_advisory_lock(" in connection.statements[0][0]
    assert "pg_advisory_unlock(" in connection.statements[-1][0]
    assert connection.closed


def test_shared_session_cannot_upgrade_to_reindex(monkeypatch):
    guard = module()
    connection = Connection()
    monkeypatch.setattr(guard, "_connect_index", lambda storage: connection)
    with guard.board_kb_session(BOARD):
        with pytest.raises(guard.BoardIndexBusyError):
            with guard.board_kb_session(BOARD, mode="reindex"):
                pytest.fail("Upgrading a shared lock is unsupported")


@pytest.mark.parametrize("operation", ["dense", "hybrid", "answer", "agent", "ingest"])
def test_library_guard_blocks_before_providers_or_file_work(monkeypatch, operation):
    guard = module()
    monkeypatch.setattr(guard, "_connect_index", lambda storage: Connection([(False,)]))
    if operation == "dense":
        from src.retrieval.dense import search_by_text

        call = partial(search_by_text, "hello", BOARD)
    elif operation == "hybrid":
        from src.retrieval.hybrid import search_candidates

        call = partial(search_candidates, "hello", BOARD)
    elif operation == "answer":
        from src.answering.service import answer_question

        call = partial(answer_question, "hello", BOARD, top_k=3, candidate_k=20)
    elif operation == "agent":
        from src.agent.service import chat_with_agent

        call = partial(chat_with_agent, "hello", BOARD)
    else:
        from src.ingestion.pipeline import ingest_file_to_storage

        call = partial(ingest_file_to_storage, "missing-file.txt", BOARD, BOARD)
    with pytest.raises(guard.BoardIndexBusyError):
        call()


def test_answer_service_does_not_wrap_index_errors_as_no_evidence(monkeypatch):
    guard = module()
    monkeypatch.setattr(guard, "_connect_index", lambda storage: Connection())
    from src.answering import service

    def unavailable(*args, **kwargs):
        raise guard.BoardIndexRebuildRequiredError()

    monkeypatch.setattr(service, "_retrieve_evidence", unavailable)
    with pytest.raises(guard.BoardIndexRebuildRequiredError):
        service.answer_question("hello", BOARD, top_k=3, candidate_k=20)


@pytest.mark.parametrize("failure_point", ["unlock", "close"])
@pytest.mark.parametrize("original_error", [None, "legacy", "body"])
def test_cleanup_errors_are_translated_without_masking_original_error(
    monkeypatch, failure_point, original_error
):
    guard = module()
    from src.persistence.errors import DatabaseConnectionError

    class BrokenCleanup(Connection):
        def execute(self, sql, params=None):
            super().execute(sql, params)
            if failure_point == "unlock" and "pg_advisory_unlock" in sql:
                raise psycopg.OperationalError("control connection lost")

        def close(self):
            super().close()
            if failure_point == "close":
                raise psycopg.OperationalError("control connection lost")

    connection = BrokenCleanup([(True,), (False, original_error == "legacy")])
    monkeypatch.setattr(guard, "_connect_index", lambda storage: connection)
    expected = {
        None: DatabaseConnectionError,
        "legacy": guard.BoardIndexRebuildRequiredError,
        "body": ValueError,
    }[original_error]
    with pytest.raises(expected):
        with guard.board_kb_session(BOARD):
            if original_error == "body":
                raise ValueError("original operation error")
    assert connection.closed


def test_lifecycle_mode_allows_legacy_bge_board_but_blocks_pending_reindex(monkeypatch):
    guard = module()
    legacy_conn = Connection([(True,), (False, True)])
    monkeypatch.setattr(guard, "_connect_index", lambda storage: legacy_conn)

    # Read mode blocks legacy incompatible board
    with pytest.raises(guard.BoardIndexRebuildRequiredError):
        with guard.board_kb_session(BOARD, mode="read"):
            pass

    # Lifecycle mode allows delete/retry despite legacy incompatible docs
    legacy_conn2 = Connection([(True,), (False, True)])
    monkeypatch.setattr(guard, "_connect_index", lambda storage: legacy_conn2)
    entered = False
    with guard.board_kb_session(BOARD, mode="lifecycle"):
        entered = True
    assert entered

    # Lifecycle mode still blocks while active/pending reindex is in progress
    pending_conn = Connection([(True,), (True, False)])
    monkeypatch.setattr(guard, "_connect_index", lambda storage: pending_conn)
    with pytest.raises(guard.BoardIndexBusyError):
        with guard.board_kb_session(BOARD, mode="lifecycle"):
            pass
