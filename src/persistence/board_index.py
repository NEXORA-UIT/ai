"""Cross-process board KB maintenance scopes backed by PostgreSQL session locks."""

import hashlib
import inspect
import json
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from typing import Literal
from uuid import UUID

import psycopg

from src.persistence.errors import DatabaseConnectionError
from src.persistence.postgres import ConnectionProvider, connect_pgvector
from src.retrieval.metadata import DEFAULT_EMBEDDING_FINGERPRINT
from src.validation import BOARD_ID_INVALID_UUID


class BoardIndexError(RuntimeError):
    """The board's document index cannot currently be used."""

    code = "KB_REINDEXING"
    message = "Knowledge base is being reindexed. Please try again later."


class BoardIndexBusyError(BoardIndexError):
    """An exclusive maintenance lock or unfinished migration blocks the board."""


class BoardIndexRebuildRequiredError(BoardIndexError):
    code = "KB_REINDEX_REQUIRED"
    message = "Knowledge base requires reindexing before it can be searched."


@dataclass
class _Lease:
    board_id: UUID
    mode: str
    storage: ConnectionProvider | None
    active: bool = True


_leases: ContextVar[tuple[_Lease, ...]] = ContextVar("board_kb_leases", default=())


def board_index_lock_key(board_id: UUID) -> int:
    payload = f"nexora:kb-index:{UUID(str(board_id))}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=True)


def _connect_index(storage: ConnectionProvider | None):
    return storage.get_connection() if storage is not None else connect_pgvector()


_READINESS_SQL = """
SELECT
    EXISTS (
        SELECT 1 FROM documents d
        WHERE d.board_id = %(board_id)s AND d.deleted_at IS NULL
          AND d.metadata ? 'index_migration'
          AND d.metadata -> 'index_migration' ->> 'state' IS DISTINCT FROM 'complete'
    ),
    EXISTS (
        SELECT 1 FROM documents d
        WHERE d.board_id = %(board_id)s AND d.deleted_at IS NULL
          AND d.status = 'READY'::"DocumentStatus"
          AND NOT (d.metadata @> %(index_fingerprint)s::jsonb)
    );
"""


@contextmanager
def board_kb_session(
    board_id: UUID | str,
    *,
    mode: Literal["read", "reindex", "lifecycle"] = "read",
    storage: ConnectionProvider | None = None,
):
    """Use try-locks, short autocommit queries and finally cleanup, never wait."""
    try:
        board_uuid = UUID(str(board_id))
    except (ValueError, TypeError, AttributeError):
        raise ValueError(BOARD_ID_INVALID_UUID) from None
    if mode not in {"read", "reindex", "lifecycle"}:
        raise ValueError("Invalid board index session mode")
    for lease in reversed(_leases.get()):
        if (
            lease.active
            and lease.board_id == board_uuid
            and (storage is None or storage is lease.storage)
        ):
            if mode == "reindex" and lease.mode != "reindex":
                raise BoardIndexBusyError()
            yield
            return

    connection = _connect_index(storage)
    shared = "_shared" if mode in {"read", "lifecycle"} else ""
    acquired = False
    lease = _Lease(board_uuid, mode, storage)
    token = None
    key = board_index_lock_key(board_uuid)
    try:
        connection.autocommit = True  # No open transaction during cloud/LLM work.
        with connection.cursor() as cursor:
            cursor.execute(f"SELECT pg_try_advisory_lock{shared}(%s);", (key,))
            row = cursor.fetchone()
            if not row or row[0] is not True:
                raise BoardIndexBusyError()
            acquired = True
            if mode in {"read", "lifecycle"}:
                cursor.execute(
                    _READINESS_SQL,
                    {
                        "board_id": board_uuid,
                        "index_fingerprint": json.dumps(
                            DEFAULT_EMBEDDING_FINGERPRINT.as_metadata()
                        ),
                    },
                )
                pending, incompatible = cursor.fetchone()
                if pending:
                    raise BoardIndexBusyError()
                if mode == "read" and incompatible:
                    raise BoardIndexRebuildRequiredError()
        token = _leases.set((*_leases.get(), lease))
        yield
    except psycopg.Error:
        raise DatabaseConnectionError(
            "Knowledge base database is unavailable"
        ) from None
    finally:
        original_error = sys.exception()
        cleanup_failed = False
        lease.active = False
        if token is not None:
            _leases.reset(token)
        try:
            if acquired:
                try:
                    with connection.cursor() as cursor:
                        cursor.execute(
                            f"SELECT pg_advisory_unlock{shared}(%s);", (key,)
                        )
                except psycopg.Error:
                    cleanup_failed = True
        finally:
            try:
                connection.close()
            except psycopg.Error:
                cleanup_failed = True
        if cleanup_failed and original_error is None:
            raise DatabaseConnectionError(
                "Knowledge base database is unavailable"
            ) from None


def board_kb_operation(function):
    """Guard synchronous library operations; HTTP routes use explicit scopes."""
    signature = inspect.signature(function)

    @wraps(function)
    def guarded(*args, **kwargs):
        arguments = signature.bind(*args, **kwargs)
        arguments.apply_defaults()
        with board_kb_session(
            arguments.arguments["board_id"],
            storage=arguments.arguments.get("storage"),
        ):
            return function(*args, **kwargs)

    return guarded
