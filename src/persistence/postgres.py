"""PostgreSQL connection setup and pooling for AI document reads and writes."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Protocol

import psycopg
from pgvector.psycopg import register_vector

from src.persistence.config import DATABASE_STORAGE_CONNECT_TIMEOUT_SECONDS
from src.persistence.errors import DatabaseConnectionError

logger = logging.getLogger(__name__)

try:
    from psycopg_pool import ConnectionPool
except ImportError:  # pragma: no cover - optional fallback when pool not installed
    logger.warning(
        "psycopg_pool is not installed; falling back to per-request PostgreSQL "
        "connections."
    )
    ConnectionPool = None  # type: ignore[assignment,misc]

_POOL_LOCK = threading.Lock()
_POOLS: dict[str, object] = {}


class ConnectionProvider(Protocol):
    """Supply a connection that the caller owns and closes."""

    def get_connection(self) -> psycopg.Connection: ...


def _resolve_database_url(database_url: str | None = None) -> str:
    url = database_url or os.environ.get("DATABASE_URL")
    if not url:
        raise DatabaseConnectionError("DATABASE_URL is not configured.")
    return url


def _configure_pgvector_connection(conn: psycopg.Connection) -> None:
    register_vector(conn)


def get_connection_pool(
    database_url: str | None = None,
    *,
    min_size: int = 1,
    max_size: int = 10,
) -> ConnectionPool | None:
    """Return a shared psycopg_pool.ConnectionPool for the given DATABASE_URL."""
    if ConnectionPool is None:
        return None
    url = _resolve_database_url(database_url)
    with _POOL_LOCK:
        existing = _POOLS.get(url)
        if existing is not None:
            return existing  # type: ignore[return-value]
        try:
            pool = ConnectionPool(
                conninfo=url,
                min_size=min_size,
                max_size=max_size,
                timeout=DATABASE_STORAGE_CONNECT_TIMEOUT_SECONDS,
                kwargs={"connect_timeout": DATABASE_STORAGE_CONNECT_TIMEOUT_SECONDS},
                configure=_configure_pgvector_connection,
                open=True,
            )
        except Exception as exc:
            logger.warning(
                "Failed to initialize PostgreSQL connection pool: %s",
                type(exc).__name__,
            )
            raise DatabaseConnectionError(
                "Failed to initialize PostgreSQL connection pool."
            ) from exc
        _POOLS[url] = pool
        return pool


def close_all_pools() -> None:
    """Close and discard all cached connection pools (used in shutdown/tests)."""
    with _POOL_LOCK:
        pools = list(_POOLS.values())
        _POOLS.clear()
    for pool in pools:
        try:
            pool.close()  # type: ignore[attr-defined]
        except Exception:
            pass


def connect_pgvector(
    *,
    database_url: str | None = None,
    connection_factory: Callable[[], psycopg.Connection] | None = None,
) -> psycopg.Connection:
    try:
        if connection_factory is not None:
            connection = connection_factory()
        else:
            url = _resolve_database_url(database_url)
            connection = psycopg.connect(
                url, connect_timeout=DATABASE_STORAGE_CONNECT_TIMEOUT_SECONDS
            )
        if isinstance(connection, psycopg.Connection):
            try:
                register_vector(connection)
            except psycopg.Error:
                connection.close()
                raise
        return connection
    except psycopg.Error as exc:
        raise DatabaseConnectionError(
            f"Failed to connect to PostgreSQL: {exc}"
        ) from exc


@contextmanager
def connection_context(
    *,
    database_url: str | None = None,
    connection_factory: Callable[[], psycopg.Connection] | None = None,
) -> Iterator[psycopg.Connection]:
    """Yield a pgvector-ready connection, using psycopg_pool when available."""
    if connection_factory is not None:
        conn = connect_pgvector(connection_factory=connection_factory)
        try:
            yield conn
        finally:
            conn.close()
        return

    pool = get_connection_pool(database_url=database_url)
    if pool is not None:
        cm = pool.connection()
        try:
            conn = cm.__enter__()
        except psycopg.Error as exc:
            logger.warning(
                "Failed to acquire PostgreSQL pooled connection: %s",
                type(exc).__name__,
            )
            raise DatabaseConnectionError(
                "Failed to acquire PostgreSQL pooled connection."
            ) from exc
        try:
            yield conn
        except BaseException as exc:
            cm.__exit__(type(exc), exc, exc.__traceback__)
            raise
        else:
            cm.__exit__(None, None, None)
        return

    conn = connect_pgvector(database_url=database_url)
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def open_connection(
    storage: ConnectionProvider | None = None,
    *,
    database_url: str | None = None,
) -> Iterator[psycopg.Connection]:
    """Borrow a connection from storage (pooled if supported) or global pool."""
    if storage is not None:
        if callable(getattr(type(storage), "connection", None)):
            with storage.connection() as conn:  # type: ignore[attr-defined]
                yield conn
            return
        conn = storage.get_connection()
        try:
            yield conn
        finally:
            conn.close()
        return
    with connection_context(database_url=database_url) as conn:
        yield conn
