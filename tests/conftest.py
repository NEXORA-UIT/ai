"""Pytest root configuration and environment setup."""

import os
from pathlib import Path

import pytest

from scripts.local_env import load_local_env


def pytest_configure(config) -> None:
    """Load .env file into os.environ if present, before running tests."""
    load_local_env(Path(__file__).parent.parent / ".env")


def pytest_collection_modifyitems(items):
    """A configured API key alone must never enable paid smoke calls."""
    if os.environ.get("RUN_CLOUD_TESTS") != "1":
        marker = pytest.mark.skip(reason="Live cloud tests require RUN_CLOUD_TESTS=1")
        for item in items:
            if item.get_closest_marker("cloud"):
                item.add_marker(marker)


@pytest.fixture(autouse=True)
def unit_board_index_database(request, monkeypatch):
    """Unit callers get a separate control DB double; never bypass guard logic.

    Existing retrieval/API/agent tests replace the data DB or use-case boundary.
    The guard's new control connection must also be substituted. Database-marked
    tests and persistence/board-index tests always retain their own providers.
    """
    relative = Path(request.node.path).relative_to(Path(__file__).parent)
    unit_group = relative.parts[0] in {
        "api",
        "agent",
        "answering",
        "retrieval",
        "evaluation",
    } or relative.parts[:2] in {
        ("ingestion", "workflow"),
        ("providers", "llm"),
    }
    if not unit_group or request.node.get_closest_marker("database"):
        return
    from src.persistence import board_index
    from tests.persistence.test_board_index import Connection

    monkeypatch.setattr(board_index, "_connect_index", lambda storage: Connection())
