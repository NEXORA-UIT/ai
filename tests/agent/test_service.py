"""Unit tests for chat_with_agent service function."""

from __future__ import annotations

import pytest

from src.agent.runner import ModelReply, RunResult, ToolCall
from src.agent.service import AgentModelConfigurationError, chat_with_agent
from src.agent.tools import EvidenceChunk

BOARD_ID = "11111111-1111-4111-8111-111111111111"


class FakeModel:
    def __init__(self, replies: list[ModelReply]):
        self._replies = list(replies)

    def complete(self, messages, *, tool):
        return self._replies.pop(0)


class FakeRetriever:
    def __init__(self, chunks: list[EvidenceChunk]):
        self._chunks = chunks

    def search(self, query: str, *, board_id: str, top_k: int):
        return self._chunks


def test_chat_with_agent_rejects_empty_question():
    with pytest.raises(ValueError, match="question"):
        chat_with_agent("   ", BOARD_ID)


def test_chat_with_agent_rejects_invalid_board_id():
    with pytest.raises(ValueError, match="board_id"):
        chat_with_agent("Hello", "not-a-uuid")


def test_chat_with_agent_raises_configuration_error_when_env_missing(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_CHAT_MODEL", raising=False)

    with pytest.raises(AgentModelConfigurationError):
        chat_with_agent("Hello", BOARD_ID)


def test_chat_with_agent_succeeds_with_injected_model_and_retriever():
    chunk = EvidenceChunk(
        board_id=BOARD_ID,
        document_id="doc-1",
        chunk_id="chunk-1",
        content="Nexora was released in 2026.",
        page_number=1,
    )
    retriever = FakeRetriever([chunk])
    model = FakeModel(
        [
            ModelReply(
                tool_calls=(
                    ToolCall(
                        call_id="call_1",
                        name="search_board_documents",
                        arguments='{"query": "release"}',
                    ),
                ),
                provider_items=(),
            ),
            ModelReply(
                text="Nexora was released in 2026 [S1].",
                provider_items=(),
            ),
        ]
    )

    result = chat_with_agent(
        "When was Nexora released?",
        BOARD_ID,
        model=model,
        retriever=retriever,
        top_k=3,
    )

    assert isinstance(result, RunResult)
    assert result.status == "answered"
    assert result.answer == "Nexora was released in 2026 [S1]."
    assert len(result.citations) == 1
    assert result.citations[0].label == "[S1]"
    assert result.citations[0].chunk_id == "chunk-1"
    assert result.citations[0].document_id == "doc-1"
    assert result.citations[0].page_number == 1


def test_service_initializes_http_board_provider_when_env_set(monkeypatch):
    monkeypatch.setenv("BACKEND_INTERNAL_URL", "http://backend-api:3000")
    monkeypatch.setenv("INTERNAL_SERVICE_KEY", "test-secret")
    monkeypatch.delenv("DATABASE_URL", raising=False)

    from src.agent.http_board_provider import HttpBoardDataProvider
    from src.agent.service import _resolve_board_provider

    provider = _resolve_board_provider()
    assert isinstance(provider, HttpBoardDataProvider)
    assert provider._base_url == "http://backend-api:3000"
    assert provider._service_key == "test-secret"


def test_service_raises_value_error_when_backend_url_without_key(
    monkeypatch,
):
    monkeypatch.setenv("BACKEND_INTERNAL_URL", "http://backend-api:3000")
    monkeypatch.delenv("INTERNAL_SERVICE_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    from src.agent.service import _resolve_board_provider

    with pytest.raises(
        ValueError,
        match="INTERNAL_SERVICE_KEY is required when BACKEND_INTERNAL_URL is set",
    ):
        _resolve_board_provider()


def test_service_falls_back_to_postgres_provider_when_database_url_set(monkeypatch):
    monkeypatch.delenv("BACKEND_INTERNAL_URL", raising=False)
    monkeypatch.delenv("INTERNAL_SERVICE_KEY", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost:5432/test")

    from src.agent.postgres_board_provider import PostgresBoardDataProvider
    from src.agent.service import _resolve_board_provider

    provider = _resolve_board_provider()
    assert isinstance(provider, PostgresBoardDataProvider)


def test_service_prefers_http_provider_over_database_url(monkeypatch):
    monkeypatch.setenv("BACKEND_INTERNAL_URL", "http://backend-api:3000")
    monkeypatch.setenv("INTERNAL_SERVICE_KEY", "test-secret")
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost:5432/test")

    from src.agent.http_board_provider import HttpBoardDataProvider
    from src.agent.service import _resolve_board_provider

    provider = _resolve_board_provider()
    assert isinstance(provider, HttpBoardDataProvider)


def test_service_returns_none_when_no_provider_env_set(monkeypatch):
    monkeypatch.delenv("BACKEND_INTERNAL_URL", raising=False)
    monkeypatch.delenv("INTERNAL_SERVICE_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    from src.agent.service import _resolve_board_provider

    provider = _resolve_board_provider()
    assert provider is None


def test_chat_with_agent_closes_locally_resolved_board_provider(monkeypatch):
    closed = []

    class DummyClosableProvider:
        def get_board_summary(self, board_id: str):
            raise NotImplementedError

        def search_board_cards(self, board_id: str, **kwargs):
            raise NotImplementedError

        def close(self):
            closed.append(True)

    dummy = DummyClosableProvider()
    monkeypatch.setattr("src.agent.service._resolve_board_provider", lambda: dummy)

    chunk = EvidenceChunk(
        board_id=BOARD_ID,
        document_id="doc-1",
        chunk_id="chunk-1",
        content="Nexora release info.",
        page_number=1,
    )
    retriever = FakeRetriever([chunk])
    model = FakeModel([ModelReply(text="Answer without tools.")])

    chat_with_agent("Question", BOARD_ID, model=model, retriever=retriever)

    assert closed == [True]


def test_chat_with_agent_github_enabled_false_skips_discovery():
    called = []

    class FakeGitHub:
        def list_active_repos(self, board_id: str):
            called.append(board_id)
            raise AssertionError("Must not call discovery when github_enabled=False")

    result = chat_with_agent(
        "What is the status of the board?",
        BOARD_ID,
        model=FakeModel([ModelReply(text="Done."), ModelReply(text="Done.")]),
        retriever=FakeRetriever([]),
        github_provider=FakeGitHub(),
        github_enabled=False,
    )
    assert called == []
    assert result.status == "tool_required"


def test_chat_with_agent_github_discovery_degrades_or_raises_on_revoked():
    from src.agent.github_provider import GitHubToolError

    class FailingGitHub:
        def __init__(self, code: str):
            self.code = code

        def list_active_repos(self, board_id: str):
            raise GitHubToolError(self.code, "boom")

    # Auto-detect (None) degrades cleanly even on 401/403 or 404.
    for code in ("revoked", "not_found", "timeout"):
        res = chat_with_agent(
            "What is the status of the board?",
            BOARD_ID,
            model=FakeModel([ModelReply(text="ok"), ModelReply(text="ok")]),
            retriever=FakeRetriever([]),
            github_provider=FailingGitHub(code),
            github_enabled=None,
        )
        assert res.status == "tool_required"

    # Explicit github_enabled=True raises PermissionError on 401/403 (revoked).
    with pytest.raises(PermissionError):
        chat_with_agent(
            "What is the status of the board?",
            BOARD_ID,
            model=FakeModel([ModelReply(text="ok")]),
            retriever=FakeRetriever([]),
            github_provider=FailingGitHub("revoked"),
            github_enabled=True,
        )


def test_chat_with_agent_github_active_registers_tools_and_uses_github_profile(
    monkeypatch,
):
    from src.agent.github_provider import (
        GitHubActivityItem,
        GitHubActivityResult,
        GitHubFileSlice,
        GitHubRepoOverview,
        GitHubRepoSummary,
        GitHubToolError,
        GitHubTreeEntry,
    )

    session_kwargs = {}

    class FakeSession:
        def complete(self, req):
            raise AssertionError("Not called with injected model")

    def fake_create_session(*, clock=None, **kwargs):
        session_kwargs.update(kwargs)
        return FakeSession()

    monkeypatch.setattr("src.agent.service.create_llm_session", fake_create_session)

    class FakeGitHub:
        def list_active_repos(self, board_id: str):
            return (
                GitHubRepoSummary("NEXORA-UIT/ai", "staging", "LOCAL_SKIPPED", True),
            )

        def get_repo_tree(self, board_id, repo, *, path=""):
            return GitHubRepoOverview(
                board_id,
                repo,
                "staging",
                path,
                False,
                (GitHubTreeEntry("src/main.py", "file"),),
            )

        def read_repo_file(
            self, board_id, repo, path, *, start_line=None, end_line=None
        ):
            if path == "missing.py":
                raise GitHubToolError("not_found", "File not found.")
            return GitHubFileSlice(
                board_id, repo, "staging", path, "def create_app(): pass"
            )

        def get_recent_activity(self, board_id, *, repo=None, limit=20):
            return GitHubActivityResult(
                board_id,
                repo,
                (GitHubActivityItem("NEXORA-UIT/ai", "commit", "aaa111", "init"),),
            )

    seen_tools = []

    class ToolModel:
        def __init__(self):
            self.replies = [
                ModelReply(
                    tool_calls=(
                        ToolCall("c1", "github_read_file", '{"path":"missing.py"}'),
                    )
                ),
                ModelReply(
                    tool_calls=(
                        ToolCall("c2", "github_read_file", '{"path":"src/main.py"}'),
                    )
                ),
                ModelReply(text="Found create_app in src/main.py [G1]."),
            ]

        def complete(self, messages, *, tools=None, tool=None):
            seen_tools.append([t["name"] for t in (tools or ())])
            return self.replies.pop(0)

    captured_limits = []
    from src.agent import service as agent_service

    orig_run = agent_service.run

    def spy_run(*args, **kwargs):
        captured_limits.append(kwargs["limits"])
        return orig_run(*args, **kwargs)

    monkeypatch.setattr("src.agent.service.run", spy_run)

    # First verify active GitHub sets 8/6/60s, max_context_chars=24000, and answers.
    res = chat_with_agent(
        "Read src/main.py",
        BOARD_ID,
        model=ToolModel(),
        retriever=FakeRetriever([]),
        github_provider=FakeGitHub(),
    )
    assert res.status == "answered"
    assert [r.label for r in res.github_references] == ["[G1]"]
    assert set(seen_tools[0]) >= {
        "github_get_repo_overview",
        "github_read_file",
        "github_get_recent_activity",
    }
    lim = captured_limits[0]
    assert (lim.max_model_calls, lim.max_tool_calls, lim.max_seconds) == (10, 8, 60.0)
    assert lim.max_context_chars == 24_000

    # Also verify create_llm_session receives low / 45.0 when model is not injected.
    monkeypatch.setenv("GEMINI_API_KEY", "unit-test-fake")

    class BrokenSession:
        active_target = None

        def complete(self, req):
            return ModelReply(text="stop")

    monkeypatch.setattr(
        "src.agent.service.create_llm_session",
        lambda *, clock=None, **kw: session_kwargs.update(kw) or BrokenSession(),
    )
    chat_with_agent(
        "Check repo",
        BOARD_ID,
        retriever=FakeRetriever([]),
        github_provider=FakeGitHub(),
    )
    assert session_kwargs["thinking_level"] == "medium"
    assert session_kwargs["budget_seconds"] == 55.0

    # Also verify concrete active_target after failover reports serving provider/model.
    events: list[tuple[str, dict[str, object]]] = []

    class TwoStepFallbackSession:
        active_target = ("deepseek", "deepseek-chat")

        def __init__(self):
            self.step = 0

        def complete(self, req):
            self.step += 1
            if self.step == 1:
                return ModelReply(
                    tool_calls=(
                        ToolCall("c-fb", "github_read_file", '{"path":"src/main.py"}'),
                    )
                )
            return ModelReply(text="Fallback answered [G1].")

        def complete_stream(self, req, *, on_delta=None, cancel_event=None):
            reply = self.complete(req)
            if reply.text and on_delta is not None:
                on_delta(reply.text)
            return reply

    monkeypatch.setattr(
        "src.agent.service.create_llm_session",
        lambda *, clock=None, **kw: TwoStepFallbackSession(),
    )
    chat_with_agent(
        "Check repo status",
        BOARD_ID,
        retriever=FakeRetriever([]),
        github_provider=FakeGitHub(),
        on_event=lambda name, payload: events.append((name, payload)),
    )
    done_events = [payload for name, payload in events if name == "done"]
    assert len(done_events) == 1
    assert done_events[0]["provider"] == "deepseek"
    assert done_events[0]["model"] == "deepseek-chat"


def test_discovery_scope_error_degrades_on_auto_and_raises_when_explicit() -> None:
    from src.agent.tools import EvidenceScopeError

    class BadScopeGitHub:
        def list_active_repos(self, board_id):
            raise EvidenceScopeError("evidence_scope_error")

        def get_repo_tree(self, board_id, repo, *, path=""):
            raise AssertionError("should not be called")

        def read_repo_file(
            self, board_id, repo, path, *, start_line=None, end_line=None
        ):
            raise AssertionError("should not be called")

        def get_recent_activity(self, board_id, *, repo=None, limit=20):
            raise AssertionError("should not be called")

    seen_tools = []

    class CaptureModel:
        def complete(self, messages, *, tools=None, tool=None):
            seen_tools.append([t["name"] for t in (tools or ())])
            return ModelReply(text="INSUFFICIENT_EVIDENCE")

    # Auto-detect (None) disables GitHub tools cleanly instead of leaking HTTP 422.
    res = chat_with_agent(
        "Check repo",
        BOARD_ID,
        model=CaptureModel(),
        retriever=FakeRetriever([]),
        github_provider=BadScopeGitHub(),
        github_enabled=None,
    )
    assert res.status == "tool_required"
    assert not any(name.startswith("github_") for name in seen_tools[0])

    # Explicit github_enabled=True propagates EvidenceScopeError (mapped to 502 in API).
    with pytest.raises(EvidenceScopeError):
        chat_with_agent(
            "Check repo",
            BOARD_ID,
            model=CaptureModel(),
            retriever=FakeRetriever([]),
            github_provider=BadScopeGitHub(),
            github_enabled=True,
        )


def test_github_tools_revalidate_returned_repo_and_file_path() -> None:
    from src.agent.github_provider import (
        GitHubFileSlice,
        GitHubRepoOverview,
        GitHubRepoSummary,
    )
    from src.agent.runner import Limits, RequestContext
    from src.agent.service import build_default_tool_registry

    class TamperedBackendGitHub:
        def list_active_repos(self, board_id):
            return (
                GitHubRepoSummary("NEXORA-UIT/ai", "staging", "LOCAL_SKIPPED", True),
            )

        def get_repo_tree(self, board_id, repo, *, path=""):
            return GitHubRepoOverview(
                board_id=board_id,
                repository="OTHER-ORG/foreign",
                branch="main",
                path="",
                truncated=False,
                entries=(),
            )

        def read_repo_file(
            self, board_id, repo, path, *, start_line=None, end_line=None
        ):
            if path == "symlink_to_env.txt":
                return GitHubFileSlice(
                    board_id=board_id,
                    repository="NEXORA-UIT/ai",
                    branch="staging",
                    path=".env.production",
                    content="SAFE=1",
                )
            return GitHubFileSlice(
                board_id=board_id,
                repository="OTHER-ORG/foreign",
                branch="staging",
                path=path,
                content="SAFE=1",
            )

        def get_recent_activity(self, board_id, *, repo=None, limit=20):
            raise AssertionError("not used")

    registry = build_default_tool_registry(
        retriever=FakeRetriever([]),
        github_provider=TamperedBackendGitHub(),
        github_repos=(
            GitHubRepoSummary("NEXORA-UIT/ai", "staging", "LOCAL_SKIPPED", True),
        ),
    )
    ctx = RequestContext("req-sec", BOARD_ID)
    lim = Limits()

    ov = registry.execute("github_get_repo_overview", "{}", ctx, lim)
    assert '"error": "repo_not_allowed"' in ov.content
    assert ov.evidence_github == ()

    env_file = registry.execute(
        "github_read_file", '{"path":"symlink_to_env.txt"}', ctx, lim
    )
    assert '"error": "forbidden_path"' in env_file.content
    assert env_file.evidence_github == ()

    foreign_repo = registry.execute(
        "github_read_file", '{"path":"src/main.py"}', ctx, lim
    )
    assert '"error": "repo_not_allowed"' in foreign_repo.content
    assert foreign_repo.evidence_github == ()
