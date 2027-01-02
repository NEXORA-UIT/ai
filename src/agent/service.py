"""Agent service orchestration layer for Board-scoped chat interactions."""

from __future__ import annotations

import inspect
import logging
import os
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from uuid import UUID, uuid4

from src.agent.attachment_tools import (
    ALLOWED_ATTACHMENT_EXTENSIONS,
    MAX_ATTACHMENT_BYTES,
    extract_attachment_text,
    validate_attachment_extension,
)
from src.agent.board_context_provider import (
    BoardContextProvider,
    BoardContextToolError,
)
from src.agent.board_context_tools import (
    MEMBERS_WORKLOAD_TOOL_NAME,
    QUICK_NOTES_TOOL_NAME,
    format_context_tool_error,
    format_members_workload_result,
    format_quick_notes_result,
    members_workload_tool_schema,
    quick_notes_tool_schema,
    validate_members_workload_args,
    validate_quick_notes_args,
)
from src.agent.board_provider import BoardDataProvider
from src.agent.board_tools import (
    BOARD_PLAYBOOK_TOOL_NAME,
    CARD_COMMENTS_ACTIVITY_TOOL_NAME,
    CARD_DETAILS_TOOL_NAME,
    READ_CARD_ATTACHMENT_TOOL_NAME,
    SEARCH_CARDS_TOOL_NAME,
    SUMMARY_TOOL_NAME,
    UPCOMING_DEADLINES_TOOL_NAME,
    board_playbook_tool_schema,
    card_comments_activity_tool_schema,
    card_details_tool_schema,
    format_board_playbook,
    format_board_summary,
    format_card_attachment_result,
    format_card_comments_and_activity,
    format_card_details,
    read_card_attachment_tool_schema,
    search_cards_tool_schema,
    summary_tool_schema,
    upcoming_deadlines_tool_schema,
    validate_board_playbook_args,
    validate_card_comments_activity_args,
    validate_card_details_args,
    validate_read_card_attachment_args,
    validate_search_cards_args,
    validate_summary_args,
    validate_upcoming_deadlines_args,
)
from src.agent.github_provider import (
    GitHubDataProvider,
    GitHubRepoSummary,
    GitHubToolError,
)
from src.agent.github_tools import (
    GITHUB_ACTIVITY_TOOL_NAME,
    GITHUB_OVERVIEW_TOOL_NAME,
    GITHUB_PR_DIFF_TOOL_NAME,
    GITHUB_READ_FILE_TOOL_NAME,
    GitHubEvidence,
    build_repo_overview_url,
    filter_activity_items,
    format_activity_result,
    format_file_slice,
    format_github_tool_error,
    format_pr_diff,
    format_repo_overview,
    github_activity_tool_schema,
    github_overview_tool_schema,
    github_pr_diff_tool_schema,
    github_read_file_tool_schema,
    redact_secrets,
    resolve_allowed_repo,
    sanitize_github_url,
    validate_activity_args,
    validate_overview_args,
    validate_pr_diff_args,
    validate_read_file_args,
    validate_safe_repo_path,
)
from src.agent.models import (
    BoardEvidenceSource,
    BoardSummary,
    CardSearchResult,
    CardSummary,
)
from src.agent.proposal_tools import (
    MAX_PROPOSALS_PER_TURN,
    MAX_SEMANTIC_DEDUP_CANDIDATES,
    PROPOSAL_TOOL_NAME,
    ProposalValidationError,
    build_proposed_action,
    format_proposal_error,
    format_proposed_action_ack,
    normalize_title_tokens,
    parse_proposal_envelope,
    proposal_tool_schema,
)
from src.agent.retriever import HybridSearchRetriever
from src.agent.runner import (
    Limits,
    Message,
    Model,
    RequestContext,
    Retriever,
    RunResult,
    run,
)
from src.agent.tool_registry import ToolExecutionResult, ToolRegistry
from src.agent.tools import (
    TOOL_NAME,
    EvidenceScopeError,
    check_board_scope,
    tool_schema,
    validate_query,
)
from src.embedding.gemini import GeminiEmbedder
from src.observability.langfuse_trace import TraceRecord, emit_trace_safely
from src.persistence.board_index import board_kb_operation
from src.providers.gemini.client import DEFAULT_GEMINI_CHAT_MODEL
from src.providers.llm.adapters import SessionModel
from src.providers.llm.contracts import LlmConfigurationError
from src.providers.llm.factory import (
    LlmRuntimeConfig,
    create_llm_session,
    resolve_llm_target,
)
from src.validation import BOARD_ID_INVALID_UUID, QUESTION_TEXT_REQUIRED

logger = logging.getLogger("uvicorn.error")

# Total wall-clock budget for the single pre-embed call made outside state_lock.
PROPOSAL_EMBED_DEADLINE_SECONDS = 5.0
PROPOSAL_EMBED_MAX_TEXTS = 128


class AgentModelConfigurationError(RuntimeError):
    """Raised when the AI model credentials or configuration are absent."""


_PROPOSAL_ROLES = frozenset({"OWNER", "PM"})


def _payload_requests_assignees(action_type: str, payload: dict[str, object]) -> bool:
    if action_type in ("CREATE_CARD", "REASSIGN_CARD"):
        raw = payload.get("suggestedAssigneeIds")
        return isinstance(raw, list) and any(
            isinstance(x, str) and x.strip() for x in raw
        )
    if action_type == "CREATE_CARDS_BATCH":
        items = payload.get("items")
        if not isinstance(items, list):
            return False
        for item in items:
            if isinstance(item, dict):
                raw = item.get("suggestedAssigneeIds")
                if isinstance(raw, list) and any(
                    isinstance(x, str) and x.strip() for x in raw
                ):
                    return True
    return False


def _payload_requests_list(action_type: str, payload: dict[str, object]) -> bool:
    if action_type == "MOVE_CARD":
        return True
    if action_type == "CREATE_CARD":
        return bool(payload.get("listId"))
    if action_type == "CREATE_CARDS_BATCH":
        items = payload.get("items")
        if not isinstance(items, list):
            return False
        return any(isinstance(i, dict) and bool(i.get("listId")) for i in items)
    return False


def build_default_tool_registry(
    retriever: Retriever,
    board_provider: BoardDataProvider | None = None,
    *,
    board_context_provider: BoardContextProvider | None = None,
    github_provider: GitHubDataProvider | None = None,
    github_repos: Sequence[GitHubRepoSummary] = (),
    user_role: str | None = None,
    proposal_embedder: object | None = None,
    cancel_event: threading.Event | None = None,
) -> ToolRegistry:
    registry = ToolRegistry()
    state_lock = threading.Lock()
    embed_cond = threading.Condition(state_lock)
    summary_cache: list[BoardSummary] = []
    cards_by_id: dict[str, CardSummary] = {}
    detail_cards_by_id: dict[str, CardSummary] = {}
    cards_fetched = False  # a fetch was attempted (possibly truncated)
    embedder_disabled = False
    embedding_in_progress = False
    members_cache: list[tuple] = []
    proposed_count = 0
    proposed_cards: list[CardSummary] = []
    embedding_cache: dict[str, Sequence[float]] = {}

    def _fetch_board_labels_for_role(board_id: str):
        if user_role not in _PROPOSAL_ROLES:
            return ()
        get_labels_fn = getattr(board_provider, "get_board_labels", None)
        if not callable(get_labels_fn):
            return ()
        try:
            return tuple(get_labels_fn(board_id))
        except EvidenceScopeError:
            raise
        except Exception:
            return ()

    def _record_cards(
        cards: Sequence[CardSummary], *, from_detail: bool = False
    ) -> None:
        for card in cards:
            if from_detail:
                detail_cards_by_id[card.id] = card
                cards_by_id[card.id] = card
            elif card.id in detail_cards_by_id:
                # Keep the OCC version the model inspected via get_card_details.
                continue
            else:
                cards_by_id[card.id] = card

    def _resolve_card_summary_for_evidence(
        board_id: str, card_id: str, *, fallback_title: str | None = None
    ) -> CardSummary:
        with state_lock:
            cached = detail_cards_by_id.get(card_id) or cards_by_id.get(card_id)
        if cached is not None:
            return cached
        details_fn = getattr(board_provider, "get_card_details", None)
        if callable(details_fn):
            try:
                detail = details_fn(board_id, card_id)
            except EvidenceScopeError:
                raise
            except Exception:
                detail = None
            if detail is not None:
                check_board_scope(detail.board_id, board_id)
                resolved = CardSummary(
                    id=detail.id,
                    title=detail.title,
                    priority=detail.priority,
                    status_group=detail.status_group,
                    list_name=detail.list_name,
                    due_date=detail.due_date,
                    is_overdue=detail.is_overdue,
                    card_key=detail.card_key,
                    list_id=detail.list_id,
                    updated_at=detail.updated_at,
                )
                with state_lock:
                    _record_cards((resolved,), from_detail=True)
                return resolved
        return CardSummary(
            id=card_id,
            title=fallback_title or f"Card {card_id[:8]}",
            priority="UNKNOWN",
            status_group="UNKNOWN",
            list_name="Unknown",
            is_placeholder=True,
        )

    def _handle_doc_search(
        ctx: RequestContext, args: str, lim: Limits
    ) -> ToolExecutionResult:
        q = validate_query(args, max_query_chars=lim.max_query_chars)
        chunks = tuple(retriever.search(q, board_id=ctx.board_id, top_k=lim.max_chunks))
        return ToolExecutionResult(
            evidence_chunks=chunks,
            is_empty_result=len(chunks) == 0,
        )

    registry.register(
        TOOL_NAME,
        lambda lim: tool_schema(lim.max_query_chars),
        _handle_doc_search,
    )

    if board_provider is not None:

        def _handle_summary(
            ctx: RequestContext, args: str, lim: Limits
        ) -> ToolExecutionResult:
            validate_summary_args(args)
            summary = board_provider.get_board_summary(ctx.board_id)
            board_id = check_board_scope(summary.board_id, ctx.board_id)
            scoped = replace(summary, board_id=board_id)
            with state_lock:
                summary_cache.clear()
                summary_cache.append(scoped)
            return ToolExecutionResult(
                content=format_board_summary(
                    scoped,
                    include_ids=(user_role in _PROPOSAL_ROLES),
                    board_labels=_fetch_board_labels_for_role(ctx.board_id),
                )
            )

        registry.register(
            SUMMARY_TOOL_NAME,
            lambda lim: summary_tool_schema(),
            _handle_summary,
        )

        def _handle_card_search(
            ctx: RequestContext, args: str, lim: Limits
        ) -> ToolExecutionResult:
            parsed = validate_search_cards_args(
                args, max_query_chars=lim.max_query_chars
            )
            search_res = board_provider.search_board_cards(
                ctx.board_id,
                query=parsed.get("query"),
                status_group=parsed.get("status_group"),
                priority=parsed.get("priority"),
                is_overdue=parsed.get("is_overdue"),
                limit=parsed.get("limit", 20),
            )
            with state_lock:
                _record_cards(search_res.cards)
            return ToolExecutionResult(
                evidence_cards=search_res.cards,
                is_empty_result=search_res.total_count == 0,
                card_search_result=search_res,
            )

        registry.register(
            SEARCH_CARDS_TOOL_NAME,
            lambda lim: search_cards_tool_schema(lim.max_query_chars),
            _handle_card_search,
        )

        get_details_fn = getattr(board_provider, "get_card_details", None)
        if callable(get_details_fn):

            def _handle_card_details(
                ctx: RequestContext, args: str, lim: Limits
            ) -> ToolExecutionResult:
                parsed = validate_card_details_args(args)
                try:
                    detail = get_details_fn(ctx.board_id, parsed["card_id"])
                except EvidenceScopeError:
                    raise
                except ValueError:
                    return ToolExecutionResult(
                        content="Requested card was not found on this Board.",
                        is_empty_result=True,
                    )
                except Exception:
                    return ToolExecutionResult(
                        content="Card details could not be loaded right now."
                    )
                check_board_scope(detail.board_id, ctx.board_id)
                card_summary = CardSummary(
                    id=detail.id,
                    title=detail.title,
                    priority=detail.priority,
                    status_group=detail.status_group,
                    list_name=detail.list_name,
                    due_date=detail.due_date,
                    is_overdue=detail.is_overdue,
                    card_key=detail.card_key,
                    list_id=detail.list_id,
                    updated_at=detail.updated_at,
                )
                with state_lock:
                    _record_cards((card_summary,), from_detail=True)
                labels = _fetch_board_labels_for_role(ctx.board_id)
                include_ids = user_role in _PROPOSAL_ROLES
                return ToolExecutionResult(
                    evidence_cards=(card_summary,),
                    card_formatter=lambda lbls, d=detail, bl=labels, inc=include_ids: (
                        format_card_details(
                            d,
                            label=lbls[0] if lbls else "[C1]",
                            include_ids=inc,
                            board_labels=bl,
                        )
                    ),
                )

            registry.register(
                CARD_DETAILS_TOOL_NAME,
                lambda lim: card_details_tool_schema(),
                _handle_card_details,
            )

        get_comments_fn = getattr(board_provider, "get_card_comments", None)
        get_activity_fn = getattr(board_provider, "get_card_activity", None)
        if callable(get_comments_fn) or callable(get_activity_fn):

            def _handle_card_comments_activity(
                ctx: RequestContext, args: str, lim: Limits
            ) -> ToolExecutionResult:
                parsed = validate_card_comments_activity_args(args)
                comments_res = None
                activity_res = None
                comments_err = None
                activity_err = None
                if callable(get_comments_fn):
                    try:
                        comments_res = get_comments_fn(
                            ctx.board_id, parsed["card_id"], limit=parsed["limit"]
                        )
                        check_board_scope(comments_res.board_id, ctx.board_id)
                    except EvidenceScopeError:
                        raise
                    except Exception:
                        comments_err = "Could not load comments for this card."
                if callable(get_activity_fn):
                    try:
                        activity_res = get_activity_fn(
                            ctx.board_id, parsed["card_id"], limit=parsed["limit"]
                        )
                        check_board_scope(activity_res.board_id, ctx.board_id)
                    except EvidenceScopeError:
                        raise
                    except Exception:
                        activity_err = "Could not load activity logs for this card."
                if comments_res is None and activity_res is None:
                    return ToolExecutionResult(
                        content=format_card_comments_and_activity(
                            None,
                            None,
                            comments_error=comments_err,
                            activity_error=activity_err,
                        )
                    )
                card_summary = _resolve_card_summary_for_evidence(
                    ctx.board_id, parsed["card_id"]
                )
                def _fmt_discussion(
                    lbls: Sequence[str],
                    cr=comments_res,
                    ar=activity_res,
                    ce=comments_err,
                    ae=activity_err,
                ) -> str:
                    return format_card_comments_and_activity(
                        cr,
                        ar,
                        card_label=(lbls[0] if lbls else None),
                        comments_error=ce,
                        activity_error=ae,
                    )

                return ToolExecutionResult(
                    evidence_cards=(card_summary,),
                    card_search_result=CardSearchResult((card_summary,), 1, False),
                    card_formatter=_fmt_discussion,
                )

            registry.register(
                CARD_COMMENTS_ACTIVITY_TOOL_NAME,
                lambda lim: card_comments_activity_tool_schema(),
                _handle_card_comments_activity,
            )

        get_playbook_fn = getattr(board_provider, "get_board_playbook", None)
        if callable(get_playbook_fn):

            def _handle_board_playbook(
                ctx: RequestContext, args: str, lim: Limits
            ) -> ToolExecutionResult:
                validate_board_playbook_args(args)
                try:
                    playbook = get_playbook_fn(ctx.board_id)
                except EvidenceScopeError:
                    raise
                except Exception:
                    return ToolExecutionResult(
                        content="Board playbook could not be loaded right now."
                    )
                check_board_scope(playbook.board_id, ctx.board_id)
                pb_title = f"Board Playbook ({playbook.playbook_template or 'custom'})"
                return ToolExecutionResult(
                    evidence_board_sources=(
                        BoardEvidenceSource("playbook", playbook.board_id, pb_title),
                    ),
                    board_source_formatter=lambda lbls, pb=playbook: (
                        format_board_playbook(pb, label=(lbls[0] if lbls else None))
                    ),
                )

            registry.register(
                BOARD_PLAYBOOK_TOOL_NAME,
                lambda lim: board_playbook_tool_schema(),
                _handle_board_playbook,
            )

        search_cards_fn = getattr(board_provider, "search_board_cards", None)
        supports_dates = False
        if callable(search_cards_fn):
            sig_search = inspect.signature(search_cards_fn)
            supports_dates = (
                "due_from" in sig_search.parameters
                and "due_to" in sig_search.parameters
            )
        if supports_dates:

            def _handle_upcoming_deadlines(
                ctx: RequestContext, args: str, lim: Limits
            ) -> ToolExecutionResult:
                parsed = validate_upcoming_deadlines_args(args)
                res = board_provider.search_board_cards(
                    ctx.board_id,
                    status_group=parsed["status_group"],
                    due_from=parsed["from_date"],
                    due_to=parsed["to_date"],
                    limit=50,
                )
                with state_lock:
                    _record_cards(res.cards)
                return ToolExecutionResult(
                    evidence_cards=res.cards,
                    is_empty_result=res.total_count == 0,
                    card_search_result=res,
                )

            registry.register(
                UPCOMING_DEADLINES_TOOL_NAME,
                lambda lim: upcoming_deadlines_tool_schema(),
                _handle_upcoming_deadlines,
            )

        read_att_fn = getattr(board_provider, "read_card_attachment_bytes", None)
        if callable(read_att_fn):

            def _handle_read_card_attachment(
                ctx: RequestContext, args: str, lim: Limits
            ) -> ToolExecutionResult:
                parsed = validate_read_card_attachment_args(args)
                try:
                    sig_att = inspect.signature(read_att_fn)
                    if "allowed_extensions" in sig_att.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in sig_att.parameters.values()
                    ):
                        att = read_att_fn(
                            ctx.board_id,
                            parsed["card_id"],
                            parsed["attachment_id"],
                            max_bytes=MAX_ATTACHMENT_BYTES,
                            allowed_extensions=ALLOWED_ATTACHMENT_EXTENSIONS,
                        )
                    else:
                        att = read_att_fn(
                            ctx.board_id,
                            parsed["card_id"],
                            parsed["attachment_id"],
                            max_bytes=MAX_ATTACHMENT_BYTES,
                        )
                    validate_attachment_extension(att.file_name)
                    text, truncated = extract_attachment_text(
                        att.content_bytes, att.file_name, att.mime_type
                    )
                except EvidenceScopeError:
                    raise
                except ValueError as exc:
                    return ToolExecutionResult(content=str(exc))
                except Exception:
                    return ToolExecutionResult(
                        content="Attachment content could not be read right now."
                    )
                card_summary = _resolve_card_summary_for_evidence(
                    ctx.board_id,
                    parsed["card_id"],
                    fallback_title=att.file_name,
                )
                def _fmt_attachment(
                    lbls: Sequence[str],
                    fn=att.file_name,
                    body=text,
                    tr=truncated,
                ) -> str:
                    return format_card_attachment_result(
                        fn,
                        body,
                        truncated=tr,
                        card_label=(lbls[0] if lbls else None),
                    )

                return ToolExecutionResult(
                    evidence_cards=(card_summary,),
                    card_search_result=CardSearchResult((card_summary,), 1, False),
                    card_formatter=_fmt_attachment,
                )

            registry.register(
                READ_CARD_ATTACHMENT_TOOL_NAME,
                lambda lim: read_card_attachment_tool_schema(),
                _handle_read_card_attachment,
            )

    if board_context_provider is not None:

        def _handle_quick_notes(
            ctx: RequestContext, args: str, lim: Limits
        ) -> ToolExecutionResult:
            parsed = validate_quick_notes_args(
                args, max_query_chars=lim.max_query_chars
            )
            try:
                notes = board_context_provider.get_quick_notes(
                    ctx.board_id,
                    query=parsed["query"],
                    limit=parsed["limit"],
                )
            except BoardContextToolError as exc:
                return ToolExecutionResult(content=format_context_tool_error(exc))
            check_board_scope(notes.board_id, ctx.board_id)
            return ToolExecutionResult(
                content=format_quick_notes_result(notes),
                is_empty_result=len(notes.items) == 0,
            )

        def _handle_members_workload(
            ctx: RequestContext, args: str, lim: Limits
        ) -> ToolExecutionResult:
            validate_members_workload_args(args)
            try:
                workload = board_context_provider.get_members_workload(ctx.board_id)
            except BoardContextToolError as exc:
                return ToolExecutionResult(content=format_context_tool_error(exc))
            check_board_scope(workload.board_id, ctx.board_id)
            with state_lock:
                members_cache.clear()
                members_cache.append(workload.members)
            return ToolExecutionResult(
                content=format_members_workload_result(
                    workload, include_ids=(user_role in _PROPOSAL_ROLES)
                ),
                is_empty_result=len(workload.members) == 0,
            )

        registry.register(
            QUICK_NOTES_TOOL_NAME,
            lambda lim: quick_notes_tool_schema(lim.max_query_chars),
            _handle_quick_notes,
        )
        registry.register(
            MEMBERS_WORKLOAD_TOOL_NAME,
            lambda lim: members_workload_tool_schema(),
            _handle_members_workload,
        )

    allowlist = tuple(repo.repository for repo in github_repos if repo.is_active)
    if github_provider is not None and allowlist:

        def _handle_github_overview(
            ctx: RequestContext, args: str, lim: Limits
        ) -> ToolExecutionResult:
            parsed = validate_overview_args(args)
            try:
                if parsed["repo"] is None and len(allowlist) > 1:
                    names = ", ".join(allowlist)
                    return ToolExecutionResult(
                        content=(
                            "Multiple repositories are connected to this Board. "
                            f"Specify repo from: {names}"
                        )
                    )
                repo = resolve_allowed_repo(parsed["repo"], allowlist)
                safe_path = validate_safe_repo_path(parsed["path"], allow_empty=True)
                overview = github_provider.get_repo_tree(
                    ctx.board_id, repo, path=safe_path
                )
                check_board_scope(overview.board_id, ctx.board_id)
                resolve_allowed_repo(overview.repository, allowlist)
                safe_returned_path = validate_safe_repo_path(
                    overview.path, allow_empty=True
                )
                normalized_overview = replace(overview, path=safe_returned_path)
            except GitHubToolError as exc:
                return ToolExecutionResult(content=format_github_tool_error(exc))
            ev = GitHubEvidence(
                repository=normalized_overview.repository,
                kind="repo",
                path=normalized_overview.path or None,
                url=build_repo_overview_url(
                    normalized_overview.repository,
                    normalized_overview.branch,
                    normalized_overview.path,
                ),
                title=(
                    f"{normalized_overview.repository} ({normalized_overview.branch})"
                ),
            )
            return ToolExecutionResult(
                evidence_github=(ev,),
                github_formatter=lambda labels, ov=normalized_overview: (
                    format_repo_overview(ov, labels=labels)
                ),
            )

        def _handle_github_read_file(
            ctx: RequestContext, args: str, lim: Limits
        ) -> ToolExecutionResult:
            parsed = validate_read_file_args(args)
            try:
                repo = resolve_allowed_repo(parsed["repo"], allowlist)
                safe_path = validate_safe_repo_path(parsed["path"])
                file_slice = github_provider.read_repo_file(
                    ctx.board_id,
                    repo,
                    safe_path,
                    start_line=parsed["start_line"],
                    end_line=parsed["end_line"],
                )
                check_board_scope(file_slice.board_id, ctx.board_id)
                resolve_allowed_repo(file_slice.repository, allowlist)
                safe_returned_path = validate_safe_repo_path(file_slice.path)
                normalized_file_slice = replace(file_slice, path=safe_returned_path)
                # Run binary/redaction/truncation checks before registering evidence.
                format_file_slice(normalized_file_slice)
            except GitHubToolError as exc:
                return ToolExecutionResult(content=format_github_tool_error(exc))
            ev = GitHubEvidence(
                repository=normalized_file_slice.repository,
                kind="file",
                path=normalized_file_slice.path,
                url=sanitize_github_url(normalized_file_slice.url),
                title=normalized_file_slice.path,
            )
            return ToolExecutionResult(
                evidence_github=(ev,),
                github_formatter=lambda labels, fs=normalized_file_slice: (
                    format_file_slice(fs, labels=labels)
                ),
            )

        def _handle_github_activity(
            ctx: RequestContext, args: str, lim: Limits
        ) -> ToolExecutionResult:
            parsed = validate_activity_args(args)
            try:
                selected_repo = (
                    resolve_allowed_repo(parsed["repo"], allowlist)
                    if parsed["repo"] is not None
                    else None
                )
                activity = github_provider.get_recent_activity(
                    ctx.board_id, repo=selected_repo, limit=parsed["limit"]
                )
            except GitHubToolError as exc:
                return ToolExecutionResult(content=format_github_tool_error(exc))
            check_board_scope(activity.board_id, ctx.board_id)
            filtered = filter_activity_items(activity, allowlist)
            if not filtered:
                return ToolExecutionResult(
                    content=format_activity_result(activity, allowlist=allowlist),
                    is_empty_result=True,
                )
            evidence_items = tuple(
                GitHubEvidence(
                    repository=item.repository,
                    kind=item.kind,
                    identifier=item.identifier,
                    url=sanitize_github_url(item.url),
                    title=item.title,
                )
                for item in filtered
            )
            return ToolExecutionResult(
                evidence_github=evidence_items,
                github_formatter=lambda labels, res=activity: format_activity_result(
                    res, allowlist=allowlist, labels=labels
                ),
            )

        registry.register(
            GITHUB_OVERVIEW_TOOL_NAME,
            lambda lim: github_overview_tool_schema(),
            _handle_github_overview,
        )
        registry.register(
            GITHUB_READ_FILE_TOOL_NAME,
            lambda lim: github_read_file_tool_schema(),
            _handle_github_read_file,
        )
        registry.register(
            GITHUB_ACTIVITY_TOOL_NAME,
            lambda lim: github_activity_tool_schema(),
            _handle_github_activity,
        )

        get_pull_diff_fn = getattr(github_provider, "get_pull_diff", None)
        if callable(get_pull_diff_fn):

            def _handle_github_pr_diff(
                ctx: RequestContext, args: str, lim: Limits
            ) -> ToolExecutionResult:
                parsed = validate_pr_diff_args(args)
                try:
                    if parsed["repo"] is None and len(allowlist) > 1:
                        names = ", ".join(allowlist)
                        return ToolExecutionResult(
                            content=(
                                "Multiple repositories are connected to this Board. "
                                f"Specify repo from: {names}"
                            )
                        )
                    repo = resolve_allowed_repo(parsed["repo"], allowlist)
                    diff = get_pull_diff_fn(
                        ctx.board_id, parsed["pull_number"], repo=repo
                    )
                    check_board_scope(diff.board_id, ctx.board_id)
                    resolve_allowed_repo(diff.repo, allowlist)
                except GitHubToolError as exc:
                    return ToolExecutionResult(content=format_github_tool_error(exc))
                ev = GitHubEvidence(
                    repository=diff.repo,
                    kind="pull_request",
                    identifier=str(diff.pull_number),
                    url=sanitize_github_url(diff.url),
                    title=diff.title,
                )
                return ToolExecutionResult(
                    evidence_github=(ev,),
                    github_formatter=lambda labels, d=diff: format_pr_diff(
                        d, labels=labels
                    ),
                )

            registry.register(
                GITHUB_PR_DIFF_TOOL_NAME,
                lambda lim: github_pr_diff_tool_schema(),
                _handle_github_pr_diff,
            )

    if user_role in _PROPOSAL_ROLES and (
        board_provider is not None or board_context_provider is not None
    ):

        def _unavailable(message: str) -> ToolExecutionResult:
            return ToolExecutionResult(
                content=format_proposal_error(
                    ProposalValidationError("context_unavailable", message)
                )
            )

        def _handle_propose_action(
            ctx: RequestContext, args: str, lim: Limits
        ) -> ToolExecutionResult:
            nonlocal cards_fetched, embedder_disabled, embedding_in_progress
            nonlocal proposed_count
            try:
                action_type, _summary, payload = parse_proposal_envelope(args)
            except ProposalValidationError as exc:
                return ToolExecutionResult(content=format_proposal_error(exc))

            # Check flags under lock, perform slow HTTP/DB fetches OUTSIDE state_lock.
            with state_lock:
                if proposed_count >= MAX_PROPOSALS_PER_TURN:
                    return ToolExecutionResult(
                        content=format_proposal_error(
                            ProposalValidationError(
                                "proposal_limit_reached",
                                f"Maximum of {MAX_PROPOSALS_PER_TURN} proposals "
                                "per turn reached.",
                            )
                        )
                    )
                need_summary = (
                    _payload_requests_list(action_type, payload) and not summary_cache
                )
                target_card_id = (
                    payload.get("cardId")
                    if isinstance(payload.get("cardId"), str)
                    else None
                )
                has_detail_snapshot = bool(
                    action_type in ("UPDATE_CARD", "ARCHIVE_CARD", "ADD_CARD_COMMENT")
                    and target_card_id
                    and target_card_id in detail_cards_by_id
                )
                need_cards = (
                    action_type != "CREATE_QUICK_NOTE"
                    and not has_detail_snapshot
                    and not cards_fetched
                )
                need_members = (
                    _payload_requests_assignees(action_type, payload)
                    and not members_cache
                )

            fetched_summary: BoardSummary | None = None
            if need_summary:
                if board_provider is None:
                    return _unavailable(
                        "Board lists are unavailable to validate target list."
                    )
                try:
                    summary = board_provider.get_board_summary(ctx.board_id)
                    board_id = check_board_scope(summary.board_id, ctx.board_id)
                    fetched_summary = replace(summary, board_id=board_id)
                except EvidenceScopeError:
                    raise
                except Exception:
                    return _unavailable(
                        "Board lists could not be loaded to validate target list."
                    )

            fetched_cards_all: list[CardSummary] = []
            cards_truncated = False
            if need_cards:
                if board_provider is None:
                    return _unavailable(
                        "Board cards are unavailable to validate duplicates/snapshots."
                    )
                try:
                    sig = inspect.signature(board_provider.search_board_cards)
                    supports_offset = "offset" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in sig.parameters.values()
                    )
                    page_size = 200
                    max_pages = 20
                    offset = 0
                    seen_page_ids: set[str] = set()
                    for _ in range(max_pages):
                        if supports_offset:
                            fetched = board_provider.search_board_cards(
                                ctx.board_id, limit=page_size, offset=offset
                            )
                        else:
                            fetched = board_provider.search_board_cards(
                                ctx.board_id, limit=page_size
                            )
                        new_cards = [
                            c for c in fetched.cards if c.id not in seen_page_ids
                        ]
                        for c in new_cards:
                            seen_page_ids.add(c.id)
                            fetched_cards_all.append(c)
                        if not fetched.has_more:
                            break
                        if not supports_offset or not new_cards:
                            cards_truncated = True
                            break
                        offset += len(fetched.cards)
                    else:
                        cards_truncated = True
                except EvidenceScopeError:
                    raise
                except Exception:
                    return _unavailable(
                        "Board cards could not be loaded for proposal validation."
                    )

            fetched_members: tuple | None = None
            if need_members:
                if board_context_provider is None:
                    return _unavailable(
                        "Member workload data is unavailable to validate assignees."
                    )
                try:
                    workload = board_context_provider.get_members_workload(ctx.board_id)
                    check_board_scope(workload.board_id, ctx.board_id)
                    fetched_members = workload.members
                except EvidenceScopeError:
                    raise
                except Exception:
                    return _unavailable(
                        "Member workload data could not be loaded to validate "
                        "assignees."
                    )

            # Pre-embed OUTSIDE state_lock; coordinate concurrent calls via Condition
            # so a second call waits for cached vectors instead of skipping dedup.
            texts: list[str] = []
            if proposal_embedder is not None and action_type != "CREATE_QUICK_NOTE":
                wait_deadline = time.monotonic() + PROPOSAL_EMBED_DEADLINE_SECONDS
                with embed_cond:
                    while embedding_in_progress and not embedder_disabled:
                        if cancel_event is not None and cancel_event.is_set():
                            break
                        remaining = wait_deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        embed_cond.wait(timeout=min(remaining, 0.1))
                    if (
                        not embedder_disabled
                        and not embedding_in_progress
                        and (cancel_event is None or not cancel_event.is_set())
                    ):
                        known = {
                            c.id: c for c in (*cards_by_id.values(), *fetched_cards_all)
                        }
                        texts = _proposal_embed_texts(
                            action_type,
                            payload,
                            [*known.values(), *proposed_cards],
                            set(embedding_cache),
                        )
                        if texts:
                            embedding_in_progress = True

            if texts:
                vectors = None
                try:
                    vectors = _embed_with_deadline(
                        proposal_embedder, texts, cancel_event
                    )
                finally:
                    with embed_cond:
                        embedding_in_progress = False
                        if vectors is None:
                            embedder_disabled = True
                        else:
                            for text, vec in zip(texts, vectors, strict=True):
                                embedding_cache[normalize_title_tokens(text)[0]] = vec
                        embed_cond.notify_all()

            with state_lock:
                if proposed_count >= MAX_PROPOSALS_PER_TURN:
                    return ToolExecutionResult(
                        content=format_proposal_error(
                            ProposalValidationError(
                                "proposal_limit_reached",
                                f"Maximum of {MAX_PROPOSALS_PER_TURN} proposals "
                                "per turn reached.",
                            )
                        )
                    )
                if fetched_summary is not None and not summary_cache:
                    summary_cache.append(fetched_summary)
                if need_cards and not cards_fetched:
                    _record_cards(fetched_cards_all)
                    cards_fetched = True
                    if cards_truncated:
                        logger.warning(
                            "Board card fetch truncated (has_more without further "
                            "pagination); duplicate checks are best-effort."
                        )
                if fetched_members is not None and not members_cache:
                    members_cache.append(fetched_members)

                board_lists = summary_cache[0].lists if summary_cache else ()
                members = members_cache[0] if members_cache else ()
                existing_cards = tuple(cards_by_id.values())
                duplicate_check_cards = (*existing_cards, *proposed_cards)

                try:
                    action = build_proposed_action(
                        args,
                        proposal_index=proposed_count + 1,
                        board_lists=board_lists,
                        existing_cards=existing_cards,
                        members=members,
                        duplicate_check_cards=duplicate_check_cards,
                        embedder=(
                            _CacheOnlyEmbedder()
                            if proposal_embedder is not None
                            else None
                        ),
                        embedding_cache=embedding_cache,
                    )
                except ProposalValidationError as exc:
                    return ToolExecutionResult(content=format_proposal_error(exc))

                proposed_count += 1
                if action.action_type == "CREATE_CARD":
                    proposed_cards.append(
                        CardSummary(
                            action.client_proposal_id,
                            str(action.payload_json["title"]),
                            "MEDIUM",
                            "TODO",
                            "",
                        )
                    )
                elif action.action_type == "CREATE_CARDS_BATCH":
                    for item in action.payload_json.get("items", ()):
                        if isinstance(item, dict) and isinstance(
                            item.get("title"), str
                        ):
                            proposed_cards.append(
                                CardSummary(
                                    str(
                                        item.get("clientKey")
                                        or action.client_proposal_id
                                    ),
                                    item["title"],
                                    "MEDIUM",
                                    "TODO",
                                    "",
                                )
                            )
                return ToolExecutionResult(
                    content=format_proposed_action_ack(action),
                    proposed_actions=(action,),
                )

        registry.register(
            PROPOSAL_TOOL_NAME,
            lambda lim: proposal_tool_schema(),
            _handle_propose_action,
        )

    return registry


def _resolve_board_provider() -> BoardDataProvider | None:
    """Resolve board data provider from environment based on priority.

    Priority:
    1. BACKEND_INTERNAL_URL (HTTP provider)
    2. DATABASE_URL (Direct PostgreSQL provider)
    3. None
    """
    backend_url = os.environ.get("BACKEND_INTERNAL_URL")
    if backend_url and backend_url.strip():
        service_key = os.environ.get("INTERNAL_SERVICE_KEY")
        if not service_key or not service_key.strip():
            raise ValueError(
                "INTERNAL_SERVICE_KEY is required when BACKEND_INTERNAL_URL is set"
            )
        from src.agent.http_board_provider import HttpBoardDataProvider

        return HttpBoardDataProvider(base_url=backend_url, service_key=service_key)

    db_url = os.environ.get("DATABASE_URL")
    if db_url and db_url.strip():
        try:
            from src.agent.postgres_board_provider import PostgresBoardDataProvider

            return PostgresBoardDataProvider(db_url)
        except Exception:
            logger.warning(
                "Could not initialize PostgresBoardDataProvider from DATABASE_URL"
            )
            return None

    return None


def _resolve_board_context_provider() -> BoardContextProvider | None:
    """Resolve optional HTTP Board context reader when Backend internal env is set."""
    backend_url = os.environ.get("BACKEND_INTERNAL_URL")
    service_key = os.environ.get("INTERNAL_SERVICE_KEY")
    if (
        not backend_url
        or not backend_url.strip()
        or not service_key
        or not service_key.strip()
    ):
        return None
    from src.agent.http_board_context_provider import HttpBoardContextProvider

    return HttpBoardContextProvider(base_url=backend_url, service_key=service_key)


def _resolve_github_provider() -> GitHubDataProvider | None:
    """Resolve optional HTTP GitHub reader only when Backend internal env is set."""
    backend_url = os.environ.get("BACKEND_INTERNAL_URL")
    service_key = os.environ.get("INTERNAL_SERVICE_KEY")
    if (
        not backend_url
        or not backend_url.strip()
        or not service_key
        or not service_key.strip()
    ):
        return None
    from src.agent.http_github_provider import HttpGitHubDataProvider

    return HttpGitHubDataProvider(base_url=backend_url, service_key=service_key)


def _discover_active_github_repos(
    provider: GitHubDataProvider,
    board_id: str,
    *,
    github_enabled: bool | None,
) -> tuple[GitHubRepoSummary, ...]:
    try:
        repos = provider.list_active_repos(board_id)
    except EvidenceScopeError:
        if github_enabled is True:
            raise
        logger.warning(
            "Disabling GitHub tools after discovery Board scope validation failure"
        )
        return ()
    except GitHubToolError as exc:
        if github_enabled is True and exc.code == "revoked":
            raise PermissionError("GitHub integration authentication failed") from None
        logger.warning(
            "Disabling GitHub tools after discovery failure (code=%s)", exc.code
        )
        return ()
    return tuple(repo for repo in repos if repo.is_active)


_STREAM_ERROR_STATUSES = frozenset(
    {
        "invalid_citation",
        "model_error",
        "model_timeout",
        "model_incomplete",
        "evidence_scope_error",
        "cancelled",
        "protocol_error",
        "retrieval_error",
        "retrieval_timeout",
        "budget_exhausted",
        "invalid_arguments",
        "invalid_tool",
        "tool_required",
    }
)


def _safe_error_detail(status: str) -> str:
    if status in {"model_error", "model_timeout", "model_incomplete"}:
        return "AI is temporarily unavailable. Please try again."
    if status == "invalid_citation":
        return "Assistant answer failed citation verification."
    if status == "evidence_scope_error":
        return "Upstream evidence scope validation failed."
    if status == "cancelled":
        return "Request was cancelled."
    if status == "budget_exhausted":
        return "Assistant request exceeded its execution budget."
    return "Agent execution failed."


def serialize_run_result_payload(
    result: RunResult,
    *,
    board_id: str,
    question: str,
    is_persisted: bool | None = None,
    provider: str | None = None,
    model: str | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "request_id": result.request_id,
        "board_id": board_id,
        "question": question,
        "status": result.status,
        "reason_code": result.reason_code,
        "answer": (
            "AI is temporarily unavailable. Please try again."
            if result.status in {"model_error", "model_timeout", "model_incomplete"}
            else result.answer
        ),
        "citations": [
            {
                "label": c.label,
                "document_id": c.document_id,
                "chunk_id": c.chunk_id,
                "page_number": c.page_number,
                "file_name": c.file_name,
                "snippet": c.snippet,
            }
            for c in result.citations
        ],
        "referenced_cards": [
            {"label": r.label, "card_id": r.card_id, "title": r.title}
            for r in result.referenced_cards
        ],
        "github_references": [
            {
                "label": r.label,
                "repository": r.repository,
                "kind": r.kind,
                "identifier": r.identifier,
                "path": r.path,
                "url": r.url,
                "title": r.title,
            }
            for r in result.github_references
        ],
        "board_references": [
            {
                "label": r.label,
                "key": r.key,
                "board_id": r.board_id,
                "title": r.title,
            }
            for r in result.board_references
        ],
        "proposed_actions": [action.to_dict() for action in result.proposed_actions],
    }
    if is_persisted is not None:
        payload["is_persisted"] = is_persisted
    if provider is not None:
        payload["provider"] = provider
    if model is not None:
        payload["model"] = model
    if result.usage is not None:
        payload["usage"] = {
            "prompt_tokens": result.usage.prompt_tokens,
            "completion_tokens": result.usage.completion_tokens,
            "total_tokens": result.usage.total_tokens,
            "thoughts_tokens": result.usage.thoughts_tokens,
            "is_estimated": result.usage.is_estimated,
        }
    return payload


class _CacheOnlyEmbedder:
    """Never touches the network: dedup reads vectors pre-seeded in the cache."""

    def embed_texts(self, texts: Sequence[str]) -> list:
        return []


def _proposal_embed_texts(
    action_type: str,
    payload: dict,
    pool: Sequence[CardSummary],
    cached_keys: set[str],
) -> list[str]:
    """Titles still missing from the embedding cache for this proposal."""
    if action_type == "CREATE_CARD":
        raw_titles = [payload.get("title")]
    elif action_type == "CREATE_CARDS_BATCH":
        items = payload.get("items")
        raw_titles = (
            [i.get("title") for i in items if isinstance(i, dict)]
            if isinstance(items, list)
            else []
        )
    else:
        return []
    titles = [t for t in raw_titles if isinstance(t, str) and t.strip()]
    if not titles:
        return []
    titles += [c.title for c in pool[-MAX_SEMANTIC_DEDUP_CANDIDATES:]]
    seen = set(cached_keys)
    out: list[str] = []
    for title in titles:
        key = normalize_title_tokens(title)[0]
        if key and key not in seen:
            seen.add(key)
            out.append(title)
    return out[:PROPOSAL_EMBED_MAX_TEXTS]


def _embed_with_deadline(
    embedder: object, texts: list[str], cancel_event: threading.Event | None = None
) -> list | None:
    """Allow at most one short attempt for proposal embeddings."""
    embed_fn = getattr(embedder, "embed_texts", None)
    if not callable(embed_fn) or (cancel_event is not None and cancel_event.is_set()):
        return None
    deadline = time.monotonic() + PROPOSAL_EMBED_DEADLINE_SECONDS
    stop_embedding = threading.Event()
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        sanitized_texts = [redact_secrets(text) for text in texts]
        if isinstance(embedder, _LazyProposalEmbedder):
            future = pool.submit(
                embedder.embed_texts, sanitized_texts, stop_embedding, deadline
            )
        elif isinstance(embedder, GeminiEmbedder):
            future = pool.submit(
                embedder.embed_texts,
                sanitized_texts,
                batch_size=64,
                cancel_event=stop_embedding,
                deadline=deadline,
            )
        else:
            future = pool.submit(embed_fn, sanitized_texts)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or (cancel_event is not None and cancel_event.is_set()):
                return None
            completed, _ = wait([future], timeout=min(remaining, 0.1))
            if completed:
                vectors = list(future.result())
                break
        if len(vectors) != len(texts):
            logger.warning(
                "Proposal embedding count mismatch; using lexical duplicate check."
            )
            return None
        return vectors
    except Exception as exc:
        logger.warning(
            "Proposal pre-embed unavailable (%s); using lexical duplicate check.",
            type(exc).__name__,
        )
        return None
    finally:
        stop_embedding.set()
        pool.shutdown(wait=False, cancel_futures=True)


def _has_platform_embedding_key() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


class _LazyProposalEmbedder:
    """Defer loading the default embedder until semantic dedup actually runs."""

    def embed_texts(
        self, texts: Sequence[str], cancel_event: threading.Event, deadline: float
    ):
        if not _has_platform_embedding_key():
            return None
        from src.retrieval.dense import get_default_embedder

        return get_default_embedder().embed_texts(
            list(texts),
            batch_size=64,
            cancel_event=cancel_event,
            deadline=deadline,
        )


@board_kb_operation
def chat_with_agent(
    question: str,
    board_id: str | UUID,
    *,
    top_k: int = 5,
    candidate_k: int | None = None,
    limits: Limits | None = None,
    model: Model | None = None,
    retriever: Retriever | None = None,
    board_provider: BoardDataProvider | None = None,
    board_context_provider: BoardContextProvider | None = None,
    github_provider: GitHubDataProvider | None = None,
    github_enabled: bool | None = None,
    tool_registry: ToolRegistry | None = None,
    history: Sequence[Message] = (),
    user_role: str | None = None,
    domain_category: str | None = None,
    llm_config: LlmRuntimeConfig | None = None,
    clock: Callable[[], float] = time.monotonic,
    on_event: Callable[[str, dict[str, object]], None] | None = None,
    cancel_event: threading.Event | None = None,
    proposal_embedder: object | None = None,
) -> RunResult:
    """Run bounded Agent chat against authorized Board and optional GitHub tools."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError(QUESTION_TEXT_REQUIRED)

    try:
        board_uuid = UUID(str(board_id))
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError(BOARD_ID_INVALID_UUID) from exc

    request_id = str(uuid4())
    context = RequestContext(request_id=request_id, board_id=str(board_uuid))

    active_retriever = retriever or HybridSearchRetriever(candidate_k=candidate_k)

    active_board_provider = board_provider
    should_close_provider = False
    if active_board_provider is None and tool_registry is None:
        active_board_provider = _resolve_board_provider()
        should_close_provider = active_board_provider is not None

    active_context_provider = board_context_provider
    should_close_context = False
    if active_context_provider is None and tool_registry is None:
        active_context_provider = _resolve_board_context_provider()
        should_close_context = active_context_provider is not None

    active_github_provider = github_provider
    should_close_github = False
    if (
        active_github_provider is None
        and tool_registry is None
        and github_enabled is not False
    ):
        active_github_provider = _resolve_github_provider()
        should_close_github = active_github_provider is not None

    owned_llm_session = None
    try:
        active_github_repos: tuple[GitHubRepoSummary, ...] = ()
        if (
            active_github_provider is not None
            and tool_registry is None
            and github_enabled is not False
        ):
            active_github_repos = _discover_active_github_repos(
                active_github_provider,
                context.board_id,
                github_enabled=github_enabled,
            )

        has_github_tools = bool(active_github_repos)
        has_proposal_tools = user_role in _PROPOSAL_ROLES and (
            active_board_provider is not None or active_context_provider is not None
        )
        has_extended_profile = (
            has_github_tools
            or bool(history)
            or active_context_provider is not None
            or on_event is not None
            or has_proposal_tools
        )
        if limits is not None:
            effective_limits = limits
        elif has_proposal_tools:
            effective_limits = Limits(
                max_model_calls=12,
                max_tool_calls=10,
                max_corrections=2,
                max_seconds=60.0,
                max_chunks=top_k,
                max_context_chars=24_000,
            )
        elif has_extended_profile:
            effective_limits = Limits(
                max_model_calls=10,
                max_tool_calls=8,
                max_corrections=2,
                max_seconds=60.0,
                max_chunks=top_k,
                max_context_chars=24_000,
            )
        else:
            effective_limits = Limits(max_chunks=top_k, max_corrections=2)

        active_registry = tool_registry
        if active_registry is None and (
            active_board_provider is not None
            or active_context_provider is not None
            or has_github_tools
        ):
            effective_proposal_embedder = (
                proposal_embedder
                if proposal_embedder is not None
                else (
                    _LazyProposalEmbedder()
                    if has_proposal_tools and _has_platform_embedding_key()
                    else None
                )
            )
            active_registry = build_default_tool_registry(
                retriever=active_retriever,
                board_provider=active_board_provider,
                board_context_provider=active_context_provider,
                github_provider=active_github_provider if has_github_tools else None,
                github_repos=active_github_repos,
                user_role=user_role,
                proposal_embedder=effective_proposal_embedder,
                cancel_event=cancel_event,
            )

        active_model = model
        active_provider_name: str | None = None
        active_model_name: str = (
            os.environ.get("GEMINI_CHAT_MODEL", DEFAULT_GEMINI_CHAT_MODEL).strip()
            or DEFAULT_GEMINI_CHAT_MODEL
        )
        thinking_level = "medium"
        if active_model is None:
            try:
                active_provider_name, active_model_name, _ = resolve_llm_target(
                    llm_config
                )
                budget_seconds = (
                    55.0 if (has_proposal_tools or has_extended_profile) else 30.0
                )
                owned_llm_session = create_llm_session(
                    clock=clock,
                    llm_config=llm_config,
                    thinking_level=thinking_level,
                    budget_seconds=budget_seconds,
                )
                active_model = SessionModel(owned_llm_session)
            except LlmConfigurationError:
                raise AgentModelConfigurationError(
                    "AI model is not configured"
                ) from None
        elif llm_config is not None:
            active_provider_name = llm_config.provider.strip().lower()
            if llm_config.model_name:
                active_model_name = llm_config.model_name.strip()

        turn_started = time.perf_counter()
        first_delta_ms: float | None = None

        def _wrapped_on_event(name: str, payload: dict[str, object]) -> None:
            nonlocal first_delta_ms
            if (
                name == "delta"
                and first_delta_ms is None
                and isinstance(payload.get("text"), str)
                and payload["text"]
            ):
                first_delta_ms = (time.perf_counter() - turn_started) * 1000
            if on_event is not None:
                on_event(name, payload)

        if on_event is not None:
            on_event(
                "start",
                {"request_id": context.request_id, "board_id": context.board_id},
            )

        result = run(
            question=question.strip(),
            context=context,
            model=active_model,
            retriever=active_retriever if active_registry is None else None,
            tool_registry=active_registry,
            limits=effective_limits,
            clock=clock,
            history=history,
            user_role=user_role,
            domain_category=domain_category,
            on_event=_wrapped_on_event if on_event is not None else None,
            cancel_event=cancel_event,
        )
        if (
            owned_llm_session is not None
            and owned_llm_session.active_target is not None
        ):
            active_provider_name, active_model_name = owned_llm_session.active_target
        result = replace(
            result,
            provider=active_provider_name,
            model=active_model_name if active_provider_name else None,
        )
        e2e_ms = (time.perf_counter() - turn_started) * 1000
        if on_event is not None:
            if result.status in _STREAM_ERROR_STATUSES:
                on_event(
                    "error",
                    {
                        "request_id": result.request_id,
                        "status": result.status,
                        "reason_code": result.reason_code,
                        "detail": _safe_error_detail(result.status),
                    },
                )
            else:
                on_event(
                    "done",
                    serialize_run_result_payload(
                        result,
                        board_id=context.board_id,
                        question=question.strip(),
                        is_persisted=False,
                        provider=active_provider_name,
                        model=active_model_name if active_provider_name else None,
                    ),
                )
        emit_trace_safely(
            TraceRecord(
                request_id=result.request_id,
                board_id=context.board_id,
                route_kind="agent_stream" if on_event is not None else "agent",
                model=active_model_name,
                thinking_level=thinking_level,
                status=result.status,
                citation_count=(
                    len(result.citations)
                    + len(result.referenced_cards)
                    + len(result.github_references)
                ),
                llm_ttft_ms=first_delta_ms,
                e2e_ms=e2e_ms,
                question_preview=question.strip(),
                answer_preview=result.answer,
                prompt_tokens=(
                    result.usage.prompt_tokens if result.usage is not None else None
                ),
                completion_tokens=(
                    result.usage.completion_tokens if result.usage is not None else None
                ),
                total_tokens=(
                    result.usage.total_tokens if result.usage is not None else None
                ),
                thoughts_tokens=(
                    result.usage.thoughts_tokens if result.usage is not None else None
                ),
                usage_is_estimated=(
                    result.usage.is_estimated if result.usage is not None else None
                ),
            )
        )
        return result
    finally:
        if owned_llm_session is not None and hasattr(owned_llm_session, "close"):
            owned_llm_session.close()
        if should_close_provider and hasattr(active_board_provider, "close"):
            active_board_provider.close()
        if should_close_context and hasattr(active_context_provider, "close"):
            active_context_provider.close()
        if should_close_github and hasattr(active_github_provider, "close"):
            active_github_provider.close()


def stream_chat_with_agent(
    question: str,
    board_id: str | UUID,
    *,
    on_event: Callable[[str, dict[str, object]], None],
    cancel_event: threading.Event | None = None,
    **kwargs,
) -> RunResult:
    """Execute one Agent chat request while emitting ordered SSE event tuples."""
    return chat_with_agent(
        question,
        board_id,
        on_event=on_event,
        cancel_event=cancel_event,
        **kwargs,
    )
