from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from src.agent.github_tools import GitHubEvidence
from src.agent.models import BoardEvidenceSource, CardSearchResult, CardSummary
from src.agent.proposal_tools import ProposedAction
from src.agent.tools import EvidenceChunk, InvalidArguments


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    content: str = ""
    evidence_chunks: tuple[EvidenceChunk, ...] = ()
    evidence_cards: tuple[CardSummary, ...] = ()
    is_empty_result: bool = False
    card_search_result: CardSearchResult | None = None
    card_formatter: Callable[[Sequence[str]], str] | None = None
    evidence_github: tuple[GitHubEvidence, ...] = ()
    github_formatter: Callable[[Sequence[str]], str] | None = None
    evidence_board_sources: tuple[BoardEvidenceSource, ...] = ()
    board_source_formatter: Callable[[Sequence[str]], str] | None = None
    proposed_actions: tuple[ProposedAction, ...] = ()


ToolSchemaFn = Callable[[Any], dict[str, object]]
ToolHandlerFn = Callable[[Any, str, Any], ToolExecutionResult]


@dataclass(frozen=True, slots=True)
class _RegisteredTool:
    name: str
    schema_fn: ToolSchemaFn
    handler: ToolHandlerFn


class ToolRegistry:
    """Registry maintaining tool schemas and handlers for bounded runner."""

    def __init__(self) -> None:
        self._tools: dict[str, _RegisteredTool] = {}

    def register(
        self,
        name: str,
        schema_fn: ToolSchemaFn,
        handler: ToolHandlerFn,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Tool name must be non-empty string")
        self._tools[name] = _RegisteredTool(name, schema_fn, handler)

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def get_schemas(self, limits: Any) -> tuple[dict[str, object], ...]:
        return tuple(tool.schema_fn(limits) for tool in self._tools.values())

    def execute(
        self,
        name: str,
        arguments: str,
        context: Any,
        limits: Any,
    ) -> ToolExecutionResult:
        tool = self._tools.get(name)
        if tool is None:
            raise InvalidArguments(f"Unknown tool: {name}")
        return tool.handler(context, arguments, limits)
