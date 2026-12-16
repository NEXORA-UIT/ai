"""Agent module providing bounded tool-calling reasoning and execution."""

from importlib import import_module
from typing import TYPE_CHECKING

from src.agent.groq_model import GroqResponsesModel
from src.agent.retriever import HybridSearchRetriever
from src.agent.runner import (
    Citation,
    Limits,
    Message,
    Model,
    ModelIncompleteError,
    ModelReply,
    RequestContext,
    RunResult,
    ToolCall,
    run,
)
from src.agent.tools import EvidenceChunk, Retriever, tool_schema, validate_query

if TYPE_CHECKING:
    from src.agent.service import AgentModelConfigurationError, chat_with_agent


def __getattr__(name: str):
    # Provider contracts import runner records. Eagerly loading the service here
    # would import the provider factory again before it finishes initializing.
    if name in {"AgentModelConfigurationError", "chat_with_agent"}:
        return getattr(import_module("src.agent.service"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AgentModelConfigurationError",
    "Citation",
    "EvidenceChunk",
    "GroqResponsesModel",
    "HybridSearchRetriever",
    "Limits",
    "Message",
    "Model",
    "ModelIncompleteError",
    "ModelReply",
    "RequestContext",
    "Retriever",
    "RunResult",
    "ToolCall",
    "chat_with_agent",
    "run",
    "tool_schema",
    "validate_query",
]
