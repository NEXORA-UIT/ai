"""Agent module providing bounded tool-calling reasoning and execution."""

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
from src.agent.service import AgentModelConfigurationError, chat_with_agent
from src.agent.tools import EvidenceChunk, Retriever, tool_schema, validate_query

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
