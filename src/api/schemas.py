"""Public request and response models for the internal AI API."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)

from src.documents.status import DocumentStatus
from src.retrieval.config import (
    DEFAULT_CANDIDATE_K,
    DEFAULT_SEARCH_TOP_K,
    MAX_CANDIDATE_K,
    MAX_SEARCH_TOP_K,
)
from src.validation import QUESTION_TEXT_REQUIRED


class DocumentUploadResponse(BaseModel):
    """Summary of a document ingested successfully."""

    document_id: UUID
    status: Literal[DocumentStatus.READY]
    chunk_count: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    processing_generation: UUID | None = None


class DocumentSummaryResponse(BaseModel):
    """Public metadata for a non-deleted Board document."""

    document_id: UUID
    board_id: UUID
    uploaded_by: UUID
    file_name: str
    mime_type: str
    file_size: int = Field(ge=0)
    status: DocumentStatus
    processing_generation: UUID | None = None
    chunk_count: int = Field(ge=0)
    error_message: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class DocumentListResponse(BaseModel):
    """Board-scoped list of active Knowledge Base documents."""

    board_id: UUID
    documents: list[DocumentSummaryResponse]


class DocumentChunkPreviewResponse(BaseModel):
    """Single chunk slice for previewing parsed document text."""

    chunk_id: str
    chunk_index: int = Field(ge=0)
    content: str
    page_number: int | None = None
    start_offset: int | None = None
    end_offset: int | None = None


class DocumentChunksResponse(BaseModel):
    """Paginated chunk previews belonging to a Board-scoped document."""

    document_id: UUID
    board_id: UUID
    file_name: str
    status: DocumentStatus
    total_chunks: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    chunks: list[DocumentChunkPreviewResponse]


class DocumentDeleteResponse(BaseModel):
    """Confirmation of soft-deleting a document and purging its vector chunks."""

    document_id: UUID
    deleted: Literal[True] = True
    chunks_deleted: int = Field(ge=0)


class SearchRequest(BaseModel):
    """Board-scoped retrieval query and bounded candidate limits."""

    question: str = Field(
        min_length=1,
        description="Question used to find the most relevant document chunks",
    )
    board_id: UUID = Field(description="UUID of the caller-authorized Board")
    top_k: Annotated[
        int,
        Field(
            default=DEFAULT_SEARCH_TOP_K,
            ge=1,
            le=MAX_SEARCH_TOP_K,
            strict=True,
            description="Number of final citation chunks to return",
        ),
    ]
    candidate_k: Annotated[
        int,
        Field(
            default=DEFAULT_CANDIDATE_K,
            ge=1,
            le=MAX_CANDIDATE_K,
            strict=True,
            description="Maximum dense and BM25 candidate pool before reranking",
        ),
    ]

    @field_validator("question")
    @classmethod
    def question_must_contain_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(QUESTION_TEXT_REQUIRED)
        return value

    @model_validator(mode="after")
    def candidate_pool_must_cover_final_results(self) -> SearchRequest:
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be greater than or equal to top_k")
        return self


class SearchChunkResponse(BaseModel):
    """Citation-ready chunk fields intentionally excluding storage internals."""

    chunk_id: str
    document_id: str
    chunk_index: int
    file_name: str
    content: str
    page_number: int | None
    start_offset: int | None
    end_offset: int | None
    rerank_score: float = Field(description="Compatibility alias of rrf_score")
    rrf_score: float


class SearchResponse(BaseModel):
    """Public retrieval response scoped to one Board."""

    question: str
    board_id: UUID
    chunks: list[SearchChunkResponse]


class CitationResponse(BaseModel):
    chunk_id: str
    document_id: str
    file_name: str
    page_number: int | None
    start_offset: int | None
    end_offset: int | None
    snippet: str = ""


class AnswerResponse(BaseModel):
    question: str
    board_id: UUID
    answer: str
    refused: bool
    citations: list[CitationResponse]


class AgentCitation(BaseModel):
    """Verified citation returned by the Agent."""

    label: str
    document_id: str
    chunk_id: str
    page_number: int | None = None
    file_name: str | None = None
    snippet: str | None = None


class AgentCardReference(BaseModel):
    """Verified card reference returned by the Agent."""

    label: str
    card_id: str
    title: str


class AgentBoardReference(BaseModel):
    """Verified board-level source reference returned by the Agent."""

    label: str
    key: str
    board_id: str
    title: str


class AgentGitHubReference(BaseModel):
    """Verified GitHub source reference returned by the Agent."""

    label: str
    repository: str
    kind: str
    identifier: str | None = None
    path: str | None = None
    url: str | None = None
    title: str | None = None


MAX_HISTORY_MESSAGES = 20
MAX_HISTORY_MESSAGE_CHARS = 4_000
MAX_HISTORY_TOTAL_CHARS = 16_000
MAX_DOMAIN_CATEGORY_CHARS = 100
MAX_LLM_MODEL_NAME_CHARS = 120
MAX_LLM_API_KEY_CHARS = 512
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


class AgentLlmConfig(BaseModel):
    """Optional request-scoped BYOK LLM configuration supplied by Backend."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal["gemini", "deepseek", "openai"]
    fallback_provider: Literal["gemini", "deepseek", "openai"] | None = None
    model_name: str | None = Field(default=None, max_length=MAX_LLM_MODEL_NAME_CHARS)
    fallback_model_name: str | None = Field(
        default=None, max_length=MAX_LLM_MODEL_NAME_CHARS
    )
    api_key: SecretStr = Field(min_length=1, max_length=MAX_LLM_API_KEY_CHARS)
    fallback_api_key: SecretStr | None = Field(
        default=None, max_length=MAX_LLM_API_KEY_CHARS
    )

    @field_validator("model_name", "fallback_model_name")
    @classmethod
    def validate_model_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if _CONTROL_CHARS_RE.search(value):
            raise ValueError("model_name must not contain control characters")
        cleaned = value.strip()
        return cleaned if cleaned else None

    @field_validator("api_key", "fallback_api_key")
    @classmethod
    def validate_api_key_non_blank(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        if not value.get_secret_value().strip():
            raise ValueError("api_key must not be blank")
        return value


class AgentHistoryMessage(BaseModel):
    """One validated prior conversation message supplied by Backend."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_HISTORY_MESSAGE_CHARS)

    @field_validator("content")
    @classmethod
    def content_must_contain_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("history message content must not be blank")
        return cleaned


class AgentChatRequest(BaseModel):
    """Board-scoped Agent chat request."""

    question: str = Field(
        min_length=1,
        description="Question for the agent to answer using Board documents",
    )
    board_id: UUID = Field(description="UUID of the caller-authorized Board")
    top_k: Annotated[
        int,
        Field(
            default=5,
            ge=1,
            le=MAX_SEARCH_TOP_K,
            strict=True,
            description="Maximum number of chunks the agent can retrieve",
        ),
    ] = 5
    github_enabled: bool | None = Field(
        default=None,
        description=(
            "Optional override for GitHub read-only tools (None auto-detects active "
            "repos via Backend internal API)."
        ),
    )
    history: list[AgentHistoryMessage] = Field(
        default_factory=list,
        max_length=MAX_HISTORY_MESSAGES,
        description="Ordered prior user/assistant messages for multi-turn context.",
    )
    user_role: Literal["OWNER", "PM", "MEMBER"] | None = Field(
        default=None,
        description="Authenticated Board role supplied by Backend for policy guidance.",
    )
    domain_category: str | None = Field(
        default=None,
        max_length=MAX_DOMAIN_CATEGORY_CHARS,
        description="Optional Board domain category (e.g. SOFTWARE, MARKETING).",
    )
    llm_config: AgentLlmConfig | None = Field(
        default=None,
        description=(
            "Optional workspace-scoped BYOK LLM credentials supplied by Backend. "
            "Never cached globally or logged."
        ),
    )

    @field_validator("question")
    @classmethod
    def question_must_contain_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError(QUESTION_TEXT_REQUIRED)
        return value.strip()

    @field_validator("domain_category")
    @classmethod
    def validate_domain_category(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if _CONTROL_CHARS_RE.search(value):
            raise ValueError("domain_category must not contain control characters")
        cleaned = value.strip()
        return cleaned if cleaned else None

    @model_validator(mode="after")
    def history_total_chars_within_limit(self) -> AgentChatRequest:
        total = sum(len(message.content) for message in self.history)
        if total > MAX_HISTORY_TOTAL_CHARS:
            raise ValueError(
                f"history total content exceeds {MAX_HISTORY_TOTAL_CHARS} characters"
            )
        return self


class AgentProposedAction(BaseModel):
    """Non-persisted HITL action proposal returned for Backend storage/review."""

    clientProposalId: str
    actionType: Literal[
        "CREATE_CARD",
        "CREATE_CARDS_BATCH",
        "BREAKDOWN_CARD_TASKS",
        "RESCHEDULE_CARD",
        "REASSIGN_CARD",
        "MOVE_CARD",
        "LINK_DEPENDENCIES",
    ]
    summary: str
    payloadJson: dict[str, Any]
    targetSnapshotsJson: list[dict[str, Any]] = Field(default_factory=list)


class AgentUsageMetrics(BaseModel):
    """Token usage metrics returned by the LLM provider."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    thoughts_tokens: int = Field(default=0, ge=0)
    is_estimated: bool = False


class AgentChatResponse(BaseModel):
    """Agent response with grounded answer, execution status, and verified citations."""

    request_id: str
    board_id: UUID
    question: str
    status: str
    reason_code: str
    answer: str | None = None
    citations: list[AgentCitation] = Field(default_factory=list)
    referenced_cards: list[AgentCardReference] = Field(default_factory=list)
    github_references: list[AgentGitHubReference] = Field(default_factory=list)
    board_references: list[AgentBoardReference] = Field(default_factory=list)
    proposed_actions: list[AgentProposedAction] = Field(default_factory=list)
    usage: AgentUsageMetrics | None = None
    provider: str | None = None
    model: str | None = None
