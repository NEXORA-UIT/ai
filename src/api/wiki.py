"""FastAPI routes for Living Wiki indexing and permission-filtered hybrid GraphRAG."""

from __future__ import annotations

import os
import secrets
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Header, HTTPException, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import AliasChoices, BaseModel, Field

from src.api.config import (
    SERVICE_API_KEY_ENV,
    SERVICE_API_KEY_MISSING_DETAIL,
    SERVICE_API_KEY_SCHEME_NAME,
    SERVICE_API_KEY_UNCONFIGURED_DETAIL,
)
from src.persistence.postgres import DatabaseConnectionError
from src.wiki.diff_agent import (
    CheckStalenessRequest,
    CheckStalenessResponse,
    ProposeWikiUpdateRequest,
    ProposeWikiUpdateResponse,
    check_wiki_staleness,
    propose_wiki_update,
)
from src.wiki.service import (
    index_wiki_page,
    remove_wiki_page_index,
    run_wiki_rag_query,
)
from src.wiki.storage import WikiIndexPagePayload, WikiRagScope

_bearer_scheme = HTTPBearer(auto_error=False, scheme_name=SERVICE_API_KEY_SCHEME_NAME)
_bearer_dep = Security(_bearer_scheme)


def require_wiki_internal_auth(
    credentials: HTTPAuthorizationCredentials | None = _bearer_dep,
    x_internal_service_key: str | None = Header(
        default=None, alias="X-Internal-Service-Key"
    ),
    x_internal_secret: str | None = Header(default=None, alias="X-Internal-Secret"),
) -> None:
    """Accept Bearer API key or internal headers via constant-time compare."""
    expected_keys = [
        os.environ.get(name)
        for name in (SERVICE_API_KEY_ENV, "INTERNAL_SERVICE_KEY", "AI_INTERNAL_SECRET")
    ]
    expected_keys = [key for key in expected_keys if key]
    if not expected_keys:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=SERVICE_API_KEY_UNCONFIGURED_DETAIL,
        )

    provided = (
        (credentials.credentials if credentials is not None else "")
        or (x_internal_service_key or "")
        or (x_internal_secret or "")
    )
    if not any(
        secrets.compare_digest(provided.encode("utf-8"), key.encode("utf-8"))
        for key in expected_keys
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=SERVICE_API_KEY_MISSING_DETAIL,
            headers={"WWW-Authenticate": "Bearer"},
        )


class IndexWikiPageRequest(BaseModel):
    page_id: UUID = Field(validation_alias=AliasChoices("pageId", "page_id"))
    workspace_id: UUID = Field(
        validation_alias=AliasChoices("workspaceId", "workspace_id")
    )
    board_id: UUID | None = Field(
        default=None, validation_alias=AliasChoices("boardId", "board_id")
    )
    slug: str | None = None
    title: str
    visibility: Literal["WORKSPACE", "BOARD", "RESTRICTED"] = "WORKSPACE"
    allowed_user_ids: list[UUID] = Field(
        default_factory=list,
        validation_alias=AliasChoices("allowedUserIds", "allowed_user_ids"),
    )
    allowed_functional_roles: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices(
            "allowedFunctionalRoles", "allowed_functional_roles"
        ),
    )
    created_by: UUID = Field(validation_alias=AliasChoices("createdBy", "created_by"))
    content_markdown: str = Field(
        default="", validation_alias=AliasChoices("contentMarkdown", "content_markdown")
    )
    version: int | None = None


class WikiRagScopeRequest(BaseModel):
    workspaceId: UUID
    userId: UUID
    isWorkspaceOwner: bool = False
    accessibleBoardIds: list[UUID] = Field(default_factory=list)
    functionalRoles: list[str] = Field(default_factory=list)
    accessibleWikiPageIds: list[UUID] | None = None
    pageId: UUID | None = None
    boardId: UUID | None = None


class WikiRagQueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    scope: WikiRagScopeRequest
    topK: int = Field(default=6, ge=1, le=20)


router = APIRouter(tags=["wiki"], dependencies=[Depends(require_wiki_internal_auth)])


@router.post("/api/v1/wiki/ingest")
@router.post("/v1/wiki/index-page")
def index_page_endpoint(body: IndexWikiPageRequest) -> dict[str, object]:
    payload = WikiIndexPagePayload(
        page_id=body.page_id,
        workspace_id=body.workspace_id,
        board_id=body.board_id,
        slug=body.slug,
        title=body.title,
        visibility=body.visibility,
        allowed_user_ids=[str(user_id) for user_id in body.allowed_user_ids],
        allowed_functional_roles=body.allowed_functional_roles,
        created_by=body.created_by,
    )
    try:
        result = index_wiki_page(payload, body.content_markdown)
    except DatabaseConnectionError as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail="Wiki indexing unavailable"
        ) from exc
    return {**result, "pageId": result["page_id"], "chunkCount": result["chunk_count"]}


@router.delete("/v1/wiki/pages/{page_id}")
def delete_page_index_endpoint(page_id: UUID) -> dict[str, object]:
    try:
        return remove_wiki_page_index(page_id)
    except DatabaseConnectionError as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc


@router.post("/api/v1/wiki/rag/query")
def wiki_rag_query_endpoint(body: WikiRagQueryRequest) -> dict[str, object]:
    scope = WikiRagScope(
        workspace_id=body.scope.workspaceId,
        user_id=body.scope.userId,
        is_workspace_owner=body.scope.isWorkspaceOwner,
        accessible_board_ids=body.scope.accessibleBoardIds,
        functional_roles=body.scope.functionalRoles,
        accessible_wiki_page_ids=body.scope.accessibleWikiPageIds,
        page_id=body.scope.pageId,
        board_id=body.scope.boardId,
    )
    try:
        return run_wiki_rag_query(body.question, scope, top_k=body.topK)
    except DatabaseConnectionError as exc:
        raise HTTPException(status_code=503, detail="Database unavailable") from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail="Wiki retrieval unavailable"
        ) from exc


@router.post("/v1/wiki/propose-update", response_model=ProposeWikiUpdateResponse)
def propose_wiki_update_endpoint(
    body: ProposeWikiUpdateRequest,
) -> ProposeWikiUpdateResponse:
    return propose_wiki_update(body)


@router.post("/v1/wiki/check-staleness", response_model=CheckStalenessResponse)
def check_wiki_staleness_endpoint(
    body: CheckStalenessRequest,
) -> CheckStalenessResponse:
    return check_wiki_staleness(body)
