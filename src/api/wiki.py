"""FastAPI routes for Living Wiki indexing and permission-filtered hybrid GraphRAG."""

from __future__ import annotations

import os
import secrets
from typing import Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from src.api.config import (
    SERVICE_API_KEY_ENV,
    SERVICE_API_KEY_MISSING_DETAIL,
    SERVICE_API_KEY_SCHEME_NAME,
    SERVICE_API_KEY_UNCONFIGURED_DETAIL,
)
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
    expected = (
        os.environ.get(SERVICE_API_KEY_ENV)
        or os.environ.get("INTERNAL_SERVICE_KEY")
        or os.environ.get("AI_INTERNAL_SECRET")
    )
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=SERVICE_API_KEY_UNCONFIGURED_DETAIL,
        )

    provided = (
        (credentials.credentials if credentials is not None else "")
        or (x_internal_service_key or "")
        or (x_internal_secret or "")
    )
    if not secrets.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=SERVICE_API_KEY_MISSING_DETAIL,
            headers={"WWW-Authenticate": "Bearer"},
        )


class IndexWikiPageRequest(BaseModel):
    page_id: str
    workspace_id: str
    board_id: str | None = None
    slug: str | None = None
    title: str
    visibility: Literal["WORKSPACE", "BOARD", "RESTRICTED"] = "WORKSPACE"
    allowed_user_ids: list[str] = Field(default_factory=list)
    allowed_functional_roles: list[str] = Field(default_factory=list)
    created_by: str
    content_markdown: str = ""


class WikiRagScopeRequest(BaseModel):
    workspaceId: str
    userId: str
    isWorkspaceOwner: bool = False
    accessibleBoardIds: list[str] = Field(default_factory=list)
    functionalRoles: list[str] = Field(default_factory=list)
    accessibleWikiPageIds: list[str] | None = None
    pageId: str | None = None
    boardId: str | None = None


class WikiRagQueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    scope: WikiRagScopeRequest
    topK: int = Field(default=6, ge=1, le=20)


router = APIRouter(tags=["wiki"], dependencies=[Depends(require_wiki_internal_auth)])


@router.post("/v1/wiki/index-page")
async def index_page_endpoint(body: IndexWikiPageRequest) -> dict[str, object]:
    payload = WikiIndexPagePayload(
        page_id=body.page_id,
        workspace_id=body.workspace_id,
        board_id=body.board_id,
        slug=body.slug,
        title=body.title,
        visibility=body.visibility,
        allowed_user_ids=body.allowed_user_ids,
        allowed_functional_roles=body.allowed_functional_roles,
        created_by=body.created_by,
    )
    return index_wiki_page(payload, body.content_markdown)


@router.delete("/v1/wiki/pages/{page_id}")
async def delete_page_index_endpoint(page_id: str) -> dict[str, object]:
    return remove_wiki_page_index(page_id)


@router.post("/api/v1/wiki/rag/query")
async def wiki_rag_query_endpoint(body: WikiRagQueryRequest) -> dict[str, object]:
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
    return run_wiki_rag_query(body.question, scope, top_k=body.topK)


@router.post("/v1/wiki/propose-update", response_model=ProposeWikiUpdateResponse)
async def propose_wiki_update_endpoint(
    body: ProposeWikiUpdateRequest,
) -> ProposeWikiUpdateResponse:
    return propose_wiki_update(body)


@router.post("/v1/wiki/check-staleness", response_model=CheckStalenessResponse)
async def check_wiki_staleness_endpoint(
    body: CheckStalenessRequest,
) -> CheckStalenessResponse:
    return check_wiki_staleness(body)
