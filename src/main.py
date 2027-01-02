"""HTTP process entrypoint."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from os import environ

from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool

from src.api.agent import router as agent_router
from src.api.answers import router as answers_router
from src.api.documents import router as documents_router
from src.api.search import router as search_router
from src.api.wiki import router as wiki_router
from src.embedding.runtime import close_default_embedder, get_default_embedder
from src.persistence.postgres import close_all_pools
from src.wiki.storage import ensure_wiki_chunks_schema


def _warmup_models() -> None:
    get_default_embedder().embed_texts(["Nexora model warmup"])


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    try:
        if environ.get("AUTO_BOOTSTRAP_WIKI_SCHEMA", "").strip().lower() == "true":
            await run_in_threadpool(ensure_wiki_chunks_schema)
        if environ.get("AI_WARMUP_MODELS") == "1":
            await run_in_threadpool(_warmup_models)
        yield
    finally:
        await run_in_threadpool(close_default_embedder)
        await run_in_threadpool(close_all_pools)


def create_app() -> FastAPI:
    app = FastAPI(title="Nexora AI Service", version="0.1.0", lifespan=_lifespan)
    app.include_router(documents_router)
    app.include_router(search_router)
    app.include_router(answers_router)
    app.include_router(agent_router)
    app.include_router(wiki_router)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
