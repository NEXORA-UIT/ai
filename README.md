# Nexora AI

![Nexora AI — research foundation](assets/ai-banner.svg)

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white) ![FastAPI foundation](https://img.shields.io/badge/FastAPI-foundation-009688?style=for-the-badge&logo=fastapi&logoColor=white) ![Phase 0 foundation](https://img.shields.io/badge/Phase-0%20foundation-6D5DFB?style=for-the-badge)

The AI service for Nexora. FastAPI provides a health endpoint and internal Swagger routes for synchronous document ingestion, Board-scoped search, and optional grounded answers with verified citations. Retrieval combines dense and BM25 candidates, RRF fusion, and deterministic top-k selection. Express remains the public API and owns user authentication and Board authorization.

## Repository map

```text
src/main.py                       FastAPI entrypoint and optional cloud warmup
src/api/                          Service key, HTTP routes and payloads
src/documents/                    Shared document models and lifecycle states
src/ingestion/                    Extract, clean, chunk, embed and persist
src/embedding/                    Gemini document/query embeddings (1024/L2)
src/retrieval/                    Board-scoped dense/BM25 and RRF top-k
src/answering/                    Grounding, system prompt and citations
src/providers/deepseek/           DeepSeek HTTP transport and answer client
src/persistence/                  PostgreSQL connections, probes, reads and writes
scripts/db/                       Connectivity check and explicit per-board reindex
scripts/ingestion/                Ingest, inspect, preview and launch local Tika
evaluation/                     retrieval and answer evaluation tools
tests/ingestion/                extraction, cleaning, persistence, workflow tests
tests/ingestion/chunking/        chunker and tokenizer tests
tests/structure/                CLI entrypoint checks
docs/architecture/              architecture notes
docs/guides/ingestion/          ingestion guides
docs/plans/                     implementation plans and design specs
docs/refactor/                  repository organization plans
```

## Run the Swagger demo

Set `AI_SERVICE_API_KEY`, `GEMINI_API_KEY` and a container-reachable `DATABASE_URL` in `.env`. The Backend must apply its Prisma migrations first. Compose starts only AI and Tika; it does not bootstrap a separate database. For a host database on Windows, use `host.docker.internal` in the container connection URL. Then run:

```powershell
docker compose up -d --build --wait --wait-timeout 900
```

Once the images are built, use `docker compose up -d --no-build --pull never --wait --wait-timeout 900`
to start with the local images. Rebuild after changing the API source or its dependencies.

Open [Swagger](http://127.0.0.1:8000/docs) and follow the
[Vietnamese demo guide](docs/guides/api/swagger-demo.md). Compose runs the API,
and Tika. Uploads use a Docker volume; the shared PostgreSQL/pgvector database is managed by the Backend. No local model weights are downloaded.

## Run the health endpoint with local Python

Install uv and run these commands from the AI repository root. uv reads
`.python-version` for Python 3.12 and installs the packages in `uv.lock`.
The health endpoint does not require PostgreSQL or environment variables.

```powershell
uv python install
uv sync --locked
uv run --locked uvicorn src.main:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000/health`. The authenticated upload and search routes also appear in `/docs` when `AI_SERVICE_API_KEY` is configured.

## Run the development checks

Run Ruff and the offline test suite locally. No local model cache is required. Live cloud tests require explicit opt-in.

```powershell
uv run --locked ruff check .
uv run --locked pytest -q -m "not integration and not cloud and not real_model and not database"
```

Run tests marked `integration`, `cloud`, or `database` separately. The
[isolated integration guide](docs/guides/testing.md) explains how to connect
to PostgreSQL and Tika with the actual Backend Prisma migrations.

## Check PostgreSQL and pgvector

Run the database check with local settings:

```powershell
uv run --locked --env-file .env python -m scripts.db.check_db
```

On success, the command prints `PostgreSQL/pgvector check passed (vector <version>).` It only reads the extension version and runs a vector operation. The backend repository owns extension creation and all Prisma migrations.

## Search documents (standalone Python)

`search_documents()` runs Board-scoped hybrid retrieval and RRF top-k selection. Export `DATABASE_URL` or start Python with
`uv run --locked --env-file .env python`. Pass a Board ID the caller is
already authorized to access.

```python
from src.retrieval import search_documents

results = search_documents(
    "What is the document retention policy?",
    board_id="11111111-1111-4111-8111-111111111111",
    top_k=5,
)

for chunk in results.chunks:
    print(chunk.file_name, chunk.page_number, chunk.content)
```

Each returned chunk includes document/chunk IDs, source locations, and RRF scores (`rerank_score` is a compatibility alias). The public result intentionally omits the internal storage key.

## Service boundary

The [RAG architecture](docs/architecture/rag-architecture.md) records the responsibilities of each service. The Swagger routes are an internal demo boundary: Express must authenticate callers and authorize Board access before passing a Board ID to AI. Production storage and database migrations remain owned by the backend.

## Cloud embedding and maintenance

`gemini-embedding-001` is pinned to 1024 dimensions with local L2 normalization,
RETRIEVAL_DOCUMENT/RETRIEVAL_QUERY task profiles and no embedding-model fallback.
Chunking uses cl100k_base (512 content tokens, target overlap 64). PDF/DOCX use
Apache Tika; TXT/MD use strict UTF-8 without a Tika request. Chat provider migration
is tracked separately from this embedding issue.

Explicitly rebuild one board from its complete original-file export:

```text
uv run python -m scripts.db.reindex_board --board-id <uuid> --sources <manifest.json> --check
uv run python -m scripts.db.reindex_board --board-id <uuid> --sources <manifest.json>
```

Check mode writes nothing and never calls Gemini. The run preserves source IDs/keys,
pauses that board's knowledge base, and keeps a durable pending marker if interrupted.
Fix the failure and rerun the entire board; source files are never deleted or changed.
See the [Backend handover](docs/handovers/2026-12-12-ai-issue-6-backend.md) for the
manifest and shared lock/mutation contract. Other boards and card CRUD remain available.
The Backend must honor the same lock/marker contract before modifying KB sources.

Live smoke instructions and explicit opt-in are in [testing](docs/guides/testing.md).
Frozen legacy evaluation corpora retain their original fingerprints/checksums; they
must be regenerated and reviewed as Gemini datasets before a live Gemini benchmark.
Variant C is retained as an RRF top-k compatibility alias, not a cross-encoder benchmark.
