# Nexora RAG Architecture

FastAPI is an internal service behind Express. Express authenticates users,
authorizes Board access, owns original file storage and Prisma migrations.
AI uses the same PostgreSQL17/pgvector database and performs synchronous
extraction, chunking, embedding and retrieval. AI #6 does not add a background
worker or implement the Backend KB lifecycle proxy.

## Ingestion

PDF/DOCX bytes go through Apache Tika; TXT/MD are decoded as strict UTF-8.
The cleaner preserves Unicode and verified page/character offsets. cl100k_base
counts content tokens (512 target,64 overlap). Gemini document embeddings use
`gemini-embedding-001`, RETRIEVAL_DOCUMENT,1024 dimensions and L2 normalization.
No torch/Hugging Face weights, local tokenizer model, or cross-encoder is used.
Only429/5xx are retried with bounded backoff; there is no embedding-model fallback.

Claim/token ownership and final chunk replacement use short transactions; no
transaction stays open during Tika/cloud calls. The final transaction checks the
processing token, replaces chunks and metadata, updates chunk_count, and sets
READY. Original source identity is preserved when reindexing an existing record.

## Retrieval

Express supplies an authorized Board ID. Gemini queries use RETRIEVAL_QUERY
with the same model/dimension. Dense cosine and BM25 use the same eligibility:
Board, READY, deleted_at IS NULL, full provider/model/task/tokenizer/chunk fingerprint.
RRF (k60) fuses at most20 candidates; deterministic top-k is at most5. Legacy
`rerank_score` is an alias of RRF score; no cross-encoder is called. Legacy
injected reranker arguments remain accepted and ignored for caller compatibility.

Generation/agent provider migration is a separate issue. Existing answer clients
consume grounded source records and verified citation IDs; #6 does not silently
switch the chat provider.

## Board maintenance

`scripts.db.reindex_board` requires a complete manifest of original local exports
for one board. `--check` is read-only and does not call Gemini. Execution holds a
session advisory exclusive lock, smoke-checks the model, marks all documents
pending, ingests sequentially, then marks all complete in one transaction only
after READY/fingerprint/count verification. A failed run remains pending after
lock release or process restart; rerun explicitly. Source files are never removed.

Normal KB operations hold a shared lock and check durable markers. While paused,
the API returns503/KB_REINDEXING; legacy READY embeddings return503/KB_REINDEX_REQUIRED.
Other boards and card APIs remain available. Backend mutations must honor the
same connection/lock/marker contract before modifying source files or records.

## Runtime and validation

Compose starts AI and Tika only; configure an existing Prisma-migrated shared DB.
Import/health does not create a Gemini client or require a key; optional paid
warmup is off by default. The default suite never enables cloud just because a
key exists. Live smoke requires RUN_CLOUD_TESTS=1 and uses generated sample files
with an isolated Prisma-migrated DB. Frozen legacy evaluation corpora retain their
fingerprints/checksums; Gemini benchmark corpora require a new reviewed freeze.
Variant C is now an RRF top-k compatibility alias.

See [testing](../guides/testing.md), [embedding](../guides/ingestion/embedding.md),
[approved spec](../superpowers/specs/2026-12-12-ai-issue-6-gemini-embedding-design.md)
and [Backend handover](../handovers/2026-12-12-ai-issue-6-backend.md).
