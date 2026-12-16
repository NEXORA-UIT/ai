"""Opt-in full Gemini/Tika/reindex smoke on actual Backend Prisma schema."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from src.embedding.gemini import GeminiEmbedder
from src.ingestion.reindex import reindex_board
from src.retrieval import search_documents
from tests.ingestion.fixtures import create_sample_docx, create_sample_multipage_pdf
from tests.persistence.test_board_index_prisma import (
    prisma_index_database as prisma_index_database,
)

pytestmark = [pytest.mark.cloud, pytest.mark.integration, pytest.mark.database]


def test_real_gemini_tika_board_reindex(prisma_index_database, tmp_path):
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        pytest.skip("GEMINI_API_KEY is required for live reindex smoke")
    storage, board, other, _, seed = prisma_index_database
    entries = []
    for name, create in [
        ("guide.docx", create_sample_docx),
        ("architecture.pdf", create_sample_multipage_pdf),
    ]:
        path = create(tmp_path / name)
        doc_id, _ = seed(metadata={"model_id": "BAAI/bge-m3"})
        with storage.get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE documents SET file_name=%s, storage_key=%s,
                    file_size=%s, checksum=%s, mime_type=%s WHERE id=%s
            """,
                (
                    name,
                    f"attachment://cloud-smoke/{doc_id}",
                    path.stat().st_size,
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    "application/pdf"
                    if name.endswith("pdf")
                    else (
                        "application/vnd.openxmlformats-officedocument."
                        "wordprocessingml.document"
                    ),
                    doc_id,
                ),
            )
        entries.append({"document_id": doc_id, "path": str(path)})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"documents": entries}), encoding="utf-8")
    embedder = GeminiEmbedder()
    try:
        result = reindex_board(board, manifest, storage=storage, embedder=embedder)
        assert result.succeeded == 2 and result.failed_document_id is None
        for question, expected_name, expected_content in [
            ("Apache Tika", "guide.docx", "Trích xuất bằng Apache Tika"),
            (
                "Kien truc AI Ingestion pipeline",
                "architecture.pdf",
                "Kien truc AI Ingestion pipeline",
            ),
        ]:
            hits = search_documents(
                question, board, top_k=2, storage=storage, embedder=embedder
            ).chunks
            assert any(
                hit.file_name == expected_name and expected_content in hit.content
                for hit in hits
            )
            assert {hit.document_id for hit in hits} <= {
                e["document_id"] for e in entries
            }
        assert (
            search_documents(
                "Apache Tika", other, storage=storage, embedder=embedder
            ).chunks
            == ()
        )
        for entry in entries:
            assert Path(entry["path"]).is_file()
    finally:
        embedder.close()
