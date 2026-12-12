"""Live provider smoke, explicitly opt-in even when a key is configured."""

import math
import os

import pytest

from src.embedding.gemini import GeminiEmbedder

pytestmark = pytest.mark.cloud


def test_real_gemini_document_and_query_vectors():
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        pytest.skip("GEMINI_API_KEY is required for live embedding smoke")
    embedder = GeminiEmbedder()
    try:
        documents = embedder.embed_texts(
            [
                "Nexora uses Apache Tika to extract PDF and DOCX documents.",
                "The cafeteria serves coffee and sandwiches.",
            ]
        )
        query = embedder.embed_query("Which parser extracts PDF and DOCX files?")
        assert embedder.model_name == "gemini-embedding-001"
        for vector in [*documents, query]:
            assert len(vector) == 1024
            assert all(math.isfinite(x) for x in vector)
            assert math.hypot(*vector) == pytest.approx(1, abs=1e-4)
        similarities = [
            sum(x * y for x, y in zip(query, doc, strict=True)) for doc in documents
        ]
        assert similarities[0] > similarities[1]
    finally:
        embedder.close()
