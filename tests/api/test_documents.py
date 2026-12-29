"""HTTP contract tests for synchronous document ingestion."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

import src.api.documents as documents_api
from src.main import create_app

_API_KEY = "test-service-key"
_BOARD_ID = UUID("11111111-1111-4111-8111-111111111111")
_UPLOADER_ID = UUID("22222222-2222-4222-8222-222222222222")


@pytest.fixture
def api_client(monkeypatch: pytest.MonkeyPatch, tmp_path) -> TestClient:
    monkeypatch.setenv("AI_SERVICE_API_KEY", _API_KEY)
    monkeypatch.setenv("AI_UPLOAD_DIRECTORY", str(tmp_path / "uploads"))
    return TestClient(create_app())


def _upload(client: TestClient, filename: str, content: bytes):
    return client.post(
        "/v1/documents",
        headers={"Authorization": f"Bearer {_API_KEY}"},
        data={"board_id": str(_BOARD_ID), "uploaded_by": str(_UPLOADER_ID)},
        files={"file": (filename, content, "text/plain")},
    )


def test_upload_persists_file_and_returns_public_ingestion_summary(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    observed: dict[str, object] = {}

    def ingest_file_to_storage(**kwargs):
        observed.update(kwargs)
        observed["bytes"] = kwargs["file_path"].path.read_bytes()
        return str(kwargs["document_id"]), SimpleNamespace(
            total_chunks=3, total_tokens=128
        )

    monkeypatch.setattr(documents_api, "ingest_file_to_storage", ingest_file_to_storage)

    response = _upload(api_client, "../../board-policy.txt", b"BOARD_SCOPED_CONTENT")

    assert response.status_code == 201, response.text
    assert response.json() == {
        "document_id": str(observed["document_id"]),
        "status": "READY",
        "chunk_count": 3,
        "total_tokens": 128,
        "processing_generation": None,
    }
    staged = observed["file_path"]
    assert staged.mime_type == "text/plain"
    assert staged.size_bytes == len(b"BOARD_SCOPED_CONTENT")
    stored_path = staged.path
    assert stored_path == (
        tmp_path / "uploads" / str(observed["document_id"]) / "board-policy.txt"
    )
    assert observed["bytes"] == b"BOARD_SCOPED_CONTENT"
    assert not stored_path.exists()
    assert observed["board_id"] == _BOARD_ID
    assert observed["uploaded_by"] == _UPLOADER_ID
    assert observed["document_id"] == UUID(str(observed["document_id"]))
    assert str(stored_path) not in response.text
    assert "storage_key" not in response.text


def test_upload_requires_service_key(api_client: TestClient) -> None:
    response = api_client.post(
        "/v1/documents",
        data={"board_id": str(_BOARD_ID), "uploaded_by": str(_UPLOADER_ID)},
        files={"file": ("policy.txt", b"content", "text/plain")},
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    ("filename", "content", "status_code"),
    [
        ("empty.txt", b"", 422),
        ("notes.exe", b"binary", 415),
        ("misnamed.pdf", b"not a pdf", 415),
    ],
)
def test_upload_rejects_invalid_files_before_ingestion(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    filename: str,
    content: bytes,
    status_code: int,
) -> None:
    def must_not_ingest(**kwargs):
        raise AssertionError("invalid file reached ingestion pipeline")

    monkeypatch.setattr(documents_api, "ingest_file_to_storage", must_not_ingest)

    response = _upload(api_client, filename, content)

    assert response.status_code == status_code
    assert list((tmp_path / "uploads").iterdir()) == []


def test_upload_rejects_file_above_configured_limit(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(documents_api, "MAX_UPLOAD_SIZE_BYTES", 4)

    response = _upload(api_client, "large.txt", b"12345")

    assert response.status_code == 413
    assert response.json() == {"detail": "Uploaded file exceeds the size limit"}


def test_upload_rejects_invalid_scope_uuids(api_client: TestClient) -> None:
    response = api_client.post(
        "/v1/documents",
        headers={"Authorization": f"Bearer {_API_KEY}"},
        data={"board_id": "not-a-uuid", "uploaded_by": str(_UPLOADER_ID)},
        files={"file": ("policy.txt", b"content", "text/plain")},
    )

    assert response.status_code == 422


def test_upload_failure_does_not_return_exception_or_filesystem_details(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_path = r"D:\private\secret.pdf"

    def fail_ingestion(**kwargs):
        raise RuntimeError(f"failed at {secret_path} with secret token=abc123")

    monkeypatch.setattr(documents_api, "ingest_file_to_storage", fail_ingestion)

    response = _upload(api_client, "policy.txt", b"content")

    assert response.status_code == 500
    assert response.json() == {"detail": "Document ingestion failed"}
    assert secret_path not in response.text
    assert "abc123" not in response.text


def test_swagger_documents_multipart_upload_and_bearer_auth(
    api_client: TestClient,
) -> None:
    docs = api_client.get("/docs")
    schema = api_client.get("/openapi.json").json()
    operation = schema["paths"]["/v1/documents"]["post"]

    assert docs.status_code == 200
    assert operation["requestBody"]["content"].get("multipart/form-data")
    assert operation["security"] == [{"AIServiceBearer": []}]
    assert schema["components"]["schemas"]["DocumentUploadResponse"]
    assert "/v1/documents/{document_id}/chunks" in schema["paths"]
    assert "delete" in schema["paths"]["/v1/documents/{document_id}"]


def test_backend_owned_upload_forwards_generation_and_cleans_temp_file(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    doc_id = UUID("55555555-5555-4555-8555-555555555555")
    gen_id = UUID("66666666-6666-4666-8666-666666666666")
    observed: dict[str, object] = {}

    def ingest_file_to_storage(**kwargs):
        observed.update(kwargs)
        assert kwargs["file_path"].path.exists()
        return str(doc_id), SimpleNamespace(total_chunks=4, total_tokens=200)

    monkeypatch.setattr(documents_api, "ingest_file_to_storage", ingest_file_to_storage)

    response = api_client.post(
        "/v1/documents",
        headers={"Authorization": f"Bearer {_API_KEY}"},
        data={
            "board_id": str(_BOARD_ID),
            "uploaded_by": str(_UPLOADER_ID),
            "document_id": str(doc_id),
            "processing_generation": str(gen_id),
            "storage_key": "boards/111/doc.md",
            "reclaim": "true",
        },
        files={"file": ("doc.md", b"# Heading\nVietnamese", "text/markdown")},
    )

    assert response.status_code == 201, response.text
    assert response.json() == {
        "document_id": str(doc_id),
        "status": "READY",
        "chunk_count": 4,
        "total_tokens": 200,
        "processing_generation": str(gen_id),
    }
    assert observed["document_id"] == doc_id
    assert observed["processing_generation"] == gen_id
    assert observed["storage_key"] == "boards/111/doc.md"
    assert observed["reclaim"] is True
    assert list((tmp_path / "uploads").iterdir()) == []


def test_backend_owned_upload_cleans_temp_file_even_on_limit_error(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from src.ingestion.exceptions import PageLimitExceededError

    def fail_page_limit(**_kwargs):
        raise PageLimitExceededError("Document has 51 pages")

    monkeypatch.setattr(documents_api, "ingest_file_to_storage", fail_page_limit)

    response = api_client.post(
        "/v1/documents",
        headers={"Authorization": f"Bearer {_API_KEY}"},
        data={
            "board_id": str(_BOARD_ID),
            "uploaded_by": str(_UPLOADER_ID),
            "document_id": "55555555-5555-4555-8555-555555555555",
            "storage_key": "boards/111/big.pdf",
        },
        files={"file": ("big.pdf", b"%PDF-1.7\n%sample", "application/pdf")},
    )

    assert response.status_code == 422
    assert list((tmp_path / "uploads").iterdir()) == []


def test_upload_maps_deleted_mismatch_and_ownership_conflicts(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.persistence.errors import (
        BoardMismatchError,
        DocumentDeletedError,
        ProcessingOwnershipLostError,
    )

    for exc, expected_code in (
        (DocumentDeletedError("deleted"), 404),
        (BoardMismatchError("wrong board"), 404),
        (ProcessingOwnershipLostError("stale generation"), 409),
    ):
        monkeypatch.setattr(
            documents_api,
            "ingest_file_to_storage",
            lambda _exc=exc, **_kw: (_ for _ in ()).throw(_exc),
        )
        res = _upload(api_client, "policy.txt", b"hello")
        assert res.status_code == expected_code


def test_list_preview_chunks_and_delete_document_endpoints(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.persistence.document_storage import ChunkPreviewRecord, DocumentRecord

    doc_id = UUID("55555555-5555-4555-8555-555555555555")
    gen_id = UUID("66666666-6666-4666-8666-666666666666")
    record = DocumentRecord(
        id=str(doc_id),
        board_id=str(_BOARD_ID),
        uploaded_by=str(_UPLOADER_ID),
        file_name="srs.md",
        storage_key="private://r2-key",
        mime_type="text/markdown",
        file_size=512,
        checksum="sha256",
        status="FAILED",
        processing_token="secret-token",
        processing_generation=str(gen_id),
        chunk_count=0,
        metadata={"error_message": "Page limit exceeded"},
    )

    class FakeStorage:
        def list_documents_by_board(self, board_id, *, status=None):
            assert board_id == _BOARD_ID
            return [record]

        def list_document_chunks(self, document_id, board_id, *, limit=50, offset=0):
            if document_id != doc_id or board_id != _BOARD_ID:
                return None
            return (
                record,
                2,
                [ChunkPreviewRecord("chunk-1", 0, "Chunk body", 1, 0, 10)],
            )

        def soft_delete_document(self, document_id, board_id):
            if document_id != doc_id or board_id != _BOARD_ID:
                return None
            return 2

    monkeypatch.setattr(documents_api, "DocumentStorage", FakeStorage)

    list_res = api_client.get(
        f"/v1/documents?board_id={_BOARD_ID}",
        headers={"Authorization": f"Bearer {_API_KEY}"},
    )
    assert list_res.status_code == 200
    body = list_res.json()
    assert len(body["documents"]) == 1
    assert body["documents"][0]["error_message"] == "Page limit exceeded"
    assert body["documents"][0]["processing_generation"] == str(gen_id)
    assert "private://r2-key" not in list_res.text
    assert "secret-token" not in list_res.text

    chunks_res = api_client.get(
        f"/v1/documents/{doc_id}/chunks?board_id={_BOARD_ID}&limit=10&offset=0",
        headers={"Authorization": f"Bearer {_API_KEY}"},
    )
    assert chunks_res.status_code == 200
    assert chunks_res.json()["total_chunks"] == 2
    assert chunks_res.json()["chunks"][0]["chunk_id"] == "chunk-1"

    other_board = "99999999-9999-4999-8999-999999999999"
    assert (
        api_client.get(
            f"/v1/documents/{doc_id}/chunks?board_id={other_board}",
            headers={"Authorization": f"Bearer {_API_KEY}"},
        ).status_code
        == 404
    )

    del_res = api_client.delete(
        f"/v1/documents/{doc_id}?board_id={_BOARD_ID}",
        headers={"Authorization": f"Bearer {_API_KEY}"},
    )
    assert del_res.status_code == 200
    assert del_res.json() == {
        "document_id": str(doc_id),
        "deleted": True,
        "chunks_deleted": 2,
    }


def test_concurrent_retry_or_duplicate_uses_isolated_staging_and_maps_409(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import threading

    from src.persistence.errors import DocumentProcessingConflictError

    doc_id = UUID("55555555-5555-4555-8555-555555555555")
    gen_1 = UUID("66666666-6666-4666-8666-666666666666")
    gen_2 = UUID("77777777-7777-4777-8777-777777777777")
    first_entered = threading.Event()
    release_first = threading.Event()
    staged_paths: list[str] = []

    def ingest_file_to_storage(**kwargs):
        staged_path = kwargs["file_path"].path
        staged_paths.append(str(staged_path))
        assert staged_path.exists()
        if kwargs.get("processing_generation") == gen_1:
            first_entered.set()
            assert release_first.wait(timeout=5)
            return str(doc_id), SimpleNamespace(total_chunks=2, total_tokens=40)
        raise DocumentProcessingConflictError("stale or duplicate generation")

    monkeypatch.setattr(documents_api, "ingest_file_to_storage", ingest_file_to_storage)

    results: list[tuple[int, dict[str, object]]] = []

    def run_first() -> None:
        res = api_client.post(
            "/v1/documents",
            headers={"Authorization": f"Bearer {_API_KEY}"},
            data={
                "board_id": str(_BOARD_ID),
                "uploaded_by": str(_UPLOADER_ID),
                "document_id": str(doc_id),
                "processing_generation": str(gen_1),
                "storage_key": "boards/111/doc.txt",
            },
            files={"file": ("doc.txt", b"first attempt", "text/plain")},
        )
        results.append((res.status_code, res.json()))

    worker = threading.Thread(target=run_first)
    worker.start()
    try:
        assert first_entered.wait(timeout=5)
        second = api_client.post(
            "/v1/documents",
            headers={"Authorization": f"Bearer {_API_KEY}"},
            data={
                "board_id": str(_BOARD_ID),
                "uploaded_by": str(_UPLOADER_ID),
                "document_id": str(doc_id),
                "processing_generation": str(gen_2),
                "storage_key": "boards/111/doc.txt",
                "reclaim": "true",
            },
            files={"file": ("doc.txt", b"second attempt", "text/plain")},
        )
        assert second.status_code == 409, second.text
    finally:
        release_first.set()
        worker.join(timeout=5)

    assert len(results) == 1
    assert results[0][0] == 201
    assert len(staged_paths) == 2
    assert staged_paths[0] != staged_paths[1]
    assert list((tmp_path / "uploads").iterdir()) == []


def test_cleanup_staged_dir_never_deletes_concurrent_sibling_via_rmtree_race(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from pathlib import Path

    upload_root = tmp_path / "uploads"
    doc_dir = upload_root / "55555555-5555-4555-8555-555555555555"
    attempt_a = doc_dir / "attempt-a"
    attempt_a.mkdir(parents=True)
    file_a = attempt_a / "doc.txt"
    file_a.write_bytes(b"attempt-a")

    concurrent_file = doc_dir / "attempt-b" / "doc.txt"
    created = False

    def spawn_attempt_b() -> None:
        nonlocal created
        if not created:
            concurrent_file.parent.mkdir(parents=True, exist_ok=True)
            concurrent_file.write_bytes(b"attempt-b")
            created = True

    orig_iterdir = Path.iterdir
    orig_rmdir = Path.rmdir

    def raced_iterdir(self: Path):
        entries = list(orig_iterdir(self))
        if self == doc_dir and not entries:
            # Simulate concurrent upload B creating its subdir right after empty check.
            spawn_attempt_b()
        return iter(entries)

    def raced_rmdir(self: Path) -> None:
        orig_rmdir(self)
        if self == attempt_a:
            # Also simulate upload B arriving immediately before doc_dir.rmdir().
            spawn_attempt_b()

    monkeypatch.setattr(Path, "iterdir", raced_iterdir)
    monkeypatch.setattr(Path, "rmdir", raced_rmdir)

    documents_api._cleanup_staged_dir(file_a, upload_root)

    assert not file_a.exists()
    assert not attempt_a.exists()
    assert concurrent_file.exists()
    assert concurrent_file.read_bytes() == b"attempt-b"


def test_concurrent_upload_does_not_fail_when_sibling_cleans_up_during_mkdir(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from pathlib import Path

    doc_id = UUID("55555555-5555-4555-8555-555555555555")
    gen_1 = UUID("66666666-6666-4666-8666-666666666666")
    gen_2 = UUID("77777777-7777-4777-8777-777777777777")
    upload_root = tmp_path / "uploads"

    # Seed an active attempt-a directory directly under upload_root.
    attempt_a_file = upload_root / f"{doc_id}-attempt-a" / "doc.txt"
    attempt_a_file.parent.mkdir(parents=True)
    attempt_a_file.write_bytes(b"first")

    monkeypatch.setattr(
        documents_api,
        "ingest_file_to_storage",
        lambda **kw: (str(doc_id), SimpleNamespace(total_chunks=1, total_tokens=10)),
    )

    orig_mkdir = Path.mkdir
    cleaned = False

    def raced_mkdir(self: Path, mode=0o777, parents=False, exist_ok=False):
        nonlocal cleaned
        # Trigger when B creates its own flat staging dir right under upload_root.
        if (
            not cleaned
            and not exist_ok
            and self.parent == upload_root
            and self.name.startswith(f"{doc_id}-")
        ):
            cleaned = True
            documents_api._cleanup_staged_dir(attempt_a_file, upload_root)
        return orig_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)

    monkeypatch.setattr(Path, "mkdir", raced_mkdir)

    res = api_client.post(
        "/v1/documents",
        headers={"Authorization": f"Bearer {_API_KEY}"},
        data={
            "board_id": str(_BOARD_ID),
            "uploaded_by": str(_UPLOADER_ID),
            "document_id": str(doc_id),
            "processing_generation": str(gen_2),
            "storage_key": "boards/111/doc.txt",
        },
        files={"file": ("doc.txt", b"second", "text/plain")},
    )

    assert res.status_code == 201, res.text
    assert res.json()["processing_generation"] == str(gen_2)
    assert gen_1 != gen_2
    assert list(upload_root.iterdir()) == []
