"""Contract tests exercise the adapter with only the external SDK substituted."""

import importlib
import importlib.util
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import pytest
from google import genai
from google.genai import errors, types

from src.documents.models import Chunk
from src.embedding.exceptions import InferenceError, VectorValidationError


class Clock:
    def __init__(self):
        self.now = 0.0
        self.delays = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.delays.append(seconds)
        self.now += seconds


def response(*vectors):
    return SimpleNamespace(
        embeddings=[SimpleNamespace(values=vector) for vector in vectors]
    )


class Client:
    def __init__(self, outcomes=()):
        self.models = self
        self.aio = self
        self.outcomes = iter(outcomes)
        self.calls = []
        self.closed = False

    async def embed_content(self, **kwargs):
        self.calls.append(kwargs)
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        if callable(outcome):
            return outcome()
        return outcome

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        self.close()


def adapter(client, clock=None):
    # A missing module is reported as an explicit missing-feature assertion.
    assert importlib.util.find_spec("src.embedding.gemini") is not None
    module = importlib.import_module("src.embedding.gemini")
    clock = clock or Clock()
    return module.GeminiEmbedder(
        client_factory=lambda: client, clock=clock, sleep=clock.sleep
    )


def test_document_vectors_are_normalized_batched_and_ordered():
    client = Client(
        [
            response([3.0, 4.0] + [0.0] * 1022, [0.0, 5.0] + [0.0] * 1022),
            response([5.0] + [0.0] * 1023),
        ]
    )
    model = adapter(client)
    vectors = model.embed_texts(["Một", "Hai", "Three"], batch_size=2)
    assert len(vectors) == 3
    assert vectors[0][:2] == pytest.approx([0.6, 0.8])
    assert vectors[1][1] == 1.0
    assert vectors[2][0] == 1.0
    assert all(len(v) == 1024 and math.isclose(math.hypot(*v), 1) for v in vectors)
    assert [call["contents"] for call in client.calls] == [["Một", "Hai"], ["Three"]]
    for call in client.calls:
        assert call["model"] == "gemini-embedding-001"
        assert call["config"].task_type == "RETRIEVAL_DOCUMENT"
        assert call["config"].output_dimensionality == 1024
        assert call["config"].http_options.retry_options.attempts == 1
        assert 0 < call["config"].http_options.timeout <= 15000


def test_query_uses_query_task_and_document_chunks_keep_identity():
    client = Client([response([2.0] * 1024), response([3.0] * 1024)])
    model = adapter(client)
    assert len(model.embed_query("Công việc nào?")) == 1024
    chunk = Chunk(0, "Nội dung", 3, start_offset=0, end_offset=8)
    embedded = model.embed_chunks([chunk])
    assert embedded[0].chunk is chunk
    assert client.calls[0]["config"].task_type == "RETRIEVAL_QUERY"
    assert client.calls[1]["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert model.model_name == "gemini-embedding-001"
    assert model.revision == "gemini-embedding-001:retrieval-v1"
    assert model.dimension == 1024


def test_dense_query_entrypoint_uses_query_profile():
    from src.retrieval.dense import embed_query

    client = Client([response([1.0] * 1024)])
    vector, fingerprint = embed_query("Công việc nào?", adapter(client))
    assert len(vector) == 1024
    assert fingerprint.model_id == "gemini-embedding-001"
    assert client.calls[0]["config"].task_type == "RETRIEVAL_QUERY"


def test_app_shutdown_closes_initialized_gemini_client(monkeypatch):
    from fastapi.testclient import TestClient

    from src.embedding import runtime
    from src.main import create_app

    client = Client()
    model = adapter(client)
    monkeypatch.setattr("src.embedding.gemini.GeminiEmbedder", lambda: model)
    monkeypatch.delenv("AI_WARMUP_MODELS", raising=False)
    runtime._cached_embedder.cache_clear()
    try:
        with TestClient(create_app()):
            assert runtime.get_default_embedder() is model
            assert not client.closed
        with pytest.raises(InferenceError, match="closed"):
            model.embed_query("hello")
        assert client.calls == []
        assert runtime._cached_embedder.cache_info().currsize == 0
    finally:
        runtime.close_default_embedder()


@pytest.mark.parametrize("status", [429, 500, 503, 599])
def test_retryable_http_failures_recover_with_same_model(status):
    clock = Clock()
    failure = errors.APIError(status, {"error": {"message": "temporary"}})
    client = Client([failure, failure, response([1.0] * 1024)])
    vectors = adapter(client, clock).embed_texts(["hello"])
    assert len(vectors) == 1
    assert clock.delays == [1.0, 2.0]
    assert len(client.calls) == 3
    assert {call["model"] for call in client.calls} == {"gemini-embedding-001"}


def test_retry_exhaustion_does_not_make_a_fourth_call():
    failure = errors.APIError(503, {"error": {"message": "temporary"}})
    client = Client([failure] * 4)
    with pytest.raises(InferenceError):
        adapter(client).embed_texts(["hello"])
    assert len(client.calls) == 3


@pytest.mark.parametrize(
    "failure",
    [
        errors.APIError(400, {"error": {"message": "bad input"}}),
        errors.APIError(401, {"error": {"message": "bad key"}}),
        httpx.ReadTimeout("timeout"),
        httpx.ConnectError("offline"),
    ],
)
def test_nonretryable_failure_is_reported_without_resending(failure):
    client = Client([failure])
    with pytest.raises(InferenceError):
        adapter(client).embed_texts(["hello"])
    assert len(client.calls) == 1


def test_deadline_reduces_final_request_timeout_and_rejects_late_success():
    clock = Clock()

    def slow_failure():
        clock.now += 23.0
        raise errors.APIError(503, {"error": {"message": "temporary"}})

    def late_success():
        clock.now += 2.0  # SDK/transport returned after the remaining deadline.
        return response([1.0] * 1024)

    client = Client([slow_failure, slow_failure, late_success])
    with pytest.raises(InferenceError):
        adapter(client, clock).embed_texts(["hello"])
    assert len(client.calls) == 3
    assert client.calls[-1]["config"].http_options.timeout <= 1000
    assert clock.delays == [1.0, 2.0]


@pytest.mark.parametrize(
    "vectors",
    [
        [],
        [[1.0] * 1024, [1.0] * 1024],
        [[1.0] * 1023],
        [[0.0] * 1024],
        [[float("nan")] * 1024],
        [[float("inf")] * 1024],
    ],
)
def test_invalid_vector_payload_is_never_returned_or_retried(vectors):
    client = Client([response(*vectors)])
    with pytest.raises(VectorValidationError):
        adapter(client).embed_texts(["hello"])
    assert len(client.calls) == 1


def test_empty_inputs_make_no_api_call_and_invalid_text_is_rejected():
    client = Client()
    model = adapter(client)
    assert model.embed_texts([]) == []
    assert model.embed_chunks([]) == []
    with pytest.raises(ValueError):
        model.embed_query("  ")
    with pytest.raises(ValueError):
        model.embed_texts(["valid", ""])
    with pytest.raises(ValueError):
        model.embed_texts(["hello"], batch_size=0)
    assert client.calls == []


def test_request_closes_sdk_context_and_closed_adapter_refuses_new_requests():
    client = Client([response([1.0] * 1024)])
    model = adapter(client)
    model.embed_query("hello")
    assert client.closed
    model.close()
    with pytest.raises(InferenceError, match="closed"):
        model.embed_query("hello")
    assert len(client.calls) == 1


def test_real_sdk_does_not_multiply_adapter_retries():
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(503, json={"error": {"code": 503, "message": "busy"}})

    def factory():
        return genai.Client(
            api_key="test-only",
            http_options=types.HttpOptions(
                httpx_async_client=httpx.AsyncClient(
                    transport=httpx.MockTransport(handle)
                )
            ),
        )

    module = importlib.import_module("src.embedding.gemini")
    clock = Clock()
    model = module.GeminiEmbedder(
        client_factory=factory, clock=clock, sleep=clock.sleep
    )
    with pytest.raises(InferenceError):
        model.embed_texts(["hello"])
    assert len(requests) == 3


def test_real_sdk_serializes_query_contract_and_parses_success():
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200, json={"embeddings": [{"values": [3.0, 4.0] + [0.0] * 1022}]}
        )

    def factory():
        return genai.Client(
            api_key="test-only",
            http_options=types.HttpOptions(
                httpx_async_client=httpx.AsyncClient(
                    transport=httpx.MockTransport(handle)
                )
            ),
        )

    module = importlib.import_module("src.embedding.gemini")
    vector = module.GeminiEmbedder(client_factory=factory).embed_query("hello")
    assert vector[:2] == pytest.approx([0.6, 0.8])
    assert requests[0]["requests"][0]["taskType"] == "RETRIEVAL_QUERY"
    assert requests[0]["requests"][0]["outputDimensionality"] == 1024


def test_default_runtime_shares_then_closes_and_recreates_client(monkeypatch):
    from src.embedding import runtime

    assert hasattr(runtime, "close_default_embedder")
    module = importlib.import_module("src.embedding.gemini")
    clients = [Client(), Client()]
    instances = iter(clients)
    monkeypatch.setattr(module, "GeminiEmbedder", lambda: next(instances))
    runtime._cached_embedder.cache_clear()
    try:
        first = runtime.get_default_embedder()
        assert runtime.get_default_embedder() is first
        runtime.close_default_embedder()
        assert clients[0].closed
        assert runtime.get_default_embedder() is clients[1]
    finally:
        runtime.close_default_embedder()


def test_health_lifespan_needs_no_gemini_key_or_client(monkeypatch):
    from fastapi.testclient import TestClient

    from src.main import create_app

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("AI_WARMUP_MODELS", raising=False)

    def forbidden(*args, **kwargs):
        pytest.fail("Health must not initialize a Gemini client")

    monkeypatch.setattr(genai, "Client", forbidden)
    with TestClient(create_app()) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_total_timeout_cancels_a_response_that_keeps_sending_bytes(monkeypatch):
    """An inactivity timeout must not let periodic bytes defeat the total budget."""
    module = importlib.import_module("src.embedding.gemini")
    monkeypatch.setattr(module, "GEMINI_REQUEST_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(module, "GEMINI_BATCH_DEADLINE_SECONDS", 0.12)
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(self.path)
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            try:
                for _ in range(6):
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    time.sleep(0.03)
                self.wfile.write(
                    json.dumps({"embeddings": [{"values": [1.0] * 1024}]}).encode()
                )
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:

        def factory():
            return genai.Client(
                api_key="test-only",
                http_options=types.HttpOptions(
                    base_url=f"http://127.0.0.1:{server.server_port}"
                ),
            )

        model = module.GeminiEmbedder(client_factory=factory)
        started = time.monotonic()
        with pytest.raises(InferenceError):
            model.embed_query("hello")
        elapsed = time.monotonic() - started
        assert len(calls) == 1
        assert elapsed < 0.15, f"request blocked for {elapsed:.3f}s"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
