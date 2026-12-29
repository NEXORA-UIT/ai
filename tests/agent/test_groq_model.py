"""Groq wire contracts exercised through the runner and fake retrieval."""

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event, local

import httpx
import pytest

from src.agent.groq_model import GroqResponsesModel, ProviderError
from src.agent.runner import Limits, Message, RequestContext, run
from src.agent.tools import TOOL_NAME, EvidenceChunk, tool_schema

BOARD = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
CONTEXT = RequestContext("responses-test", BOARD)
CHUNK = EvidenceChunk(
    BOARD, "synthetic-doc", "synthetic-chunk", "Release is December 1."
)
ANSWER = "Release is December 1. [S1]"
REASONING = {
    "id": "rs_1",
    "type": "reasoning",
    "status": "completed",
    "content": [{"type": "reasoning_text", "text": "private-reasoning"}],
    "summary": [],
}


def function_call(call_id="call_1", query="release date", **changes):
    return {
        "id": "fc_" + call_id,
        "type": "function_call",
        "status": "completed",
        "call_id": call_id,
        "name": TOOL_NAME,
        "arguments": json.dumps({"query": query}),
        **changes,
    }


def final_message(text=ANSWER):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def completed(*items, **changes):
    return {"status": "completed", "output": list(items), "error": None, **changes}


class FakeRetriever:
    def __init__(self, *results):
        self.results = list(results) or [(CHUNK,)]
        self.calls = []

    def search(self, query, *, board_id, top_k):
        self.calls.append((query, board_id, top_k))
        assert self.results, "Unexpected retrieval"
        return self.results.pop(0)


class Wire:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        assert self.responses, "Unexpected provider request"
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if isinstance(response, httpx.Response):
            return response
        return httpx.Response(200, json=response)

    def model(self):
        return GroqResponsesModel(
            model="configured-model",
            api_key="test-secret",
            timeout_seconds=7,
            transport=httpx.MockTransport(self),
        )


def execute(wire, retriever=None, **kwargs):
    with wire.model() as model:
        return run(
            "When is release?",
            CONTEXT,
            model=model,
            retriever=retriever or FakeRetriever(),
            **kwargs,
        )


def assert_stopped(result, status):
    assert result.status == status
    assert result.answer is None
    assert result.citations == ()


def test_runner_round_trip_checks_both_provider_payloads_and_citations(caplog):
    caplog.set_level(logging.DEBUG)
    call = function_call(call_id="provider-call-123")
    wire = Wire(completed(REASONING, call), completed(final_message()))
    retriever = FakeRetriever()
    result = execute(wire, retriever)

    assert result.status == "answered"
    assert result.answer == ANSWER
    assert len(result.citations) == 1
    citation = result.citations[0]
    assert (citation.label, citation.document_id, citation.chunk_id) == (
        "[S1]",
        CHUNK.document_id,
        CHUNK.chunk_id,
    )
    assert citation.page_number is None
    assert retriever.calls == [("release date", BOARD, 5)]
    assert len(wire.requests) == 2
    first, second = [json.loads(request.content) for request in wire.requests]
    assert first["model"] == "configured-model"
    assert first["tools"] == [
        {**tool_schema(2000), "type": "function", "strict": False}
    ]
    assert set(first["tools"][0]["parameters"]["properties"]) == {"query"}
    assert "parallel_tool_calls" not in first
    assert first["tool_choice"] == "auto"
    assert "store" not in first
    assert "include" not in first
    assert [item["role"] for item in first["input"]] == ["system", "user"]
    assert first["input"][1]["content"] == "When is release?"
    assert second["input"][:-1] == first["input"] + [REASONING, call]
    output = second["input"][-1]
    assert output["type"] == "function_call_output"
    assert output["call_id"] == "provider-call-123"
    assert json.loads(output["output"]) == {
        "chunks": [
            {
                "label": "[S1]",
                "content": CHUNK.content,
                "document_id": CHUNK.document_id,
                "chunk_id": CHUNK.chunk_id,
                "page_number": None,
            }
        ]
    }
    for request in wire.requests:
        assert str(request.url) == "https://api.groq.com/openai/v1/responses"
        assert request.headers["authorization"] == "Bearer test-secret"
        assert all(value == 7 for value in request.extensions["timeout"].values())
    assert "test-secret" not in caplog.text
    assert CHUNK.content not in caplog.text
    assert "private-reasoning" not in caplog.text
    assert ANSWER not in caplog.text


@pytest.mark.parametrize("full", [False, True])
def test_empty_tool_result_replays_call_id_and_original_source(full):
    wire = Wire(
        completed(function_call()),
        completed(function_call("call_2", "another topic")),
        completed(final_message()),
    )
    second = (replace(CHUNK, chunk_id="unsent", content="New fact."),) if full else ()
    result = execute(wire, FakeRetriever((CHUNK,), second), limits=Limits(max_chunks=1))
    assert result.status == "answered"
    assert result.citations[0].chunk_id == CHUNK.chunk_id
    payload = json.loads(wire.requests[2].content)
    assert payload["input"][-1] == {
        "type": "function_call_output",
        "call_id": "call_2",
        "output": '{"chunks": []}',
    }
    assert "unsent" not in wire.requests[2].content.decode()


def test_argument_correction_replays_original_call_id():
    wire = Wire(
        completed(function_call(arguments="{}")),
        completed(function_call("corrected")),
        completed(final_message()),
    )
    assert execute(wire).status == "answered"
    error = json.loads(wire.requests[1].content)["input"][-1]
    assert error["call_id"] == "call_1"
    assert json.loads(error["output"]) == {"error": "invalid_arguments"}


def test_skipped_tool_correction_preserves_provider_assistant_message():
    draft = final_message("Unverified draft")
    wire = Wire(
        completed(draft), completed(function_call()), completed(final_message())
    )
    assert execute(wire).status == "answered"
    payload = json.loads(wire.requests[1].content)
    assert payload["input"][-2] == draft
    assert payload["input"][-1] == {
        "role": "user",
        "content": "Call the document search tool first.",
    }


@pytest.mark.parametrize(
    "text,status",
    [("[S1]", "invalid_citation"), ("INSUFFICIENT_EVIDENCE", "insufficient_evidence")],
)
def test_final_response_keeps_runner_citation_and_insufficient_evidence_guards(
    text, status
):
    wire = Wire(completed(function_call()), completed(final_message(text)))
    assert_stopped(execute(wire), status)


@pytest.mark.parametrize("status", ["incomplete", "in_progress", "queued", "cancelled"])
def test_incomplete_reply_never_dispatches_partial_tool_call(status):
    wire = Wire(completed(function_call(), status=status))
    retriever = FakeRetriever()
    assert_stopped(execute(wire, retriever), "model_incomplete")
    assert not retriever.calls
    assert len(wire.requests) == 1


def test_incomplete_final_reply_discards_partial_answer():
    wire = Wire(
        completed(function_call()),
        completed(final_message(), status="incomplete"),
    )
    assert_stopped(execute(wire), "model_incomplete")


@pytest.mark.parametrize(
    "response,status",
    [
        (httpx.ReadTimeout("private raw response"), "model_timeout"),
        (httpx.ConnectError("test-secret"), "model_error"),
        (httpx.Response(401, text="test-secret"), "model_error"),
        (httpx.Response(429, text="private raw response"), "model_error"),
        (httpx.Response(500, text="private raw response"), "model_error"),
        (httpx.Response(200, text="not json private raw response"), "model_error"),
        (completed(final_message(), status="failed"), "model_error"),
        (completed(final_message(), error={"message": "private"}), "model_error"),
        (completed(function_call(status="incomplete")), "model_incomplete"),
        (completed(function_call(status="failed")), "model_error"),
        (completed(function_call(call_id="")), "model_error"),
        (completed(function_call(arguments=None)), "model_error"),
        ({"output": []}, "model_error"),
        (completed(), "model_error"),
        ([], "model_error"),
        (completed({"type": "web_search_call"}), "model_error"),
        (completed({"type": "message", "role": "user", "content": []}), "model_error"),
        (
            completed(
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "refusal", "refusal": "private raw response"}],
                }
            ),
            "model_error",
        ),
    ],
)
def test_provider_failures_are_safe_and_never_retrieve(response, status, caplog):
    caplog.set_level(logging.DEBUG)
    wire = Wire(response)
    retriever = FakeRetriever()
    result = execute(wire, retriever)
    assert_stopped(result, status)
    assert not retriever.calls
    assert len(wire.requests) == 1
    for secret in ("test-secret", "private raw response"):
        assert secret not in repr(result)
        assert secret not in caplog.text


def test_provider_exception_does_not_include_response_or_exception_chain():
    wire = Wire(httpx.Response(401, text="private raw response"))
    with wire.model() as model, pytest.raises(ProviderError) as error:
        model.complete(
            (Message("system", "s"), Message("user", "q")), tool=tool_schema(20)
        )
    assert str(error.value) == "provider_http_error"
    assert error.value.__cause__ is None
    assert error.value.http_status == 401


@pytest.mark.parametrize("status", [400, 401, 402, 404, 429, 500])
def test_safe_diagnostics_survive_runner_failure_and_model_close(status, caplog):
    wire = Wire(httpx.Response(status, text="test-secret private raw response"))
    retriever = FakeRetriever()
    with wire.model() as model:
        result = run("When is release?", CONTEXT, model=model, retriever=retriever)
    assert_stopped(result, "model_error")
    assert model.last_error_code == "provider_http_error"
    assert model.last_http_status == status
    assert not retriever.calls
    assert "test-secret" not in caplog.text
    assert "private raw response" not in caplog.text


def test_safe_diagnostics_distinguish_invalid_response_from_http_failure():
    wire = Wire(httpx.Response(200, text="private raw response"))
    with wire.model() as model:
        result = run(
            "When is release?", CONTEXT, model=model, retriever=FakeRetriever()
        )
    assert_stopped(result, "model_error")
    assert model.last_error_code == "invalid_provider_response"
    assert model.last_http_status is None


def test_smoke_failure_reports_only_safe_diagnostics(monkeypatch):
    wire = Wire(httpx.Response(402, text="test-secret private raw response"))
    monkeypatch.setattr(GroqResponsesModel, "from_env", wire.model)
    with pytest.raises(AssertionError) as error:
        test_live_model_with_synthetic_document_and_fake_retriever()
    message = str(error.value)
    assert "provider=provider_http_error; http_status=402; tool_calls=0" in message
    assert "test-secret" not in message
    assert "private raw response" not in message


def test_smoke_success_prints_tool_call_count(monkeypatch, capsys):
    wire = Wire(completed(function_call()), completed(final_message()))
    monkeypatch.setattr(GroqResponsesModel, "from_env", wire.model)
    test_live_model_with_synthetic_document_and_fake_retriever()
    assert "status=answered; tool_calls=1; citations=1" in capsys.readouterr().out


def test_multiple_calls_with_repeated_query_hit_budget_guard():
    wire = Wire(completed(function_call(), function_call("call_2")))
    retriever = FakeRetriever()
    result = execute(wire, retriever)
    assert_stopped(result, "budget_exhausted")
    assert result.reason_code == "repeated_query"
    # Pre-check failure on call #2 must prevent call #1 from executing.
    assert len(retriever.calls) == 0


def test_new_run_does_not_reuse_previous_board_transcript():
    wire = Wire(
        completed(function_call()),
        completed(final_message()),
        completed(function_call()),
        completed(final_message()),
    )
    with wire.model() as model:
        for board in (BOARD, "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"):
            result = run(
                "When is release?",
                RequestContext("r", board),
                model=model,
                retriever=FakeRetriever((replace(CHUNK, board_id=board),)),
            )
            assert result.status == "answered"
    assert json.loads(wire.requests[0].content) == json.loads(wire.requests[2].content)


@pytest.mark.parametrize("first", ["A", "B"])
def test_concurrent_runs_keep_reasoning_and_evidence_in_their_own_transcript(first):
    second = "B" if first == "A" else "A"
    entered = {name: Event() for name in (first, second)}
    first_done = Event()
    worker = local()
    requests = {name: [] for name in (first, second)}
    boards = {"A": BOARD, "B": "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"}
    reasoning = {
        name: {
            **REASONING,
            "id": f"rs_{name}",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": f"private-{name}"}],
        }
        for name in boards
    }

    def wire(request):
        name = worker.name
        payload = json.loads(request.content)
        requests[name].append(payload)
        if len(requests[name]) == 1:
            return httpx.Response(
                200, json=completed(reasoning[name], function_call("same-call-id"))
            )
        return httpx.Response(200, json=completed(final_message()))

    class PausedRetriever:
        def search(self, query, *, board_id, top_k):
            name = worker.name
            assert board_id == boards[name]
            entered[name].set()
            if name == first:
                assert entered[second].wait(5), "Second run never reached retrieval"
            else:
                assert first_done.wait(5), "First run never finished"
            return (
                replace(
                    CHUNK,
                    board_id=board_id,
                    document_id=f"doc-{name}",
                    chunk_id=f"chunk-{name}",
                    content=f"evidence-{name}",
                ),
            )

    with GroqResponsesModel(
        model="fake-model", api_key="fake-key", transport=httpx.MockTransport(wire)
    ) as model:

        def invoke(name):
            worker.name = name
            try:
                return run(
                    "When is release?",
                    RequestContext(name, boards[name]),
                    model=model,
                    retriever=PausedRetriever(),
                )
            finally:
                if name == first:
                    first_done.set()

        with ThreadPoolExecutor(max_workers=2) as pool:
            first_result = pool.submit(invoke, first)
            assert entered[first].wait(5), "First run never reached retrieval"
            second_result = pool.submit(invoke, second)
            results = {first: first_result.result(10), second: second_result.result(10)}

    for name, other in ((first, second), (second, first)):
        serialized = json.dumps(requests[name])
        for prefix in ("private", "evidence", "doc", "chunk"):
            assert f"{prefix}-{other}" not in serialized
        assert results[name].status == "answered"
        assert results[name].citations[0].document_id == f"doc-{name}"
        assert len(requests[name]) == 2
        assert requests[name][1]["input"][2] == reasoning[name]
        assert requests[name][1]["input"][3] == function_call("same-call-id")
        output = requests[name][1]["input"][-1]
        assert output["call_id"] == "same-call-id"
        assert (
            json.loads(output["output"])["chunks"][0]["content"] == f"evidence-{name}"
        )
    assert requests[first][0] == requests[second][0]


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), True])
def test_invalid_timeout_rejected(timeout):
    with pytest.raises(ValueError, match="TIMEOUT"):
        GroqResponsesModel(model="m", api_key="k", timeout_seconds=timeout)


@pytest.mark.parametrize("missing", ["GROQ_API_KEY", "GROQ_MODEL"])
def test_from_env_requires_explicit_model_and_key(monkeypatch, missing):
    monkeypatch.setenv("GROQ_API_KEY", "test-secret")
    monkeypatch.setenv("GROQ_MODEL", "configured-model")
    monkeypatch.delenv(missing)
    with pytest.raises(ValueError, match=missing):
        GroqResponsesModel.from_env()


def test_from_env_uses_configured_model_and_timeout(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-secret")
    monkeypatch.setenv("GROQ_MODEL", "configured-model")
    monkeypatch.setenv("GROQ_TIMEOUT_SECONDS", "3.5")
    with GroqResponsesModel.from_env() as model:
        assert model._model == "configured-model"
        assert model._client.timeout.read == 3.5


@pytest.mark.skipif(
    os.environ.get("NEXORA_RUN_MODEL_SMOKE") != "1",
    reason="Opt in with NEXORA_RUN_MODEL_SMOKE=1 and Groq model/key environment",
)
def test_live_model_with_synthetic_document_and_fake_retriever():
    retriever = FakeRetriever((CHUNK,), (CHUNK,))
    with GroqResponsesModel.from_env() as model:
        result = run(
            "Find the release date in the Board documents and cite your source.",
            CONTEXT,
            model=model,
            retriever=retriever,
            limits=Limits(max_seconds=90),
        )
    # Do not print model drafts, document payloads or credentials on failure.
    diagnostic = (
        f"runner={result.reason_code}; provider={model.last_error_code}; "
        f"http_status={model.last_http_status}; tool_calls={len(retriever.calls)}"
    )
    assert result.status == "answered", diagnostic
    assert result.citations
    assert all(c.chunk_id == CHUNK.chunk_id for c in result.citations)
    assert retriever.calls
    assert all(call[1] == BOARD for call in retriever.calls)
    print(
        f"Tool Calling smoke: status=answered; tool_calls={len(retriever.calls)}; "
        f"citations={len(result.citations)}"
    )


def test_groq_model_accepts_multiple_tools():
    tool1 = {"name": "tool_one", "description": "First tool"}
    tool2 = {"name": "tool_two", "description": "Second tool"}
    wire = Wire(completed(final_message("hello")))
    model = GroqResponsesModel(
        model="m",
        api_key="k",
        transport=httpx.MockTransport(wire),
    )
    reply = model.complete((Message("user", "hi"),), tools=(tool1, tool2))
    assert reply.text == "hello"
    payload = json.loads(wire.requests[0].content)
    assert len(payload["tools"]) == 2
    assert payload["tools"][0] == {
        "name": "tool_one",
        "description": "First tool",
        "type": "function",
        "strict": False,
    }
    assert payload["tools"][1] == {
        "name": "tool_two",
        "description": "Second tool",
        "type": "function",
        "strict": False,
    }


def test_groq_model_requires_tools_or_tool():
    model = GroqResponsesModel(
        model="m",
        api_key="k",
        transport=httpx.MockTransport(Wire()),
    )
    with pytest.raises(ValueError, match="Either tools or tool must be provided"):
        model.complete((Message("user", "hi"),))
