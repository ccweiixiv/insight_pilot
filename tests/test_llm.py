import importlib
import json
import threading
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

from backend import llm

api_module = importlib.import_module("backend.app")


class SampleOutput(BaseModel):
    name: str
    values: list[int] = Field(max_length=2)


class DefaultedOutput(BaseModel):
    note: str | None = None


class DynamicOutput(BaseModel):
    parameters: dict[str, object]


class DynamicStepsOutput(BaseModel):
    steps: list[dict[str, object]]


class FakeTurn:
    def __init__(self, result=None, error=None, wait: threading.Event | None = None):
        self.result = result
        self.error = error
        self.wait = wait
        self.interrupted = False

    def run(self):
        if self.wait is not None:
            self.wait.wait(1)
        if self.error:
            raise self.error
        return self.result

    def interrupt(self):
        self.interrupted = True
        if self.wait is not None:
            self.wait.set()


class FakeThread:
    id = "thread-test"

    def __init__(self, turn: FakeTurn):
        self.fake_turn = turn
        self.turn_calls = []

    def turn(self, prompt, **kwargs):
        self.turn_calls.append((prompt, kwargs))
        return self.fake_turn


class SequencedThread(FakeThread):
    def __init__(self, turns: list[FakeTurn]):
        self.turns = list(turns)
        self.turn_calls = []

    def turn(self, prompt, **kwargs):
        self.turn_calls.append((prompt, kwargs))
        return self.turns.pop(0)


class FakeClient:
    def __init__(self, thread: FakeThread, *, logged_in: bool = True):
        self.thread = thread
        self.logged_in = logged_in
        self.start_calls = []
        self.account_calls = 0
        self.closed = False

    def account(self):
        self.account_calls += 1
        return SimpleNamespace(requires_openai_auth=True,
                               account=object() if self.logged_in else None)

    def thread_start(self, **kwargs):
        self.start_calls.append(kwargs)
        return self.thread

    def close(self):
        self.closed = True


def result(final_response):
    return SimpleNamespace(
        id="turn-test",
        status=SimpleNamespace(value="completed"),
        final_response=final_response,
        usage=SimpleNamespace(last=SimpleNamespace(input_tokens=11, output_tokens=7)),
    )


@pytest.fixture(autouse=True)
def fake_thread_options(monkeypatch):
    monkeypatch.setattr(llm, "_codex_thread_options",
                        lambda: {"approval_mode": "deny_all", "sandbox": "read_only"})
    monkeypatch.setattr(llm, "CODEX_REASONING_EFFORT", None)


def test_codex_structured_output_and_usage() -> None:
    turn = FakeTurn(result('{"name":"sales","values":[1,2]}'))
    client = FakeClient(FakeThread(turn))
    provider = llm.CodexProvider(client_factory=lambda: client)
    try:
        generated = provider.generate_structured(SampleOutput, "Return a summary", {"source": "x"})
        assert generated.parsed == SampleOutput(name="sales", values=[1, 2])
        assert generated.usage == {"input_tokens": 11, "output_tokens": 7}
        assert generated.metadata == {
            "backend": "codex", "model": llm.CODEX_MODEL, "effort": None,
            "thread_id": "thread-test",
            "turn_id": "turn-test", "status": "completed",
        }
        assert client.start_calls[0]["ephemeral"] is True
        assert client.start_calls[0]["config"] == {"web_search": "disabled"}
        assert client.start_calls[0]["approval_mode"] == "deny_all"
        output_schema = client.thread.turn_calls[0][1]["output_schema"]
        assert output_schema["additionalProperties"] is False
        assert output_schema["required"] == ["name", "values"]
    finally:
        provider.close()


def test_codex_invalid_structured_output_preserves_proposal() -> None:
    turn = FakeTurn(result('{"name":"sales","values":[1,2,3]}'))
    provider = llm.CodexProvider(client_factory=lambda: FakeClient(FakeThread(turn)))
    try:
        generated = provider.generate_structured(SampleOutput, "Return a summary", {})
        assert generated.parsed is None
        assert isinstance(generated.parsing_error, ValueError)
        assert generated.proposal == {"name": "sales", "values": [1, 2, 3]}
    finally:
        provider.close()


def test_strict_schema_requires_defaulted_fields_and_removes_defaults() -> None:
    schema = llm._strict_output_schema(DefaultedOutput.model_json_schema())
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["note"]
    assert "default" not in schema["properties"]["note"]


def test_dynamic_mapping_uses_json_envelope() -> None:
    schema, wrapped = llm._codex_output_schema(DynamicOutput.model_json_schema())
    assert wrapped
    assert schema["required"] == ["payload_json"]
    assert schema["additionalProperties"] is False


def test_codex_decodes_dynamic_mapping_envelope() -> None:
    response = '{"payload_json":"{\\"parameters\\":{\\"limit\\":10}}"}'
    turn = FakeTurn(result(response))
    thread = FakeThread(turn)
    provider = llm.CodexProvider(client_factory=lambda: FakeClient(thread))
    try:
        generated = provider.generate_structured(DynamicOutput, "Return parameters", {})
        assert generated.parsed == DynamicOutput(parameters={"limit": 10})
        assert thread.turn_calls[0][1]["output_schema"]["required"] == ["payload_json"]
    finally:
        provider.close()


def test_codex_preserves_malformed_dynamic_payload_for_retry() -> None:
    malformed = '{"parameters":{"limit":10,}}'
    response = json.dumps({"payload_json": malformed})
    provider = llm.CodexProvider(client_factory=lambda: FakeClient(FakeThread(FakeTurn(result(response)))))
    try:
        generated = provider.generate_structured(DynamicOutput, "Return parameters", {})
        assert generated.parsed is None
        assert isinstance(generated.parsing_error, json.JSONDecodeError)
        assert generated.proposal == {"payload_json": malformed}
    finally:
        provider.close()


def test_codex_repairs_malformed_dynamic_payload_once() -> None:
    malformed = '{"parameters":{limit:10}}'
    repaired = '{"parameters":{"limit":10}}'
    thread = SequencedThread([
        FakeTurn(result(json.dumps({"payload_json": malformed}))),
        FakeTurn(result(json.dumps({"payload_json": repaired}))),
    ])
    provider = llm.CodexProvider(client_factory=lambda: FakeClient(thread))
    try:
        generated = provider.generate_structured(DynamicOutput, "Return parameters", {})
        assert generated.parsed == DynamicOutput(parameters={"limit": 10})
        assert generated.parsing_error is None
        assert len(thread.turn_calls) == 2
        assert "只修正 JSON 語法" in thread.turn_calls[1][0]
    finally:
        provider.close()


def test_codex_deterministically_closes_parameters_before_step_purpose() -> None:
    malformed = ('{"steps":[{"id":"derive_rates","parameters":{"columns":{"rate":1},'
                 '"purpose":"calculate"},{"id":"sort","parameters":{},"purpose":"order"}]}')
    thread = FakeThread(FakeTurn(result(json.dumps({"payload_json": malformed}))))
    provider = llm.CodexProvider(client_factory=lambda: FakeClient(thread))
    try:
        generated = provider.generate_structured(DynamicStepsOutput, "Return steps", {})
        assert generated.parsing_error is None
        assert generated.parsed == DynamicStepsOutput(steps=[
            {"id": "derive_rates", "parameters": {"columns": {"rate": 1}}, "purpose": "calculate"},
            {"id": "sort", "parameters": {}, "purpose": "order"},
        ])
        assert len(thread.turn_calls) == 1
    finally:
        provider.close()


@pytest.mark.parametrize("missing", [
    # Two steps with the same slip, then one step that leaves two objects open.
    ('{"steps":[{"id":"a","parameters":{"columns":{"x":1},"purpose":"p"},'
     '{"id":"b","parameters":{},"purpose":"q"},'
     '{"id":"c","parameters":{"columns":{"x":1},"purpose":"p"},{"id":"d","parameters":{},"purpose":"q"}]}'),
    ('{"steps":[{"id":"a","parameters":{"columns":{"x":1,"purpose":"p"},'
     '{"id":"b","parameters":{},"purpose":"q"},'
     '{"id":"c","parameters":{"columns":{"x":1}},"purpose":"p"},{"id":"d","parameters":{},"purpose":"q"}]}'),
])
def test_codex_closes_every_open_step_without_asking_the_model_again(missing) -> None:
    thread = FakeThread(FakeTurn(result(json.dumps({"payload_json": missing}))))
    provider = llm.CodexProvider(client_factory=lambda: FakeClient(thread))
    try:
        generated = provider.generate_structured(DynamicStepsOutput, "Return steps", {})
        assert generated.parsing_error is None
        assert generated.parsed == DynamicStepsOutput(steps=[
            {"id": "a", "parameters": {"columns": {"x": 1}}, "purpose": "p"},
            {"id": "b", "parameters": {}, "purpose": "q"},
            {"id": "c", "parameters": {"columns": {"x": 1}}, "purpose": "p"},
            {"id": "d", "parameters": {}, "purpose": "q"},
        ])
        assert len(thread.turn_calls) == 1
    finally:
        provider.close()


def test_codex_text_output_and_usage() -> None:
    turn = FakeTurn(result("分析完成"))
    provider = llm.CodexProvider(client_factory=lambda: FakeClient(FakeThread(turn)))
    try:
        generated = provider.generate_text("explain")
        assert generated.content == "分析完成"
        assert generated.usage == {"input_tokens": 11, "output_tokens": 7}
        assert generated.metadata["thread_id"] == "thread-test"
    finally:
        provider.close()


def test_codex_reasoning_effort_is_applied_to_every_turn(monkeypatch) -> None:
    monkeypatch.setattr(llm, "CODEX_REASONING_EFFORT", "high")
    thread = FakeThread(FakeTurn(result("分析完成")))
    provider = llm.CodexProvider(client_factory=lambda: FakeClient(thread))
    try:
        generated = provider.generate_text("explain")
        assert thread.turn_calls[0][1]["effort"] == "high"
        assert generated.metadata["effort"] == "high"
        assert provider.status().effort == "high"
    finally:
        provider.close()


@pytest.mark.parametrize("final_response", [None, ""])
def test_codex_text_requires_final_response(final_response) -> None:
    turn = FakeTurn(result(final_response))
    provider = llm.CodexProvider(client_factory=lambda: FakeClient(FakeThread(turn)))
    try:
        with pytest.raises(ValueError, match="未回傳最終文字結果"):
            provider.generate_text("explain")
    finally:
        provider.close()


def test_codex_timeout_interrupts_turn() -> None:
    waiting = threading.Event()
    turn = FakeTurn(result("late"), wait=waiting)
    provider = llm.CodexProvider(
        client_factory=lambda: FakeClient(FakeThread(turn)), timeout_seconds=0.01
    )
    try:
        with pytest.raises(TimeoutError, match="超過"):
            provider.generate_text("explain")
        assert turn.interrupted
    finally:
        provider.close()


def test_codex_initializes_once_and_closes() -> None:
    client = FakeClient(FakeThread(FakeTurn(result("ok"))))
    calls = 0

    def factory():
        nonlocal calls
        calls += 1
        return client

    provider = llm.CodexProvider(client_factory=factory)
    assert provider.status().configured
    assert provider.status().configured
    assert calls == 1
    assert client.account_calls == 1
    provider.close()
    assert client.closed


def test_codex_logged_out_status_is_actionable() -> None:
    client = FakeClient(FakeThread(FakeTurn(result("ok"))), logged_in=False)
    provider = llm.CodexProvider(client_factory=lambda: client)
    try:
        status = provider.status()
        assert not status.configured
        assert status.error and "codex login" in status.error
        assert client.closed
    finally:
        provider.close()


def test_health_exposes_provider_fields(monkeypatch) -> None:
    monkeypatch.setattr(api_module, "provider_status", lambda **_kwargs:
                        llm.ProviderStatus("codex", "codex-test", False, "請執行 codex login"))
    health = api_module.health()
    assert health["llm_backend"] == "codex"
    assert health["llm_model"] == "codex-test"
    assert health["llm_effort"] is None
    assert health["llm_error"] == "請執行 codex login"
    assert not health["llm_configured"]
    assert not health["multi_dataset_analysis"]
