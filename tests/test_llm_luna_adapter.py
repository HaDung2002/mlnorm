"""Luna request compatibility over the real OpenAI SDK, with no network."""

import json
import socket

import pytest

from mlnorm.backends.llm.parsing import TokenSlotProtocolError, token_slot_response_format
from mlnorm.backends.llm.providers import IncompleteGenerationError, OpenAIProvider
from mlnorm.llm_trace import TraceWriter, load_trace
from mlnorm.normalizer import Normalizer
from mlnorm.runners import normalize_tokens_file


ENDPOINT = "http://localhost:9999/v1"
FORBIDDEN = {"temperature", "seed", "max_tokens", "logprobs", "top_logprobs"}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MLNORM_NETWORK_POLICY", "offline")

    def no_network(*args, **kwargs):
        raise AssertionError("Real network access is forbidden in this test")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)


@pytest.fixture
def mock_sdk():
    httpx = pytest.importorskip("httpx", reason="needs httpx (installed with openai): pip install 'mlnorm-kit[llm]'")
    openai = pytest.importorskip("openai", reason="needs openai: pip install 'mlnorm-kit[llm]'")
    clients = []

    def attach(provider, seen, *, finish="stop", refusal=None, missing=False):
        def handler(request):
            body = json.loads(request.content)
            seen.append(body)
            payload = json.loads(body["messages"][1]["content"])
            items = [
                {"sid": sentence["sid"], **target,
                 "out": {"u": "you"}.get(target["src"], target["src"])}
                for sentence in payload["sentences"]
                for target in sentence["targets"]
            ]
            if missing:
                items.pop()
            return httpx.Response(200, json={
                "id": "offline-completion", "object": "chat.completion",
                "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": finish,
                             "message": {"role": "assistant", "refusal": refusal,
                                         "content": None if refusal else json.dumps({"items": items})}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 30,
                          "total_tokens": 50,
                          "completion_tokens_details": {"reasoning_tokens": 10}},
            })

        provider._client = openai.OpenAI(
            base_url=ENDPOINT, api_key="offline-test-key", max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        clients.append(provider._client)

    yield attach
    for client in clients:
        client.close()


USER = json.dumps({"sentences": [{"sid": 647, "targets": [
    {"id": 0, "src": "u"}, {"id": 2, "src": "hello"},
]}]})


@pytest.mark.parametrize("budget", [256, 16384, 20000])
def test_luna_effective_request_and_provenance(mock_sdk, budget):
    provider = OpenAIProvider("gpt-6-luna", endpoint=ENDPOINT)
    seen = []
    mock_sdk(provider, seen)
    schema = token_slot_response_format(2, allow_deletion=False, exact_count=True)
    response = provider.complete(
        "system", USER, temperature=0.7, seed=42, max_tokens=budget,
        logprobs=True, timeout=180, response_format=schema,
    )
    assert len(seen) == 1
    body = seen[0]
    assert body == {
        "model": "gpt-6-luna", "reasoning_effort": "medium",
        "max_completion_tokens": budget, "response_format": schema,
        "messages": [{"role": "system", "content": "system"},
                     {"role": "user", "content": USER}],
    }
    assert response.provenance["sdk_request"] == {
        **{k: v for k, v in body.items() if k != "messages"}, "timeout": 180,
    }
    assert response.provenance["usage"]["completion_tokens_details"]["reasoning_tokens"] == 10
    assert response.logprob is None
    assert provider.supports_logprobs is False
    assert provider.supports_seed is False


@pytest.mark.parametrize("model", [
    "gpt-4o-mini-2024-07-18", "Qwen2.5-72B-Instruct", "gpt-6-luna-custom",
])
def test_other_model_requests_remain_unchanged(mock_sdk, model):
    provider = OpenAIProvider(model, endpoint=ENDPOINT)
    seen = []
    mock_sdk(provider, seen)
    response = provider.complete(
        "system", USER, temperature=0.3, seed=7, max_tokens=800,
        logprobs=True, timeout=60,
    )
    assert seen == [{
        "model": model, "temperature": 0.3, "seed": 7, "max_tokens": 800,
        "logprobs": True, "top_logprobs": 1,
        "messages": [{"role": "system", "content": "system"},
                     {"role": "user", "content": USER}],
    }]
    assert response.provenance["sdk_request"] == {
        **{k: v for k, v in seen[0].items() if k != "messages"}, "timeout": 60,
    }
    assert provider.supports_logprobs is True
    assert provider.supports_seed is True


def normalizer():
    return Normalizer(lang="en", backend="llm", backend_config={
        "provider": "openai", "model": "gpt-6-luna", "endpoint": ENDPOINT,
        "mode": "token", "cache": "none", "on_reject": "copy",
        "max_tokens": 16384, "context_window_tokens": 1050000,
        "max_output_tokens": 128000, "structured_output": "json_schema",
        "batch_sentences": 1, "max_retries": 1, "timeout_s": 180,
    })


def test_runner_trace_on_off_preserves_request_and_output(tmp_path, mock_sdk):
    src = tmp_path / "input.jsonl"
    src.write_text(json.dumps({"sentence_idx": 647,
                               "tokens": ["u", "hello", "@u", "."]}) + "\n")
    requests = []
    outputs = []
    for traced in (False, True):
        nz = normalizer()
        seen = []
        mock_sdk(nz._ensure_backend()._get_provider(), seen)
        dst = tmp_path / f"out-{traced}.jsonl"
        trace = TraceWriter(str(tmp_path / "trace")) if traced else None
        try:
            assert normalize_tokens_file(
                nz, str(src), str(dst), lang="en", protect_tokens=True,
                require_ids=True, batch_sentences=1, trace=trace,
            ) == 1
        finally:
            if trace is not None:
                trace.finish("completed")
        assert len(seen) == 1
        requests.append(seen[0])
        outputs.append(dst.read_bytes())

    assert requests[0] == requests[1]
    assert outputs[0] == outputs[1]
    assert json.loads(outputs[0]) == {
        "sentence_idx": 647, "tokens": ["you", "hello", "@u", "."],
    }
    body = requests[1]
    assert not FORBIDDEN.intersection(body)
    assert body["reasoning_effort"] == "medium"
    assert body["max_completion_tokens"] == 16384
    schema = body["response_format"]["json_schema"]["schema"]["properties"]["items"]
    assert schema["minItems"] == schema["maxItems"] == 2
    _, events = load_trace(str(tmp_path / "trace"))
    response = next(e for e in events if e["kind"] == "response")
    sent = response["provider_metadata"]["sdk_request"]
    assert sent["response_format"]["same_as_request"] is True
    assert {k: v for k, v in sent.items() if k != "response_format"} == {
        **{k: v for k, v in body.items() if k not in {"messages", "response_format"}},
        "timeout": 180,
    }
    assert next(e for e in events if e["kind"] == "publication")["status"] == "published"


@pytest.mark.parametrize("reply, error", [
    ({"finish": "length"}, IncompleteGenerationError),
    ({"refusal": "refused"}, IncompleteGenerationError),
    ({"missing": True}, TokenSlotProtocolError),
])
def test_invalid_luna_response_is_never_published(tmp_path, mock_sdk, reply, error):
    nz = normalizer()
    seen = []
    mock_sdk(nz._ensure_backend()._get_provider(), seen, **reply)
    src, dst = tmp_path / "input.jsonl", tmp_path / "output.jsonl"
    src.write_text(json.dumps({"sentence_idx": 647, "tokens": ["u", "hello"]}) + "\n")
    trace = TraceWriter(str(tmp_path / "trace"))
    try:
        with pytest.raises(error):
            normalize_tokens_file(nz, str(src), str(dst), lang="en",
                                  require_ids=True, trace=trace)
    finally:
        trace.finish("failed")
    # L09 recovery: the rejected answer is asked once more (recovery_retries
    # defaults to 1); both are rejected, nothing is published.
    assert len(seen) == 2
    assert not dst.exists()
    _, events = load_trace(str(tmp_path / "trace"))
    requests = [e for e in events if e["kind"] == "request"]
    assert [e["recovery"] and e["recovery"]["kind"] for e in requests] == [None, "retry"]
    assert next(e for e in events if e["kind"] == "publication")["status"] == "failed_before_publication"
