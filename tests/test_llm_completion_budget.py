"""
Regression tests for L08 of the LLM token-normalization audit: missing
generation-completion validation and model-aware budgeting.

Before the fix, a reply cut off by the output limit was accepted as long as it
happened to be valid JSON answering every target, and every request asked for
``max(max_tokens, 40 * targets)`` output tokens whatever the payload's real
size and the model's context window. These tests cover:

* each provider adapter's mapping from its own response shape to
  ``CompletionStatus`` — through the adapter's real ``complete()``;
* the completion gate in token mode, strict and lenient, in every request
  shape, and in the runner;
* the completion-gated cache contract and the legacy-cache policy;
* request budgeting: limits, prompt counting, output cap, regrouping and
  oversized sentences.

No real API call is made and no model is downloaded.
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
import sys
from types import ModuleType, SimpleNamespace

import pytest

from mlnorm.backend import BackendContractError
from mlnorm.backends.llm import LlmBackend
from mlnorm.backends.llm.backend import TokenBudgetConfigError, TokenBudgetError
from mlnorm.backends.llm.cache import (
    CACHE_CONTRACT,
    LlmCache,
    _COMPLETION_TABLE,
    _make_cache_key,
)
from mlnorm.backends.llm.parsing import TokenSlotProtocolError
from mlnorm.backends.llm.prompts import TOKEN_PROTOCOL, _token_slot_system_prompt
from mlnorm.backends.llm.providers import (
    AnthropicProvider,
    CompletionStatus,
    HuggingFaceProvider,
    IncompleteGenerationError,
    LlmProvider,
    LlmResponse,
    ModelLimits,
    OpenAIProvider,
    _hf_completion,
    utf8_token_bound,
)
from mlnorm.normalizer import Normalizer
from mlnorm.runners import FileReport, normalize_tokens_file

C = CompletionStatus
_ENDPOINT = "http://localhost:9999/v1"
_LIMITS = {"context_window_tokens": 32768, "max_output_tokens": 8192}
# Tight limits for the oversized-sentence tests, and the fake HF model's
# window: the English system prompt plus a fixed room (4000 and 4096 when the
# prompt was ~2.5 KB). Tied to the prompt so that the sentence under test, not
# the prompt's wording, decides what fits.
_SYSTEM_PROMPT = _token_slot_system_prompt("English", allow_deletion=False)
_TIGHT = {"context_window_tokens": utf8_token_bound(_SYSTEM_PROMPT) + 1540,
          "max_output_tokens": 1500}
_HF_POSITIONS = len(_SYSTEM_PROMPT) + 1636
LEXICON = {"u": "you", "r": "are", "wanna": "want to", "gdbye": "goodbye"}

# Non-contiguous corpus ids; targets (10,0) (10,2) | (12,0) (12,1) | (15,0).
_CORPUS = [["u", ".", "wanna"], ["u", "r", "!"], ["gdbye"]]
_IDS = [10, 12, 15]
_NORMALIZED = [["you", ".", "want to"], ["you", "are", "!"], ["goodbye"]]
_SHAPES = [(1, 1), (2, 1), (8, 1), (1, 3)]
_SHAPE_IDS = ["one-per-request", "two-per-request", "one-request", "concurrent"]


def _reply(request: dict, lexicon=LEXICON) -> str:
    """A valid reply answering every target of *request*."""
    return json.dumps({"items": [
        {"sid": s["sid"], "id": t["id"], "src": t["src"],
         "out": lexicon.get(t["src"], t["src"])}
        for s in request["sentences"] for t in s["targets"]
    ]}, ensure_ascii=False)


class ReplyProvider(LlmProvider):
    """
    Answers every request with a valid, complete-looking reply, and reports
    the completion status *status(request)* returns — COMPLETE by default.
    Records everything it was sent.
    """

    def __init__(self, status=None, lexicon=LEXICON):
        self.status = status or (lambda request: (C.COMPLETE, "stop"))
        self.lexicon = lexicon
        self.requests: list[dict] = []
        self.calls: list[dict] = []

    def complete(self, system, user, *, temperature=0.0, seed=None,
                 max_tokens=256, logprobs=False, timeout=None):
        request = json.loads(user)
        self.requests.append(request)
        self.calls.append({"system": system, "user": user, "max_tokens": max_tokens})
        status, reason = self.status(request)
        return LlmResponse(text=_reply(request, self.lexicon), completion=status,
                           finish_reason=reason)


def _only_for(sid, status, reason):
    """Report *status* for requests containing sentence *sid*, else COMPLETE."""
    def pick(request):
        if sid in {s["sid"] for s in request["sentences"]}:
            return status, reason
        return C.COMPLETE, "stop"
    return pick


def _nz(provider, **cfg):
    config = {"provider": "local", "model": "Qwen2.5-72B-Instruct", "cache": "none", "on_reject": "copy", "endpoint": _ENDPOINT, **_LIMITS}
    config.update(cfg)
    nz = Normalizer(lang="en", backend="llm", backend_config=config)
    nz._ensure_backend()._provider = provider
    return nz


def _targets(provider):
    return [(s["sid"], t["id"], t["src"])
            for r in provider.requests for s in r["sentences"] for t in s["targets"]]


def _sources(alignment):
    return [[e["candidate_source"] for e in record["tokens"]] for record in alignment]


# ---------------------------------------------------------------------------
# A. Provider adapters: provider response -> CompletionStatus
# ---------------------------------------------------------------------------

def _openai_body(content, finish, refusal=None, tool_calls=None, choices=True):
    message = {"role": "assistant", "content": content, "refusal": refusal}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "cmpl", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": finish, "message": message}]
        if choices else [],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }


_TOOL_CALL = [{"id": "c1", "type": "function",
               "function": {"name": "f", "arguments": "{}"}}]

_OPENAI_CASES = [
    # (body, status, raw finish_reason, text, detail substring)
    (_openai_body('{"items": []}', "stop"), C.COMPLETE, "stop", '{"items": []}', None),
    (_openai_body('{"items": [', "length"), C.TRUNCATED, "length", '{"items": [', "max_tokens"),
    (_openai_body('{"items": []}', "content_filter"), C.REFUSED, "content_filter", '{"items": []}', "filter"),
    (_openai_body(None, "stop", refusal="I can't help with that."), C.REFUSED, "stop", "", "can't help"),
    (_openai_body(None, "tool_calls", tool_calls=_TOOL_CALL), C.UNSUPPORTED, "tool_calls", "", "tool"),
    (_openai_body(None, "stop"), C.UNSUPPORTED, "stop", "", "no text"),
    (_openai_body('{"items": []}', None), C.UNKNOWN, None, '{"items": []}', "no finish_reason"),
    (_openai_body('{"items": []}', "abort"), C.UNKNOWN, "abort", '{"items": []}', "unrecognized"),
    (_openai_body("x", "stop", choices=False), C.UNKNOWN, None, "", "no choices"),
]
_OPENAI_IDS = ["stop", "length", "content_filter", "refusal", "tool_calls",
               "stop-without-content", "no-finish-reason", "unknown-reason",
               "no-choices"]


class TestOpenAIAdapter:
    """``OpenAIProvider.complete()`` over the real SDK, served in-process."""

    @staticmethod
    def _provider(body, seen):
        httpx = pytest.importorskip("httpx", reason="needs httpx (installed with openai): pip install 'mlnorm-kit[llm]'")
        openai = pytest.importorskip("openai", reason="needs openai: pip install 'mlnorm-kit[llm]'")

        def handler(request):
            seen.append(json.loads(request.content))
            return httpx.Response(200, json=body)

        provider = OpenAIProvider(model="m", endpoint=_ENDPOINT, api_key="test")
        provider._client = openai.OpenAI(
            base_url=_ENDPOINT, api_key="test", max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        return provider

    @pytest.mark.parametrize("body, status, reason, text, detail", _OPENAI_CASES,
                             ids=_OPENAI_IDS)
    def test_sdk_response_maps_to_completion(self, body, status, reason, text, detail):
        seen = []
        response = self._provider(body, seen).complete("sys", "user", max_tokens=77)
        assert response.completion is status
        assert response.finish_reason == reason
        assert response.text == text
        if detail:
            assert detail in response.completion_detail
        assert seen[0]["max_tokens"] == 77

    @pytest.mark.parametrize("body, status, reason, text, detail", _OPENAI_CASES,
                             ids=_OPENAI_IDS)
    def test_sdk_shaped_objects_map_the_same_way(self, body, status, reason, text, detail):
        # The same adapter code on plain objects shaped like the SDK's, so the
        # mapping is covered where the SDK is not installed.
        def ns(value):
            if isinstance(value, dict):
                return SimpleNamespace(**{k: ns(v) for k, v in value.items()})
            if isinstance(value, list):
                return [ns(v) for v in value]
            return value

        provider = OpenAIProvider(model="m", endpoint=_ENDPOINT)
        provider._client = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kw: ns(body))))
        response = provider.complete("sys", "user")
        assert (response.completion, response.finish_reason, response.text) \
            == (status, reason, text)


def _block(kind, **fields):
    return SimpleNamespace(type=kind, **fields)


def _message(stop_reason, blocks, stop_details=None):
    return SimpleNamespace(
        stop_reason=stop_reason, content=blocks, stop_details=stop_details,
        usage=SimpleNamespace(input_tokens=5, output_tokens=7),
    )


_TEXT = _block("text", text='{"items": []}')
_THINK = _block("thinking", thinking="", signature="sig")

_ANTHROPIC_CASES = [
    # (message, status, text, detail substring)
    (_message("end_turn", [_TEXT]), C.COMPLETE, '{"items": []}', None),
    # The answer is every text block, not content[0]: a thinking block first.
    (_message("end_turn", [_THINK, _block("text", text='{"items": '),
                           _block("text", text="[]}")]),
     C.COMPLETE, '{"items": []}', None),
    (_message("max_tokens", [_block("text", text='{"items": [')]), C.TRUNCATED, '{"items": [', "max_tokens"),
    (_message("refusal", [], SimpleNamespace(type="refusal", category="cyber",
                                             explanation="declined")),
     C.REFUSED, "", "cyber"),
    (_message("tool_use", [_TEXT, _block("tool_use", id="t", name="f", input={})]),
     C.UNSUPPORTED, '{"items": []}', "tool_use"),
    (_message("end_turn", [_TEXT, _block("server_tool_use", id="s", name="web_search", input={})]),
     C.UNSUPPORTED, '{"items": []}', "server_tool_use"),
    (_message("pause_turn", [_TEXT]), C.UNSUPPORTED, '{"items": []}', "pause_turn"),
    (_message("stop_sequence", [_TEXT]), C.UNSUPPORTED, '{"items": []}', "stop_sequence"),
    (_message("end_turn", [_THINK]), C.UNSUPPORTED, "", "no text"),
    (_message(None, [_TEXT]), C.UNKNOWN, '{"items": []}', "no stop_reason"),
    (_message("model_context_window_exceeded", [_TEXT]), C.UNKNOWN, '{"items": []}', "unrecognized"),
]
_ANTHROPIC_IDS = ["end_turn", "text-after-thinking", "max_tokens", "refusal",
                  "tool_use", "server-tool-block", "pause_turn", "stop_sequence",
                  "no-text", "no-stop-reason", "unrecognized-reason"]


class TestAnthropicAdapter:
    """
    ``AnthropicProvider.complete()`` on objects shaped like the Messages API
    response (the ``anthropic`` SDK is not installed in the test
    environments; the shape follows the documented contract).
    """

    @pytest.mark.parametrize("message, status, text, detail", _ANTHROPIC_CASES,
                             ids=_ANTHROPIC_IDS)
    def test_message_maps_to_completion(self, monkeypatch, message, status, text, detail):
        from mlnorm.backends.llm import providers

        monkeypatch.setattr(providers, "check_remote_api_allowed", lambda name: None)
        sent = {}
        provider = AnthropicProvider(model="claude-test")
        provider._client = SimpleNamespace(messages=SimpleNamespace(
            create=lambda **kw: sent.update(kw) or message))
        response = provider.complete("sys", "user", max_tokens=55)
        assert response.completion is status
        assert response.finish_reason == message.stop_reason
        assert response.text == text
        if detail:
            assert detail in response.completion_detail
        assert sent["max_tokens"] == 55
        assert (response.prompt_tokens, response.completion_tokens) == (5, 7)


class _GenConfig(SimpleNamespace):
    pass


def _gen(eos=2, pad=None, forced=None):
    return _GenConfig(eos_token_id=eos, pad_token_id=pad, forced_eos_token_id=forced)


class TestHuggingFaceCompletion:
    """``_hf_completion``: how ``generate()`` ended, read off the token ids."""

    @pytest.mark.parametrize("ids, config, limit, status, reason", [
        ([7, 8, 2], _gen(eos=2), 16, C.COMPLETE, "eos:2"),
        # Several EOS ids (e.g. <|im_end|> and <|endoftext|>): any one ends it.
        ([7, 8, 5], _gen(eos=[2, 5]), 16, C.COMPLETE, "eos:5"),
        # Budget used up without an EOS.
        ([7, 8, 9, 9], _gen(eos=2), 4, C.TRUNCATED, "length"),
        # Stopped early without an EOS: a stop string or custom criterion.
        ([7, 8], _gen(eos=2), 16, C.UNKNOWN, "no_eos"),
        ([7, 8, 9, 9], _gen(eos=None), 4, C.TRUNCATED, "length"),
        ([7, 8], _gen(eos=None), 16, C.UNKNOWN, "no_eos_configured"),
        # PAD == EOS, padding after the stop.
        ([7, 2, 2, 2], _gen(eos=2, pad=2), 16, C.COMPLETE, "eos:2"),
        # PAD != EOS, padding after the stop.
        ([7, 2, 0, 0], _gen(eos=2, pad=0), 16, C.COMPLETE, "eos:2"),
        # Real tokens after the EOS: not a clean stop.
        ([7, 2, 8], _gen(eos=2, pad=0), 16, C.UNKNOWN, "eos:2"),
        # EOS on the last allowed step while forced_eos_token_id is set: the
        # processor would have put it there anyway.
        ([7, 8, 9, 2], _gen(eos=2, forced=2), 4, C.UNKNOWN, "eos_at_limit:2"),
        # ... but an EOS before the last step is the model's own.
        ([7, 2], _gen(eos=2, forced=2), 4, C.COMPLETE, "eos:2"),
        # Without a forced EOS, an EOS on the last step is genuine.
        ([7, 8, 9, 2], _gen(eos=2), 4, C.COMPLETE, "eos:2"),
    ], ids=["eos", "eos-list", "limit", "early-no-eos", "no-eos-config-limit",
            "no-eos-config-early", "pad-is-eos", "pad-after-eos",
            "tokens-after-eos", "forced-eos-at-limit", "forced-configured-early",
            "eos-at-limit-unforced"])
    def test_status_from_token_ids(self, ids, config, limit, status, reason):
        got, raw, detail = _hf_completion(ids, config, limit)
        assert (got, raw) == (status, reason)
        assert f"max_new_tokens={limit}" in detail

    def test_tensor_like_eos_ids(self):
        tensor = SimpleNamespace(tolist=lambda: [2, 5])
        assert _hf_completion([7, 5], _gen(eos=tensor), 8)[0] is C.COMPLETE


# --- A fake transformers model/tokenizer driving the real HF adapter --------

_BOS, _EOS, _PAD = 1, 2, 3


class _FakeTokenizer:
    """One token per character (ord + 10); a visible chat template."""

    def __init__(self, model_max_length=int(1e30)):
        self.model_max_length = model_max_length

    @staticmethod
    def apply_chat_template(messages, tokenize=False, add_generation_prompt=True):
        assert tokenize is False and add_generation_prompt is True
        system, user = (m["content"] for m in messages)
        return f"<sys>{system}<usr>{user}<asst>"

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        ids = ([_BOS] if add_special_tokens else []) + [ord(c) + 10 for c in text]
        if return_tensors == "pt":
            import torch
            return {"input_ids": torch.tensor([ids]),
                    "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
        return {"input_ids": ids}

    @staticmethod
    def decode(ids, skip_special_tokens=True):
        ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        return "".join(chr(i - 10) for i in ids if i >= 10)


class _FakeModel:
    """
    Answers the request found in its prompt, honouring ``max_new_tokens``:
    the reply is cut there, without an EOS, when it does not fit.
    """

    device = "cpu"

    def __init__(self, lexicon=LEXICON, positions=4096, eos=_EOS, pad=_PAD):
        self.lexicon = lexicon
        self.config = SimpleNamespace(max_position_embeddings=positions)
        self.generation_config = _gen(eos=eos, pad=pad)
        self.max_new_tokens: list[int] = []
        self.prompt_lengths: list[int] = []

    def generate(self, input_ids, max_new_tokens, **kwargs):
        import torch
        self.max_new_tokens.append(max_new_tokens)
        self.prompt_lengths.append(input_ids.shape[1])
        prompt = _FakeTokenizer.decode(input_ids[0])
        request = json.loads(prompt.split("<usr>", 1)[1].rsplit("<asst>", 1)[0])
        reply = [ord(c) + 10 for c in _reply(request, self.lexicon)] + [_EOS]
        generated = reply[:max_new_tokens]
        return SimpleNamespace(sequences=torch.cat(
            [input_ids, torch.tensor([generated])], dim=1))


def _hf_provider(model=None, tokenizer=None):
    provider = HuggingFaceProvider(model="fake/hf-model", device="cpu")
    provider._model = model or _FakeModel()
    provider._tokenizer = tokenizer or _FakeTokenizer()
    return provider


class TestHuggingFaceAdapter:
    """The real ``HuggingFaceProvider`` on a fake model and tokenizer."""

    def test_limits_come_from_model_metadata_not_the_sentinel(self):
        provider = _hf_provider(_FakeModel(positions=4096), _FakeTokenizer(int(1e30)))
        limits = provider.model_limits()
        assert (limits.context_window, limits.max_output_tokens) == (4096, 4096)
        assert "max_position_embeddings" in limits.source

    def test_smaller_of_two_trustworthy_limits_wins(self):
        provider = _hf_provider(_FakeModel(positions=8192), _FakeTokenizer(2048))
        assert provider.model_limits().context_window == 2048

    def test_sentinel_alone_is_no_limit(self):
        provider = _hf_provider(_FakeModel(positions=None), _FakeTokenizer(int(1e30)))
        assert provider.model_limits() == ModelLimits(
            None, None, "no usable limit in model/tokenizer metadata")

    def test_prompt_count_is_exactly_what_generate_receives(self):
        pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[llm-huggingface]'")
        provider = _hf_provider()
        system, user = "sys", json.dumps({"sentences": [
            {"sid": 0, "context": [[0, "u"]], "targets": [{"id": 0, "src": "u"}]}]})
        count = provider.count_prompt_tokens(system, user, overhead=999)
        assert count.exact and count.method == "hf-chat-template"
        response = provider.complete(system, user, max_tokens=500)
        assert provider._model.prompt_lengths == [count.tokens]
        assert response.completion is C.COMPLETE
        assert response.finish_reason == f"eos:{_EOS}"
        assert json.loads(response.text)["items"][0]["out"] == "you"

    def test_budget_exhausted_without_eos_is_truncated(self):
        pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[llm-huggingface]'")
        provider = _hf_provider()
        user = json.dumps({"sentences": [
            {"sid": 0, "context": [[0, "u"]], "targets": [{"id": 0, "src": "u"}]}]})
        response = provider.complete("sys", user, max_tokens=10)
        assert response.completion is C.TRUNCATED
        assert response.finish_reason == "length"


# ---------------------------------------------------------------------------
# B. The completion gate in token mode
# ---------------------------------------------------------------------------

_INCOMPLETE = [
    (C.TRUNCATED, "length"),
    (C.UNKNOWN, None),
    (C.UNKNOWN, "abort"),
    (C.REFUSED, "content_filter"),
    (C.UNSUPPORTED, "tool_calls"),
]
_INCOMPLETE_IDS = ["truncated", "no-reason", "unknown-reason", "refused", "unsupported"]


class TestCompletionGate:
    def test_confirmed_complete_reply_is_accepted(self):
        out, _ = _nz(ReplyProvider()).normalize_tokens(_CORPUS, sentence_ids=_IDS)
        assert out == _NORMALIZED

    @pytest.mark.parametrize("status, reason", _INCOMPLETE, ids=_INCOMPLETE_IDS)
    def test_valid_complete_json_is_rejected_when_generation_did_not_finish(
        self, status, reason,
    ):
        # The very reply accepted above — valid JSON, every target, src
        # echoed — but the provider did not confirm the generation finished.
        fake = ReplyProvider(lambda request: (status, reason))
        with pytest.raises(IncompleteGenerationError, match=status.value):
            _nz(fake).normalize_tokens(_CORPUS, sentence_ids=_IDS)

    @pytest.mark.parametrize("shape", _SHAPES, ids=_SHAPE_IDS)
    @pytest.mark.parametrize("status, reason", _INCOMPLETE[:2], ids=_INCOMPLETE_IDS[:2])
    def test_every_request_shape_is_gated(self, shape, status, reason):
        bs, workers = shape
        fake = ReplyProvider(_only_for(12, status, reason))
        nz = _nz(fake, batch_sentences=bs, concurrency=workers)
        with pytest.raises(IncompleteGenerationError, match="sid=12"):
            nz.normalize_tokens(_CORPUS, sentence_ids=_IDS)

    def test_incomplete_generation_is_retried_only_by_recovery(self):
        # Not a transport failure: max_retries never re-sends it. Only the
        # recovery budget (L09) does — once by default, never with 0.
        fake = ReplyProvider(lambda request: (C.TRUNCATED, "length"))
        with pytest.raises(IncompleteGenerationError):
            _nz(fake, max_retries=4).normalize_tokens([["u"]])
        assert len(fake.requests) == 2
        fake = ReplyProvider(lambda request: (C.TRUNCATED, "length"))
        with pytest.raises(IncompleteGenerationError):
            _nz(fake, max_retries=4, recovery_retries=0).normalize_tokens([["u"]])
        assert len(fake.requests) == 1

    def test_error_names_status_reason_and_addresses(self):
        fake = ReplyProvider(lambda request: (C.TRUNCATED, "length"))
        with pytest.raises(IncompleteGenerationError) as info:
            _nz(fake).normalize_tokens([["u", ".", "wanna"]], sentence_ids=[42])
        message = str(info.value)
        assert "truncated" in message and "'length'" in message
        assert "sid=42" in message and "2 target(s)" in message

    @pytest.mark.parametrize("bs, split, expected", [
        (1, False, [["you", ".", "want to"], ["u", "r", "!"], ["goodbye"]]),
        (8, False, [["u", ".", "wanna"], ["u", "r", "!"], ["gdbye"]]),
        # Recovery split (L09): 10 and 15 are asked again on their own.
        (8, True, [["you", ".", "want to"], ["u", "r", "!"], ["goodbye"]]),
    ])
    def test_lenient_run_falls_back_for_the_whole_request(self, bs, split, expected):
        fake = ReplyProvider(_only_for(12, C.TRUNCATED, "length"))
        out, alignment = _nz(fake, batch_sentences=bs,
                             recovery_split=split).normalize_tokens(
            _CORPUS, sentence_ids=_IDS, strict=False,
        )
        assert out == expected
        sources = _sources(alignment)
        assert sources[1] == ["fallback", "fallback", "passthrough"]
        if bs == 1 or split:
            assert sources[0] == ["llm", "passthrough", "llm"]

    def test_lenient_fallback_keeps_raw_slots_with_stripped_punctuation(self):
        fake = ReplyProvider(lambda request: (C.UNKNOWN, None))
        out, alignment = _nz(fake).normalize_tokens(
            [["u,", "...", "(wanna)"]], strip_punct=True, strict=False,
        )
        assert out == [["u,", "...", "(wanna)"]]
        assert _sources(alignment) == [["fallback", "passthrough", "fallback"]]

    def test_real_openai_adapter_truncation_is_rejected_end_to_end(self):
        httpx = pytest.importorskip("httpx", reason="needs httpx (installed with openai): pip install 'mlnorm-kit[llm]'")
        openai = pytest.importorskip("openai", reason="needs openai: pip install 'mlnorm-kit[llm]'")

        def handler(request):
            user = json.loads(json.loads(request.content)["messages"][1]["content"])
            return httpx.Response(200, json=_openai_body(_reply(user), "length"))

        provider = OpenAIProvider(model="m", endpoint=_ENDPOINT, api_key="test")
        provider._client = openai.OpenAI(
            base_url=_ENDPOINT, api_key="test", max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        with pytest.raises(IncompleteGenerationError, match="truncated"):
            _nz(provider).normalize_tokens([["internet"]])

    def test_real_hf_adapter_end_to_end(self):
        pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[llm-huggingface]'")
        # Limits come from the model itself: no context_window_tokens set.
        model = _FakeModel(positions=_HF_POSITIONS)
        nz = Normalizer(lang="en", backend="llm", backend_config={"model": "Qwen2.5-72B-Instruct",
            "provider": "huggingface", "cache": "none", "on_reject": "copy"})
        nz._ensure_backend()._provider = _hf_provider(model)
        out, _ = nz.normalize_tokens(_CORPUS, sentence_ids=_IDS)
        assert out == _NORMALIZED
        for prompt, new in zip(model.prompt_lengths, model.max_new_tokens):
            assert prompt + new <= _HF_POSITIONS

    def test_real_hf_adapter_truncation_is_rejected(self):
        pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[llm-huggingface]'")
        # An answer far longer than the output estimate: generation hits
        # max_new_tokens before its EOS.
        model = _FakeModel(lexicon={"u": "you " * 300}, positions=_HF_POSITIONS)
        nz = Normalizer(lang="en", backend="llm", backend_config={"model": "Qwen2.5-72B-Instruct",
            "provider": "huggingface", "cache": "none", "on_reject": "copy"})
        nz._ensure_backend()._provider = _hf_provider(model)
        with pytest.raises(IncompleteGenerationError, match="truncated"):
            nz.normalize_tokens([["u"]])


# ---------------------------------------------------------------------------
# C. Cache: only confirmed completions are kept, and a hit is gated again
# ---------------------------------------------------------------------------

def _key_args(system, user, max_tokens):
    cfg = LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", endpoint=_ENDPOINT, **_LIMITS).cfg
    return (cfg.provider, cfg.model, system, user, cfg.temperature, cfg.seed,
            max_tokens), {"endpoint": _ENDPOINT, "logprobs": False}


def _request_format(n_targets):
    """The identity the backend keys an n-target request under."""
    return LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", endpoint=_ENDPOINT, **_LIMITS)._response_format(n_targets)[1]


def _probe(corpus=(("u", "."),)):
    """The exact request token mode sends for *corpus*: (system, user, max_tokens)."""
    fake = ReplyProvider()
    _nz(fake).normalize_tokens([list(s) for s in corpus])
    call = fake.calls[0]
    return call["system"], call["user"], call["max_tokens"]


class TestCompletionCache:
    def test_completion_metadata_survives_a_round_trip(self, tmp_path):
        cache = LlmCache(str(tmp_path / "c.sqlite"))
        stored = LlmResponse(text="t", logprob=-0.5, prompt_tokens=3,
                             completion_tokens=4, completion=C.COMPLETE,
                             finish_reason="end_turn", completion_detail="ok")
        assert cache.put("p", "m", "s", "u", 0.0, 0, 9, stored,
                         protocol=TOKEN_PROTOCOL, completion=True)
        got = cache.get("p", "m", "s", "u", 0.0, 0, 9,
                        protocol=TOKEN_PROTOCOL, completion=True)
        assert got.source == "cache"                 # a hit says so
        assert dataclasses.replace(got, source="provider") == stored
        cache.close()

    @pytest.mark.parametrize("status", [C.TRUNCATED, C.REFUSED, C.UNSUPPORTED, C.UNKNOWN])
    def test_incomplete_generation_is_never_stored(self, tmp_path, status):
        cache = LlmCache(str(tmp_path / "c.sqlite"))
        response = LlmResponse(text='{"items": []}', completion=status,
                               finish_reason="length")
        assert not cache.put("p", "m", "s", "u", 0.0, 0, 9, response,
                             protocol=TOKEN_PROTOCOL, completion=True)
        assert cache.get("p", "m", "s", "u", 0.0, 0, 9,
                         protocol=TOKEN_PROTOCOL, completion=True) is None
        cache.close()

    def test_truncated_reply_is_not_replayed_on_the_next_run(self, tmp_path):
        path = str(tmp_path / "c.sqlite")
        first = ReplyProvider(lambda request: (C.TRUNCATED, "length"))
        with pytest.raises(IncompleteGenerationError):
            _nz(first, cache="sqlite", cache_path=path).normalize_tokens([["u"]])
        second = ReplyProvider()
        nz = _nz(second, cache="sqlite", cache_path=path)
        assert nz.normalize_tokens([["u"]])[0] == [["you"]]
        nz._ensure_backend().unload("en")
        assert len(second.requests) == 1          # asked again, not replayed
        third = ReplyProvider()
        nz = _nz(third, cache="sqlite", cache_path=path)
        assert nz.normalize_tokens([["u"]])[0] == [["you"]]
        nz._ensure_backend().unload("en")
        assert third.requests == []               # the complete one is reused
        with sqlite3.connect(path) as conn:
            rows = conn.execute(
                f"SELECT completion, finish_reason FROM {_COMPLETION_TABLE}"
            ).fetchall()
        assert rows == [("complete", "stop")]

    def test_legacy_entries_cannot_pass_the_gate(self, tmp_path):
        system, user, max_tokens = _probe()
        path = str(tmp_path / "c.sqlite")
        args, kw = _key_args(system, user, max_tokens)
        legacy = LlmCache(path)
        # As string mode and pre-L08 token mode stored responses: no
        # completion status. Both the unversioned and the protocol key.
        legacy.put(*args, LlmResponse(text=_reply(json.loads(user), {"u": "OLD"})), **kw)
        legacy.put(*args, LlmResponse(text=_reply(json.loads(user), {"u": "OLD"})),
                   protocol=TOKEN_PROTOCOL, **kw)
        legacy.close()
        with sqlite3.connect(path) as conn:
            before = conn.execute("SELECT * FROM cache ORDER BY key").fetchall()
        fake = ReplyProvider()
        nz = _nz(fake, cache="sqlite", cache_path=path)
        assert nz.normalize_tokens([["u", "."]])[0] == [["you", "."]]
        nz._ensure_backend().unload("en")
        assert len(fake.requests) == 1
        with sqlite3.connect(path) as conn:
            after = conn.execute("SELECT * FROM cache ORDER BY key").fetchall()
        assert after == before                    # legacy rows left untouched

    def test_cache_hit_still_goes_through_gate_and_validator(self, tmp_path):
        # An entry older code cached before validating (L09): the hit is
        # validated for this request, rejected, removed, and one fresh
        # response replaces it. It is never used, and never replayed again.
        system, user, max_tokens = _probe()
        path = str(tmp_path / "c.sqlite")
        args, kw = _key_args(system, user, max_tokens)
        request = json.loads(user)
        key = _make_cache_key(*args, endpoint=_ENDPOINT, logprobs=False,
                              protocol=TOKEN_PROTOCOL, contract=CACHE_CONTRACT,
                              request_format=_request_format(1))
        item = json.loads(_reply(request))["items"][0]
        duplicated = json.dumps({"items": [item, item]})

        def plant(text, completion):
            with sqlite3.connect(path) as conn:
                conn.execute(f"DELETE FROM {_COMPLETION_TABLE}")
                conn.execute(
                    f"INSERT INTO {_COMPLETION_TABLE} (key, response_text, "
                    f"completion, finish_reason) VALUES (?, ?, ?, ?)",
                    (key, text, completion, "stop"))

        def stored():
            with sqlite3.connect(path) as conn:
                return conn.execute(
                    f"SELECT response_text, completion FROM {_COMPLETION_TABLE} "
                    f"WHERE key = ?", (key,)).fetchall()

        cache = LlmCache(path)
        cache.put(*args, LlmResponse(text=_reply(request), completion=C.COMPLETE,
                                     finish_reason="stop"),
                  protocol=TOKEN_PROTOCOL, completion=True,
                  request_format=_request_format(1), **kw)   # creates the table
        cache.close()
        # A row that claims anything but "complete" is rejected by the gate,
        # even though put() would never have written it; an invalid one by
        # the validator.
        for text, completion in ((duplicated, "complete"),
                                 (_reply(request), "truncated")):
            plant(text, completion)
            fake = ReplyProvider()
            out, _ = _nz(fake, cache="sqlite", cache_path=path).normalize_tokens(
                [["u", "."]])
            assert out == [["you", "."]]
            assert len(fake.requests) == 1        # the hit was not used
            assert stored() == [(_reply(request), "complete")]
            again = ReplyProvider()
            assert _nz(again, cache="sqlite", cache_path=path).normalize_tokens(
                [["u", "."]])[0] == [["you", "."]]
            assert again.requests == []           # the valid entry is replayed

    def test_contract_is_part_of_the_key_and_versioned_apart_from_protocol(self):
        args = ("p", "m", "s", "u", 0.0, 0, 9)
        keys = {
            _make_cache_key(*args, protocol=TOKEN_PROTOCOL),
            _make_cache_key(*args, protocol=TOKEN_PROTOCOL, contract=CACHE_CONTRACT),
            _make_cache_key(*args, protocol=TOKEN_PROTOCOL, contract=CACHE_CONTRACT + 1),
            _make_cache_key(*args, protocol="other/9", contract=CACHE_CONTRACT),
        }
        assert len(keys) == 4    # each version changes the key on its own

    def test_string_mode_cache_is_unchanged(self, tmp_path):
        path = str(tmp_path / "c.sqlite")

        class Plain(LlmProvider):
            calls = 0

            def complete(self, system, user, **kw):
                Plain.calls += 1
                return LlmResponse(text="hello there")   # no completion status

        backend = LlmBackend(mode="string", provider="local", model="Qwen2.5-72B-Instruct", cache="sqlite", cache_path=path, on_reject="copy",
                             max_edit_ratio=None, max_len_ratio=None,
                             enforce_passthrough=False, endpoint=_ENDPOINT)
        backend._provider = Plain()
        from mlnorm.models import Token, TokenKind
        sent = [[Token("hello", 0, 5, TokenKind.WORD, True),
                 Token("thr", 6, 9, TokenKind.WORD, False)]]
        assert backend.predict_string(sent, "en") == ["hello there"]
        assert backend.predict_string(sent, "en") == ["hello there"]
        backend.unload("en")
        assert Plain.calls == 1                   # stored and replayed as before
        with sqlite3.connect(path) as conn:
            tables = {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
        assert tables == {"cache"}                # no completion table created


# ---------------------------------------------------------------------------
# D. Budget: limits, counting, output cap, regrouping, oversized sentences
# ---------------------------------------------------------------------------

def _plan_numbers(corpus, **cfg):
    """(prompt bound, output estimate) of the single request for *corpus*."""
    fake = ReplyProvider()
    nz = _nz(fake, batch_sentences=64, context_window_tokens=10**7,
             max_output_tokens=10**6, **cfg)
    nz.normalize_tokens(corpus)
    backend = nz._ensure_backend()
    assert len(fake.calls) == 1
    call = fake.calls[0]
    prompt = (utf8_token_bound(call["system"]) + utf8_token_bound(call["user"])
              + backend.cfg.prompt_overhead_tokens)
    expected = {(s["sid"], t["id"]): t["src"]
                for s in fake.requests[0]["sentences"] for t in s["targets"]}
    return prompt, backend._estimate_output_tokens(fake, expected)


class TestBudget:
    def test_missing_limits_are_reported_before_any_request(self):
        fake = ReplyProvider()
        nz = Normalizer(lang="en", backend="llm", backend_config={"provider": "local", "model": "Qwen2.5-72B-Instruct",
            "cache": "none", "on_reject": "copy", "endpoint": _ENDPOINT})
        nz._ensure_backend()._provider = fake
        with pytest.raises(TokenBudgetConfigError, match="context_window_tokens"):
            nz.normalize_tokens([["u"]])
        assert fake.requests == []

    def test_passthrough_only_input_needs_no_limits_and_no_request(self):
        fake = ReplyProvider()
        nz = Normalizer(lang="en", backend="llm", backend_config={"provider": "local", "model": "Qwen2.5-72B-Instruct",
            "cache": "none", "on_reject": "copy", "endpoint": _ENDPOINT})
        nz._ensure_backend()._provider = fake
        assert nz.normalize_tokens([[".", "!", ""]])[0] == [[".", "!", ""]]
        assert fake.requests == []

    def test_provider_metadata_may_supply_the_limits(self):
        class Reported(ReplyProvider):
            def model_limits(self):
                return ModelLimits(32768, 4096, "provider metadata")

        fake = Reported()
        # Only huggingface reports limits; the others need them in the config.
        nz = Normalizer(lang="en", backend="llm", backend_config={"provider": "huggingface", "model": "Qwen2.5-72B-Instruct",
            "cache": "none", "on_reject": "copy"})
        nz._ensure_backend()._provider = fake
        assert nz.normalize_tokens([["u"]])[0] == [["you"]]
        assert fake.calls[0]["max_tokens"] <= 4096

    def test_config_above_the_reported_limit_uses_the_reported_one(self):
        class Reported(ReplyProvider):
            def model_limits(self):
                return ModelLimits(1000, 500, "provider metadata")

        backend = _nz(Reported(), context_window_tokens=10**6,
                      max_output_tokens=10**5)._ensure_backend()
        budget = backend._token_budget(backend._provider)
        assert (budget.context_window, budget.max_output_tokens) == (1000, 500)

    def test_exactly_at_the_limit_fits_and_one_less_does_not(self):
        corpus = [["u", ".", "wanna"]]
        prompt, estimate = _plan_numbers(corpus)
        fake = ReplyProvider()
        out, _ = _nz(fake, context_window_tokens=prompt + estimate,
                     max_output_tokens=estimate).normalize_tokens(corpus)
        assert out == [["you", ".", "want to"]]
        assert fake.calls[0]["max_tokens"] == estimate

        for limits in ({"context_window_tokens": prompt + estimate - 1,
                        "max_output_tokens": estimate},
                       {"context_window_tokens": prompt + estimate,
                        "max_output_tokens": estimate - 1}):
            fake = ReplyProvider()
            with pytest.raises(TokenBudgetError, match="sid=0"):
                _nz(fake, **limits).normalize_tokens(corpus)
            assert fake.requests == []

    def test_every_request_stays_within_both_limits(self):
        corpus = [["u", "wanna", "x" * n, "."] for n in range(1, 40)]
        fake = ReplyProvider()
        # Room for any one sentence, not for all of them: the budget, not
        # batch_sentences, must split the batch. Derived from the measured
        # prompt, so the size of the system prompt does not matter.
        cap = 700
        context = max(sum(_plan_numbers([s])) for s in corpus) + cap
        nz = _nz(fake, batch_sentences=16, concurrency=3,
                 context_window_tokens=context, max_output_tokens=cap)
        out, _ = nz.normalize_tokens(corpus)
        assert out == [["you", "want to", "x" * n, "."] for n in range(1, 40)]
        overhead = nz._ensure_backend().cfg.prompt_overhead_tokens
        assert len(fake.calls) > 1               # the budget, not the count, split it
        for call in fake.calls:
            prompt = (utf8_token_bound(call["system"])
                      + utf8_token_bound(call["user"]) + overhead)
            assert call["max_tokens"] <= cap
            assert prompt + call["max_tokens"] <= context

    def test_same_slot_count_different_payloads_budget_differently(self):
        short = [["u"] * 20]
        long = [["x" * 200 + str(i) for i in range(20)]]
        short_prompt, short_out = _plan_numbers(short)
        long_prompt, long_out = _plan_numbers(long)
        assert long_prompt > short_prompt + 20 * 200
        assert long_out > short_out + 2 * 20 * 200   # src echoed, out room
        # A budget that the short sentence fits and the long one does not.
        limits = {"context_window_tokens": short_prompt + short_out + 100,
                  "max_output_tokens": short_out + 100}
        assert _nz(ReplyProvider(), **limits).normalize_tokens(short)[0] == [["you"] * 20]
        with pytest.raises(TokenBudgetError):
            _nz(ReplyProvider(), **limits).normalize_tokens(long)

    def test_prompt_bound_counts_system_rules_structure_and_overhead(self):
        fake_en, fake_sr = ReplyProvider(), ReplyProvider()
        _nz(fake_en).normalize_tokens([["u"]])
        nz_sr = Normalizer(lang="sr", backend="llm", backend_config={"provider": "local", "model": "Qwen2.5-72B-Instruct",
            "cache": "none", "on_reject": "copy", "endpoint": _ENDPOINT, **_LIMITS})
        nz_sr._ensure_backend()._provider = fake_sr
        nz_sr.normalize_tokens([["u"]])
        # Serbian adds a script rule to the system prompt: counted.
        assert len(fake_sr.calls[0]["system"]) > len(fake_en.calls[0]["system"])
        backend = _nz(ReplyProvider())._ensure_backend()
        call = fake_en.calls[0]
        count = backend._count_prompt(ReplyProvider(), call["system"], call["user"])
        assert count.tokens == (utf8_token_bound(call["system"])
                                + utf8_token_bound(call["user"]) + 64)
        assert not count.exact
        wider = _nz(ReplyProvider(), prompt_overhead_tokens=500)._ensure_backend()
        assert wider._count_prompt(ReplyProvider(), call["system"],
                                   call["user"]).tokens == count.tokens + 436

    def test_regrouping_keeps_every_target_and_address(self):
        corpus = [["u", "x" * (10 * i), "wanna", "."] for i in range(1, 13)]
        ids = [100 + 7 * i for i in range(12)]
        # Tight enough to split the batch, loose enough for any one sentence.
        largest = max(sum(_plan_numbers([s])) for s in corpus)
        wide, tight = ReplyProvider(), ReplyProvider()
        out_wide, _ = _nz(wide, batch_sentences=64).normalize_tokens(
            corpus, sentence_ids=ids)
        out_tight, _ = _nz(tight, batch_sentences=64,
                           context_window_tokens=largest + 200,
                           max_output_tokens=largest).normalize_tokens(
            corpus, sentence_ids=ids)
        assert len(wide.calls) == 1 and len(tight.calls) > 1
        assert _targets(tight) == _targets(wide)      # same set, same order
        assert out_tight == out_wide
        context = {s["sid"]: s["context"] for s in wide.requests[0]["sentences"]}
        for request in tight.requests:
            for s in request["sentences"]:
                assert s["context"] == context[s["sid"]]

    def _oversized(self):
        """A corpus whose sentence 2 cannot fit alone; the others can."""
        fits = ["u", "wanna"]
        huge = ["x" * 3000, "u"]
        return [fits, fits, huge, fits], [30, 31, 32, 33]

    @pytest.mark.parametrize("bs, workers", _SHAPES, ids=_SHAPE_IDS)
    def test_oversized_sentence_fails_before_any_request(self, bs, workers):
        corpus, ids = self._oversized()
        fake = ReplyProvider()
        nz = _nz(fake, batch_sentences=bs, concurrency=workers, **_TIGHT)
        with pytest.raises(TokenBudgetError, match="sid=32 slots 0-1"):
            nz.normalize_tokens(corpus, sentence_ids=ids)
        assert fake.requests == []

    def test_oversized_is_judged_alone_wherever_it_sits(self):
        limits = _TIGHT
        huge = ["x" * 3000, "u"]
        placements = {
            "alone": ([huge], [7]),
            "end of batch": ([["u"], ["wanna"], huge], [5, 6, 7]),
            "split fragment": ([["u", "go."] + huge], [7]),
        }
        for name, (corpus, ids) in placements.items():
            fake = ReplyProvider()
            with pytest.raises(TokenBudgetError, match="sid=7"):
                _nz(fake, batch_sentences=8, **limits).normalize_tokens(
                    corpus, sentence_ids=ids, split_sentences=True)
            assert fake.requests == [], name
        # A sentence that fits alone is never oversized just because the
        # request it would join is full: it starts the next request.
        near = ["y" * 300, "u"]
        prompt, estimate = _plan_numbers([near])
        tight = {"context_window_tokens": prompt + estimate + 20,
                 "max_output_tokens": estimate + 20}
        fake = ReplyProvider()
        out, _ = _nz(fake, batch_sentences=8, **tight).normalize_tokens(
            [["u"], ["wanna"], near], sentence_ids=[5, 6, 7])
        assert out == [["you"], ["want to"], ["y" * 300, "you"]]
        assert [[s["sid"] for s in r["sentences"]] for r in fake.requests] \
            == [[5, 6], [7]]

    def test_lenient_oversized_sentence_falls_back_and_others_run(self):
        corpus, ids = self._oversized()
        fake = ReplyProvider()
        out, alignment = _nz(fake, **_TIGHT).normalize_tokens(
            corpus, sentence_ids=ids, strict=False)
        assert out == [["you", "want to"], ["you", "want to"],
                       corpus[2], ["you", "want to"]]
        assert _sources(alignment)[2] == ["fallback", "fallback"]
        assert 32 not in {s["sid"] for r in fake.requests for s in r["sentences"]}

    def test_hf_budget_uses_the_real_tokenizer_count(self):
        pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[llm-huggingface]'")
        from mlnorm.backends.llm.prompts import _token_slot_system_prompt
        # One character per token: room for the system prompt and one
        # sentence with its reply, not for all nine.
        window = len(_token_slot_system_prompt("English", allow_deletion=False)) + 1500
        model = _FakeModel(positions=window)
        nz = Normalizer(lang="en", backend="llm", backend_config={"model": "Qwen2.5-72B-Instruct",
            "provider": "huggingface", "cache": "none", "on_reject": "copy",
            "batch_sentences": 16})
        provider = _hf_provider(model)
        nz._ensure_backend()._provider = provider
        corpus = [["u", "w" * (5 * i), "."] for i in range(1, 10)]
        out, _ = nz.normalize_tokens(corpus)
        assert out == [["you", "w" * (5 * i), "."] for i in range(1, 10)]
        assert len(model.prompt_lengths) > 1     # the window forced regrouping
        for prompt, new in zip(model.prompt_lengths, model.max_new_tokens):
            assert prompt + new <= window


# ---------------------------------------------------------------------------
# D2. Preflight: unusable token-mode limits are refused before anything runs
# ---------------------------------------------------------------------------

def _no_client(monkeypatch):
    """Fail the test if a provider client is built."""
    from mlnorm.backends.llm import backend as backend_module

    def refuse(*args, **kwargs):
        raise AssertionError("preflight built a provider client")
    monkeypatch.setattr(backend_module, "make_provider", refuse)


def _sdk_importable(monkeypatch, name="openai"):
    """
    Let the preflight import an SDK that may not be installed (core has none).

    An empty module, undone after the test. It has no client class, so a test
    that built a real client would fail on it, not use an installed SDK.
    """
    monkeypatch.setitem(sys.modules, name, ModuleType(name))


def _llm(**cfg):
    config = {"provider": "openai", "model": "gpt-x", "endpoint": _ENDPOINT,
              "cache": "none", "on_reject": "copy", **cfg}
    return LlmBackend(**config)


class TestBudgetPreflight:
    @pytest.mark.parametrize("provider", ["openai", "local", "anthropic"])
    @pytest.mark.parametrize("given, missing", [
        ({}, "context_window_tokens and max_output_tokens are"),
        ({"max_output_tokens": 8192}, "context_window_tokens is"),
        ({"context_window_tokens": 32768}, "max_output_tokens is"),
    ], ids=["both", "window", "output"])
    def test_missing_limits_are_named_before_a_client_is_built(
            self, monkeypatch, provider, given, missing):
        # The SDK check passes; the limits do not.
        _sdk_importable(monkeypatch, "anthropic" if provider == "anthropic" else "openai")
        _no_client(monkeypatch)
        backend = _llm(provider=provider, **given)       # mode: token by default
        with pytest.raises(TokenBudgetConfigError, match=f"{missing} not known"):
            backend.check_requirements()
        assert backend._provider is None

    @pytest.mark.parametrize("provider, sdk, install", [
        ("openai", "openai", "pip install mlnorm-kit[llm]"),
        ("local", "openai", "pip install mlnorm-kit[llm]"),
        ("anthropic", "anthropic", "pip install anthropic"),
    ])
    @pytest.mark.parametrize("mode", ["token", "string"])
    def test_a_missing_sdk_is_named_before_a_client_is_built(
            self, monkeypatch, mode, provider, sdk, install):
        monkeypatch.setitem(sys.modules, sdk, None)     # import fails, installed or not
        _no_client(monkeypatch)
        backend = _llm(provider=provider, mode=mode, **_LIMITS)   # nothing else is wrong
        with pytest.raises(ImportError) as exc:
            backend.check_requirements()
        assert f"The '{sdk}' package is required" in str(exc.value)
        assert install in str(exc.value)
        assert backend._provider is None

    def test_message_names_the_field_and_where_to_set_it(self, monkeypatch):
        _sdk_importable(monkeypatch)
        _no_client(monkeypatch)
        with pytest.raises(TokenBudgetConfigError) as exc:
            _llm(max_output_tokens=8192).check_requirements()
        message = str(exc.value)
        assert "Set context_window_tokens in the LLM config" in message
        assert "--backend-config" in message
        assert "configs/" not in message          # no path that exists only in a checkout

    def test_limits_in_the_config_pass(self, monkeypatch):
        _sdk_importable(monkeypatch)
        _no_client(monkeypatch)
        _llm(**_LIMITS).check_requirements()

    def test_string_config_forced_to_token_mode_is_checked(self, monkeypatch):
        _sdk_importable(monkeypatch)
        _no_client(monkeypatch)
        backend = _llm(mode="string")
        backend.check_requirements()                     # string mode: no limits
        with pytest.raises(TokenBudgetConfigError, match="context_window_tokens"):
            backend.check_requirements(force_token_mode=True)

    def test_huggingface_preflight_loads_no_model(self, monkeypatch):
        pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[llm-huggingface]'")
        pytest.importorskip("transformers", reason="needs transformers: pip install 'mlnorm-kit[llm-huggingface]'")
        _no_client(monkeypatch)
        backend = _llm(provider="huggingface", endpoint=None)
        backend.check_requirements(force_token_mode=True)   # limits come later
        assert backend._provider is None

    def test_token_mode_does_not_check_the_string_fallback(self, monkeypatch):
        _sdk_importable(monkeypatch)
        checked = []
        fallback = SimpleNamespace(check_requirements=lambda: checked.append("fallback"))
        token = _llm(on_reject="ufal", **_LIMITS)
        monkeypatch.setattr(token, "_get_fallback_backend", lambda: fallback)
        token.check_requirements()
        token.check_requirements(force_token_mode=True)
        assert checked == []
        string = _llm(mode="string", on_reject="ufal")
        monkeypatch.setattr(string, "_get_fallback_backend", lambda: fallback)
        string.check_requirements()
        assert checked == ["fallback"]

    def test_normalizer_forwards_the_flag_to_the_llm(self, monkeypatch):
        _sdk_importable(monkeypatch)
        _no_client(monkeypatch)
        nz = Normalizer(lang="en", backend="llm", backend_config={
            "provider": "openai", "model": "gpt-x", "endpoint": _ENDPOINT,
            "mode": "string", "cache": "none", "on_reject": "copy"})
        nz.check_requirements(input_is_tokenized=True)
        with pytest.raises(TokenBudgetConfigError, match="max_output_tokens"):
            nz.check_requirements(input_is_tokenized=True, force_token_mode=True)

    def test_backend_without_the_flag_keeps_its_plain_check(self):
        calls = []

        class PlainBackend:                 # e.g. a third-party plugin
            def supports(self, lang):
                return True

            def check_requirements(self):
                calls.append("plain")

        nz = Normalizer(lang="en", backend="mfr")
        nz._backend = PlainBackend()
        nz.check_requirements(input_is_tokenized=True, force_token_mode=True)
        assert calls == ["plain"]

    @pytest.mark.parametrize("signature, receives", [
        ("positional-only", None), ("keyword", True), ("var-keyword", True),
        ("var-keyword-named-like-the-flag", True),
    ])
    def test_flag_is_passed_only_where_it_can_be_a_keyword(self, signature, receives):
        seen = []
        if signature == "positional-only":
            class Plugin:
                def supports(self, lang):
                    return True

                def check_requirements(self, force_token_mode=None, /):
                    seen.append(force_token_mode)
        elif signature == "keyword":
            class Plugin:
                def supports(self, lang):
                    return True

                def check_requirements(self, *, force_token_mode=None):
                    seen.append(force_token_mode)
        elif signature == "var-keyword":
            class Plugin:
                def supports(self, lang):
                    return True

                def check_requirements(self, **kwargs):
                    seen.append(kwargs.get("force_token_mode"))
        else:
            class Plugin:
                def supports(self, lang):
                    return True

                def check_requirements(self, **force_token_mode):
                    seen.append(force_token_mode.get("force_token_mode"))
        nz = Normalizer(lang="en", backend="mfr")
        nz._backend = Plugin()
        nz.check_requirements(input_is_tokenized=True, force_token_mode=True)
        assert seen == [receives]

    @pytest.mark.parametrize("provider_built", [True, False],
                             ids=["fake-provider", "no-client"])
    def test_punctuation_only_input_with_abstain_below_needs_no_limits(
            self, tmp_path, monkeypatch, provider_built):
        # Nothing to predict: as before, no limits are needed, with or without
        # abstention — whether a provider exists yet or would have to be built
        # from a credential that is not there.
        _no_client(monkeypatch)
        nz = Normalizer(
            lang="en", backend="llm", abstain_below=0.75,
            backend_config={"provider": "openai", "model": "gpt-x",
                            "endpoint": _ENDPOINT, "cache": "none",
                            "on_reject": "copy",
                            "api_key_file": str(tmp_path / "missing.key")})
        fake = ReplyProvider()
        fake.supports_logprobs = True            # abstention is usable with it
        if provider_built:
            nz._ensure_backend()._provider = fake
        out, alignment = nz.normalize_tokens([[".", "!"]])
        assert out == [[".", "!"]]
        assert fake.requests == []
        assert _sources(alignment) == [["passthrough", "passthrough"]]

    @pytest.mark.parametrize("call", ["normalize", "normalize_batch",
                                      "normalize_tokens", "abstain_below"])
    def test_api_names_missing_limits_before_reading_the_credential(
            self, tmp_path, monkeypatch, call):
        # The key file does not exist: reading it first would report a
        # FileNotFoundError instead of the configuration's real problem.
        _no_client(monkeypatch)
        nz = Normalizer(
            lang="en", backend="llm",
            abstain_below=0.5 if call == "abstain_below" else None,
            backend_config={"provider": "openai", "model": "gpt-x",
                            "endpoint": _ENDPOINT, "cache": "none",
                            "on_reject": "copy",
                            "api_key_file": str(tmp_path / "missing.key")})
        run = {"normalize": lambda: nz.normalize("u r late"),
               "normalize_batch": lambda: nz.normalize_batch(["u r late"]),
               "normalize_tokens": lambda: nz.normalize_tokens([["u", "r"]]),
               "abstain_below": lambda: nz.normalize_tokens([["u", "r"]])}[call]
        with pytest.raises(TokenBudgetConfigError,
                           match="context_window_tokens and max_output_tokens are"):
            run()

    def test_cascade_stage_is_checked_by_the_same_rule(self, monkeypatch):
        _sdk_importable(monkeypatch)
        _no_client(monkeypatch)
        stage = {"name": "llm", "provider": "openai", "model": "gpt-x",
                 "endpoint": _ENDPOINT, "cache": "none", "on_reject": "copy"}
        ok = Normalizer(lang="en", backend="cascade",
                        backend_config={"stages": [{**stage, **_LIMITS}]})
        ok.check_requirements(input_is_tokenized=True)
        missing = Normalizer(lang="en", backend="cascade",
                             backend_config={"stages": [stage]})
        with pytest.raises(TokenBudgetConfigError, match="context_window_tokens"):
            missing.check_requirements(input_is_tokenized=True)

    def test_cascade_stage_without_provider_or_model_is_refused(self):
        stage = {"name": "llm", "endpoint": _ENDPOINT, "cache": "none",
                 "on_reject": "copy", **_LIMITS}
        nz = Normalizer(lang="en", backend="cascade",
                        backend_config={"stages": [stage]})
        with pytest.raises(ValueError, match="LLM configuration needs provider and model"):
            nz.check_requirements(input_is_tokenized=True)


# ---------------------------------------------------------------------------
# D3. Token mode is the default for every entry point
# ---------------------------------------------------------------------------

class TestTokenModeByDefault:
    def _nz(self, fake):
        nz = Normalizer(lang="en", backend="llm", backend_config={
            "provider": "openai", "model": "gpt-x", "endpoint": _ENDPOINT,
            "cache": "none", "on_reject": "copy", **_LIMITS})
        nz._ensure_backend()._provider = fake
        return nz

    def test_text_api_uses_the_token_slot_protocol(self):
        fake = ReplyProvider()
        result = self._nz(fake).normalize("u r late")
        assert result.text == "you are late"
        # Every request was a token-slot request, never a sentence rewrite.
        assert fake.requests and all("sentences" in r for r in fake.requests)

    def test_batch_api_uses_the_token_slot_protocol(self):
        fake = ReplyProvider()
        results = self._nz(fake).normalize_batch(["u r late", "gdbye"])
        assert [r.text for r in results] == ["you are late", "goodbye"]
        assert fake.requests and all("sentences" in r for r in fake.requests)

    def test_unanswered_slots_fail_the_text_api(self):
        # Every reply is cut off, recovery included: under the default strict
        # contract the call fails instead of returning copies.
        fake = ReplyProvider(lambda request: (C.TRUNCATED, "length"))
        with pytest.raises(IncompleteGenerationError):
            self._nz(fake).normalize("u r late")
        assert len(fake.requests) >= 2               # first try + recovery


# ---------------------------------------------------------------------------
# E. Runner: a truncated later batch publishes nothing
# ---------------------------------------------------------------------------

class TestRunner:
    @pytest.mark.parametrize("old_output", [False, True])
    def test_later_truncated_batch_publishes_no_output(self, tmp_path, old_output):
        src = tmp_path / "in.tokens.jsonl"
        src.write_text("".join(
            json.dumps({"sentence_idx": i, "tokens": t}, ensure_ascii=False) + "\n"
            for i, t in zip(_IDS, _CORPUS)), encoding="utf-8")
        dst = tmp_path / "out.tokens.jsonl"
        if old_output:
            dst.write_text("old run\n", encoding="utf-8")
        # Complete, valid JSON for every batch; the last one is cut off.
        fake = ReplyProvider(_only_for(15, C.TRUNCATED, "length"))
        report = FileReport(str(src), str(dst))
        with pytest.raises(IncompleteGenerationError, match="sid=15"):
            normalize_tokens_file(_nz(fake), str(src), str(dst), lang="en",
                                  batch_sentences=1, report=report)
        # 15 is asked twice: the cut-off answer and one recovery retry.
        assert [s["sid"] for r in fake.requests for s in r["sentences"]] == _IDS + [15]
        assert report.status == "failed"
        # No temporary output left behind, whatever its naming scheme.
        assert not [p.name for p in tmp_path.iterdir()
                    if p.name.endswith(".tmp") or ".tmp-" in p.name]
        if old_output:
            assert dst.read_text(encoding="utf-8") == "old run\n"
        else:
            assert not dst.exists()

    def test_runner_budget_failure_publishes_no_output(self, tmp_path):
        src = tmp_path / "in.tokens.jsonl"
        src.write_text(
            json.dumps({"sentence_idx": 0, "tokens": ["u"]}) + "\n"
            + json.dumps({"sentence_idx": 1, "tokens": ["x" * 5000, "u"]}) + "\n",
            encoding="utf-8")
        dst = tmp_path / "out.tokens.jsonl"
        fake = ReplyProvider()
        with pytest.raises(TokenBudgetError, match="sid=1"):
            normalize_tokens_file(
                _nz(fake, **_TIGHT),
                str(src), str(dst), lang="en", batch_sentences=1)
        assert len(fake.requests) == 1           # sentence 0 only
        assert not dst.exists()
