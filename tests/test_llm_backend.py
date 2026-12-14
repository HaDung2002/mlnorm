"""Tests for the LLM backend — providers, cache, config, guards, and predict (Phase 3).

All tests use mocked providers; no real API calls are made.
"""

from __future__ import annotations

import json
import os
import tempfile

import pytest

from mlnorm.backend import PredictOptions, _REGISTRY
from mlnorm.backends.llm import (
    LlmBackend,
    LlmConfig,
    _bridge_to_tokens,
    _edit_ratio,
    _postprocess,
    _rejoin_tokens,
)
from mlnorm.backends.llm.cache import LlmCache, NoCache, make_cache
from mlnorm.backends.llm.providers import (
    AnthropicProvider,
    CompletionStatus,
    HuggingFaceProvider,
    LlmProvider,
    LlmResponse,
    OpenAIProvider,
    make_provider,
)
from mlnorm.models import Token, TokenKind


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Dummy endpoint for tests so provider="local" validation passes.
_TEST_ENDPOINT = "http://localhost:9999/v1"


def _tok(text, start=0, end=None, kind=TokenKind.WORD, space_after=True):
    return Token(
        text=text,
        kind=kind,
        start=start,
        end=end if end is not None else start + len(text),
        space_after=space_after,
    )


def _slots(*items):
    """A token-mode response text: ``(sid, id, src, out)`` per item, as JSON."""
    return json.dumps({"items": [
        {"sid": sid, "id": slot, "src": src, "out": out}
        for sid, slot, src, out in items
    ]}, ensure_ascii=False)


def _done(text):
    """A response whose generation the provider confirmed complete."""
    return LlmResponse(text=text, completion=CompletionStatus.COMPLETE,
                       finish_reason="stop")


class MockProvider(LlmProvider):
    """Deterministic mock provider for testing."""

    supports_logprobs = True
    supports_seed = True

    def __init__(self, responses=None, fail_count=0):
        # responses: list of LlmResponse to return in order
        self._responses = list(responses or [])
        self._call_index = 0
        self._fail_count = fail_count
        self._calls: list[dict] = []

    def complete(self, system, user, *, temperature=0.0, seed=None,
                 max_tokens=256, logprobs=False, timeout=None):
        self._calls.append({
            "system": system, "user": user,
            "temperature": temperature, "seed": seed,
            "max_tokens": max_tokens, "logprobs": logprobs,
        })
        if self._fail_count > 0:
            self._fail_count -= 1
            raise ConnectionError("mock failure")
        if self._call_index < len(self._responses):
            resp = self._responses[self._call_index]
            self._call_index += 1
            return resp
        return LlmResponse(text="mock output", prompt_tokens=10, completion_tokens=5)


# ---------------------------------------------------------------------------
# Test LlmConfig
# ---------------------------------------------------------------------------

class TestLlmConfig:
    def test_defaults(self):
        cfg = LlmConfig(provider="openai", model="gpt-x")
        assert cfg.mode == "token"            # string mode is chosen explicitly
        assert (cfg.provider, cfg.model) == ("openai", "gpt-x")
        assert cfg.temperature == 0.0
        assert cfg.seed == 0
        assert cfg.max_tokens == 256
        assert cfg.scoring == "logprobs"
        assert cfg.cache == "sqlite"
        assert cfg.on_reject == "mfr"
        assert cfg.enforce_passthrough is True
        assert cfg.max_edit_ratio == 0.6
        assert cfg.max_len_ratio == 2.0
        assert cfg.device is None
        assert cfg.torch_dtype is None

    def test_custom_values(self):
        cfg = LlmConfig(
            mode="token",
            provider="openai",
            model="gpt-4o",
            temperature=0.3,
            max_retries=2,
            cache="none",
        )
        assert cfg.mode == "token"
        assert cfg.provider == "openai"
        assert cfg.model == "gpt-4o"
        assert cfg.temperature == 0.3
        assert cfg.max_retries == 2
        assert cfg.cache == "none"

    def test_frozen(self):
        cfg = LlmConfig(provider="openai", model="gpt-x")
        with pytest.raises(AttributeError):
            cfg.mode = "string"

    @pytest.mark.parametrize("given, missing", [
        ({}, "provider and model"),
        ({"provider": "openai"}, "model"),
        ({"model": "gpt-x"}, "provider"),
        ({"provider": " ", "model": None}, "provider and model"),
    ])
    def test_provider_and_model_are_required(self, given, missing):
        # No implicit model: the public dataclass refuses one, so an
        # LlmBackend(**asdict(cfg)) round trip cannot introduce one either.
        with pytest.raises(ValueError, match=f"LLM configuration needs {missing} "):
            LlmConfig(context_window_tokens=32768, max_output_tokens=8192, **given)

    def test_asdict_round_trip_keeps_the_explicit_choice(self):
        import dataclasses
        cfg = LlmConfig(provider="openai", model="gpt-x", endpoint=_TEST_ENDPOINT,
                        context_window_tokens=32768, max_output_tokens=8192)
        backend = LlmBackend(**dataclasses.asdict(cfg))
        assert backend.cfg == cfg


# ---------------------------------------------------------------------------
# Test LLM providers
# ---------------------------------------------------------------------------

class TestLlmProviders:
    def test_make_provider_openai(self):
        p = make_provider("openai", "gpt-4o")
        assert isinstance(p, OpenAIProvider)
        assert p.supports_logprobs is True
        assert p.supports_seed is True

    def test_make_provider_local(self):
        p = make_provider("local", "Qwen2.5-72B", endpoint="http://localhost:8000/v1")
        assert isinstance(p, OpenAIProvider)
        assert p.endpoint == "http://localhost:8000/v1"

    def test_make_provider_anthropic(self):
        p = make_provider("anthropic", "claude-sonnet-4-6")
        assert isinstance(p, AnthropicProvider)
        assert p.supports_logprobs is False

    def test_make_provider_huggingface(self):
        p = make_provider("huggingface", "Qwen/Qwen2.5-7B-Instruct")
        assert isinstance(p, HuggingFaceProvider)
        assert p.supports_logprobs is True
        assert p.supports_seed is True
        assert p.model_name == "Qwen/Qwen2.5-7B-Instruct"

    def test_make_provider_huggingface_with_options(self):
        p = make_provider(
            "huggingface", "meta-llama/Llama-3-8B-Instruct",
            device="cpu", torch_dtype="float32",
        )
        assert isinstance(p, HuggingFaceProvider)
        assert p.device == "cpu"
        assert p.torch_dtype == "float32"

    def test_make_provider_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown LLM provider"):
            make_provider("unknown", "model")


# ---------------------------------------------------------------------------
# Test LlmResponse
# ---------------------------------------------------------------------------

class TestLlmResponse:
    def test_fields(self):
        r = LlmResponse(text="hello", logprob=-1.5, prompt_tokens=10, completion_tokens=3)
        assert r.text == "hello"
        assert r.logprob == -1.5
        assert r.prompt_tokens == 10
        assert r.completion_tokens == 3

    def test_defaults(self):
        r = LlmResponse(text="hi")
        assert r.logprob is None
        assert r.prompt_tokens == 0
        assert r.completion_tokens == 0


# ---------------------------------------------------------------------------
# Test cache
# ---------------------------------------------------------------------------

class TestLlmCache:
    def test_round_trip(self, tmp_path):
        cache = LlmCache(str(tmp_path / "test.db"))
        resp = LlmResponse(text="normalized", logprob=-0.5,
                           prompt_tokens=20, completion_tokens=8)
        cache.put("openai", "gpt-4o", "sys", "user", 0.0, 42, 256, resp)
        hit = cache.get("openai", "gpt-4o", "sys", "user", 0.0, 42, 256)
        assert hit is not None
        assert hit.text == "normalized"
        assert hit.logprob == pytest.approx(-0.5)
        assert hit.prompt_tokens == 20
        assert hit.completion_tokens == 8
        cache.close()

    def test_miss(self, tmp_path):
        cache = LlmCache(str(tmp_path / "test.db"))
        result = cache.get("openai", "gpt-4o", "sys", "user", 0.0, 42, 256)
        assert result is None
        cache.close()

    def test_different_params_miss(self, tmp_path):
        cache = LlmCache(str(tmp_path / "test.db"))
        resp = LlmResponse(text="output")
        cache.put("openai", "gpt-4o", "sys", "user", 0.0, 42, 256, resp)
        # Different temperature -> miss
        assert cache.get("openai", "gpt-4o", "sys", "user", 0.5, 42, 256) is None
        # Different seed -> miss
        assert cache.get("openai", "gpt-4o", "sys", "user", 0.0, 99, 256) is None
        cache.close()

    def test_upsert(self, tmp_path):
        cache = LlmCache(str(tmp_path / "test.db"))
        cache.put("openai", "gpt-4o", "sys", "user", 0.0, 0, 256,
                  LlmResponse(text="first"))
        cache.put("openai", "gpt-4o", "sys", "user", 0.0, 0, 256,
                  LlmResponse(text="second"))
        hit = cache.get("openai", "gpt-4o", "sys", "user", 0.0, 0, 256)
        assert hit.text == "second"
        cache.close()


class TestNoCache:
    def test_always_miss(self):
        c = NoCache()
        assert c.get("a", "b", "c", "d", 0.0, 0, 256) is None
        c.put("a", "b", "c", "d", 0.0, 0, 256, LlmResponse(text="x"))
        assert c.get("a", "b", "c", "d", 0.0, 0, 256) is None
        c.close()


class TestMakeCache:
    def test_sqlite(self, tmp_path):
        c = make_cache("sqlite", str(tmp_path / "cache.db"))
        assert isinstance(c, LlmCache)
        c.close()

    def test_none(self):
        c = make_cache("none")
        assert isinstance(c, NoCache)

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown cache type"):
            make_cache("redis")


# ---------------------------------------------------------------------------
# Test post-processing
# ---------------------------------------------------------------------------

class TestPostprocess:
    def test_strips_quotes(self):
        assert _postprocess('"hello world"', "en") == "hello world"

    def test_strips_code_fence(self):
        assert _postprocess("```\nhello world\n```", "en") == "hello world"

    def test_strips_label(self):
        assert _postprocess("Output: hello world", "en") == "hello world"

    def test_nfc_normalization(self):
        import unicodedata
        nfd = unicodedata.normalize("NFD", "caf\u00e9")
        result = _postprocess(nfd, "en")
        assert result == unicodedata.normalize("NFC", "caf\u00e9")

    def test_collapses_spaces(self):
        assert _postprocess("hello   world", "en") == "hello world"

    def test_multiline_takes_first(self):
        assert _postprocess("hello\nThis is commentary.", "en") == "hello"

    def test_empty_string(self):
        assert _postprocess("", "en") == ""

    def test_spaceless_script_thai(self):
        # Thai: spaces between non-Latin chars should be removed
        result = _postprocess("\u0e2a\u0e27\u0e31\u0e2a \u0e14\u0e35", "th")
        assert " " not in result

    def test_preserves_spaces_for_latin(self):
        result = _postprocess("hello world", "en")
        assert result == "hello world"


# ---------------------------------------------------------------------------
# Test edit ratio
# ---------------------------------------------------------------------------

class TestEditRatio:
    def test_identical(self):
        assert _edit_ratio("hello", "hello") == 0.0

    def test_completely_different(self):
        assert _edit_ratio("abc", "xyz") == pytest.approx(1.0)

    def test_empty_source(self):
        assert _edit_ratio("", "abc") == 1.0

    def test_empty_target(self):
        assert _edit_ratio("abc", "") == 1.0

    def test_partial_edit(self):
        ratio = _edit_ratio("hello", "hallo")
        assert 0.0 < ratio < 1.0
        assert ratio == pytest.approx(1 / 5)  # 1 substitution / 5 chars

    def test_insertion(self):
        ratio = _edit_ratio("helo", "hello")
        assert ratio == pytest.approx(1 / 5)  # 1 insertion / max(4,5)


# ---------------------------------------------------------------------------
# Test rejoin tokens
# ---------------------------------------------------------------------------

class TestRejoinTokens:
    def test_basic(self):
        tokens = [
            _tok("hello", space_after=True),
            _tok("world", space_after=False),
        ]
        assert _rejoin_tokens(tokens) == "hello world"

    def test_no_space_after(self):
        tokens = [
            _tok("hello", space_after=False),
            _tok("!", space_after=False),
        ]
        assert _rejoin_tokens(tokens) == "hello!"

    def test_empty(self):
        assert _rejoin_tokens([]) == ""

    def test_single_token(self):
        assert _rejoin_tokens([_tok("hi", space_after=False)]) == "hi"


# ---------------------------------------------------------------------------
# Test bridge_to_tokens
# ---------------------------------------------------------------------------

class TestBridgeToTokens:
    def test_identical_output(self):
        tokens = [_tok("hello", space_after=True), _tok("world", space_after=False)]
        preds = _bridge_to_tokens(tokens, "hello world")
        assert len(preds) == 2
        assert preds[0].output == "hello"
        assert preds[0].candidates[0].source == "copy"
        assert preds[1].output == "world"

    def test_substitution(self):
        tokens = [_tok("u", space_after=True), _tok("ok", space_after=False)]
        preds = _bridge_to_tokens(tokens, "you ok")
        assert preds[0].output == "you"
        assert preds[0].candidates[0].source == "llm"
        assert preds[1].output == "ok"
        assert preds[1].candidates[0].source == "copy"

    def test_fewer_output_words(self):
        tokens = [_tok("a"), _tok("b"), _tok("c", space_after=False)]
        preds = _bridge_to_tokens(tokens, "x y")
        # With DP alignment: 3 inputs, 2 outputs → one is deleted
        assert len(preds) == 3
        outputs = [p.output for p in preds]
        assert "x" in outputs
        assert "y" in outputs
        assert "" in outputs  # one token is deleted

    def test_more_output_words(self):
        tokens = [_tok("gonna", space_after=False)]
        preds = _bridge_to_tokens(tokens, "going to")
        assert "going" in preds[0].output
        assert "to" in preds[0].output

    def test_empty_tokens(self):
        assert _bridge_to_tokens([], "anything") == []

    def test_empty_output(self):
        tokens = [_tok("hello", space_after=False)]
        preds = _bridge_to_tokens(tokens, "")
        assert preds[0].output == "hello"  # fallback to original
        assert preds[0].candidates[0].source == "copy"


# ---------------------------------------------------------------------------
# Test LlmBackend registration and attributes
# ---------------------------------------------------------------------------

class TestLlmBackendAttributes:
    def test_registered(self):
        assert "llm" in _REGISTRY
        assert _REGISTRY["llm"] is LlmBackend

    def test_name(self):
        b = LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", endpoint=_TEST_ENDPOINT, cache="none", on_reject="copy")
        assert b.name == "llm"

    def test_capabilities_string_mode(self):
        b = LlmBackend(mode="string", provider="local", model="Qwen2.5-72B-Instruct", endpoint=_TEST_ENDPOINT, cache="none", on_reject="copy")
        cap = b.capabilities
        assert cap.granularity == "string"
        assert cap.provides_scores is True
        assert cap.provides_candidates is False
        assert cap.supports_context is True
        assert cap.deterministic is False
        assert cap.batchable is True

    def test_capabilities_token_mode(self):
        b = LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", mode="token", endpoint=_TEST_ENDPOINT, cache="none", on_reject="copy")
        assert b.capabilities.granularity == "token"

    def test_capabilities_no_scores(self):
        b = LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", scoring="none", endpoint=_TEST_ENDPOINT, cache="none", on_reject="copy")
        assert b.capabilities.provides_scores is False

    def test_capabilities_requires_network(self):
        b = LlmBackend(model="Qwen2.5-72B-Instruct", provider="openai", cache="none", on_reject="copy")
        assert b.capabilities.requires_network is True

    def test_capabilities_local_no_network(self):
        b = LlmBackend(model="Qwen2.5-72B-Instruct", provider="local", endpoint=_TEST_ENDPOINT, cache="none", on_reject="copy")
        assert b.capabilities.requires_network is False

    def test_capabilities_huggingface_no_network(self):
        b = LlmBackend(model="Qwen2.5-72B-Instruct", provider="huggingface", cache="none", on_reject="copy")
        assert b.capabilities.requires_network is False

    def test_huggingface_config_fields(self):
        b = LlmBackend(
            provider="huggingface",
            model="Qwen/Qwen2.5-7B-Instruct",
            device="cuda",
            torch_dtype="bfloat16",
            cache="none",
            on_reject="copy",
        )
        assert b.cfg.provider == "huggingface"
        assert b.cfg.device == "cuda"
        assert b.cfg.torch_dtype == "bfloat16"

    def test_rejects_unknown_config_keys(self):
        with pytest.raises(ValueError, match="Unknown LLM config key"):
            LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", cache="none", on_reject="copy", unknown_key="value",
                        endpoint=_TEST_ENDPOINT)

    @pytest.mark.parametrize("given", [{}, {"endpoint": None}, {"endpoint": ""},
                                       {"endpoint": "   "}],
                             ids=["omitted", "null", "empty", "blank"])
    def test_rejects_local_without_endpoint(self, given):
        """provider='local' has no default endpoint (L5)."""
        with pytest.raises(ValueError, match="provider 'local' needs an explicit endpoint"):
            LlmBackend(model="Qwen2.5-72B-Instruct", provider="local", cache="none",
                       on_reject="copy", **given)


SECRET = "SECRET-VALUE-NOT-TO-BE-SHOWN"
_BAD_ENDPOINTS = [
    f"https://user:{SECRET}@api.example.com/v1",
    f"https://{SECRET}@api.example.com/v1",
    f"user:{SECRET}@api.example.com:8000/v1",                   # no scheme
    f"https://api.example.com/v1?api_key={SECRET}",
    f"https://api.example.com/v1?key={SECRET}",
    f"https://api.example.com/v1?X-Api-Key={SECRET}",
    f"https://api.example.com/v1?Access_Token={SECRET}",
    f"https://api.example.com/v1?subscription-key={SECRET}",
    f"https://api.example.com/v1?api-version=1&sig={SECRET}",   # SAS signature
    f"https://api.example.com/v1?code={SECRET}",                # Functions key
    f"//user:{SECRET}@api.example.com/v1",                      # scheme-relative
    f"//{SECRET}@api.example.com/v1",
    f"HTTPS://user:{SECRET}@api.example.com/v1",
    f"https:/user:{SECRET}@api.example.com/v1",                 # one slash
    f"https:\\\\user:{SECRET}@api.example.com/v1",              # backslashes
    f"https://user:{SECRET}@[::1/v1",                           # urlsplit rejects it
]
_GOOD_ENDPOINTS = [
    "https://api.openai.com/v1",
    "http://localhost:8000/v1",
    "https://r.openai.azure.com/openai/deployments/d?api-version=2024-02-01",
    "http://127.0.0.1:9/v1?route=a",
    "https://api.example.com/v1/models@latest",                 # '@' after the host
]
_LIMITS = {"context_window_tokens": 4096, "max_output_tokens": 512}


class TestEndpointCredentials:
    """An endpoint carrying credentials is refused before any client exists."""

    @staticmethod
    def _no_provider(monkeypatch):
        import mlnorm.backends.llm.backend as backend_module
        made = []
        monkeypatch.setattr(backend_module, "make_provider",
                            lambda *a, **k: made.append((a, k)))
        return made

    @pytest.mark.parametrize("endpoint", _BAD_ENDPOINTS)
    def test_refused_without_repeating_it(self, endpoint, monkeypatch):
        made = self._no_provider(monkeypatch)
        for build in (
            lambda: LlmConfig(provider="openai", model="m", endpoint=endpoint),
            lambda: LlmBackend(provider="openai", model="m", endpoint=endpoint,
                               cache="none", on_reject="copy"),
        ):
            with pytest.raises(ValueError, match="contains credentials") as exc:
                build()
            message = str(exc.value)
            assert SECRET not in message and "api.example.com" not in message
            assert "api_key_file" in message
        assert made == []

    @pytest.mark.parametrize("endpoint", _GOOD_ENDPOINTS)
    def test_an_endpoint_without_credentials_is_kept_as_given(self, endpoint):
        backend = LlmBackend(provider="openai", model="m", endpoint=endpoint,
                             cache="none", on_reject="copy")
        assert backend.cfg.endpoint == endpoint

    @pytest.mark.parametrize("call", ["normalize", "normalize_tokens"])
    def test_the_api_refuses_before_any_client_or_request(self, monkeypatch, call):
        from mlnorm.normalizer import Normalizer
        made = self._no_provider(monkeypatch)
        nz = Normalizer("en", backend="llm", backend_config={
            "provider": "openai", "model": "m", "endpoint": _BAD_ENDPOINTS[3],
            "cache": "none", **_LIMITS})
        with pytest.raises(ValueError, match="contains credentials") as exc:
            if call == "normalize":
                nz.normalize("u r late")
            else:
                nz.normalize_tokens([["u", "r"]])
        assert SECRET not in str(exc.value) and made == []

    def test_a_cascade_stage_is_refused_the_same_way(self, monkeypatch):
        from mlnorm.normalizer import Normalizer
        made = self._no_provider(monkeypatch)
        nz = Normalizer("en", backend="cascade", backend_config={"stages": [
            {"name": "llm", "provider": "openai", "model": "m",
             "endpoint": _BAD_ENDPOINTS[0], "cache": "none", **_LIMITS}]})
        with pytest.raises(ValueError, match="contains credentials") as exc:
            nz.check_requirements(input_is_tokenized=True)
        assert SECRET not in str(exc.value) and made == []


# ---------------------------------------------------------------------------
# L5: the endpoint a run uses is resolved once, per provider
# ---------------------------------------------------------------------------

OPENAI_API = "https://api.openai.com/v1"

# Not usable as a base URL; refused without quoting them. "//host" has no
# scheme, so the SDK cannot send to it either.
_MALFORMED_ENDPOINTS = [
    "//api.example.com/v1",
    "localhost:8000/v1",
    "ftp://files.example.com/v1",
    "http:///v1",
    "http://h.example.com:99999/v1",
    "http://h.example.com /v1",
    "http://h.example.com/v1\n",
]

_LOOPBACK = ["http://localhost:8000/v1", "http://LOCALHOST:8000/v1",
             "http://127.0.0.1:8000/v1", "http://127.0.0.2:8000/v1",
             "http://[::1]:8000/v1", "http://[::ffff:127.0.0.1]:8000/v1"]
# Hosts that are not this machine, whatever the URL contains.
_NOT_LOOPBACK = ["http://localhost.evil.example/v1", "http://evil.example/localhost/v1",
                 "http://evil.example/v1?host=127.0.0.1", "http://127.0.0.1.nip.io/v1",
                 "http://my-localhost:8000/v1", "http://0.0.0.0:8000/v1",
                 "http://[::]:8000/v1", "http://10.0.0.5:8000/v1", OPENAI_API]


@pytest.fixture
def fake_openai(monkeypatch):
    """An in-process 'openai' SDK: records each client's arguments and calls."""
    import sys
    import types
    from types import SimpleNamespace

    clients = []

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.max_retries = kwargs.get("max_retries")
            self.calls = []
            clients.append(self)
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            self.calls.append(kwargs)
            message = SimpleNamespace(content="ok", refusal=None)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=message, finish_reason="stop", logprobs=None)], usage=None)

    class FakeHttpClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    module = types.ModuleType("openai")
    module.OpenAI = FakeOpenAI
    module.DefaultHttpxClient = FakeHttpClient
    monkeypatch.setitem(sys.modules, "openai", module)
    return clients


class TestEndpointResolution:
    """Which address a run sends to, and that client, cache and checkpoint agree on it."""

    @pytest.mark.parametrize("given", [{}, {"endpoint": None}], ids=["omitted", "null"])
    def test_openai_without_endpoint_is_the_openai_api(self, given):
        assert LlmConfig(provider="openai", model="m", **given).endpoint == OPENAI_API
        assert make_provider("openai", "m", **given).endpoint == OPENAI_API

    @pytest.mark.parametrize("given", [{}, {"endpoint": None}], ids=["omitted", "null"])
    def test_the_client_gets_it_whatever_OPENAI_BASE_URL_says(
            self, fake_openai, monkeypatch, given):
        monkeypatch.setenv("OPENAI_BASE_URL", "http://elsewhere.example/v1")
        backend = LlmBackend(provider="openai", model="m", cache="none", **given, **_LIMITS)
        backend._get_provider()._get_client()
        assert fake_openai[-1].kwargs["base_url"] == OPENAI_API

    def test_the_real_sdk_keeps_the_explicit_base_url(self, monkeypatch):
        """The SDK reads OPENAI_BASE_URL only when no base_url is given (no request is sent)."""
        pytest.importorskip("openai", reason="needs the openai SDK: pip install 'mlnorm-kit[llm]'")
        monkeypatch.setenv("OPENAI_BASE_URL", "http://elsewhere.example/v1")
        client = make_provider("openai", "m", api_key="sk-test-not-a-key")._get_client()
        assert str(client.base_url).rstrip("/") == OPENAI_API

    @pytest.mark.parametrize("provider, endpoint", [
        ("openai", "https://proxy.example.com/v1"),
        ("openai", "http://127.0.0.1:8000/v1"),
        ("local", "http://127.0.0.1:8000/v1"),
        ("local", "http://gpu-server.example:8000/v1"),
    ])
    def test_an_explicit_endpoint_is_kept_and_reaches_the_client(
            self, fake_openai, provider, endpoint):
        backend = LlmBackend(provider=provider, model="m", endpoint=endpoint,
                             cache="none", **_LIMITS)
        assert backend.cfg.endpoint == endpoint
        backend._get_provider()._get_client()
        assert fake_openai[-1].kwargs["base_url"] == endpoint

    @pytest.mark.parametrize("given", [{}, {"endpoint": None}, {"endpoint": ""}],
                             ids=["omitted", "null", "empty"])
    def test_local_without_endpoint_is_refused_before_any_client(
            self, fake_openai, monkeypatch, given):
        import mlnorm.backends.llm.backend as backend_module
        made = []
        monkeypatch.setattr(backend_module, "make_provider",
                            lambda *a, **k: made.append((a, k)))
        with pytest.raises(ValueError, match="provider 'local' needs an explicit endpoint"):
            LlmBackend(provider="local", model="m", cache="none", **given, **_LIMITS)
        with pytest.raises(ValueError, match="provider 'local' needs an explicit endpoint"):
            make_provider("local", "m", endpoint=given.get("endpoint"))
        assert made == [] and fake_openai == []

    def test_openai_with_an_empty_endpoint_is_refused(self):
        with pytest.raises(ValueError, match="'openai' endpoint is empty"):
            LlmConfig(provider="openai", model="m", endpoint="  ")

    @pytest.mark.parametrize("provider", ["openai", "local"])
    @pytest.mark.parametrize("endpoint", _MALFORMED_ENDPOINTS)
    def test_a_malformed_endpoint_is_refused_without_quoting_it(self, provider, endpoint):
        with pytest.raises(ValueError, match="endpoint is not usable") as exc:
            LlmConfig(provider=provider, model="m", endpoint=endpoint)
        assert endpoint.strip() not in str(exc.value)

    def test_credentials_are_refused_before_the_shape_is_judged(self):
        """A malformed URL holding a key gets the credential message, which never quotes it."""
        with pytest.raises(ValueError, match="contains credentials") as exc:
            LlmConfig(provider="local", model="m", endpoint=f"//user:{SECRET}@host/v1")
        assert SECRET not in str(exc.value)

    def test_omitted_and_written_out_default_are_the_same_run(self):
        """Same config, cache key and checkpoint identity: nothing tells them apart."""
        from mlnorm.checkpoint import backend_identity
        from mlnorm.normalizer import Normalizer
        omitted = {"provider": "openai", "model": "m", "cache": "none", **_LIMITS}
        written = {**omitted, "endpoint": OPENAI_API}
        nz_omitted = Normalizer("en", backend="llm", backend_config=omitted)
        nz_written = Normalizer("en", backend="llm", backend_config=written)
        a, b = nz_omitted._ensure_backend(), nz_written._ensure_backend()
        assert a.cfg == b.cfg
        key = ("sys", "user", 64, False, "proto", True, None)
        assert a._cache_key_args(*key) == b._cache_key_args(*key)
        assert a._cache_key_args(*key)[1]["endpoint"] == OPENAI_API
        assert backend_identity(nz_omitted, lang="en") == backend_identity(nz_written, lang="en")
        assert backend_identity(nz_omitted, lang="en")["config"]["endpoint"] == OPENAI_API

    @pytest.mark.parametrize("endpoint", _LOOPBACK)
    def test_offline_policy_allows_a_loopback_host(self, fake_openai, monkeypatch, endpoint):
        monkeypatch.setenv("MLNORM_NETWORK_POLICY", "offline")
        provider = make_provider("local", "m", endpoint=endpoint)
        assert provider.complete("sys", "user").text == "ok"
        assert fake_openai[-1].kwargs["base_url"] == endpoint and len(fake_openai[-1].calls) == 1

    @pytest.mark.parametrize("endpoint", _NOT_LOOPBACK)
    @pytest.mark.parametrize("policy", ["offline", "explicit"])
    def test_offline_policy_blocks_any_other_host(self, fake_openai, monkeypatch, endpoint, policy):
        monkeypatch.setenv("MLNORM_NETWORK_POLICY", policy)
        provider = make_provider("local", "m", endpoint=endpoint)
        with pytest.raises(RuntimeError, match="Network access is restricted") as exc:
            provider.complete("sys", "user")
        assert fake_openai == []                          # no client, no request
        host = endpoint.split("//", 1)[1].split("/", 1)[0]
        assert host not in str(exc.value)

    def test_unspecified_host_gets_the_loopback_hint(self, fake_openai, monkeypatch):
        monkeypatch.setenv("MLNORM_NETWORK_POLICY", "offline")
        with pytest.raises(RuntimeError, match="use http://127.0.0.1"):
            make_provider("local", "m", endpoint="http://0.0.0.0:8000/v1").complete("s", "u")

    def test_auto_policy_allows_a_remote_host(self, fake_openai, monkeypatch):
        monkeypatch.setenv("MLNORM_NETWORK_POLICY", "auto")
        assert make_provider("openai", "m").complete("sys", "user").text == "ok"
        assert fake_openai[-1].kwargs["base_url"] == OPENAI_API

    @pytest.mark.parametrize("provider, endpoint, remote", [
        ("openai", None, True), ("openai", "http://127.0.0.1:8000/v1", False),
        ("local", "http://127.0.0.2:8000/v1", False), ("local", "http://[::1]:8000/v1", False),
        ("local", "http://10.0.0.5:8000/v1", True),
        ("local", "http://localhost.evil.example/v1", True),
        ("anthropic", None, True), ("huggingface", None, False),
    ])
    def test_requires_network_follows_the_host(self, provider, endpoint, remote):
        given = {} if endpoint is None else {"endpoint": endpoint}
        backend = LlmBackend(provider=provider, model="m", cache="none", **given, **_LIMITS)
        assert backend.capabilities.requires_network is remote

    @pytest.mark.parametrize("provider", ["anthropic", "huggingface"])
    @pytest.mark.parametrize("given, recorded", [
        ({}, "http://localhost:8000/v1"),                 # as recorded before L5
        ({"endpoint": None}, None),
        ({"endpoint": "http://anything.example/v1"}, "http://anything.example/v1"),
    ], ids=["omitted", "null", "explicit"])
    def test_providers_that_ignore_the_endpoint_record_it_as_before(
            self, provider, given, recorded):
        from mlnorm.checkpoint import backend_identity
        from mlnorm.normalizer import Normalizer
        nz = Normalizer("en", backend="llm", backend_config={
            "provider": provider, "model": "m", "cache": "none", **given, **_LIMITS})
        backend = nz._ensure_backend()
        assert backend.cfg.endpoint == recorded
        assert backend_identity(nz, lang="en")["config"]["endpoint"] == recorded
        key = ("sys", "user", 64, False, "proto", True, None)
        assert backend._cache_key_args(*key)[1]["endpoint"] == recorded

    def test_providers_that_ignore_the_endpoint_still_ignore_it(self):
        anthropic = make_provider("anthropic", "claude-x", endpoint="http://anything.example/v1")
        assert isinstance(anthropic, AnthropicProvider) and not hasattr(anthropic, "endpoint")
        hf = make_provider("huggingface", "org/model", endpoint="http://anything.example/v1")
        assert not hasattr(hf, "endpoint")


class TestLoopbackHttpClient:
    """
    A loopback endpoint is allowed offline because nothing leaves the machine;
    its HTTP client keeps it that way: no proxy from the environment, and no
    redirect followed. Remote endpoints keep the SDK's own client.
    """

    @pytest.mark.parametrize("endpoint", _LOOPBACK)
    def test_a_loopback_client_takes_no_proxy_and_follows_no_redirect(self, fake_openai, endpoint):
        make_provider("local", "m", endpoint=endpoint)._get_client()
        http_client = fake_openai[-1].kwargs["http_client"]
        assert http_client.kwargs == {"trust_env": False, "follow_redirects": False}

    @pytest.mark.parametrize("endpoint", _NOT_LOOPBACK)
    def test_a_remote_client_is_the_sdk_default(self, fake_openai, endpoint):
        make_provider("local", "m", endpoint=endpoint)._get_client()
        assert "http_client" not in fake_openai[-1].kwargs

    # -- with the real SDK and HTTP servers on this machine --------------------

    _CHAT = json.dumps({
        "id": "c1", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }).encode()

    @staticmethod
    def _server(reply):
        """An HTTP server on 127.0.0.1 that records request targets and answers with *reply*."""
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        seen = []

        class Handler(BaseHTTPRequestHandler):
            def _answer(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                seen.append(self.path)
                status, headers, body = reply()
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = do_CONNECT = _answer

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server, seen

    @staticmethod
    def _real_sdk():
        pytest.importorskip("openai", reason="needs the openai SDK: pip install 'mlnorm-kit[llm]'")
        pytest.importorskip("httpx", reason="needs httpx (installed with openai): pip install 'mlnorm-kit[llm]'")

    @pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
    def test_a_proxy_in_the_environment_does_not_carry_the_request(self, monkeypatch, host):
        self._real_sdk()
        target, to_target = self._server(
            lambda: (200, {"Content-Type": "application/json"}, self._CHAT))
        proxy, to_proxy = self._server(lambda: (502, {}, b"proxy"))
        try:
            for var in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy",
                        "ALL_PROXY", "all_proxy"):
                monkeypatch.setenv(var, f"http://127.0.0.1:{proxy.server_port}")
            for var in ("NO_PROXY", "no_proxy"):
                monkeypatch.delenv(var, raising=False)
            monkeypatch.setenv("MLNORM_NETWORK_POLICY", "offline")
            provider = make_provider("local", "m", api_key="not-a-real-key",
                                     endpoint=f"http://{host}:{target.server_port}/v1")
            assert provider.complete("sys", "user").text == "ok"
            assert to_target == ["/v1/chat/completions"] and to_proxy == []
        finally:
            target.shutdown()
            proxy.shutdown()

    @pytest.mark.parametrize("status", [301, 302, 307, 308])
    def test_a_redirect_is_not_followed(self, monkeypatch, status):
        """The other server stands in for any host the local one could point to."""
        self._real_sdk()
        import openai
        other, to_other = self._server(
            lambda: (200, {"Content-Type": "application/json"}, self._CHAT))
        target, to_target = self._server(lambda: (status, {
            "Location": f"http://127.0.0.1:{other.server_port}/v1/chat/completions"}, b""))
        try:
            monkeypatch.setenv("MLNORM_NETWORK_POLICY", "offline")
            provider = make_provider("local", "m", api_key="not-a-real-key",
                                     endpoint=f"http://127.0.0.1:{target.server_port}/v1")
            with pytest.raises(openai.APIStatusError) as exc:
                provider.complete("sys", "user")
            assert exc.value.status_code == status
            assert to_target == ["/v1/chat/completions"] and to_other == []
        finally:
            target.shutdown()
            other.shutdown()

    def test_the_real_sdk_client_settings(self, monkeypatch):
        self._real_sdk()
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
        loopback = make_provider("local", "m", api_key="not-a-real-key",
                                 endpoint="http://127.0.0.1:8000/v1")._get_client()._client
        assert loopback.trust_env is False and loopback.follow_redirects is False
        remote = make_provider("openai", "m", api_key="not-a-real-key")._get_client()._client
        assert remote.trust_env is True                   # unchanged: the SDK default


class TestProviderAndModelRequired:
    """No placeholder provider or model is ever sent a request."""

    @pytest.mark.parametrize("given, missing", [
        ({}, "provider and model"),
        ({"provider": "openai"}, "model"),
        ({"model": "gpt-x"}, "provider"),
    ])
    def test_missing_fields_are_named(self, given, missing):
        with pytest.raises(ValueError, match=f"LLM configuration needs {missing} "):
            LlmBackend(cache="none", on_reject="copy", **given)

    @pytest.mark.parametrize("field", ["provider", "model"])
    @pytest.mark.parametrize("value", [None, "", "   "])
    def test_empty_values_are_refused(self, field, value):
        cfg = {"provider": "openai", "model": "gpt-x", field: value}
        with pytest.raises(ValueError, match=f"needs {field} "):
            LlmBackend(cache="none", on_reject="copy", **cfg)

    def test_explicit_values_are_used(self):
        b = LlmBackend(provider="openai", model="gpt-x", cache="none", on_reject="copy")
        assert (b.cfg.provider, b.cfg.model) == ("openai", "gpt-x")


# ---------------------------------------------------------------------------
# Test LlmBackend guards
# ---------------------------------------------------------------------------

class TestLlmBackendGuards:
    def _make_backend(self, **overrides):
        defaults = {"provider": "local", "model": "Qwen2.5-72B-Instruct", "cache": "none", "on_reject": "copy", "endpoint": _TEST_ENDPOINT}
        defaults.update(overrides)
        return LlmBackend(**defaults)

    def test_edit_ratio_rejects(self):
        b = self._make_backend(max_edit_ratio=0.3)
        out, accepted = b._apply_guards(
            "hello world", "completely different text entirely", "en", 0.9,
        )
        assert not accepted

    def test_edit_ratio_accepts(self):
        b = self._make_backend(max_edit_ratio=0.5)
        out, accepted = b._apply_guards(
            "hello world", "hello World", "en", 0.9,
        )
        assert accepted

    def test_len_ratio_rejects(self):
        b = self._make_backend(max_len_ratio=1.5)
        out, accepted = b._apply_guards(
            "short", "this is a very long output string that exceeds ratio", "en", 0.9,
        )
        assert not accepted

    def test_len_ratio_accepts(self):
        b = self._make_backend(max_len_ratio=2.0)
        out, accepted = b._apply_guards(
            "hello world", "hello big world", "en", 0.9,
        )
        assert accepted

    def test_abstain_below_rejects(self):
        b = self._make_backend(abstain_below=0.7)
        out, accepted = b._apply_guards(
            "hello", "hallo", "en", 0.5,
        )
        assert not accepted

    def test_abstain_below_accepts(self):
        b = self._make_backend(abstain_below=0.3)
        out, accepted = b._apply_guards(
            "hello", "hallo", "en", 0.5,
        )
        assert accepted

    def test_all_guards_disabled(self):
        b = self._make_backend(
            max_edit_ratio=None, max_len_ratio=None,
            abstain_below=None, enforce_passthrough=False,
        )
        out, accepted = b._apply_guards(
            "hi", "completely unrelated output", "en", 0.0,
        )
        assert accepted

    def test_passthrough_enforcement(self):
        b = self._make_backend(enforce_passthrough=True)
        tokens = [
            _tok("check", kind=TokenKind.WORD),
            _tok("@user", kind=TokenKind.MENTION),
            _tok("out", kind=TokenKind.WORD),
        ]
        # @user is preserved -> no warning/rejection
        out, accepted = b._apply_guards(
            "check @user out", "check @user out", "en", 0.9, tokens,
        )
        assert accepted
        assert "@user" in out

    def test_empty_input_no_crash(self):
        b = self._make_backend()
        out, accepted = b._apply_guards("", "", "en", 0.5)
        assert accepted


# ---------------------------------------------------------------------------
# Test LlmBackend predict_string with mocked provider
# ---------------------------------------------------------------------------

class TestLlmBackendPredictString:
    def _make_backend_with_mock(self, responses, **cfg_overrides):
        defaults = {"mode": "string", "provider": "local", "model": "Qwen2.5-72B-Instruct",
            "cache": "none",
            "on_reject": "copy",
            "max_edit_ratio": None,
            "max_len_ratio": None,
            "enforce_passthrough": False,
            "endpoint": _TEST_ENDPOINT,
        }
        defaults.update(cfg_overrides)
        b = LlmBackend(**defaults)
        b._provider = MockProvider(responses)
        return b

    def test_basic_string_prediction(self):
        b = self._make_backend_with_mock([
            LlmResponse(text="you want to go", prompt_tokens=10, completion_tokens=5),
        ])
        tokens = [
            _tok("u", 0, 1),
            _tok("wanna", 2, 7),
            _tok("go", 8, 10, space_after=False),
        ]
        results = b.predict_string([tokens], "en")
        assert len(results) == 1
        assert results[0] == "you want to go"

    def test_empty_sentence(self):
        b = self._make_backend_with_mock([])
        results = b.predict_string([[]], "en")
        assert results == [""]

    def test_multiple_sentences_sequential(self):
        b = self._make_backend_with_mock([
            LlmResponse(text="hello world"),
            LlmResponse(text="goodbye"),
        ], batch_sentences=1)
        sentences = [
            [_tok("helo", 0, 4, space_after=True), _tok("wrld", 5, 9, space_after=False)],
            [_tok("gdbye", 0, 5, space_after=False)],
        ]
        results = b.predict_string(sentences, "en")
        assert len(results) == 2
        assert results[0] == "hello world"
        assert results[1] == "goodbye"

    def test_multiple_sentences_batched(self):
        b = self._make_backend_with_mock([
            LlmResponse(text="[1] hello world\n[2] goodbye"),
        ], batch_sentences=16)
        sentences = [
            [_tok("helo", 0, 4, space_after=True), _tok("wrld", 5, 9, space_after=False)],
            [_tok("gdbye", 0, 5, space_after=False)],
        ]
        results = b.predict_string(sentences, "en")
        assert len(results) == 2
        assert results[0] == "hello world"
        assert results[1] == "goodbye"

    def test_batched_missing_entry_falls_back(self):
        # Model only outputs sentence [1], missing [2] -> fallback for [2]
        b = self._make_backend_with_mock([
            LlmResponse(text="[1] hello world"),
        ], batch_sentences=16, on_reject="copy")
        sentences = [
            [_tok("helo", 0, 4, space_after=True), _tok("wrld", 5, 9, space_after=False)],
            [_tok("gdbye", 0, 5, space_after=False)],
        ]
        results = b.predict_string(sentences, "en")
        assert len(results) == 2
        assert results[0] == "hello world"
        assert results[1] == "gdbye"  # fallback to copy

    def test_postprocessing_applied(self):
        b = self._make_backend_with_mock([
            LlmResponse(text='"hello world"'),  # quotes should be stripped
        ])
        tokens = [_tok("helo", 0, 4, space_after=True), _tok("wrld", 5, 9, space_after=False)]
        results = b.predict_string([tokens], "en")
        assert results[0] == "hello world"

    def test_guard_rejection_falls_back_to_copy(self):
        b = self._make_backend_with_mock(
            [LlmResponse(text="completely different unrelated text that is way too long")],
            max_edit_ratio=0.3,
            on_reject="copy",
        )
        tokens = [_tok("hello", space_after=False)]
        results = b.predict_string([tokens], "en")
        assert results[0] == "hello"  # fallback to copy

    def test_provider_failure_falls_back(self):
        b = self._make_backend_with_mock([], on_reject="copy")
        b._provider = MockProvider(fail_count=99)  # always fails
        tokens = [_tok("hello", space_after=False)]
        results = b.predict_string([tokens], "en")
        assert results[0] == "hello"  # fallback to copy on error

    def test_usage_tracking(self):
        b = self._make_backend_with_mock([
            LlmResponse(text="output", prompt_tokens=15, completion_tokens=3),
        ])
        tokens = [_tok("input", space_after=False)]
        b.predict_string([tokens], "en")
        assert b.total_prompt_tokens == 15
        assert b.total_completion_tokens == 3
        assert b.total_calls == 1


# ---------------------------------------------------------------------------
# Test LlmBackend predict (token-level via bridge)
# ---------------------------------------------------------------------------

class TestLlmBackendPredict:
    def _make_backend_with_mock(self, responses, **cfg_overrides):
        defaults = {"provider": "local", "model": "Qwen2.5-72B-Instruct",
            "cache": "none",
            "on_reject": "copy",
            "max_edit_ratio": None,
            "max_len_ratio": None,
            "enforce_passthrough": False,
            "endpoint": _TEST_ENDPOINT,
            # Token mode budgets requests against the model's limits.
            "context_window_tokens": 32768,
            "max_output_tokens": 8192,
        }
        defaults.update(cfg_overrides)
        b = LlmBackend(**defaults)
        b._provider = MockProvider(responses)
        return b

    def test_string_mode_bridges_to_tokens(self):
        b = self._make_backend_with_mock([
            LlmResponse(text="you ok"),
        ], mode="string")
        tokens = [_tok("u", 0, 1), _tok("ok", 2, 4, space_after=False)]
        result = b.predict([tokens], "en", PredictOptions())
        assert len(result) == 1
        assert len(result[0]) == 2
        assert result[0][0].output == "you"
        assert result[0][0].backend == "llm"
        assert result[0][1].output == "ok"

    def test_token_mode_basic(self):
        b = self._make_backend_with_mock(
            [_done(_slots((0, 0, "u", "you"), (0, 1, "ok", "ok")))],
            mode="token",
        )
        tokens = [_tok("u", 0, 1), _tok("ok", 2, 4, space_after=False)]
        result = b.predict([tokens], "en", PredictOptions())
        assert len(result) == 1
        assert len(result[0]) == 2
        assert result[0][0].output == "you"
        assert result[0][1].output == "ok"

    def test_empty_input(self):
        b = self._make_backend_with_mock([], mode="string")
        result = b.predict([], "en", PredictOptions())
        assert result == []

    def test_force_token_mode_uses_token_prompt(self):
        """force_token_mode in PredictOptions bypasses string mode."""
        b = self._make_backend_with_mock(
            [_done(_slots((0, 0, "u", "you"), (0, 1, "ok", "ok")))],
            # mode is "string" (default), but force_token_mode overrides
        )
        tokens = [_tok("u", 0, 1), _tok("ok", 2, 4, space_after=False)]
        result = b.predict([tokens], "en", PredictOptions(force_token_mode=True))
        assert len(result) == 1
        assert result[0][0].output == "you"
        assert result[0][1].output == "ok"

    def test_token_mode_no_edit_guard_by_default(self):
        """Token mode uses token_max_edit_ratio (None) instead of max_edit_ratio."""
        b = self._make_backend_with_mock(
            [_done(_slots((0, 0, "wanna", "want to go")))],
            mode="token",
            max_edit_ratio=0.6,  # string guard is strict
            # token_max_edit_ratio defaults to None (disabled)
        )
        # "wanna" -> "want to go" has a huge edit ratio but should pass
        tokens = [_tok("wanna", 0, 5, space_after=False)]
        result = b.predict([tokens], "en", PredictOptions())
        assert result[0][0].output == "want to go"

    def test_token_mode_batched(self):
        """Token mode batches multiple sentences into one API call."""
        b = self._make_backend_with_mock(
            [_done(_slots(
                (0, 0, "u", "you"), (0, 1, "ok", "ok"),
                (1, 0, "gdbye", "goodbye"),
            ))],
            mode="token",
            batch_sentences=16,
        )
        sent1 = [_tok("u", 0, 1), _tok("ok", 2, 4, space_after=False)]
        sent2 = [_tok("gdbye", 0, 5, space_after=False)]
        result = b.predict([sent1, sent2], "en", PredictOptions())
        assert len(result) == 2
        assert result[0][0].output == "you"
        assert result[0][1].output == "ok"
        assert result[1][0].output == "goodbye"

    def test_token_mode_sequential_with_batch_1(self):
        """batch_sentences=1 uses sequential path (one call per sentence)."""
        b = self._make_backend_with_mock(
            [
                _done(_slots((0, 0, "u", "you"), (0, 1, "ok", "ok"))),
                _done(_slots((1, 0, "gdbye", "goodbye"))),
            ],
            mode="token",
            batch_sentences=1,
        )
        sent1 = [_tok("u", 0, 1), _tok("ok", 2, 4, space_after=False)]
        sent2 = [_tok("gdbye", 0, 5, space_after=False)]
        result = b.predict([sent1, sent2], "en", PredictOptions())
        assert len(result) == 2
        assert result[0][0].output == "you"
        assert result[1][0].output == "goodbye"


# ---------------------------------------------------------------------------
# Test LlmBackend with cache integration
# ---------------------------------------------------------------------------

class TestLlmBackendCache:
    def test_cache_hit_avoids_provider_call(self, tmp_path):
        cache_path = str(tmp_path / "test.db")
        b = LlmBackend(mode="string", provider="local", model="Qwen2.5-72B-Instruct",
            cache="sqlite", cache_path=cache_path,
            on_reject="copy",
            max_edit_ratio=None, max_len_ratio=None,
            enforce_passthrough=False,
            endpoint=_TEST_ENDPOINT,
        )
        mock = MockProvider([
            LlmResponse(text="first call"),
            LlmResponse(text="should not happen"),
        ])
        b._provider = mock

        tokens = [_tok("hello", space_after=False)]
        r1 = b.predict_string([tokens], "en")
        r2 = b.predict_string([tokens], "en")
        assert r1 == r2
        assert mock._call_index == 1  # only called once
        b.unload("en")


# ---------------------------------------------------------------------------
# Test LlmBackend system prompt
# ---------------------------------------------------------------------------

class TestLlmBackendPrompts:
    def test_system_prompt_contains_language(self):
        b = LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", endpoint=_TEST_ENDPOINT, cache="none", on_reject="copy")
        prompt = b._build_system_prompt("en")
        assert "English" in prompt

    def test_system_prompt_unknown_language(self):
        b = LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", endpoint=_TEST_ENDPOINT, cache="none", on_reject="copy")
        prompt = b._build_system_prompt("xx")
        assert "xx" in prompt

    def test_user_prompt_contains_input(self):
        b = LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", endpoint=_TEST_ENDPOINT, cache="none", on_reject="copy")
        prompt = b._build_user_prompt("hello world", "en")
        assert "hello world" in prompt
        assert "Input:" in prompt
        assert "Output:" in prompt


# ---------------------------------------------------------------------------
# Test config validation (8.1 + 8.2)
# ---------------------------------------------------------------------------

class TestConfigValidation:
    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="Invalid mode"):
            LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", mode="tokne", endpoint=_TEST_ENDPOINT,
                        cache="none", on_reject="copy")

    def test_invalid_scoring_raises(self):
        with pytest.raises(ValueError, match="Invalid scoring"):
            LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", scoring="self-consistency", endpoint=_TEST_ENDPOINT,
                        cache="none", on_reject="copy")

    def test_invalid_on_reject_raises(self):
        with pytest.raises(ValueError, match="Invalid on_reject"):
            LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", on_reject="foo", endpoint=_TEST_ENDPOINT, cache="none")

    def test_invalid_cache_raises(self):
        with pytest.raises(ValueError, match="Invalid cache"):
            LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", cache="redis", endpoint=_TEST_ENDPOINT, on_reject="copy")

    def test_batch_sentences_zero_raises(self):
        with pytest.raises(ValueError, match="batch_sentences must be >= 1"):
            LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", batch_sentences=0, endpoint=_TEST_ENDPOINT,
                        cache="none", on_reject="copy")

    def test_max_retries_zero_raises(self):
        with pytest.raises(ValueError, match="max_retries must be >= 1"):
            LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", max_retries=0, endpoint=_TEST_ENDPOINT,
                        cache="none", on_reject="copy")

    def test_negative_temperature_raises(self):
        with pytest.raises(ValueError, match="temperature must be >= 0"):
            LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", temperature=-1.0, endpoint=_TEST_ENDPOINT,
                        cache="none", on_reject="copy")

    def test_invalid_provider_raises(self):
        with pytest.raises(ValueError, match="Invalid provider"):
            LlmBackend(model="Qwen2.5-72B-Instruct", provider="gemini", cache="none", on_reject="copy")

    def test_local_json_schema_is_opt_in(self):
        options = {"provider": "local", "model": "local-model", "endpoint": _TEST_ENDPOINT}
        assert LlmBackend(**options).cfg.structured_output == "none"
        backend = LlmBackend(**options, structured_output="json_schema")
        assert backend.cfg.structured_output == "json_schema"

    @pytest.mark.parametrize("provider", ["anthropic", "huggingface"])
    def test_json_schema_rejects_other_providers(self, provider):
        with pytest.raises(ValueError, match=rf"structured_output='json_schema'.*{provider}"):
            LlmBackend(provider=provider, model="test-model", structured_output="json_schema")

    def test_unimplemented_shots_raises(self):
        with pytest.raises(NotImplementedError, match="shots.*not yet implemented"):
            LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", shots=10, endpoint=_TEST_ENDPOINT,
                        cache="none", on_reject="copy")

    def test_unimplemented_prompt_pack_raises(self):
        with pytest.raises(NotImplementedError, match="prompt_pack.*not yet implemented"):
            LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", prompt_pack="/some/path", endpoint=_TEST_ENDPOINT,
                        cache="none", on_reject="copy")

    def test_unimplemented_sem_floor_raises(self):
        with pytest.raises(NotImplementedError, match="sem_floor.*not yet implemented"):
            LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", sem_floor=0.8, endpoint=_TEST_ENDPOINT,
                        cache="none", on_reject="copy")

    def test_default_unimplemented_values_ok(self):
        """Default values for unimplemented fields should not raise."""
        b = LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", endpoint=_TEST_ENDPOINT, cache="none", on_reject="copy")
        assert b.cfg.shots == 0
        assert b.cfg.sem_floor is None

    def test_invalid_torch_dtype_raises(self):
        with pytest.raises(ValueError, match="Invalid torch_dtype"):
            LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", torch_dtype="int8", endpoint=_TEST_ENDPOINT,
                        cache="none", on_reject="copy")

    def test_invalid_max_edit_ratio_raises(self):
        with pytest.raises(ValueError, match="max_edit_ratio must be in"):
            LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", max_edit_ratio=1.5, endpoint=_TEST_ENDPOINT,
                        cache="none", on_reject="copy")


# ---------------------------------------------------------------------------
# Test passthrough guard rejection (8.3)
# ---------------------------------------------------------------------------

class TestPassthroughGuardReject:
    def test_missing_mention_rejects_output(self):
        from mlnorm.backends.llm.guards import _enforce_passthrough
        tokens = [
            _tok("check", kind=TokenKind.WORD),
            _tok("@user", kind=TokenKind.MENTION),
            _tok("out", kind=TokenKind.WORD),
        ]
        result, accepted = _enforce_passthrough(
            "check @user out", "check out", tokens,
        )
        assert not accepted
        assert result == "check @user out"  # reverted to input

    def test_present_mention_accepts(self):
        from mlnorm.backends.llm.guards import _enforce_passthrough
        tokens = [
            _tok("check", kind=TokenKind.WORD),
            _tok("@user", kind=TokenKind.MENTION),
        ]
        result, accepted = _enforce_passthrough(
            "check @user", "check @user", tokens,
        )
        assert accepted

    def test_guard_integration_rejects_and_falls_back(self):
        """Full guard pipeline should reject when passthrough token is missing."""
        b = LlmBackend(mode="string", provider="local", model="Qwen2.5-72B-Instruct",
            endpoint=_TEST_ENDPOINT, cache="none", on_reject="copy",
            enforce_passthrough=True, max_edit_ratio=None, max_len_ratio=None,
        )
        b._provider = MockProvider([
            LlmResponse(text="check out"),  # missing @user
        ])
        tokens = [
            _tok("check", kind=TokenKind.WORD),
            _tok("@user", kind=TokenKind.MENTION),
            _tok("out", kind=TokenKind.WORD),
        ]
        results = b.predict_string([tokens], "en")
        # Should fall back to copy since @user was dropped
        assert results[0] == "check @user out"


# ---------------------------------------------------------------------------
# Test monotonic bridge alignment (8.4)
# ---------------------------------------------------------------------------

class TestMonotonicBridge:
    def test_split_alignment(self):
        """1:N split: 'wanna' -> 'want to' should align correctly."""
        tokens = [_tok("wanna", space_after=True), _tok("go", space_after=False)]
        preds = _bridge_to_tokens(tokens, "want to go")
        assert len(preds) == 2
        # "wanna" should get "want to" (split)
        assert "want" in preds[0].output
        assert "to" in preds[0].output
        assert preds[1].output == "go"

    def test_merge_alignment(self):
        """N:1 merge: 'gon na' -> 'gonna' should align correctly."""
        tokens = [_tok("gon", space_after=True), _tok("na", space_after=False)]
        preds = _bridge_to_tokens(tokens, "gonna")
        assert len(preds) == 2
        # One token should get "gonna", the other should be empty (merge tail)
        outputs = [p.output for p in preds]
        assert "gonna" in outputs

    def test_simple_substitution(self):
        """1:1 sub: 'u' -> 'you'."""
        tokens = [_tok("u", space_after=True), _tok("ok", space_after=False)]
        preds = _bridge_to_tokens(tokens, "you ok")
        assert preds[0].output == "you"
        assert preds[1].output == "ok"
        assert preds[1].candidates[0].source == "copy"

    def test_identical_copy(self):
        tokens = [_tok("hello", space_after=True), _tok("world", space_after=False)]
        preds = _bridge_to_tokens(tokens, "hello world")
        assert all(p.candidates[0].source == "copy" for p in preds)

    def test_empty_output_copies(self):
        tokens = [_tok("hello", space_after=False)]
        preds = _bridge_to_tokens(tokens, "")
        assert preds[0].output == "hello"
        assert preds[0].candidates[0].source == "copy"


# ---------------------------------------------------------------------------
# Test cache key isolation (8.6a)
# ---------------------------------------------------------------------------

class TestCacheKeyIsolation:
    def test_different_endpoint_different_key(self, tmp_path):
        """Two different endpoints should not share cached responses."""
        cache = LlmCache(str(tmp_path / "test.db"))
        resp = LlmResponse(text="response_a")
        cache.put("local", "model", "sys", "user", 0.0, 0, 256, resp,
                  endpoint="http://server-a:8000/v1")
        hit = cache.get("local", "model", "sys", "user", 0.0, 0, 256,
                        endpoint="http://server-b:8000/v1")
        assert hit is None  # different endpoint -> miss
        hit = cache.get("local", "model", "sys", "user", 0.0, 0, 256,
                        endpoint="http://server-a:8000/v1")
        assert hit is not None  # same endpoint -> hit
        cache.close()

    def test_different_logprobs_different_key(self, tmp_path):
        """Request with vs without logprobs should not share cache."""
        cache = LlmCache(str(tmp_path / "test.db"))
        resp_no_lp = LlmResponse(text="output", logprob=None)
        cache.put("openai", "gpt-4o", "sys", "user", 0.0, 0, 256,
                  resp_no_lp, logprobs=False)
        hit = cache.get("openai", "gpt-4o", "sys", "user", 0.0, 0, 256,
                        logprobs=True)
        assert hit is None  # logprobs=True vs False -> miss
        cache.close()

    def test_default_kwargs_round_trip(self, tmp_path):
        """Cache calls with default endpoint=None and logprobs=False round-trip correctly."""
        cache = LlmCache(str(tmp_path / "test.db"))
        resp = LlmResponse(text="output")
        cache.put("openai", "gpt-4o", "sys", "user", 0.0, 0, 256, resp)
        hit = cache.get("openai", "gpt-4o", "sys", "user", 0.0, 0, 256)
        assert hit is not None
        assert hit.text == "output"
        cache.close()


# ---------------------------------------------------------------------------
# Test cache thread safety (Fix #1)
# ---------------------------------------------------------------------------

class TestCacheThreadSafety:
    def test_concurrent_access_no_error(self, tmp_path):
        """Multiple threads can read/write the cache without ProgrammingError."""
        import threading

        cache = LlmCache(str(tmp_path / "thread_test.db"), wal_mode=True)
        errors: list[Exception] = []

        def worker(tid):
            try:
                for i in range(10):
                    key = f"user_prompt_{tid}_{i}"
                    resp = LlmResponse(text=f"response_{tid}_{i}")
                    cache.put("local", "model", "sys", key, 0.0, 0, 256, resp)
                    hit = cache.get("local", "model", "sys", key, 0.0, 0, 256)
                    assert hit is not None
                    assert hit.text == f"response_{tid}_{i}"
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == [], f"Thread errors: {errors}"
        cache.close()


# ---------------------------------------------------------------------------
# Test passthrough boundary matching (Fix #4)
# ---------------------------------------------------------------------------

class TestPassthroughBoundaryMatching:
    def test_substring_mention_rejects(self):
        """@ann should NOT be found in output containing @anna."""
        from mlnorm.backends.llm.guards import _enforce_passthrough
        tokens = [
            _tok("hey", kind=TokenKind.WORD),
            _tok("@ann", kind=TokenKind.MENTION),
        ]
        _, accepted = _enforce_passthrough("hey @ann", "hey @anna", tokens)
        assert not accepted

    def test_exact_mention_accepts(self):
        """@ann should be found when output has exact @ann."""
        from mlnorm.backends.llm.guards import _enforce_passthrough
        tokens = [
            _tok("hey", kind=TokenKind.WORD),
            _tok("@ann", kind=TokenKind.MENTION),
        ]
        _, accepted = _enforce_passthrough("hey @ann", "hey @ann", tokens)
        assert accepted

    def test_duplicate_mention_requires_both(self):
        """Two @u tokens in input require two @u occurrences in output."""
        from mlnorm.backends.llm.guards import _enforce_passthrough
        tokens = [
            _tok("@u", kind=TokenKind.MENTION),
            _tok("and", kind=TokenKind.WORD),
            _tok("@u", kind=TokenKind.MENTION),
        ]
        # Only one @u in output — should reject
        _, accepted = _enforce_passthrough("@u and @u", "@u and me", tokens)
        assert not accepted

    def test_duplicate_mention_both_present(self):
        """Two @u tokens with two @u occurrences in output should accept."""
        from mlnorm.backends.llm.guards import _enforce_passthrough
        tokens = [
            _tok("@u", kind=TokenKind.MENTION),
            _tok("and", kind=TokenKind.WORD),
            _tok("@u", kind=TokenKind.MENTION),
        ]
        _, accepted = _enforce_passthrough("@u and @u", "@u and @u", tokens)
        assert accepted

    def test_number_substring_rejects(self):
        """100 should not match in '2100'."""
        from mlnorm.backends.llm.guards import _enforce_passthrough
        tokens = [
            _tok("costs", kind=TokenKind.WORD),
            _tok("100", kind=TokenKind.NUMBER),
        ]
        _, accepted = _enforce_passthrough("costs 100", "costs 2100", tokens)
        assert not accepted


# ---------------------------------------------------------------------------
# Test DP aligner middle deletion (Fix #2)
# ---------------------------------------------------------------------------

class TestDPAlignerMiddleDeletion:
    def test_middle_word_deleted(self):
        """'I really go' -> 'I go' should delete 'really', not misalign."""
        tokens = [
            _tok("I", space_after=True),
            _tok("really", space_after=True),
            _tok("go", space_after=False),
        ]
        preds = _bridge_to_tokens(tokens, "I go")
        assert preds[0].output == "I"
        assert preds[1].output == ""   # "really" deleted
        assert preds[2].output == "go"

    def test_leading_word_deleted(self):
        """'the cat sat' -> 'cat sat' should delete 'the'."""
        tokens = [
            _tok("the", space_after=True),
            _tok("cat", space_after=True),
            _tok("sat", space_after=False),
        ]
        preds = _bridge_to_tokens(tokens, "cat sat")
        assert preds[0].output == ""   # "the" deleted
        assert preds[1].output == "cat"
        assert preds[2].output == "sat"


# ---------------------------------------------------------------------------
# Test retryable error classification (Fix #6)
# ---------------------------------------------------------------------------

class TestRetryableErrors:
    def _make_backend_with_mock(self, **cfg_overrides):
        defaults = {"mode": "string", "provider": "local", "model": "Qwen2.5-72B-Instruct",
            "cache": "none", "on_reject": "copy",
            "max_edit_ratio": None, "max_len_ratio": None,
            "enforce_passthrough": False, "endpoint": _TEST_ENDPOINT,
        }
        defaults.update(cfg_overrides)
        return LlmBackend(**defaults)

    def test_non_retryable_error_raises_immediately(self):
        """ValueError from provider should not be retried."""
        b = self._make_backend_with_mock(max_retries=4)

        class BadProvider(LlmProvider):
            supports_logprobs = False
            supports_seed = False
            call_count = 0

            def complete(self, *a, **kw):
                self.call_count += 1
                raise ValueError("invalid param")

        bp = BadProvider()
        b._provider = bp
        tokens = [_tok("hello", space_after=False)]
        with pytest.raises(ValueError, match="invalid param"):
            b.predict_string([tokens], "en")
        assert bp.call_count == 1  # not retried

    def test_retryable_error_is_retried(self):
        """ConnectionError should be retried up to max_retries then fall back."""
        b = self._make_backend_with_mock(max_retries=3)
        mock = MockProvider(fail_count=99)
        b._provider = mock
        tokens = [_tok("hello", space_after=False)]
        results = b.predict_string([tokens], "en")
        # All 3 attempts failed -> fell back to copy
        assert results[0] == "hello"
        assert len(mock._calls) == 3  # retried max_retries times


# ---------------------------------------------------------------------------
# predict_text() — authoritative string output (string mode)
# ---------------------------------------------------------------------------

class TestLlmBackendPredictText:
    def _backend(self, responses, **overrides):
        defaults = {"mode": "string", "provider": "local", "model": "Qwen2.5-72B-Instruct",
            "cache": "none",
            "on_reject": "copy",
            "max_edit_ratio": None,
            "max_len_ratio": None,
            "enforce_passthrough": False,
            "endpoint": _TEST_ENDPOINT,
            "batch_sentences": 1,
        }
        defaults.update(overrides)
        b = LlmBackend(**defaults)
        b._provider = MockProvider(responses)
        return b

    def test_returns_text_predictions(self):
        b = self._backend([
            LlmResponse(text="you want to go", prompt_tokens=1, completion_tokens=1),
        ])
        tokens = [_tok("u", 0, 1), _tok("wanna", 2, 7),
                  _tok("go", 8, 10, space_after=False)]
        out = b.predict_text([tokens], "en")
        assert len(out) == 1
        assert out[0].text == "you want to go"
        assert out[0].alignment_fidelity == "derived"

    def test_derived_tokens_align_one_per_input_token(self):
        b = self._backend([
            LlmResponse(text="you want to go", prompt_tokens=1, completion_tokens=1),
        ])
        tokens = [_tok("u", 0, 1), _tok("wanna", 2, 7),
                  _tok("go", 8, 10, space_after=False)]
        out = b.predict_text([tokens], "en")
        assert len(out[0].derived_tokens) == len(tokens)
        assert [p.token_index for p in out[0].derived_tokens] == [0, 1, 2]

    def test_model_spacing_survives_end_to_end(self):
        """
        The whole point of predict_text: the model's spacing is preserved.

        Rebuilding from the bridged tokens would re-impose the input's
        space_after pattern and produce "Hey!Are you there?".
        """
        from mlnorm.normalizer import Normalizer

        nz = Normalizer(lang="en", backend="llm", backend_config={"mode": "string", "provider": "local", "model": "Qwen2.5-72B-Instruct",
            "cache": "none", "on_reject": "copy", "max_edit_ratio": None,
            "max_len_ratio": None, "enforce_passthrough": False,
            "endpoint": _TEST_ENDPOINT, "batch_sentences": 1,
        })
        backend = nz._ensure_backend()
        backend._provider = MockProvider([
            LlmResponse(text="Hey! Are you there?", prompt_tokens=1, completion_tokens=1),
        ])
        result = nz.normalize("hey!!!u there")
        assert result.text == "Hey! Are you there?"
        assert result.text_source == "backend"
        assert result.tokens  # derived view is still attached


# ---------------------------------------------------------------------------
# Document context (SS3.4)
# ---------------------------------------------------------------------------

class TestLlmDocumentContext:
    def _backend(self, n_responses=3, **overrides):
        defaults = {"mode": "string", "provider": "local", "model": "Qwen2.5-72B-Instruct",
            "cache": "none",
            "on_reject": "copy",
            "max_edit_ratio": None,
            "max_len_ratio": None,
            "enforce_passthrough": False,
            "endpoint": _TEST_ENDPOINT,
            "batch_sentences": 1,
        }
        defaults.update(overrides)
        b = LlmBackend(**defaults)
        b._provider = MockProvider([
            LlmResponse(text=f"out {i}", prompt_tokens=1, completion_tokens=1)
            for i in range(n_responses)
        ])
        return b

    def test_capability_declared_for_string_mode(self):
        b = self._backend()
        assert b.capabilities.supports_document_context is True

    def test_capability_absent_in_token_mode(self):
        b = self._backend(mode="token")
        assert b.capabilities.supports_document_context is False

    def test_prompt_unchanged_without_context(self):
        b = self._backend()
        sents = [[_tok("hello", 0, 5, space_after=False)]]
        b.predict_text(sents, "en")
        call = b._provider._calls[0]
        assert "Context:" not in call["user"]

    def test_previous_sentence_enters_prompt(self):
        from mlnorm.backend import Context

        b = self._backend()
        sents = [
            [_tok("bs", 0, 2, space_after=False)],
            [_tok("ok", 0, 2, space_after=False)],
        ]
        b.predict_text(sents, "en", None, Context(doc_sentences=sents, sentence_index=0))
        first, second = b._provider._calls[0], b._provider._calls[1]
        assert "Context:" not in first["user"]      # nothing precedes sentence 0
        assert "Context: bs" in second["user"]      # sentence 0 precedes sentence 1

    def test_context_rule_added_to_system_prompt(self):
        from mlnorm.backend import Context

        b = self._backend()
        sents = [[_tok("ok", 0, 2, space_after=False)]]
        b.predict_text(sents, "en", None, Context(doc_sentences=sents, sentence_index=0))
        assert "part of a longer document" in b._provider._calls[0]["system"]


class TestLlmDocumentContextAcrossBatches:
    """
    Document context must survive the backend's own prompt batching.

    With ``batch_sentences=2`` and three sentences, the second API call used
    to receive only its own sentence while the system prompt still claimed
    it was reading a document.
    """

    def _backend(self, batch_sentences, n_responses=4):
        b = LlmBackend(mode="string", provider="local", model="Qwen2.5-72B-Instruct",
            cache="none", on_reject="copy", max_edit_ratio=None,
            max_len_ratio=None, enforce_passthrough=False,
            endpoint=_TEST_ENDPOINT, batch_sentences=batch_sentences,
        )
        b._provider = MockProvider([
            LlmResponse(text=f"[1] out{i}\n[2] out{i}b",
                        prompt_tokens=1, completion_tokens=1)
            for i in range(n_responses)
        ])
        return b

    def _sentences(self, *texts):
        return [
            [_tok(word, i, i + len(word), space_after=(w < len(text.split()) - 1))
             for i, (w, word) in enumerate(enumerate(text.split()))]
            for text in texts
        ]

    def test_later_batch_carries_preceding_sentences(self):
        from mlnorm.backend import Context

        b = self._backend(batch_sentences=2)
        sents = self._sentences("first sentence", "second sentence", "third sentence")
        b.predict_text(
            sents, "en", None,
            Context(doc_sentences=sents, sentence_index=0,
                    sentence_positions=(0, 1, 2)),
        )
        calls = b._provider._calls
        assert len(calls) == 2
        assert "Context:" not in calls[0]["user"]      # nothing precedes batch 1
        assert "Context: first sentence second sentence" in calls[1]["user"]

    def test_no_context_block_without_document(self):
        b = self._backend(batch_sentences=2)
        sents = self._sentences("first sentence", "second sentence", "third sentence")
        b.predict_text(sents, "en")
        assert all("Context:" not in c["user"] for c in b._provider._calls)

    def test_history_from_earlier_calls_is_used(self):
        """Sentences from a previous chunk reach the prompt."""
        from mlnorm.backend import Context

        b = self._backend(batch_sentences=2)
        earlier = self._sentences("older sentence")
        current = self._sentences("newer sentence")
        b.predict_text(
            current, "en", None,
            Context(doc_sentences=earlier + current, sentence_index=1,
                    sentence_positions=(1,)),
        )
        assert "Context: older sentence" in b._provider._calls[0]["user"]


class TestLlmDocumentSession:
    """End-to-end: a chunked document keeps its history across calls."""

    def test_session_carries_history_between_chunks(self):
        from mlnorm.normalizer import Normalizer

        nz = Normalizer(lang="en", backend="llm", backend_config={"mode": "string", "provider": "local", "model": "Qwen2.5-72B-Instruct",
            "cache": "none", "on_reject": "copy", "max_edit_ratio": None,
            "max_len_ratio": None, "enforce_passthrough": False,
            "endpoint": _TEST_ENDPOINT, "batch_sentences": 2,
        })
        backend = nz._ensure_backend()
        backend._provider = MockProvider([
            LlmResponse(text=f"[1] a{i}\n[2] b{i}", prompt_tokens=1, completion_tokens=1)
            for i in range(4)
        ])

        session = nz.document_session(lang="en")
        session.normalize(["first sentence", "second sentence"])
        session.normalize(["third sentence", "fourth sentence"])

        calls = backend._provider._calls
        assert "Context:" not in calls[0]["user"]
        assert "Context: first sentence second sentence" in calls[1]["user"]
