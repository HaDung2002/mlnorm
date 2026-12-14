"""
Regression tests for L09 of the LLM token-normalization audit — caching and
recovery from failed requests — and the retry-budget policy.

Everything runs through ``Normalizer.normalize_tokens()`` or the runner, with
the real ``OpenAIProvider`` and openai SDK talking to an in-process
``httpx.MockTransport``. Sockets are blocked: nothing can reach a network.
The mock answers from fixed tables; it never reads the prompt.

Before the fix: a ``complete`` response with a missing target was cached
before validation and replayed on every later run; SDK connection/rate-limit
errors were never retried by the toolkit (``max_retries`` ignored them), while
a file-system ``OSError`` was; and a rejected response had no bounded retry or
split.
"""

from __future__ import annotations

import json
import socket
import sqlite3
from email.utils import format_datetime
from datetime import datetime, timedelta, timezone

import pytest

httpx = pytest.importorskip("httpx", reason="needs httpx (installed with openai): pip install 'mlnorm-kit[llm]'")
openai = pytest.importorskip("openai", reason="needs openai: pip install 'mlnorm-kit[llm]'")

from mlnorm.backends.llm import backend as backend_module          # noqa: E402
from mlnorm.backends.llm.backend import ProviderUnavailableError   # noqa: E402
from mlnorm.backends.llm.parsing import TokenSlotProtocolError     # noqa: E402
from mlnorm.backends.llm.providers import (                        # noqa: E402
    CompletionStatus, IncompleteGenerationError, LlmProvider, LlmResponse,
    OpenAIProvider,
)
from mlnorm.llm_trace import LlmTraceError, TraceWriter, load_trace, slot_report  # noqa: E402
from mlnorm.normalizer import Normalizer                            # noqa: E402
from mlnorm.runners import FileReport, normalize_tokens_file        # noqa: E402

ENDPOINT = "http://localhost:9999/v1"
LEX = {"u": "you", "r": "are", "wanna": "want to", "gdbye": "goodbye", "cu": "see you"}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setenv("MLNORM_NETWORK_POLICY", "offline")   # localhost only

    def refuse(*args, **kwargs):
        raise AssertionError("real network access attempted")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def waits(monkeypatch):
    """Record backoff waits instead of sleeping."""
    seen: list[float] = []
    monkeypatch.setattr(backend_module.time, "sleep", seen.append)
    return seen


def answer(request, *, drop=(), dup=(), bad_src=(), only_changed=False):
    items = []
    for s in request["sentences"]:
        for t in s["targets"]:
            key = (s["sid"], t["id"])
            out = LEX.get(t["src"], t["src"])
            if key in drop or (only_changed and out == t["src"]):
                continue
            item = {"sid": s["sid"], "id": t["id"],
                    "src": t["src"] + "?" if key in bad_src else t["src"], "out": out}
            items.append(item)
            if key in dup:
                items.append(dict(item))
    return json.dumps({"items": items}, ensure_ascii=False)


def body(content, finish="stop"):
    return {"id": "chatcmpl-test", "object": "chat.completion", "created": 0,
            "model": "gpt-4o-mini-2024-07-18",
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


class Server:
    """
    The mock API. *script* decides each reply from (call number, request):
    an ``httpx.Response``, an exception to raise, or response text.
    """

    def __init__(self, script=None):
        self.script = script or (lambda n, request: answer(request))
        self.bodies: list[dict] = []

    def handler(self, request):
        payload = json.loads(request.content)
        self.bodies.append(payload)
        user = json.loads(payload["messages"][1]["content"])
        result = self.script(len(self.bodies), user)
        if isinstance(result, BaseException):
            raise result
        if isinstance(result, httpx.Response):
            return result
        if isinstance(result, tuple):
            return httpx.Response(200, json=body(*result))
        return httpx.Response(200, json=body(result))

    def requests(self):
        return [json.loads(b["messages"][1]["content"]) for b in self.bodies]


@pytest.fixture
def server(monkeypatch):
    """
    Serve the production client: OpenAIProvider._get_client builds the
    client as in a real run (max_retries=0 included); only the HTTP transport
    is swapped for the mock.
    """
    srv = Server()
    real = openai.OpenAI
    built = []

    def client(*args, **kwargs):
        built.append(dict(kwargs))
        kwargs["http_client"] = httpx.Client(transport=httpx.MockTransport(srv.handler))
        kwargs.setdefault("api_key", "test-key-not-secret")
        return real(*args, **kwargs)
    monkeypatch.setattr(openai, "OpenAI", client)
    srv.built = built
    return srv


def nz_for(**cfg):
    config = {"provider": "openai", "model": "gpt-4o-mini-2024-07-18",
              "endpoint": ENDPOINT, "mode": "token", "cache": "none",
              "on_reject": "copy", "context_window_tokens": 128000,
              "max_output_tokens": 16384, "structured_output": "json_schema",
              "batch_sentences": 1, "max_retries": 3, "scoring": "none", **cfg}
    return Normalizer(lang="en", backend="llm", backend_config=config)


def status(code, headers=None):
    return httpx.Response(code, headers=headers or {},
                          json={"error": {"message": "mock", "type": "x"}})


def completion_rows(path):
    with sqlite3.connect(path) as conn:
        return conn.execute("SELECT response_text FROM completion_cache_v2").fetchall()


# ---------------------------------------------------------------------------
# A. One retry layer
# ---------------------------------------------------------------------------

class TestRetryLayer:
    def test_production_client_does_not_retry_by_itself(self, server):
        nz_for().normalize_tokens([["u"]])
        assert server.built and all(k["max_retries"] == 0 for k in server.built)

    def test_request_body_is_unchanged_for_gpt4o_mini(self, server):
        nz_for().normalize_tokens([["u", "late"]])
        [sent] = server.bodies
        assert set(sent) == {"model", "messages", "temperature", "max_tokens",
                             "seed", "response_format"}
        assert (sent["model"], sent["temperature"], sent["seed"]) == (
            "gpt-4o-mini-2024-07-18", 0.0, 0)


# ---------------------------------------------------------------------------
# B. Transient vs permanent provider failures, Retry-After, total budget
# ---------------------------------------------------------------------------

TRANSIENT = {
    "connect": lambda: httpx.ConnectError("mock: refused"),
    "timeout": lambda: httpx.ReadTimeout("mock: slow"),
    "429": lambda: status(429),
    "500": lambda: status(500),
    "503": lambda: status(503),
    "408": lambda: status(408),
}


class TestProviderFailures:
    @pytest.mark.parametrize("kind", sorted(TRANSIENT))
    def test_transient_failures_are_retried_within_the_budget(self, server, waits, kind):
        server.script = lambda n, r: TRANSIENT[kind]() if n <= 2 else answer(r)
        out, _ = nz_for(max_retries=3).normalize_tokens([["u"]])
        assert out == [["you"]]
        assert len(server.bodies) == 3                  # 2 failures + success
        assert len(waits) == 2

    @pytest.mark.parametrize("code, error", [
        (400, "BadRequestError"), (401, "AuthenticationError"),
        (403, "PermissionDeniedError"), (404, "NotFoundError"),
        (422, "UnprocessableEntityError"),
    ])
    def test_permanent_failures_are_not_retried(self, server, waits, code, error):
        server.script = lambda n, r: status(code)
        with pytest.raises(getattr(openai, error)):
            nz_for(max_retries=4).normalize_tokens([["u"]])
        assert len(server.bodies) == 1 and waits == []

    def test_permanent_failure_is_not_a_fallback_even_when_lenient(self, server, waits):
        server.script = lambda n, r: status(401)
        with pytest.raises(openai.AuthenticationError):
            nz_for(max_retries=4).normalize_tokens([["u"]], strict=False)
        assert len(server.bodies) == 1

    def test_offline_policy_is_a_configuration_error_not_retried(self, server, waits, monkeypatch):
        with pytest.raises(RuntimeError, match="Network access is restricted"):
            nz_for(endpoint="https://api.openai.com/v1", max_retries=4).normalize_tokens([["u"]])
        assert server.bodies == [] and waits == []

    def test_file_system_error_is_not_retried(self, waits):
        class Broken(LlmProvider):
            supports_json_schema = True
            calls = 0

            def complete(self, system, user, **kwargs):
                Broken.calls += 1
                raise FileNotFoundError("model file missing")
        nz = nz_for(max_retries=4)
        nz._ensure_backend()._provider = Broken()
        with pytest.raises(FileNotFoundError):
            nz.normalize_tokens([["u"]])
        assert Broken.calls == 1 and waits == []

    @pytest.mark.parametrize("headers, wait", [
        ({"retry-after": "7"}, 7.0),
        ({"retry-after-ms": "1500"}, 1.5),
        ({"retry-after": "0"}, 0.0),
    ])
    def test_retry_after_is_honoured(self, server, waits, headers, wait):
        server.script = lambda n, r: status(429, headers) if n == 1 else answer(r)
        assert nz_for().normalize_tokens([["u"]])[0] == [["you"]]
        assert waits == [wait]

    def test_retry_after_http_date(self, server, waits):
        when = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
        server.script = lambda n, r: status(503, {"retry-after": when}) if n == 1 else answer(r)
        assert nz_for().normalize_tokens([["u"]])[0] == [["you"]]
        assert len(waits) == 1 and 20 <= waits[0] <= 31

    def test_retry_after_beyond_the_limit_stops_retrying(self, server, waits):
        server.script = lambda n, r: status(429, {"retry-after": "900"})
        with pytest.raises(ProviderUnavailableError, match="1 attempt"):
            nz_for(max_retries=4).normalize_tokens([["u"]])
        assert len(server.bodies) == 1 and waits == []

    def test_total_attempt_budget_is_enforced(self, server, waits):
        server.script = lambda n, r: status(429)
        with pytest.raises(ProviderUnavailableError, match="4 attempt\\(s\\) counted by mlnorm"):
            nz_for(max_retries=4).normalize_tokens([["u"]])
        # Exactly max_retries HTTP requests: no hidden SDK retries on top.
        assert len(server.bodies) == 4 and len(waits) == 3

    def test_exhausted_budget_is_a_fallback_only_when_lenient(self, server, waits):
        server.script = lambda n, r: status(503)
        out, alignment = nz_for(max_retries=2).normalize_tokens([["u", "late"]], strict=False)
        assert out == [["u", "late"]]
        assert [e["candidate_source"] for e in alignment[0]["tokens"]] == ["fallback", "fallback"]


# ---------------------------------------------------------------------------
# C. Cache: only validated responses, a hit validated again
# ---------------------------------------------------------------------------

class TestValidatedCache:
    def test_miss_then_hit(self, server, tmp_path):
        path = str(tmp_path / "c.sqlite")
        assert nz_for(cache="sqlite", cache_path=path).normalize_tokens([["u"]])[0] == [["you"]]
        assert nz_for(cache="sqlite", cache_path=path).normalize_tokens([["u"]])[0] == [["you"]]
        assert len(server.bodies) == 1 and len(completion_rows(path)) == 1

    @pytest.mark.parametrize("bad", ["missing", "duplicate", "src", "copy-omitted"])
    def test_complete_but_invalid_response_is_never_cached_or_replayed(self, server, tmp_path, bad):
        options = {"missing": {"drop": {(0, 1)}}, "duplicate": {"dup": {(0, 0)}},
                   "src": {"bad_src": {(0, 1)}}, "copy-omitted": {"only_changed": True}}[bad]
        server.script = lambda n, r: answer(r, **options)
        path = str(tmp_path / "c.sqlite")
        for run in (1, 2):
            with pytest.raises(TokenSlotProtocolError):
                nz_for(cache="sqlite", cache_path=path).normalize_tokens([["u", "late"]])
            # Each run asks the provider itself (first answer + one recovery
            # retry): nothing rejected was cached to be replayed.
            assert len(server.bodies) == 2 * run
        assert completion_rows(path) == []

    def test_legacy_invalid_entry_is_discarded_and_replaced(self, server, tmp_path):
        path = str(tmp_path / "c.sqlite")
        # Write the entry the way older code did: cached before validation.
        good = nz_for(cache="sqlite", cache_path=path)
        good.normalize_tokens([["u", "late"]])
        [(valid,)] = completion_rows(path)
        request = server.requests()[0]
        with sqlite3.connect(path) as conn:
            conn.execute("UPDATE completion_cache_v2 SET response_text = ?",
                         (answer(request, drop={(0, 1)}),))
        server.bodies.clear()
        out, _ = nz_for(cache="sqlite", cache_path=path).normalize_tokens([["u", "late"]])
        assert out == [["you", "late"]]
        assert len(server.bodies) == 1                   # one fresh call
        assert completion_rows(path) == [(valid,)]       # the bad entry is gone
        server.bodies.clear()
        nz_for(cache="sqlite", cache_path=path).normalize_tokens([["u", "late"]])
        assert server.bodies == []                       # and the good one is replayed


# ---------------------------------------------------------------------------
# D. Bounded recovery: retry, then split; strict failure at the end
# ---------------------------------------------------------------------------

CORPUS = [["u", ".", "wanna"], ["r", "late"], ["gdbye"]]
IDS = [10, 12, 15]


def invalid_when_batched(n, request):
    """The model fumbles any request holding more than one sentence."""
    if len(request["sentences"]) > 1:
        return answer(request, drop={(request["sentences"][-1]["sid"],
                                      request["sentences"][-1]["targets"][0]["id"])})
    return answer(request)


class TestRecovery:
    def test_rejected_batch_is_split_and_addresses_preserved(self, server):
        server.script = invalid_when_batched
        out, _ = nz_for(batch_sentences=8).normalize_tokens(CORPUS, sentence_ids=IDS)
        assert out == [["you", ".", "want to"], ["are", "late"], ["goodbye"]]
        requests = server.requests()
        # The batch, one retry of it, then each sentence alone.
        assert [[s["sid"] for s in r["sentences"]] for r in requests] == [
            IDS, IDS, [10], [12], [15]]
        whole = {s["sid"]: s for s in requests[0]["sentences"]}
        for single in requests[2:]:
            [sentence] = single["sentences"]
            assert sentence == whole[sentence["sid"]]   # sid, ids, src, context
            assert single["target_count"] == len(sentence["targets"])

    def test_split_can_be_turned_off(self, server):
        server.script = invalid_when_batched
        with pytest.raises(TokenSlotProtocolError):
            nz_for(batch_sentences=8, recovery_split=False).normalize_tokens(
                CORPUS, sentence_ids=IDS)
        assert len(server.bodies) == 2

    def test_retry_budget_is_bounded(self, server):
        server.script = lambda n, r: answer(r, drop={(0, 0)})
        with pytest.raises(TokenSlotProtocolError):
            nz_for(recovery_retries=3).normalize_tokens([["u"]])
        assert len(server.bodies) == 4

    def test_truncated_response_is_retried_then_split(self, server):
        def script(n, request):
            if len(request["sentences"]) > 1:
                return (answer(request), "length")        # valid JSON, cut off
            return answer(request)
        server.script = script
        out, _ = nz_for(batch_sentences=8).normalize_tokens(CORPUS, sentence_ids=IDS)
        assert out == [["you", ".", "want to"], ["are", "late"], ["goodbye"]]

    def test_lone_failing_sentence_fails_strict_and_publishes_nothing(self, server, tmp_path):
        def script(n, request):
            if any(s["sid"] == 12 for s in request["sentences"]):
                return answer(request, dup={(12, 0)})
            return answer(request)
        server.script = script
        src = tmp_path / "in.tokens.jsonl"
        src.write_text("".join(json.dumps({"sentence_idx": i, "tokens": t}) + "\n"
                               for i, t in zip(IDS, CORPUS)), encoding="utf-8")
        dst = tmp_path / "out.tokens.jsonl"
        dst.write_text("previous run\n", encoding="utf-8")
        report = FileReport(str(src), str(dst))
        with pytest.raises(TokenSlotProtocolError, match="more than once"):
            normalize_tokens_file(nz_for(batch_sentences=8), str(src), str(dst),
                                  lang="en", batch_sentences=10, report=report,
                                  require_ids=True)
        assert dst.read_text(encoding="utf-8") == "previous run\n"
        assert report.status == "failed"
        assert sorted(p.name for p in tmp_path.iterdir()) == ["in.tokens.jsonl", "out.tokens.jsonl"]
        # The batch (x2), then each sentence alone, in order, until 12 fails
        # twice alone: the run stops there, 15 is never asked.
        sids = [[s["sid"] for s in r["sentences"]] for r in server.requests()]
        assert sids == [IDS, IDS, [10], [12], [12]]

    def test_nothing_from_a_rejected_response_is_used(self, server):
        # Batched answer: sentence 10 correct, sentence 12 missing an item.
        # Recovery answers 10 again alone — with a *different* value, to show
        # the rejected response's value for 10 is never the one used.
        def script(n, request):
            sids = [s["sid"] for s in request["sentences"]]
            if len(sids) > 1:
                return answer(request, drop={(12, 0)})
            if sids == [10]:
                return json.dumps({"items": [
                    {"sid": 10, "id": 0, "src": "u", "out": "YOU-alone"},
                    {"sid": 10, "id": 2, "src": "wanna", "out": "want to"}]})
            return answer(request)
        server.script = script
        out, _ = nz_for(batch_sentences=8).normalize_tokens(CORPUS[:2], sentence_ids=IDS[:2])
        assert out[0][0] == "YOU-alone"


# ---------------------------------------------------------------------------
# E. The trace records rejected responses and recovery requests
# ---------------------------------------------------------------------------

class TestTraceOfRecovery:
    def test_recovery_chain_is_traced(self, server, tmp_path):
        server.script = invalid_when_batched
        writer = TraceWriter(str(tmp_path / "trace"))
        src = tmp_path / "in.tokens.jsonl"
        src.write_text("".join(json.dumps({"sentence_idx": i, "tokens": t}) + "\n"
                               for i, t in zip(IDS, CORPUS)), encoding="utf-8")
        normalize_tokens_file(nz_for(batch_sentences=8, concurrency=1), str(src),
                              str(tmp_path / "out.jsonl"), lang="en",
                              batch_sentences=10, require_ids=True, trace=writer)
        writer.finish("completed")
        _, events = load_trace(str(tmp_path / "trace"))
        rid = [e for e in events if e["kind"] == "request"][0]["request_id"]
        chain = [(e["request_id"], (e.get("recovery") or {}).get("kind"))
                 for e in events if e["kind"] == "request"]
        assert chain == [(rid, None), (f"{rid}.retry1", "retry"), (f"{rid}.split1", "split"),
                         (f"{rid}.split2", "split"), (f"{rid}.split3", "split")]
        parses = {e["request_id"]: (e["outcome"], e["consequence"])
                  for e in events if e["kind"] == "parse"}
        assert parses[rid] == ("rejected_invalid", "retry")
        assert parses[f"{rid}.retry1"] == ("rejected_invalid", "split")
        assert parses[f"{rid}.split2"] == ("accepted", "used")
        # Rejected responses are recorded whole, before rejection.
        assert sum(1 for e in events if e["kind"] == "response" and e["text"]) == 5
        report = slot_report(str(tmp_path / "trace"), 12, 1)
        assert report["request"]["request_id"] == f"{rid}.split2"
        assert [a["outcome"] for a in report["attempts"]] == [
            "rejected_invalid", "rejected_invalid", "accepted"]
        assert report["final"]["final"] == "late"

    def test_trace_write_failure_is_not_retried(self, server, tmp_path, monkeypatch):
        real = TraceWriter.emit

        def emit(self, kind, **fields):
            if kind == "response":
                raise LlmTraceError("disk full")
            return real(self, kind, **fields)
        monkeypatch.setattr(TraceWriter, "emit", emit)
        writer = TraceWriter(str(tmp_path / "trace"))
        scope = writer.start_job("in", "out", {}).batch([0])
        with pytest.raises(LlmTraceError):
            nz_for(max_retries=4).normalize_tokens([["u"]], trace=scope, strict=False)
        assert len(server.bodies) == 1           # no retry, no fallback


# ---------------------------------------------------------------------------
# NUL (U+0000) in "out" is not valid output: rejected by the parser, never
# stripped, never replaced with src. Two real replies (IMDB dev sid 3993 slot
# 75, IMDB test sid 4612 slot 254) were once accepted, cached, checkpointed
# and published; CSV reconstruction then failed on them.
# ---------------------------------------------------------------------------

from mlnorm.backends.llm.parsing import _parse_token_slot_response, src_b64  # noqa: E402


class TestNulInOut:
    @pytest.mark.parametrize("field", ["src_b64", "src"])
    def test_escaped_nul_is_rejected_for_the_nul_alone(self, field):
        # A whole reply as the model sends it: JSON text in which the NUL is
        # the escape \u0000, every source echoed correctly (plain or Base64),
        # and one "out" that is the source plus a NUL.
        expected = {(3, 0): "u", (3, 1): 'Ok!",', (3, 2): "late"}
        items = [{"sid": sid, "id": slot, field: src_b64(src) if field == "src_b64" else src,
                  "out": LEX.get(src, src)} for (sid, slot), src in expected.items()]
        items[1]["out"] = 'Ok!",' + "\x00"
        text = json.dumps({"items": items}, ensure_ascii=False)
        assert "\x00" not in text and "\\u0000" in text     # the reply text escapes it
        assert json.loads(text)["items"][1]["out"] == 'Ok!",\x00'
        with pytest.raises(TokenSlotProtocolError) as exc:
            _parse_token_slot_response(text, expected, allow_deletion=False, src_field=field)
        message = str(exc.value)
        assert "sid=3 id=1" in message and "NUL character (U+0000)" in message
        # The source was echoed correctly: this is not a src/address fault.
        assert exc.value.src_mismatches == () and exc.value.address_errors == ()
        assert exc.value.target_binding_faults == ()
        # The same reply without that one character is a valid answer.
        items[1]["out"] = 'Ok!",'
        answers = _parse_token_slot_response(json.dumps({"items": items}, ensure_ascii=False), expected,
                                             allow_deletion=False, src_field=field)
        assert answers == {(3, 0): "you", (3, 1): 'Ok!",', (3, 2): "late"}

    @pytest.mark.parametrize("out", ["\x00", "\x00you", "yo\x00u", "you\x00", " you\x00 "])
    def test_a_nul_anywhere_is_rejected_not_stripped(self, out):
        text = json.dumps({"items": [{"sid": 0, "id": 0, "src": "u", "out": out}]})
        with pytest.raises(TokenSlotProtocolError, match=r"sid=0 id=0 .*NUL character \(U\+0000\)"):
            _parse_token_slot_response(text, {(0, 0): "u"}, allow_deletion=False)

    def test_an_actual_nul_is_not_the_text_backslash_u0000(self):
        expected = {(0, 0): "u"}
        literal = "a\\u0000b"                           # six ordinary characters, no NUL
        assert "\x00" not in literal and len(literal) == 8
        as_text = json.dumps({"items": [{"sid": 0, "id": 0, "src": "u", "out": literal}]})
        assert "\\\\u0000" in as_text                    # JSON escapes the backslash
        assert _parse_token_slot_response(as_text, expected, allow_deletion=False) == {(0, 0): literal}
        # One backslash less in the JSON text and it is the escape of a real NUL.
        as_nul = as_text.replace("\\\\u0000", "\\u0000")
        assert json.loads(as_nul)["items"][0]["out"] == "a\x00b"
        with pytest.raises(TokenSlotProtocolError, match="NUL character"):
            _parse_token_slot_response(as_nul, expected, allow_deletion=False)

    def test_valid_answers_keep_their_semantics(self):
        expected = {(0, 0): "u", (0, 1): "café", (0, 2): 'say!",', (0, 3): "x", (0, 4): "​zw"}
        reply = {"items": [
            {"sid": 0, "id": 0, "src": "u", "out": " you "},                 # trimmed
            {"sid": 0, "id": 1, "src": "café", "out": "café"},   # NFC-normalized
            {"sid": 0, "id": 2, "src": 'say!",', "out": 'say!",'},           # punctuation kept
            {"sid": 0, "id": 3, "src": "x", "out": None},                     # deletion
            {"sid": 0, "id": 4, "src": "​zw", "out": "​zw\t\u0001"},  # other controls: not this guard
        ]}
        answers = _parse_token_slot_response(json.dumps(reply), expected, allow_deletion=True)
        assert answers == {(0, 0): "you", (0, 1): "café", (0, 2): 'say!",', (0, 3): None,
                           (0, 4): "​zw\t\u0001"}
        for out, allow in ((None, False), ("", True), ("   ", True)):         # unchanged rejections
            reply["items"][3]["out"] = out
            with pytest.raises(TokenSlotProtocolError) as exc:
                _parse_token_slot_response(json.dumps(reply), expected, allow_deletion=allow)
            assert "NUL" not in str(exc.value)

    def test_fresh_nul_reply_goes_through_the_bounded_recovery(self, server, tmp_path):
        def nul(request):
            payload = json.loads(answer(request))
            payload["items"][1]["out"] += "\x00"
            return json.dumps(payload)
        path = str(tmp_path / "c.sqlite")
        server.script = lambda n, r: nul(r) if n == 1 else answer(r)
        out, _ = nz_for(cache="sqlite", cache_path=path).normalize_tokens([["u", "late"]])
        assert out == [["you", "late"]]                    # the retry's answer; nothing copied from RAW
        assert len(server.bodies) == 2 and server.bodies[0] == server.bodies[1]   # a plain retry
        [(cached,)] = completion_rows(path)
        assert "\\u0000" not in cached and "\x00" not in cached

    def test_nul_on_every_attempt_fails_strictly_and_caches_nothing(self, server, tmp_path):
        def nul(n, request):
            payload = json.loads(answer(request))
            payload["items"][0]["out"] = "you\x00"
            return json.dumps(payload)
        server.script = nul
        path = str(tmp_path / "c.sqlite")
        src, dst = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
        src.write_text(json.dumps({"sentence_idx": 7, "tokens": ["u", "late"]}) + "\n")
        from mlnorm.runners import normalize_tokens_file
        with pytest.raises(TokenSlotProtocolError, match=r"sid=7 id=0 .*NUL character \(U\+0000\)"):
            normalize_tokens_file(nz_for(cache="sqlite", cache_path=path), str(src), str(dst),
                                  lang="en", require_ids=True)
        assert len(server.bodies) == 2                     # first attempt + recovery_retries, no more
        assert completion_rows(path) == [] and not dst.exists()

    def test_cached_nul_entry_alone_is_discarded_and_refetched(self, server, tmp_path):
        path = str(tmp_path / "c.sqlite")
        nz_for(cache="sqlite", cache_path=path).normalize_tokens([["u", "late"], ["r", "here"]])
        before = sorted(r[0] for r in completion_rows(path))
        assert len(before) == 2 and len(server.bodies) == 2
        # As older code left it: one entry validated and cached with a NUL in "out".
        target = next(t for t in before if '"late"' in t)
        other = next(t for t in before if t != target)
        poisoned = json.loads(target)
        poisoned["items"][1]["out"] = "late\x00"
        with sqlite3.connect(path) as conn:
            changed = conn.execute("UPDATE completion_cache_v2 SET response_text = ? WHERE response_text = ?",
                                   (json.dumps(poisoned), target)).rowcount
        assert changed == 1
        server.bodies.clear()
        out, _ = nz_for(cache="sqlite", cache_path=path).normalize_tokens([["u", "late"], ["r", "here"]])
        assert out == [["you", "late"], ["are", "here"]]
        assert len(server.bodies) == 1                     # one fresh request, for the poisoned entry only
        assert server.requests()[0]["sentences"][0]["targets"][1]["src"] == "late"
        after = sorted(r[0] for r in completion_rows(path))
        assert other in after and len(after) == 2          # the other entry is untouched
        assert not any("\\u0000" in t for t in after)
        server.bodies.clear()
        nz_for(cache="sqlite", cache_path=path).normalize_tokens([["u", "late"], ["r", "here"]])
        assert server.bodies == []                         # both replayed from now on
