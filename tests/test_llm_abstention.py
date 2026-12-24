"""
L07: abstention in LLM token mode — one precedence rule, no placeholder
confidence.

Before: YAML ``abstain_below: 0.99`` was silently ignored in token mode
(``u -> you`` kept), while the same threshold through the Normalizer/CLI
turned ``u`` back into a COPY — by comparing it with the placeholder score
0.5 that token mode assigns when there are no logprobs.

Now (``LlmBackend.resolve_token_abstention``): the Normalizer/CLI value wins,
else the YAML value; either needs real scores (``scoring: logprobs`` and a
provider returning logprobs) and is refused before any request otherwise;
``abstain_margin`` is refused (no copy score). String mode is untouched.

Real ``OpenAIProvider`` + openai SDK over ``httpx.MockTransport``; sockets
blocked.
"""

from __future__ import annotations

import json
import logging
import socket

import pytest

httpx = pytest.importorskip("httpx", reason="needs httpx (installed with openai): pip install 'mlnorm-kit[llm]'")
openai = pytest.importorskip("openai", reason="needs openai: pip install 'mlnorm-kit[llm]'")

from mlnorm.backend import PredictOptions                      # noqa: E402
from mlnorm.backends.llm import LlmBackend                      # noqa: E402
from mlnorm.backends.llm.backend import TokenAbstentionError    # noqa: E402
from mlnorm.normalizer import Normalizer                        # noqa: E402

ENDPOINT = "http://localhost:9999/v1"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setenv("MLNORM_NETWORK_POLICY", "offline")

    def refuse(*args, **kwargs):
        raise AssertionError("real network access attempted")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


class Server:
    def __init__(self, logprob=-0.01, with_logprobs=True):
        self.logprob, self.with_logprobs = logprob, with_logprobs
        self.bodies: list[dict] = []

    def handler(self, request):
        body = json.loads(request.content)
        self.bodies.append(body)
        user = json.loads(body["messages"][1]["content"])
        items = [{"sid": s["sid"], "id": t["id"], "src": t["src"],
                  "out": {"u": "you"}.get(t["src"], t["src"])}
                 for s in user["sentences"] for t in s["targets"]]
        choice = {"index": 0, "finish_reason": "stop",
                  "message": {"role": "assistant", "content": json.dumps({"items": items})}}
        if self.with_logprobs and body.get("logprobs"):
            values = self.logprob if isinstance(self.logprob, list) else [self.logprob]
            choice["logprobs"] = {"content": [
                {"token": "x", "bytes": None, "top_logprobs": [],
                 **({} if value == "missing" else {"logprob": value})} for value in values]}
        return httpx.Response(200, json={
            "id": "c", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [choice], "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                                           "total_tokens": 2}})


@pytest.fixture
def server(monkeypatch):
    srv = Server()
    real = openai.OpenAI

    def client(*args, **kwargs):
        kwargs["http_client"] = httpx.Client(transport=httpx.MockTransport(srv.handler))
        kwargs.setdefault("api_key", "test-key-not-secret")
        return real(*args, **kwargs)
    monkeypatch.setattr(openai, "OpenAI", client)
    return srv


def nz_for(cli=None, **cfg):
    config = {"provider": "openai", "model": "gpt-4o-mini-2024-07-18",
              "endpoint": ENDPOINT, "mode": "token", "cache": "none",
              "on_reject": "copy", "context_window_tokens": 128000,
              "max_output_tokens": 16384, "structured_output": "json_schema",
              "scoring": "logprobs", **cfg}
    return Normalizer(lang="en", backend="llm", backend_config=config,
                      **({} if cli is None else {"abstain_below": cli}))


# Mean logprob -0.01 -> score 1 / (1 + e^-0.99) ≈ 0.73.
@pytest.mark.parametrize("yaml, cli, expected", [
    (None, None, "you"),
    (0.99, None, "u"),      # YAML alone now applies (was silently ignored)
    (None, 0.99, "u"),      # CLI alone, as before — now against a real score
    (0.99, 0.5, "you"),     # CLI takes precedence over YAML...
    (0.5, 0.99, "u"),       # ...in both directions
    (0.5, None, "you"),
])
def test_yaml_and_cli_follow_one_precedence_rule(server, yaml, cli, expected):
    cfg = {} if yaml is None else {"abstain_below": yaml}
    out, alignment = nz_for(cli, **cfg).normalize_tokens([["u"]])
    assert out == [[expected]]
    assert server.bodies[0]["logprobs"] is True
    if expected == "u":
        assert alignment[0]["tokens"][0]["abstained"] is True


def test_conflict_is_logged(server, caplog):
    caplog.set_level(logging.WARNING, logger="mlnorm.backends.llm.backend")
    nz_for(0.5, abstain_below=0.99).normalize_tokens([["u"]])
    assert any("overrides the backend config's abstain_below=0.99" in r.getMessage()
               for r in caplog.records)


@pytest.mark.parametrize("where", ["yaml", "cli"])
def test_no_scores_means_refused_before_any_request(server, where):
    nz = nz_for(0.9, scoring="none") if where == "cli" else nz_for(scoring="none", abstain_below=0.9)
    with pytest.raises(TokenAbstentionError, match="placeholder score 0.5"):
        nz.normalize_tokens([["u"]])
    assert server.bodies == []


def test_provider_without_logprobs_is_refused(server):
    nz = nz_for(0.9, model="gpt-6-luna", max_tokens=16384)
    with pytest.raises(TokenAbstentionError, match="provider returns logprobs: False"):
        nz.normalize_tokens([["u"]])
    assert server.bodies == []


def test_margin_is_refused(server):
    nz = Normalizer(lang="en", backend="llm", abstain_margin=0.1, backend_config={
        "provider": "openai", "model": "gpt-4o-mini-2024-07-18", "endpoint": ENDPOINT,
        "mode": "token", "cache": "none", "on_reject": "copy",
        "context_window_tokens": 128000, "max_output_tokens": 16384})
    with pytest.raises(TokenAbstentionError, match="abstain_margin"):
        nz.normalize_tokens([["u"]])
    assert server.bodies == []


def test_response_without_logprobs_is_not_scored_as_0_5(server):
    server.with_logprobs = False
    with pytest.raises(TokenAbstentionError, match="carried no logprobs"):
        nz_for(0.4).normalize_tokens([["u"]])
    assert len(server.bodies) == 1
    # Without abstention the same response is simply used.
    assert nz_for().normalize_tokens([["u"]])[0] == [["you"]]


# ---------------------------------------------------------------------------
# A token without a log-probability: the reply has no mean
# ---------------------------------------------------------------------------

NO_MEAN = [[-0.01, None, -0.01], [None], [-0.01, "missing"], [-0.01, "low"]]


@pytest.mark.parametrize("values", NO_MEAN)
def test_a_token_without_a_logprob_leaves_the_reply_without_a_score(server, values):
    """In 0.1.1 this was a TypeError. Neither 0 nor the mean of the rest replaces it."""
    server.logprob = values
    out, alignment = nz_for().normalize_tokens([["u", "late"]])
    assert out == [["you", "late"]]
    assert [t["score"] for t in alignment[0]["tokens"]] == [0.5, 1.0]


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("where", ["yaml", "cli"])
@pytest.mark.parametrize("values", NO_MEAN)
def test_a_token_without_a_logprob_is_not_scored_as_0_5(server, tmp_path, values, where, strict):
    import sqlite3
    server.logprob = values
    options = dict(cache="sqlite", cache_path=str(tmp_path / "c.sqlite"))
    nz = nz_for(0.4, **options) if where == "cli" else nz_for(abstain_below=0.4, **options)
    with pytest.raises(TokenAbstentionError, match="not for every token"):
        nz.normalize_tokens([["u"]], strict=strict)
    assert len(server.bodies) == 1               # neither retried nor split
    with sqlite3.connect(options["cache_path"]) as conn:
        assert conn.execute("SELECT COUNT(*) FROM completion_cache_v2").fetchone() == (0,)


def test_a_reply_without_a_mean_is_replayed_until_a_score_is_needed(server, tmp_path):
    options = dict(cache="sqlite", cache_path=str(tmp_path / "c.sqlite"))
    server.logprob = [-0.01, None]
    first = nz_for(**options).normalize_tokens([["u", "late"]])
    assert nz_for(**options).normalize_tokens([["u", "late"]]) == first
    assert len(server.bodies) == 1
    # With a threshold the entry cannot serve: one new request, and the same rule.
    with pytest.raises(TokenAbstentionError, match="not for every token"):
        nz_for(0.4, **options).normalize_tokens([["u", "late"]])
    assert len(server.bodies) == 2
    server.logprob = [-0.01, -0.01]
    for _ in range(2):
        assert nz_for(0.4, **options).normalize_tokens([["u", "late"]])[0] == [["you", "late"]]
    assert len(server.bodies) == 3


def test_string_mode_is_untouched():
    backend = LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", endpoint=ENDPOINT, cache="none", mode="string", abstain_below=0.9,
                         scoring="none")
    options = PredictOptions(abstain_below=None)
    assert backend.resolve_token_abstention(options) is options


def test_cli_manifest_records_the_effective_value(server, tmp_path):
    import yaml
    from mlnorm.cli import main
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({
        "provider": "openai", "model": "gpt-4o-mini-2024-07-18", "endpoint": ENDPOINT,
        "mode": "token", "cache": "none", "on_reject": "copy", "scoring": "logprobs",
        "context_window_tokens": 128000, "max_output_tokens": 16384,
        "abstain_below": 0.99}))
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps({"sentence_idx": 1, "tokens": ["u"]}) + "\n")
    for cli, source, token in ((None, "backend config", "u"), ("0.5", "normalizer", "you")):
        out, manifest = tmp_path / f"out-{cli}.jsonl", tmp_path / f"m-{cli}.json"
        argv = ["normalize-tokens", "--backend", "llm", "--backend-config", str(cfg),
                "--lang", "en", "--input", str(src), "--output", str(out),
                "--require-ids", "--manifest", str(manifest)]
        if cli:
            argv += ["--abstain-below", cli]
        try:
            main(argv)
        except SystemExit as exc:
            assert exc.code in (0, None)
        record = json.loads(manifest.read_text())["command"]["resolved"]["token_abstention"]
        assert record["source"].startswith(source)
        assert json.loads(out.read_text())["tokens"] == [token]


# ---------------------------------------------------------------------------
# LLM stage inside a cascade: its own precedence rule for its own tokens
# ---------------------------------------------------------------------------

def cascade_for(cli=None, margin=None, **llm):
    stage = {"name": "llm", "provider": "openai", "model": "gpt-4o-mini-2024-07-18",
             "endpoint": ENDPOINT, "mode": "token", "cache": "none", "on_reject": "copy",
             "context_window_tokens": 128000, "max_output_tokens": 16384,
             "structured_output": "json_schema", "scoring": "logprobs", **llm}
    kwargs = {}
    if cli is not None:
        kwargs["abstain_below"] = cli
    if margin is not None:
        kwargs["abstain_margin"] = margin
    return Normalizer(lang="en", backend="cascade",
                      backend_config={"stages": [stage]}, **kwargs)


@pytest.mark.parametrize("yaml, cli, expected", [
    (0.99, None, "u"),      # the stage's YAML value applies (was ignored)
    (0.99, 0.5, "you"),     # CLI/API still takes precedence
    (0.5, 0.99, "u"),
    (None, None, "you"),
])
def test_cascade_llm_stage_follows_the_same_rule(server, yaml, cli, expected):
    cfg = {} if yaml is None else {"abstain_below": yaml}
    out, alignment = cascade_for(cli, **cfg).normalize_tokens([["u"]])
    assert out == [[expected]]
    assert alignment[0]["tokens"][0]["backend"] == "cascade:llm"
    assert alignment[0]["tokens"][0]["abstained"] is (expected == "u")


def test_cascade_llm_stage_without_scores_is_refused_before_any_request(server):
    with pytest.raises(TokenAbstentionError, match="placeholder score 0.5"):
        cascade_for(scoring="none", abstain_below=0.9).normalize_tokens([["u"]])
    assert server.bodies == []


def test_cascade_keeps_accepting_a_shared_margin(server):
    # abstain_margin is the Normalizer's shared setting for every stage (as
    # before); an LLM stage cannot score a copy, but must not make the whole
    # cascade refuse it.
    out, _ = cascade_for(margin=0.1).normalize_tokens([["u"]])
    assert out == [["you"]]


# ---------------------------------------------------------------------------
# A cached response without the scores abstention now needs
# ---------------------------------------------------------------------------

def test_cached_response_without_logprobs_is_replaced_when_scores_are_needed(server, tmp_path):
    import sqlite3
    path = str(tmp_path / "c.sqlite")
    server.with_logprobs = False
    # Run 1: logprobs requested, none returned, no abstention -> valid, cached.
    assert nz_for(cache="sqlite", cache_path=path).normalize_tokens([["u"]])[0] == [["you"]]
    assert len(server.bodies) == 1
    # Runs 2 and 3: abstention on; the provider now returns logprobs.
    server.with_logprobs = True
    for run, calls in ((2, 2), (3, 2)):
        out, _ = nz_for(0.4, cache="sqlite", cache_path=path).normalize_tokens([["u"]])
        assert out == [["you"]]
        assert len(server.bodies) == calls     # run 2: one fresh call; run 3: a hit
    with sqlite3.connect(path) as conn:
        [(logprob,)] = conn.execute("SELECT logprob FROM completion_cache_v2").fetchall()
    assert logprob is not None                   # the unscored entry was replaced


def test_fresh_response_without_logprobs_is_raised_and_not_cached(server, tmp_path):
    import sqlite3
    path = str(tmp_path / "c.sqlite")
    server.with_logprobs = False
    with pytest.raises(TokenAbstentionError, match="carried no logprobs"):
        nz_for(0.4, cache="sqlite", cache_path=path).normalize_tokens([["u"]])
    assert len(server.bodies) == 1               # not retried: not a model error
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM completion_cache_v2").fetchone() == (0,)


def test_unscored_cache_hit_is_traced(server, tmp_path):
    from mlnorm.llm_trace import TraceWriter, load_trace
    path = str(tmp_path / "c.sqlite")
    server.with_logprobs = False
    nz_for(cache="sqlite", cache_path=path).normalize_tokens([["u"]])
    server.with_logprobs = True
    writer = TraceWriter(str(tmp_path / "trace"))
    scope = writer.start_job("in", "out", {}).batch([0])
    nz_for(0.4, cache="sqlite", cache_path=path).normalize_tokens([["u"]], trace=scope)
    writer.finish("completed")
    _, events = load_trace(str(tmp_path / "trace"))
    parses = [(e["outcome"], e["consequence"]) for e in events if e["kind"] == "parse"]
    assert parses == [("rejected_unscored", "cache entry discarded; fresh request"),
                      ("accepted", "used")]
    sources = [e["source"] for e in events if e["kind"] == "response"]
    assert sources == ["cache", "provider"]


def test_nested_cascade_llm_stage_applies_its_own_threshold(server):
    stage = {"name": "llm", "provider": "openai", "model": "gpt-4o-mini-2024-07-18",
             "endpoint": ENDPOINT, "mode": "token", "cache": "none", "on_reject": "copy",
             "context_window_tokens": 128000, "max_output_tokens": 16384,
             "structured_output": "json_schema", "scoring": "logprobs",
             "abstain_below": 0.99}
    nz = Normalizer(lang="en", backend="cascade", backend_config={
        "stages": [{"name": "cascade", "stages": [stage]}]})
    out, alignment = nz.normalize_tokens([["u"]])
    assert out == [["u"]] and alignment[0]["tokens"][0]["abstained"] is True
