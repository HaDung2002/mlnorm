"""
``scripts/diagnostics/check_slot_logprobs.py`` against a fake server.

The server is a real HTTP server on this machine, so the script, the OpenAI SDK
and MLNorm are used as they are; only the model is made up. Each test gives it
one defect and checks which problem the report names. No other host is reached.
"""

from __future__ import annotations

import http.server
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

pytest.importorskip("openai", reason="needs openai: pip install 'mlnorm-kit[llm]'")

PROJECT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT / "scripts" / "diagnostics" / "check_slot_logprobs.py"
_spec = importlib.util.spec_from_file_location("check_slot_logprobs", SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

ANSWERS = {"u": "you", "wanna": "want to", "2nite": "tonight", "gr8": "great", "b4": "before",
           "wuz": "was", "idk": "I don't know", "gonna": "going to"}
KEY = "sk-fake-credential-of-this-test"
#: One token per structural character, else at most two bytes: characters of
#: several bytes are split between tokens, as a real tokenizer may do.
PIECES = re.compile(rb'[{}\[\]:,"]|[^{}\[\]:,"]{1,2}', re.DOTALL)


# ---------------------------------------------------------------------------
# The server
# ---------------------------------------------------------------------------

def answer_items(body, answers=ANSWERS):
    user = json.loads(body["messages"][1]["content"])
    # A recovery request can ask for the source as Base64 instead.
    field = "src_b64" if "src_b64" in user["sentences"][0]["targets"][0] else "src"
    return [{"sid": s["sid"], "id": t["id"], field: t[field], "out": answers.get(t["src"], t["src"])}
            for s in user["sentences"] for t in s["targets"]]


def reply(body, *, items=None, answers=ANSWERS, content=None, pieces=PIECES.findall, **changes):
    """A chat completion whose tokens spell its content; the end token follows."""
    if content is None:
        content = json.dumps({"items": items or answer_items(body, answers)}, ensure_ascii=False)
    tokens = [{"token": raw.decode("utf-8", "replace"), "bytes": list(raw),
               "logprob": -0.001 * (1 + n % 90), "top_logprobs": []}
              for n, raw in enumerate(pieces(content.encode("utf-8")))]
    tokens.append({"token": "<|end|>", "bytes": list(b"<|end|>"), "logprob": -0.01, "top_logprobs": []})
    return {"id": "r", "object": "chat.completion", "created": 0, "model": body["model"],
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content},
                         "logprobs": {"content": tokens}, **changes}],
            "usage": {"prompt_tokens": 9, "completion_tokens": len(tokens), "total_tokens": 9 + len(tokens)}}


class Server(http.server.ThreadingHTTPServer):
    """Answers with *model(body, headers)*: a completion, or an HTTP status."""

    def __init__(self, model):
        self.model, self.requests = model, []
        super().__init__(("127.0.0.1", 0), Handler)

    @property
    def endpoint(self):
        return f"http://127.0.0.1:{self.server_address[1]}/v1"


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        headers = {name.lower(): value for name, value in self.headers.items()}
        self.server.requests.append((body, headers))
        result = self.server.model(body, headers)
        status, result = (result, {"error": {"message": f"bad key {KEY}"}}) if isinstance(result, int) else (200, result)
        data = json.dumps(result).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def serve():
    servers = []

    def start(model):
        server = Server(model)
        servers.append(server)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True).start()
        return server
    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def check(serve, tmp_path, monkeypatch):
    """Run the script; gives its exit status, report, server and directory."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("CHECK_KEY", KEY)

    def run(model, *extra, key=("--api-key-env", "CHECK_KEY")):
        server, directory = serve(model), tmp_path / "check"
        status = script.main(["--provider", "local", "--endpoint", server.endpoint, "--model", "fake",
                              "--output-dir", str(directory), *key, *extra])
        path = directory / "report.json"
        report = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        return status, report, server, directory
    return run


def problems(report):
    return {(p["category"], p["fatal"]) for p in report["problems"]}


def scores(report):
    return {(s["sid"], s["id"]): s["score"] for s in report["slot_table"]}


# ---------------------------------------------------------------------------
# A server that does everything right
# ---------------------------------------------------------------------------

def test_a_server_that_works(check, capsys):
    status, report, server, directory = check(lambda body, headers: reply(body))
    assert (status, report["status"], report["problems"]) == (0, "passed", [])
    assert report["requests_sent"] == len(server.requests) == 2
    targets = sum(len(tokens) for tokens in script.SENTENCES) - 2         # "?" and "," are not sent
    assert report["slots"] == {"answered": targets, "scored": targets, "scores_confirmed": targets,
                               "unavailable_reasons": {}}
    assert report["slot_scores"]["by_kind"] == {"slot": targets, "unavailable": 0, "convention": 2}
    assert all(report["exercised"].values())
    assert report["replay"] == {"requests_sent": 0, "finished": True, "same_output": True,
                                "same_scores": True, "same_counts": True}
    assert [r["bytes_after_the_reply"] for r in report["replies"]] == [7, 7]

    # The request is the product's own, and asks for no more than allowed.
    body, headers = server.requests[0]
    assert (body["logprobs"], body["temperature"]) == (True, 0.0) and body["max_tokens"] <= 2048
    assert headers["authorization"] == f"Bearer {KEY}"

    # Files: everything named, no key, no verdict on the answers.
    assert {p.name for p in directory.iterdir()} == {
        "report.json", "replies.jsonl", "input.tokens.jsonl", "output.tokens.jsonl",
        "replay.tokens.jsonl", "trace", "replay-trace", "cache.sqlite"}
    assert all(KEY.encode() not in p.read_bytes() for p in directory.rglob("*") if p.is_file())
    assert report["settings"]["key"] == "environment variable CHECK_KEY"
    assert "api_key" not in json.dumps(report)
    printed = capsys.readouterr()
    assert KEY not in printed.out + printed.err
    assert report["normalization_quality"].startswith("not assessed")
    assert "normalization quality: not assessed" in printed.out
    assert report["candidate"]["package"] == str(PROJECT / "src" / "mlnorm")
    outputs = [json.loads(line)["tokens"] for line in
               (directory / "output.tokens.jsonl").read_text(encoding="utf-8").splitlines()]
    assert outputs[0] == ["you", "want to", "go", "tonight", "?"]


def test_the_scores_are_those_of_the_reported_tokens(check):
    """By hand for one slot, from the file with the server's tokens."""
    _, report, _, directory = check(lambda body, headers: reply(body))
    first = json.loads((directory / "replies.jsonl").read_text(encoding="utf-8").splitlines()[0])
    raw = [bytes(t["bytes"]) for t in first["tokens"]]
    at = next(i for i in range(len(raw)) if raw[i:i + 6] == [b'"', b"wa", b"nt", b" t", b"o", b'"'])
    total = math.fsum(t["logprob"] for t in first["tokens"][at:at + 6])
    assert scores(report)[0, 1] == pytest.approx(math.exp(total / 4), rel=1e-12)
    assert report["tokens"]["quote_only"]["count"] >= 2 * report["slots"]["scored"]


def test_tokens_given_as_text_only(check):
    """``bytes`` is optional in the API; whole characters can stand for themselves."""
    def model(body, headers):
        result = reply(body, pieces=lambda raw: [c.encode() for c in raw.decode()])
        for token in result["choices"][0]["logprobs"]["content"]:
            del token["bytes"]
        return result
    status, report, *_ = check(model)
    assert (status, report["status"]) == (0, "passed")
    assert {r["tokens_with_bytes"] for r in report["replies"]} == {0}


# ---------------------------------------------------------------------------
# One defect each
# ---------------------------------------------------------------------------

def test_tokens_that_do_not_spell_the_reply(check):
    """Text only, and characters split between tokens: their text is lost."""
    def model(body, headers):
        result = reply(body)
        for token in result["choices"][0]["logprobs"]["content"]:
            token["bytes"] = None
        return result
    status, report, *_ = check(model)
    assert (status, problems(report)) == (1, {("mapping", True)})
    assert report["slots"]["scored"] == 0 and report["replay"]["same_scores"]
    assert set(report["slots"]["unavailable_reasons"]) == {"token_text_mismatch"}


def test_a_reply_without_logprobs(check):
    status, report, server, _ = check(lambda body, headers: reply(body, logprobs=None))
    assert (status, problems(report)) == (1, {("missing_logprobs", True)})
    assert len(server.requests) == 1 and report["replay"] is None


def blank_answers(body, **changes):
    return reply(body, items=[{**item, "out": " "} for item in answer_items(body)], **changes)


def test_a_reply_that_breaks_the_protocol(check):
    """The log-probabilities themselves are fine, and the report still says so."""
    status, report, *_ = check(lambda body, headers: blank_answers(body))
    assert status == 1 and problems(report) >= {("protocol", True)}
    assert not {"mapping", "missing_logprobs"} & {p["category"] for p in report["problems"]}
    assert all(r["spell_the_reply"] for r in report["replies"]) and report["slots"]["answered"] == 0


def test_both_defects_are_named(check):
    _, report, *_ = check(lambda body, headers: blank_answers(body, logprobs=None))
    assert problems(report) >= {("protocol", True), ("missing_logprobs", False)}


def test_a_rejected_reply_that_was_recovered_is_a_gap(check):
    calls = []

    def model(body, headers):
        calls.append(body)
        return blank_answers(body) if len(calls) == 1 else reply(body)
    status, report, server, _ = check(model)
    assert (status, report["status"]) == (3, "gaps")
    assert problems(report) == {("protocol", False), ("replay_not_checked", False)}
    assert report["replay"] is None
    assert len(server.requests) == 3 and report["slots"]["scored"] == report["slots"]["scores_confirmed"] > 0


def test_a_reply_that_was_cut_off(check):
    status, report, *_ = check(lambda body, headers: reply(body, finish_reason="length"))
    assert status == 1 and ("incomplete", True) in problems(report)


def test_a_server_that_refuses_the_request(check, capsys):
    status, report, server, directory = check(lambda body, headers: 401)
    [problem] = report["problems"]
    assert (status, problem["category"], len(server.requests)) == (1, "request", 1)
    assert "AuthenticationError, HTTP 401" in problem["detail"]
    # The server's message quoted the key.
    assert KEY not in json.dumps(report) + capsys.readouterr().out
    assert all(KEY.encode() not in p.read_bytes() for p in directory.rglob("*") if p.is_file())


def test_a_server_that_is_not_there(check, serve, tmp_path):
    server = serve(None)
    endpoint = server.endpoint
    server.shutdown()
    server.server_close()
    assert script.main(["--provider", "local", "--endpoint", endpoint, "--model", "fake",
                        "--output-dir", str(tmp_path / "check")]) == 1
    [problem] = json.loads((tmp_path / "check" / "report.json").read_text(encoding="utf-8"))["problems"]
    assert problem["category"] == "request"


def edit_tokens(find, change):
    """A model whose tokens are changed where the reply has the bytes *find*."""
    def model(body, headers):
        result = reply(body)
        tokens = result["choices"][0]["logprobs"]["content"]
        raw = [bytes(t["bytes"]) for t in tokens]
        for i in range(len(raw)):
            if b"".join(raw[i:i + len(find)]) == b"".join(find) and raw[i:i + len(find)] == find:
                change(tokens, i)
                break
        return result
    return model


YOU = [b'"', b"yo", b"u", b'"']


def test_a_token_shared_by_two_values(check):
    def merge(tokens, i):
        # From the last letter of "src": "u" to the end of "out": "you".
        first = max(j for j in range(i) if tokens[j]["bytes"] == list(b"u"))
        tokens[first]["bytes"] = [b for t in tokens[first:i + 4] for b in t["bytes"]]
        del tokens[first + 1:i + 4]
    status, report, *_ = check(edit_tokens(YOU, merge))
    assert (status, problems(report)) == (3, {("mapping", False)})
    assert report["slots"]["unavailable_reasons"] == {"shared_with_other_value": 1}
    assert report["slots"]["scores_confirmed"] == report["slots"]["scored"] == report["slots"]["answered"] - 1


def test_a_token_without_a_logprob(check):
    """It costs the slot it belongs to its score, and no other; the replay is the same."""
    status, report, *_ = check(edit_tokens(YOU, lambda tokens, i: tokens[i + 1].update(logprob=None)))
    assert (status, problems(report)) == (3, {("unusable_logprob", False)})
    assert report["slots"]["unavailable_reasons"] == {"logprob_not_reported": 1}
    assert report["slots"]["scores_confirmed"] == report["slots"]["scored"] == report["slots"]["answered"] - 1
    assert report["replies"][0]["without_usable_logprob"] == 1
    assert report["replay"]["same_scores"] and report["replay"]["requests_sent"] == 0


def test_a_token_without_a_logprob_outside_the_answers(check):
    def last(body, headers):
        result = reply(body)
        result["choices"][0]["logprobs"]["content"][-1]["logprob"] = None
        return result
    status, report, *_ = check(last)
    assert (status, problems(report)) == (0, set())
    assert report["slots"]["scored"] == report["slots"]["answered"]
    assert all(r["without_usable_logprob"] == 1 for r in report["replies"])


def test_a_reply_that_mlnorm_cannot_read(check, monkeypatch):
    from mlnorm.backends.llm import providers

    def defect(choice, tokens):
        raise TypeError("a defect in the adapter")
    monkeypatch.setattr(providers, "_openai_token_logprobs", defect)
    status, report, *_ = check(lambda body, headers: reply(body))
    assert (status, problems(report)) == (1, {("unreadable", True)})
    assert len(report["replies"]) == 1


def test_a_token_outside_the_most_likely_ones(check):
    status, report, *_ = check(edit_tokens(YOU, lambda tokens, i: tokens[i + 1].update(logprob=-9999.0)))
    assert (status, problems(report)) == (3, {("unusable_logprob", False)})
    assert sum(r["reported_as_not_in_top"] for r in report["replies"]) == 1


def test_tokens_without_text(check):
    """Those between answers are counted; one inside an answer is a gap."""
    empty = {"token": "", "bytes": [], "logprob": -2.0, "top_logprobs": []}

    def insert(tokens, i):
        tokens.insert(i + 2, dict(empty))
        tokens.insert(0, dict(empty))
    status, report, *_ = check(edit_tokens(YOU, insert))
    assert (status, problems(report)) == (3, {("tokens_without_text", False)})
    assert report["tokens"]["without_text"] == 2 and report["tokens"]["without_text_inside_an_answer"] == 1
    assert report["slots"]["scores_confirmed"] == report["slots"]["answered"]


def test_a_model_that_changes_nothing_leaves_a_case_open(check):
    status, report, *_ = check(lambda body, headers: reply(body, answers={}))
    [problem] = report["problems"]
    assert (status, problem["category"], problem["detail"]) == (3, "not_exercised", "expansion")


def test_no_request_beyond_the_limit(check):
    status, report, server, _ = check(lambda body, headers: reply(body), "--max-requests", "1")
    assert (status, problems(report)) == (1, {("limit", True)})
    assert len(server.requests) == report["requests_sent"] == 1


def test_a_key_that_comes_back_is_found(check, capsys):
    def model(body, headers):
        token = headers["authorization"].split()[-1]
        return reply(body, answers={**ANSWERS, "u": token})
    status, report, *_ = check(model)
    [problem] = [p for p in report["problems"] if p["category"] == "credential"]
    assert status == 1 and problem["fatal"] and "replies.jsonl" in problem["detail"]
    assert KEY not in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Defects of MLNorm that the check has to see
# ---------------------------------------------------------------------------

def change_scores(monkeypatch, change):
    from mlnorm.backends.llm import backend
    score_slots = backend.score_slots
    monkeypatch.setattr(backend, "score_slots", lambda *args, **kwargs: change(score_slots(*args, **kwargs)))


def test_a_wrong_score_is_found(check, monkeypatch):
    from dataclasses import replace
    change_scores(monkeypatch, lambda slots: {a: replace(s, score=s.score * .999) for a, s in slots.items()})
    status, report, *_ = check(lambda body, headers: reply(body))
    assert (status, problems(report)) == (1, {("score_mismatch", True)})
    assert report["slots"]["scores_confirmed"] == 0


@pytest.mark.parametrize("answers, message", [
    (ANSWERS, "are not the answer"),
    (dict.fromkeys(["u", "wanna"], "you"), "belong to another slot"),
], ids=["another answer", "the same answer"])
def test_the_score_of_another_slot_is_found(check, monkeypatch, answers, message):
    def swap(slots):
        if (0, 0) in slots:
            slots[0, 0], slots[0, 1] = slots[0, 1], slots[0, 0]
        return slots
    change_scores(monkeypatch, swap)
    status, report, *_ = check(lambda body, headers: reply(body, answers=answers))
    [problem] = [p for p in report["problems"] if p["category"] == "score_mismatch"]
    assert status == 1 and problem["count"] == 2 and message in problem["detail"]


def test_a_replay_with_another_score_is_found(check, monkeypatch):
    from dataclasses import replace
    calls = []

    def later_calls_differ(slots):
        calls.append(slots)
        return {a: replace(s, score=s.score / 2) for a, s in slots.items()} if len(calls) > 2 else slots
    change_scores(monkeypatch, later_calls_differ)
    status, report, *_ = check(lambda body, headers: reply(body))
    [problem] = report["problems"]
    assert (status, problem["category"], problem["detail"]) == (1, "replay", "same_scores")


def test_a_cache_that_is_not_replayed_is_found(check, monkeypatch):
    from mlnorm.backends.llm.cache import LlmCache
    monkeypatch.setattr(LlmCache, "get", lambda self, *args, **kwargs: None)
    status, report, server, _ = check(lambda body, headers: reply(body))
    assert (status, problems(report)) == (1, {("replay", True)})
    assert len(server.requests) == 2                       # the second run may not send any


# ---------------------------------------------------------------------------
# What is refused before anything is sent
# ---------------------------------------------------------------------------

def test_a_key_is_not_sent_to_another_endpoint_by_default(check, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    status, report, server, _ = check(lambda body, headers: reply(body), key=())
    assert status == 0 and {h["authorization"] for _, h in server.requests} == {"Bearer no-key"}
    assert report["settings"]["key"] == "none (placeholder sent)"


def test_which_key_is_used(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    monkeypatch.setenv("OTHER_KEY", "another key")

    def read(endpoint, *extra):
        args = script.parse_args(["--provider", "openai", "--model", "m", "--output-dir", "d", *extra])
        return script.read_key(args, endpoint)
    assert read("https://api.openai.com/v1/") == (KEY, "environment variable OPENAI_API_KEY")
    assert read("https://api.openai.com.example.org/v1")[0] is None
    assert read("https://example.org/v1", "--api-key-env", "OTHER_KEY") == (
        "another key", "environment variable OTHER_KEY")


@pytest.mark.parametrize("extra, message", [
    (["--api-key-env", "NOT_SET_HERE"], "NOT_SET_HERE is not set"),
    (["--endpoint", f"http://user:{KEY}@127.0.0.1:1/v1"], "credential"),
    (["--endpoint", "https://api.openai.com/v1", "--provider", "openai", "--model", "gpt-6-luna"],
     "does not ask model gpt-6-luna"),
    (["--provider", "openai", "--endpoint", "https://api.openai.com/v1", "--api-key-env", ""],
     "is not set"),
    (["--context-window-tokens", "0"], None),
], ids=["key not set", "key in the endpoint", "no logprobs", "empty name", "not positive"])
def test_a_setting_that_cannot_work(check, capsys, extra, message):
    if message is None:
        with pytest.raises(SystemExit):
            check(None, *extra, key=())
        return
    status, report, server, directory = check(None, *extra, key=())
    error = capsys.readouterr().err
    assert (status, report, server.requests, directory.exists()) == (2, None, [], False)
    assert message in error and KEY not in error


def test_an_existing_directory_is_left_alone(check, tmp_path, capsys):
    (tmp_path / "check").mkdir()
    status, _, server, directory = check(None)
    assert (status, server.requests, list(directory.iterdir())) == (2, [], [])
    assert "needs a new one" in capsys.readouterr().err


def test_a_dry_run_sends_and_writes_nothing(check, capsys):
    status, report, server, directory = check(None, "--dry-run", key=("--api-key-env", "NOT_SET_HERE"))
    assert (status, report, server.requests, directory.exists()) == (0, None, [], False)
    assert "at most 6 request(s)" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Which code is checked
# ---------------------------------------------------------------------------

def test_only_the_code_of_this_checkout_is_accepted(serve, tmp_path):
    """As a command: this checkout, a package equal to it, and one that is not."""
    site = tmp_path / "site"
    shutil.copytree(PROJECT / "src" / "mlnorm", site / "mlnorm", ignore=shutil.ignore_patterns("__pycache__"))
    server = serve(lambda body, headers: reply(body))

    def run(name, *extra, path=site):
        done = subprocess.run(
            [sys.executable, str(SCRIPT), "--provider", "local", "--endpoint", server.endpoint, "--model",
             "fake", "--output-dir", str(tmp_path / name), *extra], cwd=tmp_path, capture_output=True,
            text=True, timeout=60, env={**os.environ, "PYTHONPATH": str(path), "PYTHONDONTWRITEBYTECODE": "1"})
        report = tmp_path / name / "report.json"
        return done, json.loads(report.read_text(encoding="utf-8")) if report.is_file() else None

    done, report = run("checkout")
    assert done.returncode == 0, done.stderr
    assert report["candidate"]["package"] == str(PROJECT / "src" / "mlnorm")
    done, installed = run("installed", "--installed")
    assert done.returncode == 0, done.stderr
    assert installed["candidate"]["package"] == str(site / "mlnorm")
    assert installed["candidate"]["source_sha256"] == report["candidate"]["source_sha256"]

    sent = len(server.requests)
    with open(site / "mlnorm" / "models.py", "a", encoding="utf-8") as f:
        f.write("\n")
    done, report = run("changed", "--installed")
    assert (done.returncode, report) == (2, None) and "models.py" in done.stderr
    done, report = run("same", "--installed", path=PROJECT / "src")
    assert (done.returncode, report) == (2, None) and "from this checkout" in done.stderr
    assert len(server.requests) == sent
