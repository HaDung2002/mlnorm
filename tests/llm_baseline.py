"""
What mlnorm-kit 0.1.1 produces for configurations that already existed: the
reference that ``test_llm_baseline.py`` compares this checkout with.

The scenarios run with whichever ``mlnorm`` is imported, against fake
providers only: no network, model or credential. ``data/llm_baseline_0_1_1.json``
was written by the released 0.1.1 wheel, from an environment outside the
checkout::

    python -I tests/llm_baseline.py --write tests/data/llm_baseline_0_1_1.json

``--write`` refuses any other version, and a package that is not installed in
site-packages, so the reference cannot be regenerated from the code it checks.

Only what is determined by the input is compared. A value that differs from one
run to the next is replaced by a marker, and only under the exact names listed
in :data:`VARYING_FIELDS`; anything else that varies fails the comparison.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import unicodedata
from pathlib import Path

REFERENCE_VERSION = "0.1.1"
REFERENCE = Path(__file__).resolve().parent / "data" / "llm_baseline_0_1_1.json"
ENDPOINT = "http://localhost:9999/v1"

#: Fields whose value differs between two runs of the same code, by the file
#: they appear in. ``temp_path`` has a random name, and ``sdk_version``
#: describes the environment.
VARYING_FIELDS = {
    "trace": frozenset({"run_id", "session", "time_utc", "created_utc", "finished_utc",
                        "temp_path", "sdk_version"}),
    "checkpoint": frozenset({"run_id", "session", "created_utc", "time_utc"}),
    # A column of the cache tables; every other column is compared.
    "cache": frozenset({"created_at"}),
}
VARIES = "<varies>"

NFD_WORD = unicodedata.normalize("NFD", "không")

#: What the fake model answers; anything else is returned unchanged.
ANSWERS = {"u": "you", "wanna": "want to", "r": "are", "lol": None,
           "ko": NFD_WORD, "gr8": " great "}

SENTENCES = [["u", "r", "late", "!"], ["wanna", "go", "lol", "@ann"], ["ko", "gr8", "👍"]]
RECORDS = [{"sentence_idx": 7 + i, "tokens": tokens, "note": "kept"}
           for i, tokens in enumerate(SENTENCES)]


# ---------------------------------------------------------------------------
# Making runs comparable
# ---------------------------------------------------------------------------

def mask(value, names: frozenset, paths: dict[str, str]):
    """*value* with the named fields and the temporary paths replaced."""
    if isinstance(value, dict):
        return {k: VARIES if k in names else mask(v, names, paths) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [mask(v, names, paths) for v in value]
    if isinstance(value, str):
        for path, marker in paths.items():
            value = value.replace(path, marker)
    return value


def read_cache(path: str) -> dict:
    """Every table of a cache file: its definition and its rows by key."""
    with contextlib.closing(sqlite3.connect(path)) as conn:
        tables = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table' ORDER BY name").fetchall()
        out = {}
        for name, sql in tables:
            cursor = conn.execute(f"SELECT * FROM {name} ORDER BY key")
            columns = [c[0] for c in cursor.description]
            out[name] = {
                "sql": sql,
                "rows": [{c: VARIES if c in VARYING_FIELDS["cache"] else v
                          for c, v in zip(columns, row)} for row in cursor],
            }
    return out


# ---------------------------------------------------------------------------
# Fake providers
# ---------------------------------------------------------------------------

def reply_to(user: str, answers=ANSWERS) -> str:
    """The reply of a model that follows the token-slot protocol."""
    items = [{"sid": s["sid"], "id": t["id"], "src": t["src"],
              "out": answers.get(t["src"], t["src"])}
             for s in json.loads(user)["sentences"] for t in s["targets"]]
    return json.dumps({"items": items}, ensure_ascii=False)


def fake_provider(*replies, logprob=None, supports_logprobs=True):
    """
    A provider written against the 0.1.1 interface, as a user's own could be.

    It gives *replies* in order (a string, or a callable of the user message),
    then follows the protocol.
    """
    from mlnorm.backends.llm.providers import CompletionStatus, LlmProvider, LlmResponse

    class Fake(LlmProvider):
        def __init__(self):
            self.supports_logprobs = supports_logprobs
            self.pending = list(replies)
            self.calls = []

        def complete(self, system, user, *, temperature=0.0, seed=None,
                     max_tokens=256, logprobs=False, timeout=None):
            # The system message in full is in the trace of files(); here its hash.
            self.calls.append({
                "system_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
                "user": user, "temperature": temperature, "seed": seed,
                "max_tokens": max_tokens, "logprobs": logprobs, "timeout": timeout})
            reply = self.pending.pop(0) if self.pending else reply_to
            return LlmResponse(
                text=reply(user) if callable(reply) else reply,
                logprob=logprob if logprobs else None, prompt_tokens=11,
                completion_tokens=5, completion=CompletionStatus.COMPLETE,
                finish_reason="stop")

    return Fake()


def llm_config(**overrides) -> dict:
    return {"provider": "local", "model": "fake-model", "endpoint": ENDPOINT,
            "cache": "none", "on_reject": "copy", "allow_deletion": True,
            "context_window_tokens": 16384, "max_output_tokens": 2048,
            "concurrency": 1, **overrides}


def llm_normalizer(provider, *, normalizer=None, **overrides):
    from mlnorm.normalizer import Normalizer
    nz = Normalizer(lang="en", backend="llm", backend_config=llm_config(**overrides),
                    **(normalizer or {}))
    nz._ensure_backend()._provider = provider
    return nz


# ---------------------------------------------------------------------------
# Scenarios without the OpenAI SDK
# ---------------------------------------------------------------------------

def token_view(result) -> dict:
    """The documented fields of a result, by name (new attributes are not a difference)."""
    return {"text": result.text, "provenance": result.provenance_summary(), "tokens": [
        {"raw": t.raw, "output": t.output, "op": t.op.value, "score": t.score,
         "backend": t.backend, "candidate_source": t.candidate_source,
         "abstained": t.abstained} for t in result.tokens]}


def scores() -> dict:
    """The score of every kind of slot, for the scoring settings of 0.1.1."""
    out = {}
    cases = {f"logprob={lp}": dict(logprob=lp) for lp in (0.0, -0.01, -1.0, -5.0, None)}
    cases["provider without logprobs"] = dict(supports_logprobs=False)
    for name, fake in cases.items():
        for scoring in ("logprobs", "none"):
            provider = fake_provider(**fake)
            tokens, alignment = llm_normalizer(provider, scoring=scoring).normalize_tokens(SENTENCES)
            out[f"{scoring}, {name}"] = {
                "tokens": tokens, "alignment": alignment,
                "logprobs requested": [c["logprobs"] for c in provider.calls]}
    out["raw text"] = token_view(
        llm_normalizer(fake_provider(logprob=-0.2)).normalize("u wanna go now ? lol"))
    out["token_max_edit_ratio"] = llm_normalizer(
        fake_provider(logprob=-0.2), token_max_edit_ratio=0.3).normalize_tokens(SENTENCES)
    out["fallback"] = llm_normalizer(
        fake_provider(*["not json"] * 40, logprob=-0.2)).normalize_tokens(
            SENTENCES[:1], strict=False)
    for below in (0.0, 0.7, 0.73):
        out[f"abstain_below={below}"] = llm_normalizer(
            fake_provider(logprob=-0.05), normalizer={"abstain_below": below},
        ).normalize_tokens(SENTENCES)
    return out


def recovery() -> dict:
    """Which requests follow a rejected reply, and whose score is reported."""
    def wrong_src(user):
        return reply_to(user).replace('"src": "u"', '"src": "U"')

    def blank_out(user):
        return reply_to(user, {**ANSWERS, "u": " "})

    out = {}
    for name, replies in (("changed src", [wrong_src]), ("blank out", [blank_out]),
                          ("split", ["{}"] * 3)):
        provider = fake_provider(*replies, logprob=-0.3)
        result = llm_normalizer(provider).normalize_tokens(SENTENCES)
        out[name] = {"result": result, "calls": provider.calls}
    return out


def cascade() -> dict:
    """An LLM stage that is not the last one: which slots its score lets through."""
    from mlnorm.normalizer import Normalizer
    out = {}
    for name, fake in (("scored", dict(logprob=-0.2)), ("unscored", dict(supports_logprobs=False))):
        for threshold in (0.0, 0.4, 0.5, 0.6, 0.9):
            stage = {"name": "llm", **llm_config()}
            nz = Normalizer(lang="en", backend="cascade", backend_config={
                "stages": [{**stage, "min_confidence": threshold}, stage]})
            first, last = fake_provider(**fake), fake_provider(logprob=-1.5)
            for (backend, _), provider in zip(nz._ensure_backend()._ensure_stages(), (first, last)):
                backend._provider = provider
            tokens, alignment = nz.normalize_tokens(SENTENCES)
            out[f"{name}, min_confidence={threshold}"] = {
                "tokens": tokens, "alignment": alignment,
                "calls": [len(first.calls), len(last.calls)]}
    return out


def string_mode() -> dict:
    """String mode uses the same score formula for its guards."""
    out = {}
    for below in (None, 0.9):
        nz = llm_normalizer(fake_provider("you are late", logprob=-0.4),
                            mode="string", abstain_below=below)
        out[f"abstain_below={below}"] = token_view(nz.normalize("u r late"))
    return out


def cache(tmp: str) -> dict:
    """The entries a run writes, and what a second run replays."""
    path = os.path.join(tmp, "cache.sqlite")
    runs = []
    for scoring in ("logprobs", "none"):
        for _ in range(2):
            provider = fake_provider(logprob=-0.25)
            nz = llm_normalizer(provider, scoring=scoring, cache="sqlite", cache_path=path)
            runs.append({"scoring": scoring, "result": nz.normalize_tokens(SENTENCES),
                         "calls": len(provider.calls)})
            nz._ensure_backend().unload("en")
    return {"runs": runs, "tables": read_cache(path)}


def files(tmp: str) -> dict:
    """``normalize_tokens_file`` with a trace and a checkpoint: each file as written."""
    from mlnorm.llm_trace import TraceWriter, load_trace
    from mlnorm.runners import normalize_tokens_file

    def path(name):
        return os.path.join(tmp, name)

    Path(path("in.jsonl")).write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in RECORDS), encoding="utf-8")
    writer = TraceWriter(path("trace"))
    nz = llm_normalizer(fake_provider("{}", logprob=-0.25), cache="sqlite",
                        cache_path=path("files.sqlite"))
    normalize_tokens_file(nz, path("in.jsonl"), path("out.jsonl"), lang="en", strip_punct=True,
                          protect_tokens=True, require_ids=True, batch_sentences=2,
                          trace=writer, checkpoint=path("run.ckpt"))
    writer.finish("completed")
    header, events = load_trace(path("trace"))
    paths = {os.path.realpath(tmp): "<tmp>", tmp: "<tmp>"}
    lines = Path(path("run.ckpt")).read_text(encoding="utf-8").splitlines()
    return {
        "output": Path(path("out.jsonl")).read_text(encoding="utf-8"),
        "trace header": mask(header, VARYING_FIELDS["trace"], paths),
        "trace events": mask(events, VARYING_FIELDS["trace"], paths),
        "checkpoint": [mask(json.loads(line), VARYING_FIELDS["checkpoint"], paths)
                       for line in lines],
    }


def command_line(tmp: str) -> dict:
    """``mlnorm normalize`` and ``normalize-dataset``: the text of the files they write."""
    import yaml                                   # --backend-config is YAML

    from mlnorm.backends.llm.backend import LlmBackend
    from mlnorm.cli import main
    from mlnorm.runners import normalize_dataset

    def path(*parts):
        return os.path.join(tmp, *parts)

    Path(path("backend.yaml")).write_text(yaml.safe_dump(llm_config()), encoding="utf-8")
    Path(path("lines.txt")).write_text("u r late !\n\nwanna go lol\n", encoding="utf-8")
    out = {}
    original = LlmBackend._get_provider
    LlmBackend._get_provider = lambda self: fake_provider(logprob=-0.25)
    try:
        for name, extra in (("jsonl", ["--format", "jsonl", "--alignment"]),
                            ("jsonl without alignment", ["--format", "jsonl"]), ("text", [])):
            target = path("lines.out")
            with contextlib.redirect_stderr(io.StringIO()):
                try:
                    main(["normalize", "--backend", "llm", "--backend-config",
                          path("backend.yaml"), "--lang", "en", "--input", path("lines.txt"),
                          "--output", target, *extra])
                except SystemExit as exc:
                    assert exc.code in (0, None), exc.code
            out[name] = Path(target).read_text(encoding="utf-8")
        os.makedirs(path("raw"))
        Path(path("raw", "a.txt")).write_text(
            "#1\nu wanna go\n{A#B, positive}\n\n#2\nlol r late\n{A#B, negative}\n", encoding="utf-8")
        normalize_dataset(llm_normalizer(None), path("raw"), path("norm"), "vlsp-txt",
                          save_alignment=True, lang="en")
        out["dataset"] = {str(p.relative_to(path("norm"))): p.read_text(encoding="utf-8")
                          for p in sorted(Path(path("norm")).rglob("*")) if p.is_file()}
        assert len(out["dataset"]) == 2, sorted(out["dataset"])     # the text and its alignment
    finally:
        LlmBackend._get_provider = original
    return out


def other_backends(tmp: str) -> dict:
    """MFR, and a backend that scores in log space as UFAL does (no checkpoint needed)."""
    from mlnorm.backend import _REGISTRY, Backend, BackendCapabilities, register_backend
    from mlnorm.models import Candidate, TokenPrediction
    from mlnorm.normalizer import Normalizer

    class LogSpaceBackend(Backend):
        name = "baseline_log_space"
        capabilities = BackendCapabilities(
            granularity="token", provides_scores=True, provides_candidates=False,
            uses_sentence_context=True, requires_network=False, deterministic=True)

        def predict(self, sentences, lang, options, context=None):
            return [[TokenPrediction(
                i, [Candidate(ANSWERS.get(t.text) or t.text, -0.1 * (i + 1), "model")],
                self.name, copy_score=-1.0) for i, t in enumerate(sent)] for sent in sentences]

    dictionary = os.path.join(tmp, "normdict.json")
    Path(dictionary).write_text(json.dumps(
        {"u": {"you": 3, "u": 1}, "wanna": {"want to": 2}, "late": {"late": 1}}), encoding="utf-8")
    out = {}
    register_backend(LogSpaceBackend.name)(LogSpaceBackend)
    try:
        for name, config in ((LogSpaceBackend.name, None),
                             ("mfr", {"normdict_paths": {"en": dictionary}})):
            for below in (None, -0.15):
                nz = Normalizer(lang="en", backend=name, backend_config=config, abstain_below=below)
                out[f"{name}, abstain_below={below}"] = {
                    "token slots": nz.normalize_tokens(SENTENCES),
                    "raw text": token_view(nz.normalize("u wanna go late"))}
    finally:
        _REGISTRY.pop(LogSpaceBackend.name, None)
    return out


def identity() -> dict:
    """The resolved configuration, its checkpoint identity, and cache keys."""
    from mlnorm.backends.llm.cache import _make_cache_key
    from mlnorm.backends.llm.config import LlmConfig
    from mlnorm.checkpoint import api_identity, backend_identity
    args = ("local", "fake-model", "system", "user", 0.0, 0, 256)
    out = {
        "LlmConfig": dataclasses.asdict(LlmConfig(provider="local", model="fake-model",
                                                  endpoint=ENDPOINT)),
        "cache keys": {
            "string mode": _make_cache_key(*args, ENDPOINT, True),
            "token mode": _make_cache_key(*args, ENDPOINT, True, "protocol", 2, "format"),
            "token mode, no logprobs": _make_cache_key(*args, ENDPOINT, False, "protocol", 2,
                                                       "format")},
    }
    for scoring in ("logprobs", "none"):
        nz = llm_normalizer(fake_provider(), scoring=scoring)
        out[f"identity, scoring={scoring}"] = {
            "command line": backend_identity(nz, lang="en"), "python": api_identity(nz, lang="en")}
    return out


# ---------------------------------------------------------------------------
# Scenarios through OpenAIProvider and the SDK (needs openai and httpx)
# ---------------------------------------------------------------------------

def entry(token: str, logprob, **extra) -> dict:
    """One element of ``choices[0].logprobs.content`` as the API returns it."""
    return {"token": token, "logprob": logprob, "bytes": list(token.encode("utf-8")),
            "top_logprobs": [], **extra}


#: ``choice.logprobs`` as servers can return it, with the message content.
SDK_REPLIES = {
    "tokens": ("you", {"content": [entry("yo", -0.1), entry("u", -0.3)]}),
    "stripped content": ("\n you ", {"content": [entry("\n you ", -0.2)]}),
    "no bytes": ("you", {"content": [entry("you", -0.2, bytes=None)]}),
    "bytes field missing": ("you", {"content": [{"token": "you", "logprob": -0.2}]}),
    "not in the top 20": ("you", {"content": [entry("yo", -0.1), entry("u", -9999.0)]}),
    "other text": ("you", {"content": [entry("something", -0.2)]}),
    "empty list": ("you", {"content": []}),
    "null list": ("you", {"content": None}),
    "null": ("you", None),
}


def openai_provider(reply: dict, seen: list, **options):
    """An ``OpenAIProvider`` whose SDK client answers from *reply*, offline."""
    import httpx
    import openai

    from mlnorm.backends.llm.providers import OpenAIProvider

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(200, json={
            "id": "response-1", "object": "chat.completion", "created": 0,
            "model": body["model"], "system_fingerprint": "fp",
            "choices": [{"index": 0, "finish_reason": "stop", **reply}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}})

    provider = OpenAIProvider(endpoint=ENDPOINT, api_key="not-a-key",
                              **{"model": "gpt-4o-mini-2024-07-18", **options})
    provider._client = openai.OpenAI(
        base_url=ENDPOINT, api_key="not-a-key", max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return provider


def sdk() -> dict:
    """The request each configuration sends and the response the backend sees."""
    schema = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}

    def run(provider, seen, **arguments):
        response = provider.complete("system", "user", **{
            "temperature": 0.0, "seed": 3, "max_tokens": 64, "logprobs": True,
            "timeout": 5.0, **arguments})
        provenance = mask(response.provenance, VARYING_FIELDS["trace"], {})
        return {"request": seen[-1], "text": response.text, "logprob": response.logprob,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "completion": response.completion.value, "finish_reason": response.finish_reason,
                "completion_detail": response.completion_detail, "source": response.source,
                "provenance": provenance}

    out = {}
    for name, (content, logprobs) in SDK_REPLIES.items():
        seen: list = []
        reply = {"message": {"role": "assistant", "content": content}, "logprobs": logprobs}
        out[f"reply: {name}"] = run(openai_provider(reply, seen), seen)
    content, logprobs = SDK_REPLIES["tokens"]
    reply = {"message": {"role": "assistant", "content": content}, "logprobs": logprobs}
    for name, options, arguments in (
            ("no logprobs", {}, {"logprobs": False}),
            ("json_schema", {}, {"response_format": schema}),
            ("luna", {"model": "gpt-6-luna"}, {"response_format": schema})):
        seen = []
        out[f"request: {name}"] = run(openai_provider(reply, seen, **options), seen, **arguments)
    return out


# ---------------------------------------------------------------------------
# Running them
# ---------------------------------------------------------------------------

#: name -> function; the ones that write files take a temporary directory.
SCENARIOS = {
    "scores": scores, "recovery": recovery, "cascade": cascade, "string mode": string_mode,
    "cache": cache, "files": files, "command line": command_line,
    "other backends": other_backends, "identity": identity, "sdk": sdk,
}
_IN_DIRECTORY = {cache, files, command_line, other_backends}


def run_scenario(name: str):
    """One scenario's result as it reads back from JSON."""
    function = SCENARIOS[name]
    if function in _IN_DIRECTORY:
        with tempfile.TemporaryDirectory() as tmp:
            result = function(os.path.realpath(tmp))
    else:
        result = function()
    return json.loads(json.dumps(result, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--write", metavar="FILE", required=True)
    target = Path(parser.parse_args().write)
    os.environ["MLNORM_NETWORK_POLICY"] = "offline"

    import mlnorm
    if mlnorm.__version__ != REFERENCE_VERSION or "site-packages" not in Path(mlnorm.__file__).parts:
        sys.exit(f"refusing to write the reference: it describes the installed release "
                 f"{REFERENCE_VERSION}, but 'import mlnorm' loads {mlnorm.__version__} from "
                 f"{mlnorm.__file__}")
    result = {"mlnorm": mlnorm.__version__,
              "scenarios": {name: run_scenario(name) for name in SCENARIOS}}
    target.write_text(json.dumps(result, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
                      encoding="utf-8")
    print(f"{target}: {len(SCENARIOS)} scenarios from mlnorm-kit {mlnorm.__version__}")


if __name__ == "__main__":
    main()
