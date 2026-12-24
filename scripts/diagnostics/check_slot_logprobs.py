#!/usr/bin/env python3
"""
Check whether a server's log-probabilities work with ``scoring: slot_logprobs``.

Sends a few built-in sentences to one OpenAI-compatible server, through the
same runner as ``mlnorm normalize-tokens``, and checks the data that comes back:

* the reported tokens spell the reply they belong to;
* every score follows from those tokens. It is computed again here, from the
  server's own response and without MLNorm's scoring code, and the text it was
  taken from is confirmed to be the answer of that slot;
* how many slots have a score, and why the others have none;
* how many tokens were reported without text (their log-probability is in no
  score), and how many of them lie inside an answer;
* a second run from the cache sends nothing and gives the same scores.

It says nothing about the quality of the normalization. An answer can be wrong
with a high score, and no score is reported as a success.

Examples, from ``mlnorm/``::

    # What would be sent, and the limits. Nothing is sent or written.
    python scripts/diagnostics/check_slot_logprobs.py --provider openai \\
        --model MODEL --output-dir scratchpad/s8-openai --dry-run

    # The OpenAI API; the key is read from OPENAI_API_KEY.
    python scripts/diagnostics/check_slot_logprobs.py --provider openai \\
        --model MODEL --output-dir scratchpad/s8-openai

    # A local server without a key.
    python scripts/diagnostics/check_slot_logprobs.py --provider local \\
        --endpoint http://localhost:8000/v1 --model MODEL \\
        --output-dir scratchpad/s8-local

**Key.** Only read from an environment variable, never from an argument or a
file. ``OPENAI_API_KEY`` is used for the OpenAI API alone; for any other
endpoint name a variable with ``--api-key-env``, or a placeholder is sent. The
key is not written anywhere, and the files of the run are searched for it (not
for one under 12 characters: that is a dummy such as "EMPTY", not a secret).

**Which code runs.** ``mlnorm`` is imported from this checkout. With
``--installed`` it is the installed package instead, which must have the same
Python files as this checkout. Anything else is refused before any request.

**Files**, in a new ``--output-dir``: ``report.json`` (settings, checks,
problems, every slot), ``replies.jsonl`` (the tokens as the server reported
them), ``input``/``output``/``replay.tokens.jsonl``, ``trace/``,
``replay-trace/`` and ``cache.sqlite``.

**Exit status**: 0 every check passed; 3 usable, with gaps that are listed; 1 a
check failed; 2 nothing was sent (settings, source or directory refused).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterator, Optional

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src"

REPORT_FORMAT = "mlnorm-slot-logprobs-check/1"
OPENAI_KEY = "OPENAI_API_KEY"
PLACEHOLDER_KEY = "no-key"

#: Short, public and harmless. Between them: words of several bytes per
#: character, a quote that JSON has to escape, words to keep, words to expand.
SENTENCES = [
    ["u", "wanna", "go", "2nite", "?"],
    ["the", "café", "is", "gr8", "lol😂"],
    ["he", "said", '"thx"', "b4", "lunch"],
    ["東京", "wuz", "fun", "idk", "why"],
    ["không", "sao", "đâu", ",", "gonna", "b", "ok"],
]

PASSED, GAPS, FAILED = "passed", "gaps", "failed"
EXIT_STATUS = {PASSED: 0, FAILED: 1, GAPS: 3}

QUALITY_NOTE = ("not assessed: this checks the log-probability data only; a high "
                "score is no evidence that an answer is a correct normalization")


class SetupError(Exception):
    """The check cannot start as asked; nothing has been sent."""


class RequestLimitReached(Exception):
    """The run asked for more requests than allowed; this one was not sent."""


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="check_slot_logprobs.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("--provider", required=True, choices=("openai", "local"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--endpoint", default=None,
                        help="API base URL; required with --provider local")
    parser.add_argument("--api-key-env", default=None, metavar="NAME",
                        help=f"environment variable that holds the key (default: "
                             f"{OPENAI_KEY}, for the OpenAI API only)")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="a directory that does not exist yet")
    parser.add_argument("--installed", action="store_true",
                        help="check the installed package instead of this checkout")
    parser.add_argument("--dry-run", action="store_true",
                        help="show what would be sent and stop")
    parser.add_argument("--structured-output", default="none", choices=("none", "json_schema"))
    parser.add_argument("--batch-sentences", type=int, default=3)
    parser.add_argument("--max-requests", type=int, default=6,
                        help="requests that may be sent in all, retries included (default: 6)")
    parser.add_argument("--max-output-tokens", type=int, default=2048,
                        help="tokens a reply may have (default: 2048)")
    parser.add_argument("--context-window-tokens", type=int, default=16384,
                        help="the model's context window (default: 16384)")
    parser.add_argument("--timeout", type=float, default=120.0,
                        help="seconds to wait for the server, at most, in one request (default: 120)")
    args = parser.parse_args(argv)
    for name in ("batch_sentences", "max_requests", "max_output_tokens",
                 "context_window_tokens", "timeout"):
        if not getattr(args, name) > 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    return args


def python_files(package: Path) -> dict[str, str]:
    """The SHA-256 of every Python file of a package, by its path in it."""
    return {path.relative_to(package).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(package.rglob("*.py"))}


def load_candidate(installed: bool) -> dict:
    """Import mlnorm and make sure that it is the code of this checkout."""
    if not installed:
        sys.path.insert(0, str(SOURCE))
    try:
        import mlnorm
    except ImportError as exc:
        raise SetupError(f"mlnorm cannot be imported ({exc})") from exc
    package, own = Path(mlnorm.__file__).resolve().parent, (SOURCE / "mlnorm").resolve()
    if installed and package == own:
        raise SetupError(f"--installed: mlnorm was imported from this checkout ({package})")
    if not installed and package != own:
        raise SetupError(f"mlnorm was imported from {package}, not from this checkout ({own})")
    files, expected = python_files(package), python_files(own)
    different = sorted(name for name in set(files) | set(expected)
                       if files.get(name) != expected.get(name))
    if different:
        raise SetupError(
            f"the installed mlnorm ({package}) is not this checkout: {len(different)} "
            f"Python file(s) differ, first {different[0]}")
    return {"mlnorm_version": mlnorm.__version__, "package": str(package), "installed": installed,
            "python_files": len(files),
            "source_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def read_key(args: argparse.Namespace, endpoint: str) -> tuple[Optional[str], str]:
    """The key to send, or ``None``, and where it came from. Never prints it."""
    from mlnorm.backends.llm.config import OPENAI_DEFAULT_ENDPOINT

    name = args.api_key_env
    if name is None:
        if endpoint.rstrip("/") != OPENAI_DEFAULT_ENDPOINT.rstrip("/"):
            return None, "none (placeholder sent)"
        name = OPENAI_KEY
    key = os.environ.get(name, "").strip()
    if not key:
        raise SetupError(f"the environment variable {name} is not set or empty")
    return key, f"environment variable {name}"


def backend_config(args: argparse.Namespace) -> dict:
    """The LLM settings of the check, without the key."""
    config = {
        "provider": args.provider, "model": args.model, "mode": "token",
        "scoring": "slot_logprobs", "structured_output": args.structured_output,
        "temperature": 0.0, "seed": 0, "max_tokens": 256,
        "context_window_tokens": args.context_window_tokens,
        "max_output_tokens": args.max_output_tokens,
        "batch_sentences": args.batch_sentences, "concurrency": 1,
        # One call per attempt, one more attempt for a reply that was rejected.
        "max_retries": 1, "recovery_retries": 1, "recovery_split": False,
        # The backend allows this much for each sentence of a request.
        "timeout_s": args.timeout / min(args.batch_sentences, len(SENTENCES)),
        "cache": "sqlite", "on_reject": "copy",
    }
    if args.endpoint is not None:
        config["endpoint"] = args.endpoint
    return config


# ---------------------------------------------------------------------------
# What the server sent
# ---------------------------------------------------------------------------

def watch(client, limit: int, replies: list[dict]) -> None:
    """
    Record every response of the SDK client as the server gave it, and stop
    before a request over *limit*. MLNorm never sees the difference.
    """
    completions = client.chat.completions
    send = completions.create

    def create(**arguments):
        if len(replies) >= limit:
            raise RequestLimitReached(f"--max-requests {limit} reached")
        reply: dict = {"call": len(replies) + 1}
        replies.append(reply)                      # counted before it is sent
        try:
            response = send(**arguments)
        except Exception as exc:
            reply["error"] = type(exc).__name__
            raise
        reply.update(describe_response(response))
        return response
    completions.create = create


def describe_response(response) -> dict:
    """Read from the SDK object; the SDK does not validate what a server sends."""
    choice = next(iter(getattr(response, "choices", None) or []), None)
    content = getattr(getattr(choice, "message", None), "content", None)
    entries = getattr(getattr(choice, "logprobs", None), "content", None)
    return {
        "response_model": getattr(response, "model", None),
        "finish_reason": getattr(choice, "finish_reason", None),
        "content": content if isinstance(content, str) else None,
        "tokens": [{name: getattr(entry, name, None) for name in ("token", "bytes", "logprob")}
                   for entry in (entries if isinstance(entries, list) else [])],
    }


def token_bytes(token: dict) -> Optional[bytes]:
    """The bytes of a token as reported, else the UTF-8 of its text."""
    if isinstance(token["bytes"], list):
        try:
            return bytes(token["bytes"])
        except (TypeError, ValueError):
            return None
    if token["bytes"] is None and isinstance(token["token"], str):
        try:
            return token["token"].encode("utf-8")
        except UnicodeEncodeError:
            return None
    return None


def usable(logprob) -> bool:
    """A log-probability: a number up to 0, and not the API's -9999.0 stand-in."""
    return (isinstance(logprob, (int, float)) and not isinstance(logprob, bool)
            and -9999.0 < logprob <= 1e-6)


def describe_tokens(reply: dict) -> dict:
    """How the tokens of one reply match its text, judged from the response alone."""
    pieces = [token_bytes(token) for token in reply["tokens"]]
    content = (reply["content"] or "").encode("utf-8", "surrogatepass")
    known = None not in pieces
    spelled = b"".join(pieces) if known else b""
    spells = bool(pieces) and known and spelled.startswith(content)
    return {
        "call": reply["call"],
        "tokens": len(pieces),
        "tokens_with_bytes": sum(token["bytes"] is not None for token in reply["tokens"]),
        "spell_the_reply": spells,
        "bytes_after_the_reply": len(spelled) - len(content) if spells else None,
        "without_text": sum(piece == b"" for piece in pieces),
        "without_usable_logprob": sum(not usable(token["logprob"]) for token in reply["tokens"]),
        "reported_as_not_in_top": sum(token["logprob"] == -9999.0 for token in reply["tokens"]),
    }


# ---------------------------------------------------------------------------
# Checking the scores of the trace against it
# ---------------------------------------------------------------------------

def of_kind(events: list[dict], kind: str) -> list[dict]:
    return [event for event in events if event["kind"] == kind]


def replies_by_request(events: list[dict], replies: list[dict]) -> dict[str, dict]:
    """
    Which observed reply each traced request got. Requests were sent one at a
    time, each once; only one that was stopped before it was sent has none.
    """
    asked = [e for e in of_kind(events, "response") if e["source"] != "cache"]
    pairs = list(zip(asked, replies))
    if not len(replies) <= len(asked) <= len(replies) + 1 or any(
            event["source"] == "provider" and "error" in reply for event, reply in pairs):
        raise RuntimeError(f"{len(replies)} replies were observed and {len(asked)} traced, "
                           f"or in another order; the check itself is broken")
    return {event["request_id"]: reply for event, reply in pairs}


def slots_of(events: list[dict]) -> Iterator[tuple[int, Optional[str], dict]]:
    """``(sentence id, request id, slot)`` of every slot that was sent and answered."""
    for event in of_kind(events, "prediction"):
        for slot in event["slots"]:
            if slot["answer_score"] is not None:
                yield event["sid"], event["request_id"], slot


def answer_with(content: bytes, start: int, end: int, sid: int, slot: int) -> object:
    """
    The answer to one slot after the bytes from *start* to *end* have been
    replaced by a marker: the marker itself, if they were the answer.
    """
    text = (content[:start] + json.dumps(MARKER).encode() + content[end:]).decode("utf-8")
    reply = json.loads(text[text.index("{"):text.rindex("}") + 1])
    [item] = [i for i in reply["items"] if (i["sid"], i["id"]) == (sid, slot)]
    return item["out"]


MARKER = "<the answer was here>"
NOTHING_SEEN: dict = {"without_text_inside": 0, "quote_only": []}


def check_slot(sid: int, slot: dict, reply: dict) -> tuple[Optional[str], dict]:
    """
    Make the score of one slot again from the reply.

    Returns what is wrong, or ``None``, and what was seen on the way.
    """
    made_of, answer = slot["answer_score"], slot["answer"]
    seen: dict = {"without_text_inside": 0, "quote_only": []}
    if made_of["byte_span"] is None:
        return (None if made_of["score"] is None else "a score without a position"), seen
    if not describe_tokens(reply)["spell_the_reply"]:
        return "a position although the tokens do not spell the reply", seen
    start, end = made_of["byte_span"]
    content = reply["content"].encode("utf-8")
    literal = json.loads(content[start:end].decode("utf-8"))
    if isinstance(literal, str):
        literal = unicodedata.normalize("NFC", literal.strip())
    if literal != answer:
        return f"bytes {start}-{end} of the reply are not the answer", seen
    if answer_with(content, start, end, sid, slot["id"]) != MARKER:
        return f"bytes {start}-{end} of the reply belong to another slot", seen

    quote = 0 if answer is None else 1
    logprobs, content_tokens, position = [], 0, 0
    for token in reply["tokens"]:
        raw = token_bytes(token)
        first, position = position, position + len(raw)
        if not raw:
            seen["without_text_inside"] += start < first < end
        elif first < end and position > start:
            logprobs.append(token["logprob"])
            content_tokens += first < end - quote and position > start + quote
            if raw == b'"' and usable(token["logprob"]):
                seen["quote_only"].append(token["logprob"])
    if made_of["score"] is None:
        return None, seen
    if not content_tokens or not all(map(usable, logprobs)):
        return "a score although its tokens give none", seen
    score = math.exp(math.fsum(min(lp, 0.0) for lp in logprobs) / content_tokens)
    if not math.isclose(score, made_of["score"], rel_tol=1e-12):
        return f"score {made_of['score']!r}, but its tokens give {score!r}", seen
    return None, seen


def exercised(slots: list[dict]) -> dict[str, int]:
    """How many slots with a score cover each case the sentences are meant to test."""
    scored = [s for s in slots if s["score_kind"] == "slot" and s["answer"] is not None]
    return {
        "unicode": sum(not s["answer"].isascii() for s in scored),
        "quote": sum('"' in s["answer"] for s in scored),
        "copy": sum(s["answer"] == s["src"] for s in scored),
        "expansion": sum(" " in s["answer"] and " " not in s["src"] for s in scored),
    }


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

#: What a problem says about where to look.
CATEGORIES = {
    "request": "the server did not answer the request",
    "unreadable": "MLNorm failed while reading a reply the server did send",
    "limit": "the run needed more requests than --max-requests allows",
    "incomplete": "the reply was cut off, refused or not confirmed complete",
    "protocol": "the reply is not a valid answer to the request, whatever its log-probabilities",
    "missing_logprobs": "the reply has no log-probabilities",
    "mapping": "the log-probabilities cannot be matched to an answer",
    "unusable_logprob": "a token of an answer has no usable log-probability",
    "tokens_without_text": "tokens inside an answer were reported without text; "
                           "their log-probability is in no score",
    "score_mismatch": "a score does not follow from the server's data: a defect of MLNorm "
                      "or of this check",
    "replay": "a run from the cache differs from the run that filled it",
    "replay_not_checked": "a rejected reply is not cached, so a second run would have to "
                          "send that request again",
    "not_exercised": "no slot with a score covered this case; the model decides that",
    "credential": "the key was found in a file of this run",
    "other": "the run stopped for another reason",
}
_OUTCOMES = {"rejected_incomplete": "incomplete", "rejected_invalid": "protocol",
             "rejected_unscored": "missing_logprobs"}
_REASONS = {"token_text_mismatch": "mapping", "literal_not_located": "mapping",
            "shared_with_other_value": "mapping", "no_content_token": "mapping",
            "logprob_not_reported": "unusable_logprob"}


def why_it_stopped(error: BaseException, events: list[dict], replies: list[dict]) -> str:
    """The category of the error that ended the run."""
    if isinstance(error, RequestLimitReached):
        return "limit"
    if replies and "error" in replies[-1]:
        return "request"
    parses = of_kind(events, "parse")
    if not parses:
        return "other"
    if parses[-1]["outcome"] == "no_response" and replies:
        return "unreadable"
    return _OUTCOMES.get(parses[-1]["outcome"], "other")


class Report:
    """The problems found, and the status they add up to."""

    def __init__(self) -> None:
        self.problems: list[dict] = []

    def add(self, category: str, detail: str, *, fatal: bool, count: int = 1) -> None:
        self.problems.append({"category": category, "fatal": fatal, "count": count,
                              "meaning": CATEGORIES[category], "detail": detail})

    @property
    def status(self) -> str:
        if any(problem["fatal"] for problem in self.problems):
            return FAILED
        return GAPS if self.problems else PASSED


def assess(report: Report, events: list[dict], replies: list[dict],
           error: Optional[BaseException]) -> dict:
    """The checks on the first run; adds what is wrong to *report*."""
    from mlnorm.llm_trace import describe_exception

    stopped = None if error is None else why_it_stopped(error, events, replies)
    if error is not None:
        info = describe_exception(error)
        detail = str(error) if isinstance(error, RequestLimitReached) else info.get("message")
        status = f", HTTP {info['status_code']}" if "status_code" in info else ""
        report.add(stopped, fatal=True,
                   detail=f"the run stopped: {type(error).__name__}{status}"
                          + (f": {detail}" if detail else ""))
    # Replies that were rejected and asked for again.
    outcomes = Counter(e["outcome"] for e in of_kind(events, "parse"))
    for outcome, category in _OUTCOMES.items():
        recovered = outcomes[outcome] - (stopped == category)
        if recovered > 0:
            report.add(category, "a reply was rejected and requested again", fatal=False, count=recovered)

    received = [reply for reply in replies if "error" not in reply]
    described = [describe_tokens(reply) for reply in received]
    bare = sum(not reply["tokens"] for reply in received)
    if bare and not any(p["category"] == "missing_logprobs" for p in report.problems):
        report.add("missing_logprobs", "a reply came without them", fatal=False, count=bare)

    # Both sides must agree on whether the tokens spell the reply.
    by_request = replies_by_request(events, replies)
    for event in of_kind(events, "response"):
        if event["source"] == "provider" and event["token_logprobs"] is not None:
            reply = by_request[event["request_id"]]
            if (event["token_logprobs"]["problem"] is None) != describe_tokens(reply)["spell_the_reply"]:
                report.add("score_mismatch", f"call {reply['call']}: MLNorm and this check disagree "
                                             f"on whether the tokens spell the reply", fatal=True)

    slots, wrong, confirmed, inside, quotes = [], [], 0, 0, []
    for sid, request_id, slot in slots_of(events):
        reply = by_request[request_id]
        try:
            problem, seen = check_slot(sid, slot, reply)
        except Exception as exc:                                         # noqa: BLE001
            # The requests are paid for: a check that fails must not lose the report.
            problem, seen = f"could not be checked ({type(exc).__name__}: {exc})", NOTHING_SEEN
        if problem is not None:
            wrong.append(f"sentence {sid} slot {slot['id']}: {problem}")
        confirmed += problem is None and slot["answer_score"]["score"] is not None
        inside += seen["without_text_inside"]
        quotes += seen["quote_only"]
        slots.append({"sid": sid, "id": slot["id"], "src": slot["backend_text"],
                      "answer": slot["answer"], "score": slot["answer_score"]["score"],
                      "score_kind": slot["score_kind"], "reason": slot["answer_score"]["reason"],
                      "call": reply["call"]})
    if wrong:
        report.add("score_mismatch", wrong[0], fatal=True, count=len(wrong))
    scored = sum(slot["score_kind"] == "slot" for slot in slots)
    reasons = Counter(slot["reason"] for slot in slots if slot["reason"] is not None)
    for reason, count in sorted(reasons.items()):
        report.add(_REASONS[reason], f"slots without a score: {reason}", fatal=not scored, count=count)
    if inside:
        report.add("tokens_without_text", "inside an answer", fatal=False, count=inside)
    cases = exercised(slots)
    if error is None and scored:
        for case, count in cases.items():
            if not count:
                report.add("not_exercised", case, fatal=False)
    return {
        "replies": described,
        "slots": {"answered": len(slots), "scored": scored,
                  "unavailable_reasons": dict(sorted(reasons.items())),
                  "scores_confirmed": confirmed},
        "tokens": {
            "reported": sum(d["tokens"] for d in described),
            "without_text": sum(d["without_text"] for d in described),
            "without_text_inside_an_answer": inside,
            "quote_only": {"count": len(quotes),
                           "lowest_probability": math.exp(min(min(quotes), 0.0)) if quotes else None},
        },
        "exercised": cases,
        "slot_table": slots,
    }


def compare_replay(report: Report, first: dict, second: dict) -> dict:
    """The second run must send nothing and give the same output and scores."""
    def scores(events):
        return [(event["sid"], event["slots"]) for event in of_kind(events, "prediction")]
    checks = {
        "requests_sent": len(second["replies"]),
        "finished": second["error"] is None,
        "same_output": first["output"] == second["output"],
        "same_scores": scores(first["events"]) == scores(second["events"]),
        "same_counts": first["slot_scores"] == second["slot_scores"],
    }
    wrong = [name for name in checks
             if (checks[name] != 0 if name == "requests_sent" else not checks[name])]
    if wrong:
        report.add("replay", ", ".join(wrong), fatal=True)
    return checks


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def run(config: dict, directory: Path, name: str, trace: str, limit: int, batch: int) -> dict:
    """One run through the runner of ``normalize-tokens``; an error is returned, not raised."""
    from mlnorm.llm_trace import TraceWriter, load_trace
    from mlnorm.normalizer import Normalizer
    from mlnorm.runners import FileReport, normalize_tokens_file

    nz = Normalizer(lang="en", backend="llm", backend_config=config)
    replies: list[dict] = []
    watch(nz._ensure_backend()._get_provider()._get_client(), limit, replies)
    target = directory / f"{name}.tokens.jsonl"
    file = FileReport(str(directory / "input.tokens.jsonl"), str(target))
    writer, error = TraceWriter(str(directory / trace)), None
    try:
        normalize_tokens_file(nz, file.input_path, file.output_path, lang="en", require_ids=True,
                              batch_sentences=batch, trace=writer, report=file)
    except Exception as exc:                                             # noqa: BLE001
        error = exc
    writer.finish("completed" if error is None else "failed")
    nz._ensure_backend().unload("en")
    return {"replies": replies, "error": error, "events": load_trace(str(directory / trace))[1],
            "output": target.read_bytes() if target.is_file() else None,
            "slot_scores": file.slot_scores}


def files_with(directory: Path, secret: Optional[str]) -> list[str]:
    """The files of the run that hold *secret*; a dummy key is not one."""
    if secret is None or len(secret) < 12:
        return []
    return [path.relative_to(directory).as_posix() for path in sorted(directory.rglob("*"))
            if path.is_file() and secret.encode("utf-8") in path.read_bytes()]


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")


def check(args: argparse.Namespace) -> int:
    if args.output_dir.exists():
        raise SetupError(f"--output-dir {args.output_dir} exists; every check needs a new one")
    candidate = load_candidate(args.installed)
    from mlnorm.backends.llm import LlmBackend
    from mlnorm.backends.llm.slot_scores import TOKEN_SLOT_SCORE_VERSION

    config = backend_config(args)
    try:
        from importlib.metadata import version
        sdk = version("openai")
        backend = LlmBackend(**config)
        endpoint = backend.cfg.endpoint
    except ImportError as exc:
        raise SetupError("the openai package is needed: pip install 'mlnorm-kit[llm]'") from exc
    except ValueError as exc:
        raise SetupError(str(exc)) from exc
    config["endpoint"] = endpoint
    if not backend._get_provider().supports_token_logprobs:
        raise SetupError(f"mlnorm does not ask model {args.model} for log-probabilities")

    print(f"mlnorm {candidate['mlnorm_version']} from {candidate['package']}")
    print(f"{args.provider} {endpoint} model {args.model}")
    print(f"{len(SENTENCES)} sentences, {args.batch_sentences} per request; at most "
          f"{args.max_requests} request(s) of up to {args.max_output_tokens} output tokens, "
          f"at most {args.timeout:g} s each")
    if args.dry_run:
        for sid, tokens in enumerate(SENTENCES):
            print(f"  {sid}: {tokens}")
        print("dry run: nothing was sent or written")
        return 0

    key, key_source = read_key(args, endpoint)
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True)
    (directory / "input.tokens.jsonl").write_text("".join(
        json.dumps({"sentence_idx": sid, "tokens": tokens}, ensure_ascii=False) + "\n"
        for sid, tokens in enumerate(SENTENCES)), encoding="utf-8")
    config["cache_path"] = str(directory / "cache.sqlite")
    with_key = {**config, "api_key": key or PLACEHOLDER_KEY}

    report = Report()
    first = run(with_key, directory, "output", "trace", args.max_requests, args.batch_sentences)
    with open(directory / "replies.jsonl", "w", encoding="utf-8") as f:
        for reply in first["replies"]:
            f.write(json.dumps(reply, ensure_ascii=True, default=str) + "\n")
    results = assess(report, first["events"], first["replies"], first["error"])
    replay = None
    if any(e["outcome"] != "accepted" for e in of_kind(first["events"], "parse")):
        if first["error"] is None:
            report.add("replay_not_checked", "a reply was rejected in the first run", fatal=False)
    elif first["error"] is None:
        second = run(with_key, directory, "replay", "replay-trace", 0, args.batch_sentences)
        replay = compare_replay(report, first, second)

    record = {
        "format": REPORT_FORMAT,
        "status": report.status,
        "normalization_quality": QUALITY_NOTE,
        "candidate": {**candidate, "score_rule": TOKEN_SLOT_SCORE_VERSION},
        "environment": {"python": platform.python_version(), "openai": sdk},
        "settings": {"backend_config": config, "key": key_source,
                     "limits": {"requests": args.max_requests, "timeout_s": args.timeout}},
        "requests_sent": len(first["replies"]),
        "problems": report.problems,
        **results,
        "slot_scores": first["slot_scores"],
        "replay": replay,
    }
    write_json(directory / "report.json", record)
    # Last, so that the report is searched too.
    leaked = files_with(directory, key)
    if leaked:
        report.add("credential", ", ".join(leaked), fatal=True)
        record.update(status=report.status, problems=report.problems)
        write_json(directory / "report.json", record)
    print_summary(record, directory)
    return EXIT_STATUS[report.status]


def print_summary(record: dict, directory: Path) -> None:
    slots, tokens, replay = record["slots"], record["tokens"], record["replay"]
    print(f"\nstatus: {record['status']}  ({record['requests_sent']} request(s) sent)")
    spelled = sum(reply["spell_the_reply"] for reply in record["replies"])
    print(f"  replies whose tokens spell the text: {spelled} of {len(record['replies'])}")
    print(f"  slots with a score:                  {slots['scored']} of {slots['answered']}"
          + (f"  (without: {slots['unavailable_reasons']})" if slots["unavailable_reasons"] else ""))
    print(f"  scores confirmed from the response:  {slots['scores_confirmed']} of {slots['scored']}")
    print(f"  tokens reported without text:        {tokens['without_text']} of {tokens['reported']}, "
          f"{tokens['without_text_inside_an_answer']} inside an answer")
    print("  replay from the cache:               "
          + ("not checked" if replay is None else "same scores, no request"
             if not any(p["category"] == "replay" for p in record["problems"]) else f"DIFFERS {replay}"))
    for problem in record["problems"]:
        print(f"  {'FAILED' if problem['fatal'] else 'gap'} [{problem['category']}] x{problem['count']}: "
              f"{problem['detail']}\n      {problem['meaning']}")
    print(f"  normalization quality: {record['normalization_quality']}")
    print(f"report: {directory / 'report.json'}")


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        return check(args)
    except SetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    os.chdir(ROOT)                    # relative paths start at mlnorm/, as in the other scripts
    raise SystemExit(main())
