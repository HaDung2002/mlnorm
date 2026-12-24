"""
Opt-in trace of LLM token-mode normalization (``normalize-tokens --llm-trace-dir``).

An observation tool: it records what each stage actually handled, at the
boundary where the value exists, so a wrong output can be traced to the stage
that first produced it. It never changes a request, a cache key, a prediction
or an output, and nothing it writes is sent to the model.

One run writes one new directory:

``trace.json``
    Header: format version, run id, allowlisted settings, final status.
``events.jsonl``
    One JSON object per line, appended as the run goes (flushed per event, so
    a run that fails keeps everything recorded before the failure).

Events (field ``kind``); ``sid`` is the input record's ``sentence_idx`` and
``id`` an original slot index, as on the wire:

``job``          runner — one input/output file pair
``batch``        runner — the records handed to one Normalizer call
``sentence``     Normalizer — RAW slots, what the backend is given, protection,
                 punctuation split, fragments
``request``      backend — exact messages, ``response_format`` and planned
                 parameters, written *before* the provider is called
``response``     backend — the text the provider (or the cache) returned, with
                 the provider's own metadata, written *before* the completion
                 gate and the parser; or the absence of a response
``parse``        backend — validation outcome; per target the raw JSON ``out``
                 item(s) and the parsed value
``prediction``   backend — the candidate for every slot of a sentence; with
                 ``scoring: slot_logprobs`` also its score before abstention
                 and, in ``answer_score``, the log-probabilities it was made of
``final``        Normalizer — each slot's value after each shared stage
``written``      runner — the tokens written to the temporary output file
``publication``  runner — output published, or failed before publication

Nothing here holds credentials: settings and provider metadata are copied
from explicit allowlists, and a foreign exception is recorded by type (and
HTTP status) only, never by message.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit

TRACE_FORMAT = "mlnorm-llm-trace/1"
HEADER_FILE = "trace.json"
EVENTS_FILE = "events.jsonl"

#: Backend settings copied into the header — never api_key/api_key_file.
_BACKEND_SETTINGS = (
    "provider", "model", "endpoint", "mode", "structured_output",
    "structured_output_exact_count", "temperature", "seed", "max_tokens",
    "context_window_tokens", "max_output_tokens", "prompt_overhead_tokens",
    "batch_sentences", "concurrency", "max_retries", "timeout_s", "scoring",
    "on_reject", "allow_deletion", "enforce_passthrough",
    "token_max_edit_ratio", "cache", "abstain_below", "recovery_retries",
    "recovery_split",
)

#: Providers whose adapter reports the SDK response and its metadata.
TRACEABLE_PROVIDERS = ("openai", "local")


class LlmTraceError(Exception):
    """
    The trace that was asked for cannot be written, or is not supported.

    Deliberately not an ``OSError``/``RuntimeError``/``ValueError``: the LLM
    backend retries ``OSError`` as a transient network failure and turns a
    ``RuntimeError`` into fallback copies in lenient runs. A trace failure is
    neither, and must stop the run instead.
    """


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dumps(obj: Any) -> str:
    """One JSON line; exact strings survive (NFD, newlines, any code point)."""
    line = json.dumps(obj, ensure_ascii=False)
    try:
        line.encode("utf-8")
    except UnicodeEncodeError:          # e.g. a lone surrogate from a server
        line = json.dumps(obj, ensure_ascii=True)
    return line


def sanitize_endpoint(endpoint: Optional[str]) -> Optional[str]:
    """The endpoint without user info, query or fragment."""
    if not endpoint:
        return endpoint
    try:
        parts = urlsplit(endpoint)
        host = parts.hostname or ""
        if parts.port:
            host = f"{host}:{parts.port}"
        return urlunsplit((parts.scheme, host, parts.path, "", ""))
    except ValueError:
        return "<unparseable endpoint>"


def describe_exception(exc: BaseException) -> dict:
    """
    An exception as the trace records it: type, plus HTTP status when the
    exception carries one. Messages are kept only for mlnorm's own errors,
    whose text is built by this package; a foreign message (SDK, HTTP client,
    OS) may quote a credential and is left out.
    """
    cls = type(exc)
    info: dict = {"type": f"{cls.__module__}.{cls.__qualname__}"}
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        info["status_code"] = status
    if cls.__module__.startswith("mlnorm."):
        info["message"] = str(exc)
    return info


def backend_settings(cfg: Any) -> dict:
    """The allowlisted backend settings of an ``LlmConfig``."""
    out = {name: getattr(cfg, name, None) for name in _BACKEND_SETTINGS}
    out["endpoint"] = sanitize_endpoint(out.get("endpoint"))
    return out


def file_sha256(path: str) -> Optional[str]:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

class TraceWriter:
    """
    Writes one run's trace into a new (or empty) directory.

    Thread-safe: events from concurrent requests are serialized under one
    lock, each carrying its own ids, so nothing depends on line order.
    """

    def __init__(self, directory: str, *, header: Optional[dict] = None):
        path = Path(directory)
        try:
            if path.exists():
                if not path.is_dir():
                    raise LlmTraceError(f"--llm-trace-dir {directory}: not a directory")
                if any(path.iterdir()):
                    raise LlmTraceError(
                        f"--llm-trace-dir {directory} is not empty; traces are "
                        f"never appended to an earlier run — use a new directory")
            path.mkdir(parents=True, exist_ok=True)
            # Exclusive create: two runs can never share an events file.
            self._events = open(path / EVENTS_FILE, "x", encoding="utf-8")
        except LlmTraceError:
            raise
        except OSError as exc:
            raise LlmTraceError(
                f"--llm-trace-dir {directory}: cannot create the trace "
                f"({type(exc).__name__}: {exc.strerror or exc})") from exc
        self.directory = str(path)
        self.run_id = (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                       + "-" + uuid.uuid4().hex[:8])
        self._lock = threading.Lock()
        self._seq = 0
        self._jobs = itertools.count(1)
        self._closed = False
        self.header = {
            "format": TRACE_FORMAT,
            "run_id": self.run_id,
            "created_utc": _now(),
            "status": "running",
            "events_file": EVENTS_FILE,
            **(header or {}),
        }
        self._write_header()

    # -- low level -----------------------------------------------------

    def _write_header(self) -> None:
        target = Path(self.directory) / HEADER_FILE
        tmp = None
        try:
            # Exclusive, randomly named temp file: never follows a link.
            fd, tmp = tempfile.mkstemp(prefix=f".{HEADER_FILE}.", suffix=".tmp",
                                       dir=self.directory)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(json.dumps(self.header, ensure_ascii=False, indent=2))
            os.replace(tmp, target)
        except OSError as exc:
            if tmp is not None:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            raise LlmTraceError(
                f"cannot write {target} ({type(exc).__name__})") from exc

    def emit(self, kind: str, **fields: Any) -> None:
        """Append one event; raises LlmTraceError if it cannot be written."""
        with self._lock:
            if self._closed:
                raise LlmTraceError(f"trace {self.directory} is already closed")
            self._seq += 1
            record = {"seq": self._seq, "kind": kind, "run_id": self.run_id,
                      "time_utc": _now(), **fields}
            try:
                self._events.write(_dumps(record) + "\n")
                self._events.flush()
            except (OSError, ValueError) as exc:
                raise LlmTraceError(
                    f"cannot write trace event {kind!r} to {self.directory} "
                    f"({type(exc).__name__})") from exc

    # -- scopes --------------------------------------------------------

    def start_job(self, input_path: str, output_path: str, options: dict) -> "TraceJob":
        job = TraceJob(self, f"job-{next(self._jobs):04d}", input_path, output_path)
        self.emit("job", job_id=job.job_id,
                  input_path=input_path, input_realpath=os.path.realpath(input_path),
                  input_sha256=file_sha256(input_path),
                  output_path=output_path, output_realpath=os.path.realpath(output_path),
                  options=options)
        return job

    def finish(self, status: str, reason: Any = None) -> None:
        """Record the run's end state in the header and close the events file."""
        with self._lock:
            if not self._closed:
                self._closed = True
                try:
                    self._events.close()
                except OSError:
                    pass
            self.header.update(status=status, finished_utc=_now(), events=self._seq)
            if reason:
                self.header["reason"] = reason
        self._write_header()


class TraceJob:
    """One input/output pair of the runner."""

    def __init__(self, writer: TraceWriter, job_id: str, input_path: str, output_path: str):
        self.writer, self.job_id = writer, job_id
        self.input_path, self.output_path = input_path, output_path
        self._batches = itertools.count(1)

    def batch(self, sids: list) -> "TraceBatch":
        batch = TraceBatch(self, f"{self.job_id}-b{next(self._batches):05d}")
        batch.emit("batch", sids=list(sids))
        return batch

    def emit(self, kind: str, **fields: Any) -> None:
        self.writer.emit(kind, job_id=self.job_id, **fields)

    def published(self, output_path: str, records: int) -> None:
        self.emit("publication", status="published", output_path=output_path,
                  records=records, output_sha256=file_sha256(output_path))

    def failed_before_publication(self, exc: BaseException, temp_removed: bool) -> None:
        self.emit("publication", status="failed_before_publication",
                  output_path=self.output_path, error=describe_exception(exc),
                  temp_file_removed=temp_removed)


class TraceBatch:
    """The scope a Normalizer call and its backend requests write under."""

    def __init__(self, job: TraceJob, batch_id: str):
        self.job, self.batch_id = job, batch_id
        self._requests = itertools.count(1)
        self._lock = threading.Lock()

    def new_request_id(self) -> str:
        with self._lock:
            return f"{self.batch_id}-r{next(self._requests):04d}"

    def emit(self, kind: str, **fields: Any) -> None:
        self.job.emit(kind, batch_id=self.batch_id, **fields)


# ---------------------------------------------------------------------------
# Reading a trace back (offline; never writes, never calls a model)
# ---------------------------------------------------------------------------

def load_trace(directory: str) -> tuple[dict, list[dict]]:
    """The header and the events, each with its ``events.jsonl`` line number."""
    path = Path(directory)
    header = json.loads((path / HEADER_FILE).read_text(encoding="utf-8"))
    events = []
    with open(path / EVENTS_FILE, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                event = json.loads(line)
                event["_line"] = n
                events.append(event)
    return header, events


def _first(events: list[dict], kind: str, **match: Any) -> Optional[dict]:
    return next((e for e in events if e["kind"] == kind
                 and all(e.get(k) == v for k, v in match.items())), None)


def _last(events: list[dict], kind: str, **match: Any) -> Optional[dict]:
    return next((e for e in reversed(events) if e["kind"] == kind
                 and all(e.get(k) == v for k, v in match.items())), None)


def _slot(event: Optional[dict], slot: int) -> Optional[dict]:
    if event is None:
        return None
    return next((s for s in event.get("slots", []) if s.get("id") == slot), None)


def _items_from_text(text: str, sid: int, slot: int) -> Optional[list]:
    """
    Items for one address read from a response the pipeline did not parse
    (e.g. rejected as incomplete), for display only; ``None`` if unreadable.
    """
    body = text.strip()
    if body.startswith("```"):
        body = body.split("\n", 1)[-1].rsplit("```", 1)[0]
    try:
        payload = json.loads(body)
        items = payload["items"]
    except (ValueError, KeyError, TypeError):
        return None
    if not isinstance(items, list):
        return None
    # A src_b64 recovery reply carries "src_b64" (raw, as written), not "src".
    return [{"n": n, "src": i.get("src"), "src_present": "src" in i,
             **({"src_b64": i["src_b64"]} if "src_b64" in i else {}),
             "out": i.get("out"), "out_present": "out" in i}
            for n, i in enumerate(items)
            if isinstance(i, dict) and i.get("sid") == sid and i.get("id") == slot]


def slot_report(directory: str, sid: int, slot: int, job_id: Optional[str] = None,
                input_path: Optional[str] = None) -> dict:
    """
    Everything the trace recorded about one slot (``sid`` = the record's
    ``sentence_idx``, ``slot`` = its original index), stage by stage, and the
    token the published output file holds now. Read-only.
    """
    header, events = load_trace(directory)
    report: dict = {"trace": directory, "format": header.get("format"),
                    "run_id": header.get("run_id"), "trace_status": header.get("status"),
                    "sid": sid, "slot": slot}
    jobs = [e for e in events if e["kind"] == "job"
            and (job_id is None or e["job_id"] == job_id)
            and (input_path is None or os.path.realpath(input_path) == e["input_realpath"])]
    holding = [j for j in jobs if any(
        e["kind"] == "batch" and e["job_id"] == j["job_id"] and sid in e["sids"]
        for e in events)]
    if len(holding) != 1:
        report["error"] = ("no traced job holds this sentence_idx" if not holding else
                           "several jobs hold this sentence_idx; pass --job or --input")
        report["jobs"] = [(j["job_id"], j["input_path"]) for j in holding]
        return report
    job = holding[0]
    jid = job["job_id"]
    report.update(job_id=jid, input_path=job["input_path"], output_path=job["output_path"])
    job_events = [e for e in events if e.get("job_id") == jid]

    sentence = _first(job_events, "sentence", sid=sid)
    report["raw"] = _slot(sentence, slot)
    report["batch_id"] = sentence["batch_id"] if sentence else None
    if sentence is not None and report["raw"] is None:
        report["error"] = f"sentence_idx {sid} has no slot {slot}"
        return report

    # Every request that carried this slot: the first attempt, and any
    # recovery retries or split parts. The accepted one is the slot's story;
    # without one, the last attempt is.
    carried = [e for e in job_events if e["kind"] == "request" and any(
        s["sid"] == sid and any(t["id"] == slot for t in s["targets"])
        for s in e["sentences"])]
    attempts = []
    for e in carried:
        parse = _last(job_events, "parse", request_id=e["request_id"])
        attempts.append({"request_id": e["request_id"], "recovery": e.get("recovery"),
                         "outcome": parse["outcome"] if parse else None,
                         "consequence": parse["consequence"] if parse else None})
    report["attempts"] = attempts
    accepted = [e for e, a in zip(carried, attempts) if a["outcome"] == "accepted"]
    request = accepted[-1] if accepted else (carried[-1] if carried else None)
    report["request"] = None
    report["response"] = None
    report["parse"] = None
    if request is not None:
        rid = request["request_id"]
        sent = next(t for s in request["sentences"] if s["sid"] == sid
                    for t in s["targets"] if t["id"] == slot)
        report["request"] = {"request_id": rid, "sent_src": sent["src"],
                             "target_count": request["target_count"],
                             "max_tokens": request["planned"]["max_tokens"],
                             "line": request["_line"]}
        response = _last(job_events, "response", request_id=rid)
        if response is not None:
            report["response"] = {k: response.get(k) for k in (
                "source", "text", "completion", "finish_reason", "completion_detail",
                "provider_metadata", "cached_metadata", "attempts", "error")}
            if "token_logprobs" in response:             # scoring: slot_logprobs
                report["response"]["token_logprobs"] = response["token_logprobs"]
            report["response"]["line"] = response["_line"]
        parse = _last(job_events, "parse", request_id=rid)
        if parse is not None:
            entry = next((e for e in parse["slots"]
                          if e["sid"] == sid and e["id"] == slot), None)
            report["parse"] = {"outcome": parse["outcome"], "consequence": parse["consequence"],
                               "error": parse.get("error"),
                               "json_readable": parse.get("json_readable"),
                               "slot": entry, "line": parse["_line"],
                               "items_read_by": "pipeline parser"}
            text = (report["response"] or {}).get("text")
            if parse["outcome"] == "rejected_incomplete" and isinstance(text, str):
                # The pipeline never parsed this response; show what it says.
                report["parse"]["slot"] = dict(entry or {}, raw_items=_items_from_text(text, sid, slot))
                report["parse"]["items_read_by"] = "inspector (not parsed by the pipeline)"

    prediction = next((e for e in job_events if e["kind"] == "prediction" and e["sid"] == sid
                       and e["slot_range"] and e["slot_range"][0] <= slot <= e["slot_range"][1]),
                      None)
    report["prediction"] = _slot(prediction, slot)
    if prediction is not None:
        report["prediction_scope"] = {"request_id": prediction["request_id"],
                                      "no_request_reason": prediction["no_request_reason"]}
    report["final"] = _slot(_first(job_events, "final", sid=sid), slot)
    written = _first(job_events, "written", sid=sid)
    report["written"] = None if written is None else {
        "token": written["tokens"][slot] if slot < len(written["tokens"]) else None,
        "temp_line": written["temp_line"]}
    publication = _first(job_events, "publication")
    report["publication"] = None if publication is None else {
        k: publication.get(k) for k in ("status", "output_path", "records",
                                        "output_sha256", "error", "temp_file_removed")}
    report["output_file"] = _output_token(publication, sid, slot)
    report["path"] = _value_path(report)
    changed = [p for p in report["path"] if p["changed"]]
    report["first_change"] = changed[0]["stage"] if changed else None
    return report


def _output_token(publication: Optional[dict], sid: int, slot: int) -> dict:
    """What the published output file holds now — read, never written."""
    if not publication or publication.get("status") != "published":
        return {"checked": False, "reason": "this run did not publish the output"}
    path = publication["output_path"]
    if not os.path.isfile(path):
        return {"checked": False, "reason": f"{path} no longer exists"}
    same = file_sha256(path) == publication.get("output_sha256")
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                if record.get("sentence_idx") == sid:
                    tokens = record.get("tokens", [])
                    return {"checked": True, "path": path, "unchanged_since_publication": same,
                            "token": tokens[slot] if slot < len(tokens) else None}
    return {"checked": True, "path": path, "unchanged_since_publication": same,
            "token": None, "reason": "sentence_idx not found in the output file"}


def _value_path(report: dict) -> list[dict]:
    """
    The slot's value at every recorded stage, in pipeline order, each marked
    ``changed`` when it differs from the stage before. Reasons are only those
    the pipeline recorded.
    """
    raw = report.get("raw") or {}
    path = [{"stage": "RAW input", "value": raw.get("raw")},
            {"stage": "given to backend", "value": raw.get("backend_text")}]
    request = report.get("request")
    if request is not None:
        path.append({"stage": "sent src", "value": request["sent_src"]})
        entry = (report.get("parse") or {}).get("slot") or {}
        items = entry.get("raw_items") or []
        if len(items) == 1 and items[0].get("out_present"):
            path.append({"stage": "raw provider response (JSON out)", "value": items[0]["out"]})
        if entry.get("parsed_state") in ("answer", "deletion"):
            path.append({"stage": "parser", "value": entry.get("parsed"),
                         "reason": ("trimmed/NFC by the parser"
                                    if (entry.get("parser_change") or {}).get("changed") else None)})
    pred = report.get("prediction")
    if pred:
        path.append({"stage": "backend candidate", "value": pred.get("candidate"),
                     "reason": ("token guard rejected the answer" if pred.get("token_guard")
                                else pred.get("passthrough_reason"))})
    final = report.get("final") or {}
    for stage in final.get("stages", []):
        path.append({"stage": f"normalizer {stage['stage']}", "value": stage["value"],
                     "reason": stage.get("reason")})
    if "final" in final:
        path.append({"stage": "final token", "value": final["final"]})
    if report.get("written"):
        path.append({"stage": "written to temp file", "value": report["written"]["token"]})
    out = report.get("output_file") or {}
    if out.get("checked"):
        path.append({"stage": "published output file", "value": out.get("token")})
    previous = object()
    for i, step in enumerate(path):
        step["changed"] = i > 0 and step["value"] != previous
        previous = step["value"]
    return path


def _answer_score_text(answer: Optional[dict]) -> str:
    """How the score of the model's answer was made, or why it has none."""
    if answer is None:
        return ""
    if answer["score"] is None:
        return f"  (answer: no score, {answer['reason']})"
    return (f"  (answer: exp({answer['logprob_sum']} / {answer['content_tokens']}) = "
            f"{answer['score']}; {answer['covering_tokens']} token(s) from token "
            f"{answer['first_token']})")


def format_slot_report(report: dict, show_raw: bool = False) -> str:
    """Human-readable view of :func:`slot_report`."""
    q = repr
    out = [f"trace {report['trace']} ({report.get('format')}, run {report.get('run_id')}, "
           f"trace status {report.get('trace_status')})",
           f"sentence_idx={report['sid']} slot={report['slot']}"]
    if report.get("error"):
        out.append(f"ERROR: {report['error']}")
        out += [f"  {jid}: {path}" for jid, path in report.get("jobs", [])]
        return "\n".join(out)
    out.append(f"job {report['job_id']} (batch {report['batch_id']}): "
               f"{report['input_path']} -> {report['output_path']}")
    raw = report.get("raw") or {}
    split = (f"  [punctuation split {q(raw.get('prefix'))} | core | {q(raw.get('suffix'))}]"
             if raw.get("prefix") or raw.get("suffix") else "")
    out.append(f"RAW source:           {q(raw.get('raw'))}  (fragment {raw.get('fragment')}, "
               f"caller-protected {raw.get('caller_protected')}){split}")
    request = report.get("request")
    pred = report.get("prediction") or {}
    scope = report.get("prediction_scope") or {}
    if len(report.get("attempts") or []) > 1:
        out.append("attempts for this slot (recovery):")
        for a in report["attempts"]:
            why = a.get("recovery") or {}
            out.append(f"  {a['request_id']}: {a['outcome']} -> {a['consequence']}"
                       + (f"  [{why.get('kind')} after {why.get('after')}]" if why else ""))
    if request is None:
        out.append(f"sent src:             NOT SENT — {pred.get('passthrough_reason') or scope.get('no_request_reason') or 'no request recorded'}")
    else:
        out.append(f"sent src:             {q(request['sent_src'])}  (request {request['request_id']}, "
                   f"{request['target_count']} targets, max_tokens {request['max_tokens']}; "
                   f"events.jsonl line {request['line']})")
        resp = report.get("response")
        if resp is None:
            out.append("raw response:         NOT RECORDED (run stopped before it arrived)")
        elif resp["source"] == "none":
            out.append(f"raw response:         NONE — no response exists; provider call raised {resp.get('error')}")
        else:
            meta = resp.get("provider_metadata") or {}
            content = meta.get("message_content") or {}
            out.append(f"raw response:         source={resp['source']} completion={resp.get('completion')} "
                       f"finish_reason={resp.get('finish_reason')!r} response_id={meta.get('response_id')!r} "
                       f"model={meta.get('response_model')!r} system_fingerprint={meta.get('system_fingerprint')!r} "
                       f"usage={meta.get('usage')}  (events.jsonl line {resp['line']})")
            if meta:
                out.append(f"                      SDK message.content identical to pipeline text: "
                           f"{content.get('same_as_text')}")
            if resp["source"] == "cache":
                out.append(f"                      {(resp.get('cached_metadata') or {}).get('not_stored')}")
        parse = report.get("parse") or {}
        entry = parse.get("slot") or {}
        items = entry.get("raw_items")
        if resp is not None and resp["source"] != "none":
            if parse.get("json_readable") is False or items is None:
                out.append("raw response out:     JSON not readable — see the full raw response (--show-raw)")
            elif not items:
                out.append("raw response out:     the response has no item for this slot")
            else:
                shown = ", ".join(q(i["out"]) if i.get("out_present") else "<no 'out' key>" for i in items)
                out.append(f"raw response out:     {shown}"
                           + (f"   ({len(items)} items for this slot)" if len(items) > 1 else "")
                           + f"   [read by {parse.get('items_read_by')}]")
        if parse.get("outcome") == "accepted":
            change = entry.get("parser_change") or {}
            out.append(f"parsed out:           {q(entry.get('parsed'))} [{entry.get('parsed_state')}]"
                       + (f"  (parser changed it: stripped={change.get('stripped')}, nfc={change.get('nfc')})"
                          if change.get("changed") else "  (parser left it unchanged)"))
        elif parse:
            err = parse.get("error") or {}
            out.append(f"parsed out:           NONE — {parse['outcome']} ({parse['consequence']}): "
                       f"{err.get('type')}" + (f": {err.get('message')}" if err.get("message") else ""))
        else:
            out.append("parsed out:           NOT RECORDED")
    if pred:
        out.append(f"backend candidate:    {q(pred.get('candidate'))} source={pred.get('source')} "
                   f"answer_state={pred.get('answer_state')}"
                   + (f" token_guard={pred['token_guard']}" if pred.get("token_guard") else ""))
        if "score_kind" in pred:
            out.append(f"score:                {pred['score']} [{pred['score_kind']}], before "
                       f"abstention" + _answer_score_text(pred.get("answer_score")))
    else:
        out.append("backend candidate:    NOT RECORDED (the run stopped before predictions)")
    final = report.get("final")
    if final:
        for stage in final.get("stages", []):
            out.append(f"  normalizer {stage['stage']:<12} -> {q(stage['value'])}"
                       + (f"  ({stage['reason']})" if stage.get("reason") else ""))
        out.append(f"final token:          {q(final.get('final'))}"
                   + ("  [explicit deletion]" if final.get("deleted") else ""))
    else:
        out.append("final token:          NOT COMPUTED (the run stopped before the Normalizer finished)")
    written = report.get("written")
    out.append("written to temp:      " + (f"{q(written['token'])} (temp line {written['temp_line']})"
                                          if written else "not written"))
    pub = report.get("publication")
    if pub is None:
        out.append("publication:          NOT RECORDED (run still going, or stopped without a record)")
    elif pub["status"] == "published":
        out.append(f"publication:          published {pub['output_path']} "
                   f"({pub['records']} record(s), sha256 {pub['output_sha256']})")
    else:
        out.append(f"publication:          {pub['status'].upper()} — {pub.get('error')}; "
                   f"temp file removed: {pub.get('temp_file_removed')}")
    of = report.get("output_file") or {}
    out.append(f"output file now:      {q(of.get('token'))} (unchanged since publication: "
               f"{of.get('unchanged_since_publication')})" if of.get("checked")
               else f"output file now:      not checked — {of.get('reason')}")
    out.append("value path:")
    for step in report["path"]:
        mark = "CHANGED" if step["changed"] else "       "
        out.append(f"  {mark} {step['stage']:<34} {q(step['value'])}"
                   + (f"  ({step['reason']})" if step.get("reason") else ""))
    out.append(f"first changed at: {report.get('first_change') or 'no stage changed the value'}")
    if show_raw and report.get("response") and report["response"].get("text") is not None:
        resp = report["response"]
        out.append("----- full raw response text (as handed to the pipeline) -----")
        out.append(resp["text"])
        value = ((resp.get("provider_metadata") or {}).get("message_content") or {}).get("value")
        if value is not None:
            out.append("----- SDK message.content (differs from the text above) -----")
            out.append(value)
    return "\n".join(out)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
