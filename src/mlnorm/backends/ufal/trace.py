"""
Per-attempt trace of a UFAL run (``mlnorm normalize-tokens --ufal-trace``).

One JSON object per line, in the order things happened:

- ``header`` (first line): format version, a ``trace_id``, the policies that
  decide what counts as a usable candidate, what the run was given, and the
  earlier traces a resumed run links to (``previous_traces``).
- ``attempt``: one decision on one slot the model was asked about —
  ``lang``, ``sentence_idx``, ``slot`` (the caller's ids), ``raw`` (what the
  model was asked about), ``decoder_max_length``, ``decision`` (``accepted``,
  ``retry`` — another attempt follows —, ``invalid_utf8`` /
  ``incomplete_generation`` — a generation failure, raised or recorded —,
  ``format_error``, ``accepted_lenient`` — a format problem kept under
  strict=False — or ``passthrough`` — a rule fixed the output, no beam) and
  ``final`` (the slot's last attempt). Beam-based decisions add
  ``source_beam`` and how it was identified (``selection``:
  ``postprocessor_index`` — the beam the postprocessor chose, also when a
  safety rule rewrote its string —, ``dict_rerank_text`` — the beam holding
  the string the dictionary pass returned —, ``text`` — the beam holding a
  postprocessor's string that gives no index —, ``cleanup_unknown`` or
  ``any_beam`` — several candidates, all in one state), the beam's ``ids``
  (decoder start included), ``eos_index``, ``complete``,
  ``utf8_valid``/``utf8_error``, ``unexpected_ids``, and ``same_text_beams``
  (other beams that decode to the same string, with their states).
- ``restored``: a slot of a record restored from a checkpoint. It was not
  inferred in this run, so it has no attempt here. The line names the
  checkpoint session that inferred it, the trace of that session
  (``source_trace_id``), and whether that trace was given and holds the
  slot's final attempt (``linked``, with its ``decision``). A restored slot is
  never written as an attempt.
- ``summary`` (last line, written on close): attempt and restored-slot counts
  and ``replay_complete`` — every slot of the output has its final attempt in
  this trace or in a linked one.

The selected beam's IDs are enough to replay a later byte-level check without
running the model again. The trace holds corpus text and model output. It
never changes a prediction.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

UFAL_TRACE_FORMAT = "mlnorm-ufal-trace/1"
LINE_KINDS = ("header", "attempt", "restored", "summary")
#: Final decisions that leave a usable prediction (status "ok").
OK_DECISIONS = ("accepted", "passthrough", "accepted_lenient")
#: Header fields a linked earlier trace must share with this run.
LINKED_SETTINGS = ("input_sha256", "lang", "backend_config_content_sha256",
                   "decode_validation_policy", "generation_failures",
                   "decoder_retry_max_length")


class UfalTraceError(ValueError):
    """The trace cannot be opened, written, read or linked."""


class UfalTraceWriter:
    """Append-only JSONL trace. The file must not exist."""

    def __init__(self, path: str, header: Optional[dict] = None):
        self.path = path
        self.trace_id = uuid.uuid4().hex
        try:
            self._f = open(path, "x", encoding="utf-8")
        except FileExistsError:
            raise UfalTraceError(
                f"--ufal-trace {path} already exists; use a new path") from None
        except OSError as exc:
            raise UfalTraceError(
                f"--ufal-trace {path}: {exc.strerror or exc}") from None
        self.attempts = 0
        self.restored_slots = 0
        self.restored_slots_linked = 0
        self.summary: Optional[dict] = None
        self._write({"kind": "header", "format": UFAL_TRACE_FORMAT,
                     "trace_id": self.trace_id,
                     "created_utc": datetime.now(timezone.utc).isoformat(),
                     **(header or {})})

    def _write(self, record: dict) -> None:
        self._f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def attempt(self, record: dict) -> None:
        self._write({"kind": "attempt", **record})
        self.attempts += 1

    def restored(self, record: dict) -> None:
        self._write({"kind": "restored", **record})
        self.restored_slots += 1
        self.restored_slots_linked += record.get("linked") is True

    def flush(self) -> None:
        if not self._f.closed:
            self._f.flush()
            os.fsync(self._f.fileno())

    def close(self, extra: Optional[dict] = None) -> dict:
        """Write the summary line and close; return the summary."""
        if not self._f.closed:
            self.summary = {
                "attempts": self.attempts,
                "restored_slots": self.restored_slots,
                "restored_slots_linked": self.restored_slots_linked,
                "replay_complete": self.restored_slots == self.restored_slots_linked,
                **(extra or {}),
            }
            self._write({"kind": "summary", **self.summary})
            self.flush()
            self._f.close()
        return dict(self.summary or {})


@dataclass
class UfalTrace:
    """A trace file as read back."""

    path: str
    sha256: str
    header: dict
    attempts: list = field(default_factory=list)
    restored: list = field(default_factory=list)
    summary: Optional[dict] = None
    #: Bytes after the last line feed (a run killed mid-write), ignored.
    partial_tail_bytes: int = 0

    def reference(self) -> dict:
        """What a later trace records about this one."""
        return {"path": os.path.abspath(self.path), "sha256": self.sha256,
                "trace_id": self.header.get("trace_id"),
                "created_utc": self.header.get("created_utc"),
                "attempts": len(self.attempts),
                "closed": self.summary is not None,
                "partial_tail_bytes": self.partial_tail_bytes}


def read_trace(path: str, *, allow_partial_tail: bool = False) -> UfalTrace:
    """Read a trace, checking its format and line kinds.

    A run that was killed can leave a last line without its line feed. With
    *allow_partial_tail* those bytes are ignored (and counted); otherwise
    they are an error.
    """
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError as exc:
        raise UfalTraceError(f"{path}: cannot read ({exc.strerror or exc})") from None
    end = data.rfind(b"\n") + 1
    tail = len(data) - end
    if tail and not allow_partial_tail:
        raise UfalTraceError(f"{path}: ends in a partial line ({tail} byte(s))")
    try:
        text = data[:end].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise UfalTraceError(f"{path}: not UTF-8 (byte {exc.start})") from None
    lines = []
    for number, line in enumerate(text.split("\n")[:-1], start=1):
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise UfalTraceError(f"{path}:{number}: invalid JSON ({exc.msg})") from None
        if not isinstance(item, dict) or item.get("kind") not in LINE_KINDS:
            raise UfalTraceError(f"{path}:{number}: not a trace line")
        lines.append(item)
    if not lines or lines[0]["kind"] != "header" \
            or lines[0].get("format") != UFAL_TRACE_FORMAT:
        raise UfalTraceError(f"{path}: not a {UFAL_TRACE_FORMAT} trace")
    trace = UfalTrace(path=path, sha256=hashlib.sha256(data).hexdigest(),
                      header=lines[0], partial_tail_bytes=tail)
    for number, item in enumerate(lines[1:], start=2):
        kind = item["kind"]
        if trace.summary is not None or kind == "header":
            raise UfalTraceError(f"{path}:{number}: {kind} line after the "
                                 f"{'summary' if trace.summary is not None else 'header'}")
        if kind == "attempt":
            trace.attempts.append(item)
        elif kind == "restored":
            trace.restored.append(item)
        else:
            trace.summary = item
    return trace


class TraceLinker:
    """
    Links the slots a resumed run restores to the traces that hold their
    attempts.

    The checkpoint says which attempt (session) committed each record and,
    when that attempt wrote a trace, which one (``trace.ufal_trace`` in the
    commit: path and ``trace_id``). The earlier traces given here are matched
    by ``trace_id``; every restored slot whose trace is given must have its
    final attempt there, with a decision that agrees with the restored status.
    A slot whose attempt wrote no trace, or whose trace was not given, is
    written as not linked: the replay of the output is then incomplete, and
    the summary says so. Nothing is invented for it.
    """

    def __init__(self, traces: list[UfalTrace], settings: dict):
        self.traces: dict[str, UfalTrace] = {}
        for trace in traces:
            trace_id = trace.header.get("trace_id")
            if not isinstance(trace_id, str) or not trace_id:
                raise UfalTraceError(f"{trace.path}: the header has no trace_id")
            if trace_id in self.traces:
                raise UfalTraceError(f"{trace.path}: trace {trace_id} is given twice")
            differ = [k for k in LINKED_SETTINGS if trace.header.get(k) != settings.get(k)]
            if differ:
                raise UfalTraceError(
                    f"{trace.path}: written by a run with other settings "
                    f"({', '.join(f'{k}: {trace.header.get(k)!r} vs {settings.get(k)!r}' for k in differ)})")
            self.traces[trace_id] = trace
        self._index: dict[str, dict] = {}
        self.used: dict[str, int] = {trace_id: 0 for trace_id in self.traces}

    def _final_attempts(self, trace_id: str) -> dict:
        if trace_id not in self._index:
            index: dict = {}
            for item in self.traces[trace_id].attempts:
                if item.get("final") is True:
                    key = (item.get("sentence_idx"), item.get("slot"))
                    if key in index:
                        raise UfalTraceError(
                            f"{self.traces[trace_id].path}: two final attempts for "
                            f"sentence_idx {key[0]} slot {key[1]}")
                    index[key] = item
            self._index[trace_id] = index
        return self._index[trace_id]

    def link(self, sentence_idx, slot: int, status: Optional[str],
             commit: Optional[dict]) -> dict:
        """The link fields of one restored slot's ``restored`` line."""
        ref = (commit or {}).get("trace") or {}
        source = ref.get("ufal_trace") if isinstance(ref, dict) else None
        trace_id = source.get("trace_id") if isinstance(source, dict) else None
        fields = {"checkpoint_session": (commit or {}).get("session"),
                  "source_trace_id": trace_id}
        if trace_id is None:
            return {**fields, "linked": False, "link": "no_trace_recorded"}
        if trace_id not in self.traces:
            return {**fields, "linked": False, "link": "trace_not_given"}
        trace = self.traces[trace_id]
        final = self._final_attempts(trace_id).get((sentence_idx, slot))
        if final is None:
            raise UfalTraceError(
                f"{trace.path}: the checkpoint says trace {trace_id} inferred "
                f"sentence_idx {sentence_idx}, but it holds no final attempt for "
                f"slot {slot}")
        decision = final.get("decision")
        agrees = (decision == status if status not in (None, "ok")
                  else decision in OK_DECISIONS)
        if not agrees:
            raise UfalTraceError(
                f"{trace.path}: sentence_idx {sentence_idx} slot {slot}: the final "
                f"attempt decided {decision!r}, but the checkpoint restores status "
                f"{status or 'ok'!r}")
        self.used[trace_id] += 1
        return {**fields, "linked": True, "link": "attempt", "decision": decision}

    def references(self) -> list[dict]:
        return [dict(t.reference(), slots_linked=self.used[i])
                for i, t in self.traces.items()]
