"""
Recovery after a blank "out" (``token-slots-blank-out-recovery/1``).

A token-mode reply whose "out" is "" or only whitespace is rejected: an empty
string is not a deletion (JSON null is, when deletions are allowed). The
validator now reports those targets as structured data, and the next
recovery attempt of the same request carries a note naming them. Everything
runs offline: the real ``OpenAIProvider`` and openai SDK talk to an in-process
``httpx.MockTransport`` and sockets are blocked. The mock answers from fixed
rules; it proves the wiring, not that a model will answer better.

The case behind it: Gemma (Ollama) pilot, job 236449, set ``id``, sid 1 —
198 slots, 196 targets; both the first reply and the one recovery answered
all 196 items with ``out: ""`` at slot 123 and were rejected (dev/hpc.md
§6.6.2). The fixtures below are synthetic.
"""
from __future__ import annotations

import json
import threading

import pytest

pytest.importorskip("jsonschema", reason="needs jsonschema: pip install 'mlnorm-kit[dev]'")
httpx = pytest.importorskip("httpx", reason="needs httpx (installed with openai): pip install 'mlnorm-kit[llm]'")

from tests.test_llm_recovery import (  # fixtures also block real sockets
    LEX, completion_rows, no_network, nz_for, server,
)
from tests.test_llm_src_recovery import (
    LATE, answer, branches, is_b64, late_wrong, run_record, traced, published, with_src,
)
from mlnorm.backends.llm.backend import TokenBudgetError
from mlnorm.backends.llm.parsing import TokenSlotProtocolError, _parse_token_slot_response
from mlnorm.backends.llm.prompts import (
    TOKEN_BLANK_OUT_RECOVERY_VERSION, TOKEN_PROMPT_VERSION, TOKEN_PROTOCOL,
    _token_blank_out_recovery_note,
)
from mlnorm.llm_trace import TraceWriter, load_trace
from mlnorm.runners import normalize_tokens_file

BLANK_HEAD = ("\n\nRecovery: your previous reply to this same request was rejected because the\n"
              "\"out\" of the target(s) listed below was an empty or blank string.")
SRC_HEAD = "\n\nRecovery: your previous reply to this same request was rejected because it\nchanged \"src\""


def blank_at(request, addresses, value=""):
    """A complete, well-formed reply to *request* whose "out" is *value* at *addresses*."""
    payload = json.loads(answer(request))
    for item in payload["items"]:
        if (item["sid"], item["id"]) in addresses:
            item["out"] = value
    return json.dumps(payload, ensure_ascii=False)


def system(body) -> str:
    return body["messages"][0]["content"]


def blank_rows(body):
    """The rows of the blank-out note the request carries, or None without one."""
    text = system(body)
    assert text.count(BLANK_HEAD) <= 1, "blank-out notes accumulated"
    at = text.find(BLANK_HEAD)
    if at < 0:
        return None
    return json.loads(text[at:].rsplit("\n", 1)[1])


def first_and_recovery_match(first, recovery):
    """Only the system prompt grew, by notes at its end; nothing else changed."""
    assert {k: v for k, v in first.items() if k != "messages"} == \
        {k: v for k, v in recovery.items() if k != "messages"}
    assert first["messages"][1] == recovery["messages"][1]
    assert system(recovery).startswith(system(first)) and "Recovery:" not in system(first)


# ---------------------------------------------------------------------------
# A. The validator: structured blank-out facts, nothing else changed
# ---------------------------------------------------------------------------

EXPECTED = {(1, 0): "u", (1, 1): "r", (1, 2): "late"}


def reply(*items):
    return json.dumps({"items": [dict(zip(("sid", "id", "src", "out"), i)) for i in items]},
                      ensure_ascii=False)


def rejection(raw, allow_deletion=True, expected=EXPECTED) -> TokenSlotProtocolError:
    with pytest.raises(TokenSlotProtocolError) as exc:
        _parse_token_slot_response(raw, expected, allow_deletion=allow_deletion)
    return exc.value


@pytest.mark.parametrize("blank", ["", " ", "\t\n", "　", "  \r\n "])
def test_blank_out_is_rejected_and_reported_by_address(blank):
    err = rejection(reply((1, 0, "u", "you"), (1, 1, "r", blank), (1, 2, "late", "late")))
    assert err.blank_outs == ((1, 1),)
    assert err.received_out == {(1, 1): blank}               # the JSON string as received
    assert err.target_binding_faults == () and err.src_mismatches == () and err.address_errors == ()


def test_every_blank_is_reported_not_only_those_in_the_message():
    expected = {(3, i): f"w{i}" for i in range(9)}
    raw = reply(*[(3, i, f"w{i}", "" if i % 2 == 0 else f"w{i}") for i in range(9)])
    err = rejection(raw, expected=expected)
    assert err.blank_outs == ((3, 0), (3, 2), (3, 4), (3, 6), (3, 8))
    raw = reply(*[(3, i, f"w{i}", " ") for i in range(9)])
    err = rejection(raw, expected=expected)
    assert "and 4 more" in str(err)                          # the message is capped ...
    assert err.blank_outs == tuple((3, i) for i in range(9))  # ... the facts are not


@pytest.mark.parametrize("case", ["missing-out", "null-forbidden", "int", "list", "object",
                                  "wrong-src", "unknown-address", "duplicate", "nul", "missing-item"])
def test_other_faults_are_not_blank_outs(case):
    allow = case != "null-forbidden"
    items = [(1, 0, "u", "you"), (1, 1, "r", "are"), (1, 2, "late", "late")]
    if case == "missing-out":
        raw = json.dumps({"items": [{"sid": 1, "id": 0, "src": "u"}]
                          + [dict(zip(("sid", "id", "src", "out"), i)) for i in items[1:]]})
    else:
        if case == "null-forbidden":
            items[0] = (1, 0, "u", None)
        elif case in ("int", "list", "object"):
            items[0] = (1, 0, "u", {"int": 0, "list": [], "object": {}}[case])
        elif case == "wrong-src":
            items[0] = (1, 0, "U", "")                       # src fault decided first, out unread
        elif case == "unknown-address":
            items.append((1, 7, "x", ""))
        elif case == "duplicate":
            items.append((1, 0, "u", ""))
        elif case == "nul":
            items[0] = (1, 0, "u", "\x00")
        elif case == "missing-item":
            items.pop()
        raw = reply(*items)
    err = rejection(raw, allow_deletion=allow)
    assert err.blank_outs == () and err.received_out == {}


def test_accepted_replies_are_unchanged():
    answers = _parse_token_slot_response(
        reply((1, 0, "u", None), (1, 1, "r", "null"), (1, 2, "late", '""')),
        EXPECTED, allow_deletion=True)
    assert answers == {(1, 0): None, (1, 1): "null", (1, 2): '""'}   # only JSON null deletes
    assert _parse_token_slot_response(reply((1, 0, "u", " you "), (1, 1, "r", "are"), (1, 2, "late", "late")),
                                      EXPECTED, allow_deletion=False)[(1, 0)] == "you"


def test_blank_and_src_faults_are_reported_side_by_side():
    err = rejection(reply((1, 0, "U", "you"), (1, 1, "r", ""), (1, 2, "late", "late")))
    assert err.src_mismatches == ((1, 0),) and err.blank_outs == ((1, 1),)
    assert err.target_binding_faults == ("src_mismatch",)


def test_existing_constructions_still_work():
    err = TokenSlotProtocolError("message", src_mismatches=((1, 2),), received_src={(1, 2): "x"})
    assert err.blank_outs == () and err.received_out == {} and err.target_binding_faults == ("src_mismatch",)


@pytest.mark.parametrize("allow", [True, False])
def test_note_text_follows_the_deletion_policy_and_suggests_no_answer(allow):
    rows = [{"sid": 1, "id": 4, "src": 'a"b\\c\nđ́', "received_out": " \n"}]
    note = _token_blank_out_recovery_note(rows, allow_deletion=allow)
    assert note.startswith(BLANK_HEAD)
    assert json.loads(note.rsplit("\n", 1)[1]) == rows      # json.dumps: exact values back
    assert ("null" in note) is allow
    assert "every\ntarget of the request again" in note


# ---------------------------------------------------------------------------
# B. Recovery that succeeds
# ---------------------------------------------------------------------------

def test_blank_then_string(server):
    server.script = lambda n, r: blank_at(r, {(0, 0)}) if n == 1 else answer(r)
    assert nz_for(allow_deletion=True).normalize_tokens([["u", "late"]])[0] == [["you", "late"]]
    first, recovery = server.bodies
    first_and_recovery_match(first, recovery)
    assert blank_rows(recovery) == [{"sid": 0, "id": 0, "src": "u", "received_out": ""}]
    assert "null (not a string)" in system(recovery)         # as configured for Gemma and Luna


def test_first_request_is_byte_identical_to_a_run_without_the_fault(server):
    nz_for().normalize_tokens([["u", "late"]])
    clean = server.bodies[0]
    server.bodies.clear()
    server.script = lambda n, r: blank_at(r, {(0, 0)}) if n == 1 else answer(r)
    nz_for().normalize_tokens([["u", "late"]])
    assert server.bodies[0] == clean


def test_blank_then_null_is_a_deletion_when_allowed(server):
    def script(n, r):
        if n == 1:
            return blank_at(r, {(0, 1)})
        return blank_at(r, {(0, 1)}, value=None)
    server.script = script
    assert nz_for(allow_deletion=True).normalize_tokens([["u", "uh", "late"]])[0] == [["you", "", "late"]]


def test_deletion_disabled_note_never_mentions_null(server):
    server.script = lambda n, r: blank_at(r, {(0, 0)}) if n == 1 else answer(r)
    assert nz_for(allow_deletion=False).normalize_tokens([["u", "late"]])[0] == [["you", "late"]]
    note = system(server.bodies[1])[len(system(server.bodies[0])):]
    assert "null" not in note and blank_rows(server.bodies[1])[0]["id"] == 0


def test_runner_keeps_ids_order_passthrough_and_deletions(server, tmp_path):
    rows = [{"sentence_idx": 5, "tokens": ["@user", "u", "xx", "late", "."]},
            {"sentence_idx": 9, "tokens": ["r", "u"]}]
    src = tmp_path / "in.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def script(n, request):
        sent = request["sentences"][0]
        if sent["sid"] == 5:
            ids = [t["id"] for t in sent["targets"]]
            assert ids == [1, 2, 3]                           # passthrough slots are context only
            seen = sum(json.loads(b["messages"][1]["content"])["sentences"][0]["sid"] == 5
                       for b in server.bodies)
            return blank_at(request, {(5, 2)}, value="" if seen == 1 else None)
        return answer(request)
    server.script = script
    out = tmp_path / "out.jsonl"
    normalize_tokens_file(nz_for(allow_deletion=True), str(src), str(out), lang="en", require_ids=True)
    got = [json.loads(line) for line in out.read_text().splitlines()]
    assert got == [{"sentence_idx": 5, "tokens": ["@user", "you", "", "late", "."]},
                   {"sentence_idx": 9, "tokens": ["are", "you"]}]


# ---------------------------------------------------------------------------
# C. Limits: never more calls than the existing budget
# ---------------------------------------------------------------------------

def test_blank_twice_fails_strictly_after_two_calls(server):
    server.script = lambda n, r: blank_at(r, {(0, 0)})
    with pytest.raises(TokenSlotProtocolError) as exc:
        nz_for().normalize_tokens([["u", "late"]])
    assert len(server.bodies) == 2 and exc.value.blank_outs == ((0, 0),)


def test_no_recovery_retries_means_one_call(server):
    server.script = lambda n, r: blank_at(r, {(0, 0)})
    with pytest.raises(TokenSlotProtocolError):
        nz_for(recovery_retries=0).normalize_tokens([["u", "late"]])
    assert len(server.bodies) == 1


def test_blank_only_on_the_last_recovery_adds_no_attempt(server, tmp_path):
    def script(k, request, body):
        if k == 1:
            return "", "length"                               # truncated first reply
        return blank_at(request, {(45, 2)})
    with pytest.raises(TokenSlotProtocolError):
        run_record(server, tmp_path, 45, LATE, script)
    req = traced(tmp_path, "request")
    assert len(req) == 2
    assert blank_rows(server.bodies[-1]) is None              # the retry followed a truncation
    assert traced(tmp_path, "parse")[-1]["consequence"] == "raised"


def test_latest_rejection_only_no_accumulation(server):
    def script(n, r):
        return {1: lambda: blank_at(r, {(0, 0)}), 2: lambda: blank_at(r, {(0, 1)}, " ")}.get(n, lambda: answer(r))()
    server.script = script
    assert nz_for(recovery_retries=2).normalize_tokens([["u", "r", "late"]])[0] == [["you", "are", "late"]]
    assert [blank_rows(b) for b in server.bodies] == [
        None, [{"sid": 0, "id": 0, "src": "u", "received_out": ""}],
        [{"sid": 0, "id": 1, "src": "r", "received_out": " "}]]


@pytest.mark.parametrize("fault", ["json", "truncated", "missing", "src"])
def test_other_faults_get_no_blank_note(server, fault):
    def script(n, r):
        if n > 1:
            return answer(r)
        if fault == "json":
            return "not JSON"
        if fault == "truncated":
            return answer(r), "length"
        if fault == "missing":
            return json.dumps({"items": json.loads(answer(r))["items"][1:]})
        return with_src(r, {(0, 1): "Late"})
    server.script = script
    nz_for().normalize_tokens([["u", "late"]])
    assert len(server.bodies) == 2 and blank_rows(server.bodies[1]) is None


def test_lenient_falls_back_explicitly(server):
    server.script = lambda n, r: blank_at(r, {(0, 0)})
    out, alignment = nz_for().normalize_tokens([["u", "late"]], strict=False)
    assert out == [["u", "late"]] and len(server.bodies) == 2
    assert [e["candidate_source"] for e in alignment[0]["tokens"]] == ["fallback", "fallback"]


# ---------------------------------------------------------------------------
# D. Integration: the Gemma-sized case, src/src_b64, split, concurrency, budget
# ---------------------------------------------------------------------------

LONG = ["@user"] + [f"kata{i}" for i in range(1, 197)] + ["."]  # 198 slots, 196 targets


def test_gemma_sized_sentence_one_blank_at_slot_123(server, tmp_path):
    def script(k, request, body):
        assert request["target_count"] == 196
        return blank_at(request, {(1, 123)}) if k == 1 else answer(request)
    bodies, out = run_record(server, tmp_path, 1, LONG, script, allow_deletion=True)
    first, recovery = bodies
    first_and_recovery_match(first, recovery)
    assert blank_rows(recovery) == [{"sid": 1, "id": 123, "src": "kata123", "received_out": ""}]
    assert json.loads(out.read_text()) == {"sentence_idx": 1, "tokens": LONG}
    req, parse = traced(tmp_path, "request"), traced(tmp_path, "parse")
    assert "blank_out_recovery" not in req[0] and "blank_out_recovery" not in req[0]["versions"]
    assert req[1]["recovery"] == {"kind": "retry", "parent": req[0]["request_id"], "attempt": 2,
                                  "after": "TokenSlotProtocolError", "faults": [], "blank_outs": [[1, 123]]}
    assert req[1]["versions"]["blank_out_recovery"] == TOKEN_BLANK_OUT_RECOVERY_VERSION
    assert req[1]["blank_out_recovery"] == {
        "version": TOKEN_BLANK_OUT_RECOVERY_VERSION, "allow_deletion": True,
        "targets": [{"sid": 1, "id": 123, "src": "kata123", "received_out": ""}]}
    assert req[1]["system"] == system(recovery)               # the prompt actually sent
    assert f"; {TOKEN_BLANK_OUT_RECOVERY_VERSION} sha256:" in req[1]["request_format"]
    assert TOKEN_BLANK_OUT_RECOVERY_VERSION not in req[0]["request_format"]
    note = system(recovery)[len(system(first)):]
    assert req[1]["planned"]["prompt_tokens"] - req[0]["planned"]["prompt_tokens"] == len(note.encode())
    assert [(p["outcome"], p["consequence"]) for p in parse] == [("rejected_invalid", "retry"),
                                                                ("accepted", "used")]
    assert parse[0]["blank_outs"] == [{"sid": 1, "id": 123}] and "blank_outs" not in parse[1]
    assert published(tmp_path) == ["published"]


def test_blank_and_src_fault_in_one_reply(server, tmp_path):
    def with_src_blank(request):
        payload = json.loads(with_src(request, {(45, 1): "Film"}))
        for item in payload["items"]:
            if (item["sid"], item["id"]) == (45, 2):
                item["out"] = ""
        return json.dumps(payload)

    def script(k, request, body):
        return with_src_blank(request) if k == 1 else answer(request)
    bodies, out = run_record(server, tmp_path, 45, LATE, script)
    recovery = system(bodies[1])
    assert branches(bodies[1])                                # src fault: target-bound schema
    assert 0 < recovery.index(SRC_HEAD) < recovery.index(BLANK_HEAD)
    assert blank_rows(bodies[1]) == [{"sid": 45, "id": 2, "src": "u", "received_out": ""}]
    assert json.loads(out.read_text())["tokens"] == [LEX.get(t, t) for t in LATE]


def test_blank_after_target_bound_recovery(server, tmp_path):
    def script(k, request, body):
        if k == 1:
            return with_src(request, {(45, 1): "Film"})
        if k == 2:
            return blank_at(request, {(45, 2)})
        return answer(request)
    bodies, out = run_record(server, tmp_path, 45, LATE, script, recovery_retries=2)
    assert len(bodies) == 3 and branches(bodies[2])           # the bound schema stays
    assert SRC_HEAD in system(bodies[1]) and SRC_HEAD not in system(bodies[2])   # latest fault only
    assert blank_rows(bodies[1]) is None
    assert blank_rows(bodies[2]) == [{"sid": 45, "id": 2, "src": "u", "received_out": ""}]


def test_blank_inside_src_b64_recovery(server, tmp_path):
    def script(k, request, body):
        if k == 1:
            return late_wrong(request)                        # quote-holding src echoed wrongly
        if k == 2:
            assert is_b64(body)
            return blank_at(request, {(45, 0)}, "\t")
        assert is_b64(body)
        return answer(request)
    bodies, out = run_record(server, tmp_path, 45, LATE, script, recovery_retries=2)
    assert len(bodies) == 3
    assert blank_rows(bodies[2]) == [{"sid": 45, "id": 0, "src": "The", "received_out": "\t"}]
    assert '"src_b64": <src_b64>' in system(bodies[2])        # still the Base64 reply format
    assert json.loads(out.read_text())["tokens"] == [LEX.get(t, t) for t in LATE]


def test_split_children_carry_only_their_own_blanks(server):
    def script(n, request):
        sids = [s["sid"] for s in request["sentences"]]
        if len(sids) == 2:
            return blank_at(request, {(1, 0)})                # whole request: blank in sentence 1
        return answer(request)
    server.script = script
    out, _ = nz_for(batch_sentences=2).normalize_tokens([["u", "late"], ["r", "ok"]])
    assert out == [["you", "late"], ["are", "ok"]]
    sids = [[s["sid"] for s in json.loads(b["messages"][1]["content"])["sentences"]] for b in server.bodies]
    assert sids == [[0, 1], [0, 1], [0], [1]]
    assert blank_rows(server.bodies[1]) == [{"sid": 1, "id": 0, "src": "r", "received_out": ""}]
    assert blank_rows(server.bodies[2]) is None               # child without a blank: no note
    assert blank_rows(server.bodies[3]) == [{"sid": 1, "id": 0, "src": "r", "received_out": ""}]


def test_concurrent_requests_keep_their_own_blank_addresses(server):
    lock, seen = threading.Lock(), {}
    both_in_flight = threading.Barrier(2, timeout=10)

    def script(n, request):
        sid = request["sentences"][0]["sid"]
        with lock:
            seen[sid] = seen.get(sid, 0) + 1
            first = seen[sid] == 1
        if first:
            both_in_flight.wait()                             # the two first requests overlap
            return blank_at(request, {(sid, sid)})
        return answer(request)
    server.script = script
    out, _ = nz_for(concurrency=2).normalize_tokens([["u", "late"], ["late", "r"]])
    assert out == [["you", "late"], ["late", "are"]]
    notes = {}
    for body in server.bodies:
        rows = blank_rows(body)
        if rows is not None:
            notes[json.loads(body["messages"][1]["content"])["sentences"][0]["sid"]] = rows
    assert notes == {0: [{"sid": 0, "id": 0, "src": "u", "received_out": ""}],
                     1: [{"sid": 1, "id": 1, "src": "r", "received_out": ""}]}


def _planned(server, tmp_path, name, tokens, **cfg):
    """Planned prompt/estimate of a blank-then-valid run, from its trace."""
    server.bodies.clear()
    server.script = lambda n, r: blank_at(r, {(0, 0)}) if n == 1 else answer(r)
    writer = TraceWriter(str(tmp_path / name))
    scope = writer.start_job("in", "out", {}).batch([0])
    nz_for(**cfg).normalize_tokens(tokens, trace=scope)
    writer.finish("completed")
    _, events = load_trace(str(tmp_path / name))
    return [e["planned"] for e in events if e["kind"] == "request"]


def test_the_note_counts_in_the_budget_and_an_oversized_recovery_fails(server, tmp_path):
    first, recovery = _planned(server, tmp_path, "t1", [["u", "late"]])
    assert recovery["prompt_tokens"] > first["prompt_tokens"]
    window = first["prompt_tokens"] + first["output_estimate"]           # the first request just fits
    server.bodies.clear()
    server.script = lambda n, r: blank_at(r, {(0, 0)})
    with pytest.raises(TokenBudgetError, match="blank-out note"):
        nz_for(context_window_tokens=window, max_output_tokens=first["output_estimate"],
               max_tokens=first["output_estimate"]).normalize_tokens([["u", "late"]])
    assert len(server.bodies) == 1                            # never sent without its note


def test_an_oversized_recovery_of_several_sentences_splits(server, tmp_path):
    sentences = [["u"] + [f"word{i}" for i in range(40)], ["r"] + [f"term{i}" for i in range(40)]]
    first, _ = _planned(server, tmp_path, "t2", sentences, batch_sentences=2)
    window = first["prompt_tokens"] + first["output_estimate"]
    server.bodies.clear()
    server.script = lambda n, r: blank_at(r, {(0, 0)}) if len(r["sentences"]) == 2 else answer(r)
    out, _ = nz_for(batch_sentences=2, context_window_tokens=window,
                    max_output_tokens=first["output_estimate"]).normalize_tokens(sentences)
    assert out[0][0] == "you" and out[1][0] == "are"
    sids = [[s["sid"] for s in json.loads(b["messages"][1]["content"])["sentences"]] for b in server.bodies]
    assert sids == [[0, 1], [0], [1]]                         # the noted 2-sentence retry never sent
    assert blank_rows(server.bodies[1]) == [{"sid": 0, "id": 0, "src": "u", "received_out": ""}]
    assert blank_rows(server.bodies[2]) is None


# ---------------------------------------------------------------------------
# E. Cache, trace and the output file
# ---------------------------------------------------------------------------

def test_only_the_accepted_recovery_is_cached_under_its_own_identity(server, tmp_path):
    cache = str(tmp_path / "cache.sqlite")
    replies = []

    def script(k, request, body):
        text = blank_at(request, {(45, 2)}) if k == 1 else answer(request)
        replies.append(text)
        return text
    (tmp_path / "r1").mkdir()
    run_record(server, tmp_path / "r1", 45, LATE, script, cache=cache)
    assert [r[0] for r in completion_rows(cache)] == [replies[1]]          # never the blank reply
    (tmp_path / "r2").mkdir()
    bodies, out = run_record(server, tmp_path / "r2", 45, LATE, script, cache=cache)
    # The first request is not served from the recovery's entry; the same
    # blank-out recovery is, from the cache, without a provider call.
    assert len(bodies) == 1
    assert [p["cache"] for p in traced(tmp_path / "r2", "parse")] == [None, {"stored": False, "replayed": True}]
    assert json.loads(out.read_text())["tokens"] == [LEX.get(t, t) for t in LATE]


def test_strict_failure_publishes_nothing_and_keeps_an_existing_output(server, tmp_path):
    out = tmp_path / "output.jsonl"
    out.write_text("previous output\n")
    with pytest.raises(TokenSlotProtocolError):
        run_record(server, tmp_path, 45, LATE, lambda k, request, body: blank_at(request, {(45, 2)}))
    assert out.read_text() == "previous output\n"
    assert published(tmp_path) == ["failed_before_publication"]
    assert completion_rows(str(tmp_path / "cache.sqlite")) == []
    assert [p["consequence"] for p in traced(tmp_path, "parse")] == ["retry", "raised"]


def test_versions_and_protocol_of_the_first_request_are_unchanged():
    assert (TOKEN_PROMPT_VERSION, TOKEN_PROTOCOL) == ("token-slots-prompt/4", "mlnorm-token-slots/2")
    assert TOKEN_BLANK_OUT_RECOVERY_VERSION == "token-slots-blank-out-recovery/1"
