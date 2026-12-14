"""Recovery-only target binding; real SDK + mock HTTP, no live model calls."""
from __future__ import annotations

import hashlib
import json
import sqlite3

import pytest

jsonschema = pytest.importorskip("jsonschema", reason="needs jsonschema: pip install 'mlnorm-kit[dev]'")
httpx = pytest.importorskip("httpx", reason="needs httpx (installed with openai): pip install 'mlnorm-kit[llm]'")

from tests.test_llm_recovery import (  # fixtures also block real sockets
    LEX, answer as answer_src, completion_rows, no_network, nz_for, server,
)
from mlnorm.backends.llm.backend import TokenBudgetError
from mlnorm.backends.llm.parsing import (
    TOKEN_B64_TARGET_SCHEMA_VERSION, TOKEN_SCHEMA_VERSION, TOKEN_TARGET_SCHEMA_VERSION,
    TokenSlotProtocolError, TokenTargetSchemaLimitError,
    _parse_token_slot_response, decode_src_b64, src_b64, token_slot_response_format,
)
from mlnorm.backends.llm.prompts import TOKEN_B64_PROTOCOL, TOKEN_PROTOCOL, _token_slot_b64_system_prompt


def answer(request, **kwargs):
    """
    The mock model's reply in the format the request asks for: items with
    src, or (Base64 recovery) with src_b64 copied from the request. A bad src
    becomes the Base64 of the wrong text.
    """
    text = answer_src(request, **kwargs)
    if request.get("protocol") != TOKEN_B64_PROTOCOL:
        return text
    payload = json.loads(text)
    payload["items"] = [{"sid": i["sid"], "id": i["id"], "src_b64": src_b64(i["src"]), "out": i["out"]}
                        for i in payload["items"]]
    return json.dumps(payload, ensure_ascii=False)


def is_b64(body):
    return json.loads(body["messages"][1]["content"])["protocol"] == TOKEN_B64_PROTOCOL


def plain(request):
    """A request as the first attempt sent it: no protocol variant, no src_b64."""
    return {**request, "protocol": TOKEN_PROTOCOL,
            "sentences": [{**s, "targets": [{k: v for k, v in t.items() if k != "src_b64"}
                                             for t in s["targets"]]} for s in request["sentences"]]}


def set_src(item, value):
    """Make a reply item echo *value* as its source, in the reply's own field."""
    if "src_b64" in item:
        item["src_b64"] = src_b64(value)
    else:
        item["src"] = value
from mlnorm.llm_trace import TraceWriter, load_trace
from mlnorm.runners import normalize_tokens_file


def schema(body):
    return body["response_format"]["json_schema"]["schema"]


def branches(body):
    return schema(body)["properties"]["items"]["items"].get("anyOf")


def checked_identities(body):
    """
    Read actual SDK schema and compare whole triples with actual targets.
    sid/id are always pinned; src is pinned unless it holds a double quote,
    which strict Structured Outputs refuse in an enum literal.
    """
    user = json.loads(body["messages"][1]["content"])
    expected = {(s["sid"], t["id"]): t["src"]
                for s in user["sentences"] for t in s["targets"]}
    b64 = is_b64(body)
    field = "src_b64" if b64 else "src"
    variants = branches(body)
    assert variants and len(variants) == len(expected)
    identities = set()
    for v in variants:
        p = v["properties"]
        assert all(len(p[k]["enum"]) == 1 for k in ("sid", "id"))
        key = (p["sid"]["enum"][0], p["id"]["enum"][0])
        src = expected[key]
        if b64:                       # every (sid, id, src_b64) is pinned whole
            assert p["src_b64"] == {"type": "string", "enum": [src_b64(src)]}
        elif '"' in src:
            assert p["src"] == {"type": "string"}
        else:
            assert p["src"] == {"type": "string", "enum": [src]}
        identities.add((*key, src))
        assert v["additionalProperties"] is False
        assert set(v["required"]) == {"sid", "id", field, "out"}
    assert identities == {(*key, src) for key, src in expected.items()}
    return identities


def quoted_literals(body):
    """Every enum/const string with a double quote in the request's schema."""
    found = []
    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "enum":
                    found.extend(x for x in v if isinstance(x, str) and '"' in x)
                elif k == "const" and isinstance(v, str) and '"' in v:
                    found.append(v)
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(body.get("response_format"))
    return found


def provider_rule(srv, script):
    """
    The one provider rule observed in sample-20260925T151038Z-4bce1854:
    strict Structured Outputs answer HTTP 400 to a double quote inside an
    enum literal. A mock of that rule, not proof of what the API accepts.
    """
    def checked(n, request):
        if quoted_literals(srv.bodies[-1]):
            return httpx.Response(400, json={"error": {
                "message": 'Invalid schema for response_format: " is not allowed '
                           "in string literals for structured outputs (strict=true).",
                "type": "invalid_request_error", "param": "response_format"}})
        return script(n, request)
    return checked


def b64_request_matches(first_user, recovery_user):
    """A Base64 recovery request: the same sentences, each target plus its exact src_b64."""
    a, b = json.loads(first_user), json.loads(recovery_user)
    assert b["protocol"] == TOKEN_B64_PROTOCOL and b["target_count"] == a["target_count"]
    by_sid = {s["sid"]: s for s in a["sentences"]}
    for sent in b["sentences"]:
        old = by_sid[sent["sid"]]
        assert sent["context"] == old["context"]
        assert sent["targets"] == [dict(t, src_b64=src_b64(t["src"])) for t in old["targets"]]


def _note_rows(base_system, sent_system):
    """The note after the (possibly Base64-variant) base system prompt; its rows."""
    prefix = _token_slot_b64_system_prompt(base_system) if "src_b64" in sent_system else base_system
    assert sent_system.startswith(prefix) and sent_system != prefix
    note = sent_system[len(prefix):]
    assert note.startswith("\n\nRecovery: your previous reply to this same request was rejected")
    last = note.rsplit("\n", 1)[1]
    return json.loads(last) if last.startswith("[") else []


def src_note(first, recovery):
    """
    The recovery changed only the system prompt, by appending the src-recovery
    note (plain), or is the Base64 recovery of the same request; return the
    rejected-target rows the note carries, decoded from its JSON.
    """
    (s0, u0), (s1, u1) = [(b["messages"][0]["content"], b["messages"][1]["content"])
                          for b in (first, recovery)]
    if is_b64(recovery):
        b64_request_matches(u0, u1)
    else:
        assert u0 == u1
    return _note_rows(s0, s1)


def mismatch(request):
    s = request["sentences"][0]
    return answer(request, bad_src={(s["sid"], s["targets"][0]["id"])})


def with_src(request, wrong):
    """A reply to *request* that echoes *wrong* ({(sid, id): text}) as those targets' sources."""
    payload = json.loads(answer(request))
    for item in payload["items"]:
        if (item["sid"], item["id"]) in wrong:
            set_src(item, wrong[item["sid"], item["id"]])
    return json.dumps(payload, ensure_ascii=False)


def targets_of(sid, tokens, read_only=()):
    """{(sid, id): src} of a self-written record: every slot not in *read_only*."""
    return {(sid, i): t for i, t in enumerate(tokens) if i not in read_only}


def run_record(server, tmp_path, sid, tokens, script, *, lang="en", cache=None, **cfg):
    """
    Run one self-written record through the runner as the research jobs ran
    (trace, SQLite cache, split_sentences, protect_tokens), behind the mocked
    provider rule. *script(k, request, body)* answers this run's k-th call, so
    the record must stay one request: one sentence, no split.
    Return this run's request bodies and the output path.
    """
    start = len(server.bodies)
    server.script = provider_rule(server, lambda n, request: script(n - start, request, server.bodies[-1]))
    src = tmp_path / "input.jsonl"
    src.write_text(json.dumps({"sentence_idx": sid, "tokens": tokens}, ensure_ascii=False) + "\n")
    out = tmp_path / "output.jsonl"
    writer = TraceWriter(str(tmp_path / "trace"))
    nz = nz_for(model="gpt-6-luna", max_tokens=16384, cache="sqlite",
                cache_path=cache or str(tmp_path / "cache.sqlite"), **cfg)
    try:
        normalize_tokens_file(nz, str(src), str(out), lang=lang, require_ids=True,
                              split_sentences=True, protect_tokens=True, trace=writer)
    finally:
        writer.finish("completed")
        assert all(len(_sent(b)) == 1 and len(_sent(b)[0]["context"]) == len(tokens)
                   for b in server.bodies[start:]), "the record was split into several requests"
    return server.bodies[start:], out


def traced(tmp_path, kind):
    _, events = load_trace(str(tmp_path / "trace"))
    return [e for e in events if e["kind"] == kind]


def published(tmp_path):
    return [e["status"] for e in traced(tmp_path, "publication")]


def cached(tmp_path):
    return [r[0] for r in completion_rows(str(tmp_path / "cache.sqlite"))]


def prompt_growth(first, later):
    """Bytes the later request adds to the first: response_format and both messages."""
    size = [len(json.dumps(b["response_format"], ensure_ascii=False).encode())
            + len(b["messages"][0]["content"].encode())
            + len(b["messages"][1]["content"].encode()) for b in (first, later)]
    return size[1] - size[0]



# ---------------------------------------------------------------------------
# A wrong src through the runner (as in a DBRD research run): the first reply
# is rejected, the recovery binds every target, and only a valid reply is
# cached and published. Self-written record; slot 3 is read-only.
# ---------------------------------------------------------------------------

NL = ["Ik", "las", "het", "@user", "u", "gisteren", "book...'."]
NL_TARGETS = targets_of(673, NL, read_only=(3,))


@pytest.mark.parametrize("wrong", [{6: "book...'"}, {6: "book...", 5: "Gisteren"}], ids=["one", "two"])
def test_wrong_src_then_bound_recovery_through_runner(server, tmp_path, wrong):
    wrong = {(673, i): v for i, v in wrong.items()}
    replies = []

    def script(k, request, body):
        if k == 1:
            replies.append(with_src(request, wrong))
        else:
            assert k == 2
            replies.append(answer(request))
            jsonschema.validate(json.loads(replies[1]), schema(body))
            with pytest.raises(jsonschema.ValidationError):      # the bound schema excludes the rejected reply
                jsonschema.validate(json.loads(replies[0]), schema(body))
        return replies[-1]

    (first, bound), out = run_record(server, tmp_path, 673, NL, script, lang="nl")
    assert json.loads(first["messages"][1]["content"])["protocol"] == TOKEN_PROTOCOL and not branches(first)
    assert checked_identities(bound) == {(*key, src) for key, src in NL_TARGETS.items()}
    assert src_note(first, bound) == [{"sid": 673, "id": i, "expected_src": NL[i], "received_src": v}
                                      for (_, i), v in sorted(wrong.items())]
    assert bound["reasoning_effort"] == "medium" and bound["max_completion_tokens"] == 16384
    assert "temperature" not in bound and "max_tokens" not in bound
    assert json.loads(out.read_text())["tokens"] == [LEX.get(t, t) for t in NL]
    req = traced(tmp_path, "request")
    assert [e["versions"]["schema"] for e in req] == [TOKEN_SCHEMA_VERSION, TOKEN_TARGET_SCHEMA_VERSION]
    assert req[1]["recovery"]["faults"] == ["src_mismatch"]
    # No double quote in these sources: every src is pinned, and the identity
    # names the target-bound schema and the src-recovery note sent with it.
    assert req[1]["src_not_enum_bound"] == [] and not quoted_literals(bound)
    assert req[1]["request_format"].startswith(
        f"token-slots-prompt/4; response_format=json_schema {TOKEN_TARGET_SCHEMA_VERSION} sha256:")
    assert "; token-slots-src-recovery/1 sha256:" in req[1]["request_format"]
    assert req[1]["planned"]["prompt_tokens"] - req[0]["planned"]["prompt_tokens"] == prompt_growth(first, bound)
    for e in traced(tmp_path, "response"):
        if e["request_id"] == req[1]["request_id"]:
            assert e["provider_metadata"]["sdk_request"]["response_format"]["same_as_request"]
    assert cached(tmp_path) == [replies[1]]                     # never the rejected reply
    assert published(tmp_path) == ["published"]


def test_two_wrong_replies_in_a_row_fail_within_the_retry_limit(server, tmp_path):
    replies = []

    def script(k, request, body):
        replies.append(with_src(request, {(673, 6): "book...'" if k == 1 else "book..."}))
        if k == 2:
            with pytest.raises(jsonschema.ValidationError):      # the bound schema excludes it too
                jsonschema.validate(json.loads(replies[1]), schema(body))
        return replies[-1]

    with pytest.raises(TokenSlotProtocolError) as exc:
        run_record(server, tmp_path, 673, NL, script, lang="nl")
    assert exc.value.src_mismatches == ((673, 6),) and exc.value.received_src == {(673, 6): "book..."}
    assert len(replies) == 2 and len(server.bodies) == 2        # first attempt + one recovery, no split
    assert not branches(server.bodies[0]) and branches(server.bodies[1])
    assert [p["consequence"] for p in traced(tmp_path, "parse")] == ["retry", "raised"]
    assert not (tmp_path / "output.jsonl").exists() and cached(tmp_path) == []
    assert published(tmp_path) == ["failed_before_publication"]


@pytest.mark.parametrize("kind", ["json", "truncated", "blank", "null"])
def test_other_rejections_leave_schema_unchanged(server, kind):
    # Faults the target-bound schema does not address keep the plain retry.
    def script(n, req):
        if n > 1:
            return answer(req)
        if kind == "json":
            return "not JSON: echoes src"
        if kind == "truncated":
            return answer(req), "length"
        payload = json.loads(answer(req))
        payload["items"][0]["out"] = "" if kind == "blank" else None
        return json.dumps(payload)
    server.script = script
    assert nz_for().normalize_tokens([["u", "late"]])[0] == [["you", "late"]]
    assert len(server.bodies) == 2
    if kind != "blank":
        assert server.bodies[0] == server.bodies[1]
        return
    # A blank "out" (token-slots-blank-out-recovery/1): the recovery appends a
    # note naming the blank target to the system prompt. Everything else --
    # user message, schema, max_tokens and the other arguments -- is unchanged.
    first, recovery = server.bodies
    assert {k: v for k, v in first.items() if k != "messages"} == \
        {k: v for k, v in recovery.items() if k != "messages"}
    assert first["messages"][1] == recovery["messages"][1]
    base, sent = first["messages"][0]["content"], recovery["messages"][0]["content"]
    assert sent.startswith(base) and "Recovery:" not in base
    assert json.loads(sent.rsplit("\n", 1)[1]) == [{"sid": 0, "id": 0, "src": "u", "received_out": ""}]


@pytest.mark.parametrize("src", ["book...'.", 'a"b\\c', "a\nb", "e\u0301", "thân", "book\t."])
def test_literal_sources_and_read_only_slots(server, src):
    server.script = provider_rule(server, lambda n, r: mismatch(r) if n == 1 else answer(r))
    out, _ = nz_for().normalize_tokens([[".", src, "@user", "u"]], sentence_ids=[673], protect_tokens=True)
    first, recovery = server.bodies
    assert not branches(first)
    assert checked_identities(recovery) == {(673, 1, src), (673, 3, "u")}
    # Serialized, not escaped by hand: the rows decode to the exact values.
    assert src_note(first, recovery) == [
        {"sid": 673, "id": 1, "expected_src": src, "received_src": src + "?"}]
    assert out[0][0] == "." and out[0][2] == "@user" and out[0][3] == "you"


def test_bound_schema_cannot_mix_identity_fields():
    expected = {(5, 1): "u", (8, 3): "late"}
    fmt = token_slot_response_format(2, allow_deletion=False, bound_targets=expected)
    sc = fmt["json_schema"]["schema"]
    valid = {"items": [dict(sid=8, id=3, src="late", out="late"), dict(sid=5, id=1, src="u", out="you")]}
    jsonschema.validate(valid, sc)
    for k, v in [("sid", 5), ("id", 1), ("src", "u")]:
        changed = json.loads(json.dumps(valid))
        changed["items"][0][k] = v
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(changed, sc)
    # Duplicate-plus-missing still needs the parser even if count and enums fit.
    duplicate = {"items": [valid["items"][0], valid["items"][0]]}
    jsonschema.validate(duplicate, sc)
    with pytest.raises(TokenSlotProtocolError):
        _parse_token_slot_response(json.dumps(duplicate), expected, allow_deletion=False)


@pytest.mark.parametrize("exact_count", [True, False])
def test_recovery_keeps_deletion_and_count_policy(server, exact_count):
    def script(n, req):
        if n == 1:
            return mismatch(req)
        payload = json.loads(answer(req))
        payload["items"][0]["out"] = None
        jsonschema.validate(payload, schema(server.bodies[-1]))
        return json.dumps(payload)
    server.script = script
    result, _ = nz_for(allow_deletion=True, structured_output_exact_count=exact_count).normalize_tokens([["(u).", "late"]])
    assert result == [["", "late"]]
    sc = schema(server.bodies[-1])["properties"]["items"]
    assert ("minItems" in sc) == exact_count
    assert ("maxItems" in sc) == exact_count


def test_parser_marks_mismatch_even_after_many_other_errors():
    data = {"items": [dict(sid=99, id=i, src="x", out="x") for i in range(6)] +
                     [dict(sid=0, id=0, src="wrong", out="you")]}
    with pytest.raises(TokenSlotProtocolError) as exc:
        _parse_token_slot_response(json.dumps(data), {(0, 0): "u"}, allow_deletion=False)
    assert exc.value.src_mismatches == ((0, 0),)
    assert "echoes src" not in str(exc.value)  # structured signal survives preview limits


def test_duplicate_and_missing_after_binding_are_still_rejected(server, tmp_path):
    def script(n, req):
        if n == 1:
            return mismatch(req)
        payload = json.loads(answer(req))
        payload["items"][1] = dict(payload["items"][0])
        jsonschema.validate(payload, schema(server.bodies[-1]))
        return json.dumps(payload)
    server.script = script
    src = tmp_path / "input.jsonl"
    src.write_text(json.dumps(dict(sentence_idx=0, tokens=["u", "late"])) + "\n")
    dst = tmp_path / "output.jsonl"
    with pytest.raises(TokenSlotProtocolError):
        normalize_tokens_file(nz_for(), str(src), str(dst), lang="en", require_ids=True)
    assert len(server.bodies) == 2 and not dst.exists()


def test_schema_does_not_auto_repair_src_from_noncompliant_provider(server, tmp_path):
    server.script = lambda n, req: mismatch(req)
    path = str(tmp_path / "cache.sqlite")
    with pytest.raises(TokenSlotProtocolError):
        nz_for(cache="sqlite", cache_path=path).normalize_tokens([["u"]])
    assert len(server.bodies) == 2
    checked_identities(server.bodies[1])
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM completion_cache_v2").fetchone()[0] == 0


@pytest.mark.parametrize("structured_output", ["none", "json_schema"])
def test_local_sends_schema_only_when_requested(server, structured_output):
    nz = nz_for(provider="local", model="local-model", structured_output=structured_output)

    result, _ = nz.normalize_tokens([["u", "late"]])

    assert result == [["you", "late"]]
    [sent] = server.bodies
    assert sent["model"] == "local-model"
    if structured_output == "json_schema":
        assert sent["response_format"] == token_slot_response_format(2, allow_deletion=False)
    else:
        assert "response_format" not in sent


def test_local_schema_still_validates_slot_addresses(server):
    def duplicate_slot(_, request):
        reply = json.loads(answer(request))
        reply["items"][1] = dict(reply["items"][0])
        jsonschema.validate(reply, schema(server.bodies[-1]))
        return json.dumps(reply)

    server.script = duplicate_slot
    nz = nz_for(provider="local", model="local-model", recovery_retries=0)

    with pytest.raises(TokenSlotProtocolError) as exc:
        nz.normalize_tokens([["u", "late"]])

    assert set(exc.value.target_binding_faults) == {"duplicate", "missing"}
    assert len(server.bodies) == 1


def test_cache_is_separate_for_bound_recovery(server, tmp_path):
    def script(n, req):
        return answer(req) if branches(server.bodies[-1]) else mismatch(req)
    server.script = script
    path = str(tmp_path / "cache.sqlite")
    for _ in range(2):
        assert nz_for(cache="sqlite", cache_path=path).normalize_tokens([["u"]])[0] == [["you"]]
    # First run: generic rejected, bound accepted. Second: generic rejected,
    # then the validated bound cache hit (no extra provider call).
    assert len(server.bodies) == 3
    assert [bool(branches(b)) for b in server.bodies] == [False, True, False]
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM completion_cache_v2").fetchone()[0] == 1


def test_no_schema_opt_in_and_no_retry_keep_existing_behavior(server):
    server.script = lambda n, r: mismatch(r)
    with pytest.raises(TokenSlotProtocolError):
        nz_for(structured_output="none").normalize_tokens([["u"]])
    assert len(server.bodies) == 2 and all("response_format" not in b for b in server.bodies)
    server.bodies.clear()
    with pytest.raises(TokenSlotProtocolError):
        nz_for(recovery_retries=0).normalize_tokens([["u"]])
    assert len(server.bodies) == 1 and not branches(server.bodies[0])


def test_binding_survives_retry_then_split_without_dropping_context(server):
    def script(n, req):
        return mismatch(req) if len(req["sentences"]) > 1 else answer(req)
    server.script = script
    tokens = [["u", ".", "wanna"], ["r", "late"]]
    assert nz_for(batch_sentences=2).normalize_tokens(tokens, sentence_ids=[673, 900])[0] == [["you", ".", "want to"], ["are", "late"]]
    assert len(server.bodies) == 4
    assert not branches(server.bodies[0])
    originals = {s["sid"]: s for s in server.requests()[0]["sentences"]}
    for b in server.bodies[1:]:
        checked_identities(b)
        for s in json.loads(b["messages"][1]["content"])["sentences"]:
            assert s == originals[s["sid"]]


def test_binding_is_local_to_the_request_with_concurrency(server):
    # Decide from per-sid attempt counts for the concurrent check.
    import threading
    seen = set()
    lock = threading.Lock()
    def concurrent(n, req):
        sid = req["sentences"][0]["sid"]
        with lock:
            first = sid not in seen
            seen.add(sid)
        return mismatch(req) if first and sid == 673 else answer(req)
    server.script = concurrent
    assert nz_for(concurrency=3).normalize_tokens([["u"], ["r"], ["late"]], sentence_ids=[673,674,675])[0] == [["you"],["are"],["late"]]
    bound = [b for b in server.bodies if branches(b)]
    assert len(server.bodies) == 4 and len(bound) == 1
    assert checked_identities(bound[0]) == {(673,0,"u")}


@pytest.mark.parametrize("strict", [True, False])
def test_oversized_bound_schema_stops_before_second_call(server, strict):
    server.script = lambda n, r: mismatch(r)
    # Original request fits comfortably; anyOf for 30 targets exceeds 10K.
    with pytest.raises(TokenBudgetError, match="recovery request .* does not fit"):
        nz_for(context_window_tokens=10000, max_output_tokens=8192).normalize_tokens([["word"] * 30], strict=strict)
    assert len(server.bodies) == 1


def test_schema_provider_limits_reject_before_resending(server):
    server.script = lambda n, r: mismatch(r)
    with pytest.raises(TokenTargetSchemaLimitError, match="1002 enum values"):
        nz_for(context_window_tokens=1000000, max_output_tokens=128000).normalize_tokens([["u"] * 334])
    assert len(server.bodies) == 1


def test_schema_limit_recovery_splits_existing_units(server):
    server.script = lambda n, r: mismatch(r) if len(r["sentences"]) > 1 else answer(r)
    out, _ = nz_for(batch_sentences=2, context_window_tokens=1000000, max_output_tokens=128000).normalize_tokens([["u"] * 170, ["r"] * 170])
    assert out == [["you"] * 170, ["are"] * 170]
    assert len(server.bodies) == 3
    assert not branches(server.bodies[0])
    assert all(checked_identities(b) for b in server.bodies[1:])


def test_schema_string_limit():
    with pytest.raises(TokenTargetSchemaLimitError, match="string characters"):
        token_slot_response_format(1, allow_deletion=False, bound_targets={(0,0): "a" * 120000})


def test_context_budget_split_binds_each_child(server):
    server.script = lambda n, r: mismatch(r) if len(r["sentences"]) > 1 else answer(r)
    out, _ = nz_for(batch_sentences=2, context_window_tokens=14000, max_output_tokens=8192).normalize_tokens([["u"] * 15, ["r"] * 15])
    assert out == [["you"] * 15, ["are"] * 15]
    # The merged generic schema fits, bound merged does not, bound children do.
    assert len(server.bodies) == 3
    assert all(checked_identities(b) for b in server.bodies[1:])


# ---------------------------------------------------------------------------
# A double quote in src (as in an IMDB research run): strict Structured
# Outputs refused a double quote inside an enum literal. The mock enforces
# that rule; it cannot show that the real API accepts the new schemas.
# ---------------------------------------------------------------------------

QUOTED = ['"Stop', "it", "u", 'now",', "she", "said"]          # slots 0 and 3 hold a double quote
QUOTED_TARGETS = targets_of(35, QUOTED)


def test_mock_provider_rule_refuses_a_quoted_enum_literal(server):
    server.bodies.append({"response_format": {"type": "json_schema", "json_schema": {
        "name": "x", "strict": True, "schema": {"type": "string", "enum": [QUOTED[0]]}}}})
    reply = provider_rule(server, lambda n, request: answer(request))(1, {})
    assert reply.status_code == 400
    assert "not allowed in string literals" in reply.json()["error"]["message"]


def test_bound_schema_leaves_quoted_sources_unbound_but_their_slots_pinned():
    fmt = token_slot_response_format(len(QUOTED_TARGETS), allow_deletion=False, bound_targets=QUOTED_TARGETS)
    sc = fmt["json_schema"]["schema"]
    assert not quoted_literals({"response_format": fmt})
    by_slot = {v["properties"]["id"]["enum"][0]: v["properties"] for v in sc["properties"]["items"]["items"]["anyOf"]}
    assert by_slot[0] == {"sid": {"type": "integer", "enum": [35]}, "id": {"type": "integer", "enum": [0]},
                          "src": {"type": "string"}, "out": {"type": "string"}}
    assert sorted(i for i, p in by_slot.items() if "enum" not in p["src"]) == [0, 3]
    assert all(by_slot[i]["src"]["enum"] == [QUOTED[i]] for i in (1, 2, 4, 5))
    # sid/id stay locked on an unbound branch: a different slot cannot use it.
    valid = json.loads(answer({"protocol": TOKEN_PROTOCOL, "sentences": [
        {"sid": 35, "targets": [{"id": i, "src": t} for i, t in enumerate(QUOTED)]}]}))
    jsonschema.validate(valid, sc)
    valid["items"][3]["id"] = 99
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(valid, sc)


@pytest.mark.parametrize("slot", [3, 4], ids=["quoted-src", "quote-free-src"])
def test_recovery_schema_follows_the_rejected_source(server, tmp_path, slot):
    # A mismatch on a quoted source gets the src_b64 schema, which pins every
    # target; one on a quote-free source keeps the plain target-bound schema,
    # with the quoted sources unbound. Neither sends a quoted enum literal.
    received = {3: "now,", 4: "She"}[slot]
    replies = []

    def script(k, request, body):
        replies.append(with_src(request, {(35, slot): received}) if k == 1 else answer(request))
        if k == 2:
            jsonschema.validate(json.loads(replies[1]), schema(body))
        return replies[-1]

    (first, bound), out = run_record(server, tmp_path, 35, QUOTED, script)
    assert len(replies) == 2                                    # no HTTP 400 in between
    assert not quoted_literals(first) and not quoted_literals(bound)
    assert is_b64(bound) == (slot == 3)
    assert checked_identities(bound) == {(*key, src) for key, src in QUOTED_TARGETS.items()}
    assert src_note(first, bound) == [{"sid": 35, "id": slot, "expected_src": QUOTED[slot], "received_src": received}]
    assert json.loads(out.read_text())["tokens"] == [LEX.get(t, t) for t in QUOTED]
    req = traced(tmp_path, "request")
    assert [e["versions"]["schema"] for e in req] == [
        TOKEN_SCHEMA_VERSION, TOKEN_B64_TARGET_SCHEMA_VERSION if slot == 3 else TOKEN_TARGET_SCHEMA_VERSION]
    assert req[1]["response_format"] == bound["response_format"]
    assert "src_not_enum_bound" not in req[0]
    # src_b64 pins every target, quotes included; plain src leaves the quoted ones unbound.
    assert req[1]["src_not_enum_bound"] == ([] if slot == 3 else [{"sid": 35, "id": 0}, {"sid": 35, "id": 3}])
    assert req[1]["planned"]["prompt_tokens"] - req[0]["planned"]["prompt_tokens"] == prompt_growth(first, bound)
    assert cached(tmp_path) == [replies[1]]
    assert published(tmp_path) == ["published"]


@pytest.mark.parametrize("wrong", ["now\x00,", "now,", 'now\\",', "now”,"])
def test_wrong_src_on_a_quoted_source_is_still_rejected_and_not_cached(server, tmp_path, wrong):
    bad = []

    def script(k, request, body):
        if k == 1:
            return with_src(request, {(35, 3): "now,"})
        bad.append(with_src(request, {(35, 3): wrong}))
        # Base64 recovery pins (sid, id, src_b64) in the schema, and the
        # validator checks it again.
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(json.loads(bad[-1]), schema(body))
        return bad[-1]

    with pytest.raises(TokenSlotProtocolError) as exc:
        run_record(server, tmp_path, 35, QUOTED, script)
    assert exc.value.src_mismatches == ((35, 3),)
    assert exc.value.src_field == "src_b64" and exc.value.received_src == {(35, 3): src_b64(wrong)}
    assert len(bad) == 1                                        # one recovery, single unit: no split
    assert not (tmp_path / "output.jsonl").exists() and cached(tmp_path) == []


def test_unbound_sources_do_not_count_as_enum_literals():
    quoted = {(0, i): '"u' for i in range(500)}
    token_slot_response_format(500, allow_deletion=False, bound_targets=quoted)   # 1000 values
    with pytest.raises(TokenTargetSchemaLimitError, match="1003 enum values"):
        token_slot_response_format(501, allow_deletion=False,
                                   bound_targets={**quoted, (0, 500): "u"})
    token_slot_response_format(1, allow_deletion=False, bound_targets={(0, 0): '"' + "a" * 120000})


# ---------------------------------------------------------------------------
# Address/coverage faults (UD_German-GSD, sample-20260926T144110Z-940dc78c):
# a sid/id that is not a target, a duplicate or a missing target also binds
# the recovery attempt. Nothing is repaired from the rejected response.
# ---------------------------------------------------------------------------

def shuffled(text):
    payload = json.loads(text)
    payload["items"].reverse()
    return json.dumps(payload, ensure_ascii=False)


DE_TOKENS = ["Am", "Pazifik", "@user", "liegt", "der", "Gipfel", "u"]   # slot 2 is read-only
DE_TARGETS = targets_of(594, DE_TOKENS, read_only=(2,))


def wrong_sid(request):
    """The reply with sid 15 on 'Pazifik' (slot 1), a sid that is not a target."""
    payload = json.loads(answer(request))
    payload["items"][1]["sid"] = 15
    return json.dumps(payload, ensure_ascii=False)



def test_parser_reports_address_faults_as_data():
    expected = {(594, 15): "Pazifik", (594, 17): "Gipfel"}
    good = [dict(sid=594, id=15, src="Pazifik", out="Pazifik"),
            dict(sid=594, id=17, src="Gipfel", out="Gipfel")]
    cases = {
        "sid": ([dict(good[0], sid=15), good[1]], ("missing", "unknown")),
        "id": ([dict(good[0], id=16), good[1]], ("missing", "unknown")),
        "missing": ([good[1]], ("missing",)),
        "duplicate": ([good[0], good[0], good[1]], ("duplicate",)),
        "src": ([dict(good[0], src="Pazifk"), good[1]], ()),
        "blank": ([dict(good[0], out=" "), good[1]], ()),
    }
    for name, (items, faults) in cases.items():
        with pytest.raises(TokenSlotProtocolError) as exc:
            _parse_token_slot_response(json.dumps({"items": items}), expected, allow_deletion=False)
        assert exc.value.address_errors == faults, name
    # A wrong sid is two binding faults (one target unanswered, one unknown),
    # not a src mismatch.
    with pytest.raises(TokenSlotProtocolError) as exc:
        _parse_token_slot_response(json.dumps({"items": cases["sid"][0]}), expected, allow_deletion=False)
    assert exc.value.target_binding_faults == ("missing", "unknown")
    assert exc.value.src_mismatches == ()


def test_wrong_sid_recovers_with_bound_schema_through_runner(server, tmp_path):
    replies = []

    def script(k, request, body):
        if k == 1:
            replies.append(wrong_sid(request))
        else:
            replies.append(shuffled(answer(request)))
            jsonschema.validate(json.loads(replies[1]), schema(body))
            with pytest.raises(jsonschema.ValidationError):      # sid 15 has no branch
                jsonschema.validate(json.loads(replies[0]), schema(body))
        return replies[-1]

    (first, bound), out = run_record(server, tmp_path, 594, DE_TOKENS, script, lang="de")
    # The first request keeps the plain protocol; the recovery binds the exact
    # addresses and sources and adds no note (no src was wrong).
    assert json.loads(first["messages"][1]["content"])["protocol"] == TOKEN_PROTOCOL and not branches(first)
    assert first["messages"] == bound["messages"]
    assert checked_identities(bound) == {(*key, src) for key, src in DE_TARGETS.items()}
    assert json.loads(out.read_text())["tokens"] == [LEX.get(t, t) for t in DE_TOKENS]
    req = traced(tmp_path, "request")
    assert [e["versions"]["schema"] for e in req] == [TOKEN_SCHEMA_VERSION, TOKEN_TARGET_SCHEMA_VERSION]
    assert req[1]["recovery"]["faults"] == ["missing", "unknown"]
    assert req[1]["response_format"] == bound["response_format"]
    assert cached(tmp_path) == [replies[1]]
    assert published(tmp_path) == ["published"]


@pytest.mark.parametrize("wrong_id", [99, 1])            # 1: a read-only context slot
def test_right_sid_wrong_id_recovers_with_bound_schema(server, wrong_id):
    def script(n, req):
        if n > 1:
            return shuffled(answer(req))
        payload = json.loads(answer(req))
        payload["items"][0]["id"] = wrong_id
        return json.dumps(payload)
    server.script = provider_rule(server, script)
    out, _ = nz_for().normalize_tokens([["u", "@user", "late"]], sentence_ids=[594], protect_tokens=True)
    assert out == [["you", "@user", "late"]]
    first, bound = server.bodies
    assert not branches(first)
    assert checked_identities(bound) == {(594, 0, "u"), (594, 2, "late")}


@pytest.mark.parametrize("kind", ["missing", "duplicate", "extra"])
def test_coverage_faults_bind_and_accept_reordered_answer(server, kind):
    def script(n, req):
        if n > 1:
            valid = shuffled(answer(req))
            jsonschema.validate(json.loads(valid), schema(server.bodies[-1]))
            return valid
        if kind == "missing":
            return answer(req, drop={(0, 0)})
        if kind == "duplicate":
            return answer(req, dup={(0, 0)})
        payload = json.loads(answer(req))
        payload["items"].append(dict(sid=123, id=4, src="echoes src", out="x"))
        return json.dumps(payload)
    server.script = provider_rule(server, script)
    assert nz_for().normalize_tokens([["u", "late", 'say"']])[0] == [["you", "late", 'say"']]
    first, bound = server.bodies
    assert not branches(first) and first["messages"] == bound["messages"]
    checked_identities(bound)                             # 'say"' keeps src a plain string
    assert not quoted_literals(bound)


@pytest.mark.parametrize("bad", ["same", "wrong-id", "missing", "duplicate"])
def test_wrong_sid_still_wrong_after_recovery_fails_strictly(server, tmp_path, bad):
    sent = []

    def script(k, request, body):
        if k == 1 or bad == "same":
            text = wrong_sid(request)
        elif bad == "wrong-id":
            payload = json.loads(answer(request))
            payload["items"][4]["id"] = 2                       # slot 2 is read-only context
            text = json.dumps(payload, ensure_ascii=False)
        else:
            text = answer(request, **{("drop" if bad == "missing" else "dup"): {(594, 1)}})
        if k > 1:
            sent.append(text)
        return text

    with pytest.raises(TokenSlotProtocolError) as exc:
        run_record(server, tmp_path, 594, DE_TOKENS, script, lang="de")
    assert exc.value.address_errors
    assert len(sent) == 1 and len(server.bodies) == 2           # one bound retry, a lone unit: no split
    assert branches(server.bodies[1]) and not branches(server.bodies[0])
    assert not (tmp_path / "output.jsonl").exists() and cached(tmp_path) == []
    assert published(tmp_path) == ["failed_before_publication"]


# ---------------------------------------------------------------------------
# src-recovery note and src_b64 recovery (token-slots-src-recovery/1,
# token-slots-src-b64-recovery/1), as in IMDB research runs: the model kept
# writing a quoted src such as 'you!",' without its quote, also after a
# schema-only recovery. The recovery now names the rejected target and, for a
# src with a double quote, asks for src_b64, which the schema pins. The fake
# provider's correct answer proves the wiring only, not that the real model
# will comply or that the real API accepts the schema.
# ---------------------------------------------------------------------------

CTX = ["A-M", "@user", "was", "#tag", "nominated", "u", 'nice!".']   # slots 1 and 3 are read-only
CTX_TARGETS = targets_of(18, CTX, read_only=(1, 3))
CTX_ROW = {"sid": 18, "id": 6, "expected_src": 'nice!".', "received_src": "nice!."}


def wrong_ctx(received="nice!."):
    """A script: the first reply echoes *received* for 'nice!".', a recovery gets *answer*."""
    return lambda k, request, body: with_src(request, {(18, 6): received}) if k == 1 else answer(request)


def test_parser_reports_the_received_src_of_a_quoted_target():
    for received in ("nice!.", 'nice!."'):
        items = [dict(sid=sid, id=i, src=received if i == 6 else src, out=src)
                 for (sid, i), src in CTX_TARGETS.items()]
        with pytest.raises(TokenSlotProtocolError) as exc:
            _parse_token_slot_response(json.dumps({"items": items}), CTX_TARGETS, allow_deletion=False)
        assert exc.value.src_mismatches == ((18, 6),)
        assert exc.value.received_src == {(18, 6): received} and exc.value.src_field == "src"


def test_src_b64_recovery_keeps_the_context_and_publishes_a_valid_reply(server, tmp_path):
    replies = []

    def script(k, request, body):
        replies.append(with_src(request, {(18, 6): "nice!."}) if k == 1 else answer(request))
        if k == 2:
            jsonschema.validate(json.loads(replies[1]), schema(body))
        return replies[-1]

    (first, recovery), out = run_record(server, tmp_path, 18, CTX, script)
    # The recovery sends the same sentence and context: each target with its
    # raw src and the src_b64 of that src; slots 1 and 3 stay read-only context.
    sent = json.loads(recovery["messages"][1]["content"])
    assert sent["protocol"] == TOKEN_B64_PROTOCOL and sent["target_count"] == len(CTX_TARGETS)
    [sentence] = sent["sentences"]
    assert sentence["sid"] == 18 and sentence["context"] == [[i, t] for i, t in enumerate(CTX)]
    assert sentence["targets"] == [{"id": i, "src": t, "src_b64": src_b64(t)} for (_, i), t in CTX_TARGETS.items()]
    assert src_note(first, recovery) == [CTX_ROW]               # and the same targets as the first request
    system = recovery["messages"][0]["content"]
    assert '"src_b64": <src_b64>' in system and '"src": <src>' not in system
    assert '"expected_src": "nice!\\".", "received_src": "nice!."' in system
    checked_identities(recovery)                                # (sid, id, src_b64) pinned for every target
    assert not quoted_literals(recovery)
    assert json.loads(out.read_text())["tokens"] == [LEX.get(t, t) for t in CTX]
    req = traced(tmp_path, "request")
    assert req[0]["versions"]["src_b64_recovery"] is None and "src_recovery" not in req[0]
    assert req[1]["versions"] == {"prompt": "token-slots-prompt/4", "protocol": TOKEN_B64_PROTOCOL,
                                  "schema": TOKEN_B64_TARGET_SCHEMA_VERSION, "src_recovery": None,
                                  "src_b64_recovery": "token-slots-src-b64-recovery/1"}
    assert req[1]["src_recovery"] == {"version": "token-slots-src-b64-recovery/1",
                                      "reply_field": "src_b64", "mismatches": [CTX_ROW]}
    assert req[1]["recovery"]["faults"] == ["src_mismatch"]
    assert req[1]["system"] == system and req[1]["user"] == recovery["messages"][1]["content"]
    note = system[len(_token_slot_b64_system_prompt(first["messages"][0]["content"])):]
    assert req[1]["request_format"].endswith(
        f"; token-slots-src-b64-recovery/1 protocol={TOKEN_B64_PROTOCOL} sha256:"
        + hashlib.sha256(note.encode()).hexdigest()[:16])
    # The trace keeps the raw src_b64 the model wrote apart from what it decodes to.
    [parse] = [e for e in traced(tmp_path, "parse") if e["request_id"] == req[1]["request_id"]]
    [slot] = [x for x in parse["slots"] if x["id"] == 6]
    assert slot["src"] == 'nice!".' and slot["expected_src_b64"] == src_b64('nice!".')
    [raw] = slot["raw_items"]
    assert raw["src_b64"] == src_b64('nice!".') and raw["src_b64_decoded"] == 'nice!".' and "src" not in raw
    assert req[1]["planned"]["prompt_tokens"] - req[0]["planned"]["prompt_tokens"] == prompt_growth(first, recovery)
    assert cached(tmp_path) == [replies[1]]                     # the valid recovery reply, never the rejected one
    assert published(tmp_path) == ["published"]


def test_plain_src_reply_to_the_src_b64_recovery_is_rejected(server, tmp_path):
    # A reply in the first request's shape (src, not src_b64), with a wrong src
    # too: rejected for its shape, never repaired.
    def script(k, request, body):
        return with_src(plain(request) if k > 1 else request, {(18, 6): 'nice!."' if k > 1 else "nice!."})

    with pytest.raises(TokenSlotProtocolError) as exc:
        run_record(server, tmp_path, 18, CTX, script)
    assert exc.value.src_mismatches == () and exc.value.address_errors == ("missing",)
    assert "unexpected ['src']" in str(exc.value) and "missing ['src_b64']" in str(exc.value)
    assert len(traced(tmp_path, "request")) == 2                # no extra attempts
    assert not (tmp_path / "output.jsonl").exists() and cached(tmp_path) == []
    assert published(tmp_path) == ["failed_before_publication"]


@pytest.mark.parametrize("kind", ["missing", "duplicate", "extra", "copy-omitted", "wrong-out-type",
                                  "src-and-src_b64"])
def test_other_faults_in_the_src_b64_recovery_are_rejected(server, tmp_path, kind):
    def script(k, request, body):
        if k == 1:
            return with_src(request, {(18, 6): "nice!."})
        payload = json.loads(answer(request, only_changed=kind == "copy-omitted"))  # COPY targets must stay items
        if kind == "missing":
            payload["items"] = [i for i in payload["items"] if i["id"] != 6]
        elif kind == "duplicate":
            payload["items"].append(dict(payload["items"][0]))
        elif kind == "extra":
            payload["items"].append(dict(sid=18, id=99, src_b64="eA==", out="x"))
        elif kind == "wrong-out-type":
            payload["items"][0]["out"] = 5
        elif kind == "src-and-src_b64":
            payload["items"][-1]["src"] = 'nice!".'
        return json.dumps(payload, ensure_ascii=False)

    with pytest.raises(TokenSlotProtocolError):
        run_record(server, tmp_path, 18, CTX, script)
    assert not (tmp_path / "output.jsonl").exists() and cached(tmp_path) == []


def test_every_reported_mismatch_is_named(server):
    def script(n, req):
        if n > 1:
            return answer(req)
        payload = json.loads(answer(req))
        payload["items"][0]["src"] = 'u"'
        payload["items"][2]["src"] = "late\\\\"
        return json.dumps(payload)
    server.script = provider_rule(server, script)
    out, _ = nz_for().normalize_tokens([["u", "r", 'late\\n"', "x"]], sentence_ids=[7])
    assert out == [["you", "are", 'late\\n"', "x"]]
    assert src_note(*server.bodies) == [
        {"sid": 7, "id": 0, "expected_src": "u", "received_src": 'u"'},
        {"sid": 7, "id": 2, "expected_src": 'late\\n"', "received_src": "late\\\\"}]


def test_cache_identity_follows_the_note(server, tmp_path):
    cache = str(tmp_path / "shared.sqlite")
    formats = set()
    for attempt, (received, source) in enumerate([
            ("nice!.", "provider"),       # wrong, then the noted recovery is asked and cached
            ("nice!.", "cache"),          # the same note: that recovery is replayed
            ('nice!."', "provider")]):    # another wrong src, another note: not replayed
        run_dir = tmp_path / f"run{attempt}"
        run_dir.mkdir()
        bodies, _ = run_record(server, run_dir, 18, CTX, wrong_ctx(received), cache=cache)
        first, recovery = traced(run_dir, "request")
        assert recovery["src_recovery"]["mismatches"] == [dict(CTX_ROW, received_src=received)]
        assert [e["source"] for e in traced(run_dir, "response")] == ["provider", source], attempt
        assert len(bodies) == (2 if source == "provider" else 1)
        formats.add(first["request_format"])
    assert len(formats) == 1                                    # the first request never changes


def test_note_does_not_depend_on_structured_outputs(server):
    server.script = lambda n, r: mismatch(r) if n == 1 else answer(r)
    assert nz_for(structured_output="none").normalize_tokens([['say"', "u"]])[0] == [['say"', "you"]]
    first, recovery = server.bodies
    assert "response_format" not in recovery
    assert src_note(first, recovery) == [{"sid": 0, "id": 0, "expected_src": 'say"', "received_src": 'say"?'}]


def test_first_requests_have_no_note(server):
    assert nz_for().normalize_tokens([["u", 'a"b']])[0] == [["you", 'a"b']]
    [only] = server.bodies
    assert "Recovery:" not in only["messages"][0]["content"]


# ---------------------------------------------------------------------------
# The note survives a recovery that must be split: a budget or schema-limit
# error while preparing the merged recovery decides the split, but each child
# still gets the rejected-response facts for its own targets.
# ---------------------------------------------------------------------------

SPLIT_GATES = {  # sentence width, context window, output limit
    "context": (15, 14000, 8192),          # the merged bound recovery does not fit the window
    "enum_limit": (170, 1000000, 128000),  # the merged bound recovery exceeds 1000 enum values
}


def _split_nz(gate, **cfg):
    width, window, output = SPLIT_GATES[gate]
    tokens = [['you!",'] + ["u"] * (width - 1), ["r"] * width]
    return nz_for(batch_sentences=2, context_window_tokens=window, max_output_tokens=output, **cfg), tokens


def _sent(body):
    return json.loads(body["messages"][1]["content"])["sentences"]


def child_note(first, child):
    """A split child's note: its system prompt is the first request's (or its Base64 variant) plus the note."""
    return _note_rows(first["messages"][0]["content"], child["messages"][0]["content"])


@pytest.mark.parametrize("gate", sorted(SPLIT_GATES))
def test_split_recovery_keeps_the_note_for_the_affected_child_only(server, gate):
    def script(n, req):
        if len(req["sentences"]) > 1:
            return answer(req, bad_src={(10, 0), (20, 3)})   # one mismatch in each sentence
        return answer(req)
    server.script = provider_rule(server, script)
    nz, tokens = _split_nz(gate)
    out, _ = nz.normalize_tokens(tokens, sentence_ids=[10, 20])
    assert out == [['you!",'] + ["you"] * (len(tokens[0]) - 1), ["are"] * len(tokens[1])]
    first, *children = server.bodies
    assert len(children) == 2                     # no extra attempt: the merged retry is never sent
    originals = {s["sid"]: s for s in _sent(first)}
    by_sid = {_sent(b)[0]["sid"]: b for b in children}
    for sid, body in by_sid.items():
        assert plain({"protocol": "", "sentences": _sent(body)})["sentences"] == [originals[sid]]
        if is_b64(body):                               # exact src_b64 next to each src
            assert all(t["src_b64"] == src_b64(t["src"]) for t in _sent(body)[0]["targets"])
        checked_identities(body)
        assert not quoted_literals(body)
    assert child_note(first, by_sid[10]) == [
        {"sid": 10, "id": 0, "expected_src": 'you!",', "received_src": 'you!",?'}]
    assert child_note(first, by_sid[20]) == [
        {"sid": 20, "id": 3, "expected_src": "r", "received_src": "r?"}]


@pytest.mark.parametrize("gate", sorted(SPLIT_GATES))
def test_unrelated_child_gets_no_note(server, gate):
    server.script = provider_rule(server, lambda n, req: answer(req, bad_src={(10, 0)})
                                  if len(req["sentences"]) > 1 else answer(req))
    nz, tokens = _split_nz(gate)
    nz.normalize_tokens(tokens, sentence_ids=[10, 20])
    first, *children = server.bodies
    by_sid = {_sent(b)[0]["sid"]: b for b in children}
    assert child_note(first, by_sid[10])[0]["expected_src"] == 'you!",'
    assert by_sid[20]["messages"][0] == first["messages"][0]          # no note about sid 10
    assert branches(by_sid[20])                                        # still target-bound


@pytest.mark.parametrize("gate", sorted(SPLIT_GATES))
def test_split_child_still_wrong_fails_strictly_and_notes_the_latest_rejection(server, tmp_path, gate):
    wrong = iter(['you!",?', "you!,", "you!"])      # merged, child attempt 1, child retry

    def script(n, req):
        if 10 not in {s["sid"] for s in req["sentences"]}:
            return answer(req)
        payload = json.loads(answer(req))
        set_src(payload["items"][0], next(wrong))
        return json.dumps(payload, ensure_ascii=False)
    server.script = provider_rule(server, script)
    nz, tokens = _split_nz(gate, cache="sqlite", cache_path=str(tmp_path / "cache.sqlite"))
    src = tmp_path / "input.jsonl"
    src.write_text("".join(json.dumps({"sentence_idx": sid, "tokens": t}) + "\n"
                           for sid, t in zip((10, 20), tokens)))
    out = tmp_path / "output.jsonl"
    with pytest.raises(TokenSlotProtocolError) as exc:
        normalize_tokens_file(nz, str(src), str(out), lang="en", require_ids=True, batch_sentences=2)
    assert exc.value.received_src == {(10, 0): src_b64("you!")}          # a src_b64 reply
    # merged attempt, then child 10: first attempt and its one retry; strict
    # failure stops there (child 20 is never sent).
    first, child, retry = server.bodies
    assert [_sent(b)[0]["sid"] for b in (child, retry)] == [10, 10]
    assert is_b64(child) and is_b64(retry)
    assert child_note(first, child) == [                                      # the merged (plain) rejection
        {"sid": 10, "id": 0, "expected_src": 'you!",', "received_src": 'you!",?'}]
    assert child_note(first, retry) == [                                      # the child's own, not stale
        {"sid": 10, "id": 0, "expected_src_b64": src_b64('you!",'), "received_src_b64": src_b64("you!,")}]
    assert not out.exists()
    assert completion_rows(str(tmp_path / "cache.sqlite")) == []


# ---------------------------------------------------------------------------
# src_b64 recovery (token-slots-src-b64-recovery/1): the schema pins the exact
# Base64 of each src, and the validator decodes and checks it again. Anything
# else in src_b64 is rejected, and nothing of that reply is kept.
# ---------------------------------------------------------------------------

NICE_B64 = src_b64('nice!".')


@pytest.mark.parametrize("value", [
    src_b64('nice!."'),                   # valid Base64 of a wrong src
    NICE_B64.rstrip("="),                 # missing padding
    NICE_B64 + "\n", " " + NICE_B64,      # whitespace
    NICE_B64.swapcase(),                  # wrong case
    "/w==",                               # not UTF-8
    "",
    'nice!".',                            # the raw src itself
    5,
])
def test_wrong_src_b64_is_rejected_and_nothing_is_kept(server, tmp_path, value):
    assert NICE_B64.endswith("=") and NICE_B64.swapcase() != NICE_B64

    def script(k, request, body):
        if k == 1:
            return with_src(request, {(18, 6): "nice!."})
        payload = json.loads(answer(request))
        payload["items"][-1]["src_b64"] = value                 # slot 6
        with pytest.raises(jsonschema.ValidationError):         # the schema pins it too
            jsonschema.validate(payload, schema(body))
        return json.dumps(payload, ensure_ascii=False)

    with pytest.raises(TokenSlotProtocolError) as exc:
        run_record(server, tmp_path, 18, CTX, script)
    assert exc.value.src_mismatches == ((18, 6),) and exc.value.received_src == {(18, 6): value}
    assert not (tmp_path / "output.jsonl").exists() and cached(tmp_path) == []


def test_src_b64_round_trips_quotes_backslashes_and_unicode(server):
    tokens = ['“u”"', 'a\\\\"b', 'thân"', 'é"', '"😀"', "u"]
    for text in tokens:
        assert decode_src_b64(src_b64(text)) == text
    def script(n, req):
        return mismatch(req) if n == 1 else answer(req)
    server.script = provider_rule(server, script)
    out, _ = nz_for().normalize_tokens([tokens], sentence_ids=[5])
    # "out" is NFC-normalized as always; src_b64 keeps the exact (decomposed) bytes.
    assert out == [[__import__("unicodedata").normalize("NFC", t) for t in tokens[:-1]] + ["you"]]
    first, recovery_body = server.bodies
    assert is_b64(recovery_body)
    sent = _sent(recovery_body)[0]["targets"]
    assert [t["src"] for t in sent] == [t for t in tokens if t != '"😀"']   # the emoji token is passthrough
    assert [decode_src_b64(t["src_b64"]) for t in sent] == [t["src"] for t in sent]


def test_src_b64_recovery_without_structured_outputs(server):
    server.script = lambda n, r: mismatch(r) if n == 1 else answer(r)
    assert nz_for(structured_output="none").normalize_tokens([['say"', "u"]])[0] == [['say"', "you"]]
    first, recovery_body = server.bodies
    assert "response_format" not in recovery_body and is_b64(recovery_body)
    assert src_note(first, recovery_body) == [{"sid": 0, "id": 0, "expected_src": 'say"', "received_src": 'say"?'}]


# ---------------------------------------------------------------------------
# One specialized recovery beyond recovery_retries (token-slots-recovery-
# schedule/1), as in an IMDB research run: the first reply was truncated
# (finish_reason=length), the one regular retry echoed a quoted src wrongly,
# and the job failed without trying src_b64. The mock answers from the request
# it gets; it proves the schedule and wiring, not that the real model will comply.
# ---------------------------------------------------------------------------

LATE = ["The", "film", "u", 'Wow!"?']                          # slot 3 holds a double quote
LATE_TARGETS = targets_of(45, LATE)


def late_wrong(request):
    return with_src(request, {(45, 3): 'Wow!?"'})


def test_truncated_then_late_quote_mismatch_gets_one_src_b64_recovery(server, tmp_path):
    replies = []

    def script(k, request, body):
        if k == 1:
            return answer(request)[:30], "length"                # cut off by the output limit
        if k == 2:
            assert not is_b64(body) and not branches(body)      # a regular retry: the same request
            replies.append(late_wrong(request))
        else:
            assert k == 3 and is_b64(body)                      # the one extra, specialized attempt
            replies.append(answer(request))
        return replies[-1]

    bodies, out = run_record(server, tmp_path, 45, LATE, script)
    assert len(bodies) == 3 and bodies[0] == bodies[1]
    assert checked_identities(bodies[2]) == {(*key, src) for key, src in LATE_TARGETS.items()}
    assert _sent(bodies[2])[0]["targets"][3] == {"id": 3, "src": 'Wow!"?', "src_b64": src_b64('Wow!"?')}
    assert json.loads(out.read_text())["tokens"] == [LEX.get(t, t) for t in LATE]
    req = traced(tmp_path, "request")
    assert [e["request_id"].rsplit(".", 1)[-1] for e in req[1:]] == ["retry1", "retry2"]
    assert [(p["outcome"], p["consequence"]) for p in traced(tmp_path, "parse")] == [
        ("rejected_incomplete", "retry"),
        ("rejected_invalid", "specialized recovery (src_b64), once beyond recovery_retries"),
        ("accepted", "used")]
    assert "beyond_recovery_retries" not in req[1]["recovery"]
    assert req[2]["recovery"]["beyond_recovery_retries"] == "src_b64"
    assert req[2]["recovery"]["faults"] == ["src_mismatch"]
    assert req[2]["versions"]["schema"] == TOKEN_B64_TARGET_SCHEMA_VERSION
    assert req[2]["versions"]["protocol"] == TOKEN_B64_PROTOCOL
    assert req[2]["src_recovery"]["mismatches"] == [
        {"sid": 45, "id": 3, "expected_src": 'Wow!"?', "received_src": 'Wow!?"'}]
    assert req[2]["system"] == bodies[2]["messages"][0]["content"]
    assert req[2]["user"] == bodies[2]["messages"][1]["content"]
    assert req[2]["planned"]["prompt_tokens"] - req[0]["planned"]["prompt_tokens"] == prompt_growth(bodies[0], bodies[2])
    assert cached(tmp_path) == [replies[1]]                     # only the accepted src_b64 reply
    assert published(tmp_path) == ["published"]


def test_extra_recovery_still_wrong_fails_without_a_fourth_call(server, tmp_path):
    def script(k, request, body):
        assert k <= 3
        if k == 1:
            return "", "length"
        assert is_b64(body) == (k == 3)
        return late_wrong(request)                              # at k=3: src_b64 of the wrong text

    with pytest.raises(TokenSlotProtocolError) as exc:
        run_record(server, tmp_path, 45, LATE, script)
    assert exc.value.src_field == "src_b64" and exc.value.received_src == {(45, 3): src_b64('Wow!?"')}
    assert len(traced(tmp_path, "request")) == 3 and len(server.bodies) == 3
    assert traced(tmp_path, "parse")[-1]["consequence"] == "raised"
    assert not (tmp_path / "output.jsonl").exists() and cached(tmp_path) == []
    assert published(tmp_path) == ["failed_before_publication"]


@pytest.mark.parametrize("retry_ok", [True, False])
def test_early_mismatch_uses_the_regular_retry_only(server, tmp_path, retry_ok):
    def script(k, request, body):
        if k == 1:
            return late_wrong(request)
        assert k == 2 and is_b64(body)                          # the existing specialized retry
        return answer(request) if retry_ok else late_wrong(request)

    if retry_ok:
        bodies, _ = run_record(server, tmp_path, 45, LATE, script)
        assert len(bodies) == 2
    else:
        with pytest.raises(TokenSlotProtocolError):
            run_record(server, tmp_path, 45, LATE, script)
        assert len(traced(tmp_path, "request")) == 2            # src_b64 already used: no extra


@pytest.mark.parametrize("case", ["no-retries-truncated", "no-retries-mismatch", "truncated-twice",
                                  "then-json", "then-blank", "then-plain-mismatch-no-schema"])
def test_no_extra_attempt_when_not_eligible(server, tmp_path, case):
    cfg = {"recovery_retries": 0} if case.startswith("no-retries") else {}
    if case == "then-plain-mismatch-no-schema":
        cfg["structured_output"] = "none"

    def script(k, request, body):
        if case == "no-retries-mismatch":
            return late_wrong(request)
        if k == 1 or case == "truncated-twice":
            return "", "length"
        if case == "then-json":
            return "not JSON"
        payload = json.loads(answer(request))
        if case == "then-blank":
            payload["items"][0]["out"] = " "
        else:                                                   # src mismatch on 'The' (no quote)
            payload["items"][0]["src"] = "the"
        return json.dumps(payload)

    with pytest.raises(Exception):
        run_record(server, tmp_path, 45, LATE, script, **cfg)
    req = traced(tmp_path, "request")
    assert len(req) == (1 if case.startswith("no-retries") else 2)
    assert all("beyond_recovery_retries" not in (e.get("recovery") or {}) for e in req)
    assert traced(tmp_path, "parse")[-1]["consequence"] == "raised"


def test_late_address_fault_gets_one_target_bound_recovery(server, tmp_path):
    def script(k, request, body):
        if k == 1:
            return "", "length"
        if k == 2:
            payload = json.loads(answer(request))
            payload["items"][0]["sid"] = 15                     # wrong sid on 'The'
            return json.dumps(payload)
        assert k == 3 and branches(body) and not is_b64(body)   # target-bound schema, plain src
        checked_identities(body)
        return answer(request)

    bodies, _ = run_record(server, tmp_path, 45, LATE, script)
    assert len(bodies) == 3
    assert traced(tmp_path, "request")[2]["recovery"]["beyond_recovery_retries"] == "target_bound"


def test_only_one_extra_recovery_per_request(server, tmp_path):
    # The extra target-bound attempt then shows a quoted-src mismatch, which
    # src_b64 could address: still no second extra attempt.
    def script(k, request, body):
        if k == 1:
            return "", "length"
        if k == 2:
            payload = json.loads(answer(request))
            payload["items"][0]["sid"] = 15
            return json.dumps(payload)
        assert k == 3 and branches(body) and not is_b64(body)
        return late_wrong(request)

    with pytest.raises(TokenSlotProtocolError):
        run_record(server, tmp_path, 45, LATE, script)
    assert len(traced(tmp_path, "request")) == 3
    assert traced(tmp_path, "parse")[-1]["consequence"] == "raised"
    assert not (tmp_path / "output.jsonl").exists() and cached(tmp_path) == []


def test_late_mismatch_in_a_splittable_request_splits_as_before(server):
    # Two sentences in one request: the split children already start in
    # specialized mode, so no extra attempt is spent on the merged request.
    seen = []

    def script(n, req):
        sids = [s["sid"] for s in req["sentences"]]
        seen.append((sids, req["protocol"]))
        if len(sids) > 1:
            if len([s for s, _ in seen if len(s) > 1]) == 1:
                return "", "length"
            return answer(req, bad_src={(10, 0)})
        return answer(req)
    server.script = provider_rule(server, script)
    out, _ = nz_for(batch_sentences=2).normalize_tokens([['say"', "u"], ["r"]], sentence_ids=[10, 20])
    assert out == [['say"', "you"], ["are"]]
    assert seen == [([10, 20], TOKEN_PROTOCOL), ([10, 20], TOKEN_PROTOCOL),
                    ([10], TOKEN_B64_PROTOCOL), ([20], TOKEN_PROTOCOL)]
    assert all(branches(b) for b in server.bodies[2:])        # children: target-bound schemas


def test_extra_recovery_state_is_per_request_under_concurrency(server):
    import threading
    lock = threading.Lock()
    count = {}

    def script(n, req):
        sid = req["sentences"][0]["sid"]
        with lock:
            count[sid] = count.get(sid, 0) + 1
            k = count[sid]
        if sid == 10 and k == 1:
            return "", "length"
        if sid == 10 and k == 2:
            return answer(req, bad_src={(10, 0)})
        return answer(req)
    server.script = provider_rule(server, script)
    out, _ = nz_for(concurrency=3).normalize_tokens([['say"', "u"], ['go"', "r"], ["u"]], sentence_ids=[10, 20, 30])
    assert out == [['say"', "you"], ['go"', "are"], ["you"]]
    assert count == {10: 3, 20: 1, 30: 1}
