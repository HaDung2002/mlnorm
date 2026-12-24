"""
What a run with ``scoring: slot_logprobs`` leaves on record: the score of every
slot in the trace, with all it was made of; the number of slots by kind of
score in the manifest; and the version of the score rule in the checkpoint.

``normalize-tokens`` writes no scores in its output, so the trace is where they
are read. The other scoring modes write what 0.1.1 wrote. Offline.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from mlnorm import runners
from mlnorm.backends.llm import LlmBackend
from mlnorm.backends.llm.slot_scores import TOKEN_SLOT_SCORE_VERSION, UNAVAILABLE_REASONS
from mlnorm.checkpoint import CheckpointError, api_identity, backend_identity
from mlnorm.llm_trace import TraceWriter, format_slot_report, load_trace, slot_report
from mlnorm.normalizer import Normalizer
from mlnorm.runners import FileReport, normalize_tokens_file
from tests import llm_baseline as baseline
from tests.test_llm_slot_scoring_mode import (
    SENTENCES, Model, expected, normalizer, not_an_answer, reply_tokens, respond,
)

SCORE_KEYS = {"score", "score_kind", "answer_score"}


# ---------------------------------------------------------------------------
# Trace
# ---------------------------------------------------------------------------

def traced(directory, nz, sentences=SENTENCES, sids=None, **options):
    """The events of one call and what it returned."""
    writer = TraceWriter(str(directory))
    sids = list(range(len(sentences))) if sids is None else sids
    scope = writer.start_job("in", "out", {}).batch(sids)
    result = nz.normalize_tokens(sentences, sentence_ids=sids, trace=scope, **options)
    writer.finish("completed")
    return load_trace(str(directory))[1], result


def of_kind(events, kind):
    return [e for e in events if e["kind"] == kind]


def slots_of(events):
    return {(e["sid"], s["id"]): (e["request_id"], s)
            for e in of_kind(events, "prediction") for s in e["slots"]}


def check_every_score(events):
    """
    Make each score again from the events alone, and find the literal it
    belongs to in the reply. Returns how many slots had an answer.
    """
    replies = {e["request_id"]: e for e in of_kind(events, "response")}
    checked = 0
    for request_id, slot in slots_of(events).values():
        assert SCORE_KEYS <= set(slot)
        made_of = slot["answer_score"]
        if made_of is None:
            assert (slot["role"], slot["score_kind"]) == ("passthrough", "convention")
            continue
        checked += 1
        assert made_of["covering_tokens"] == len(made_of["logprobs"])
        if made_of["reason"] is None:
            total = math.fsum(min(lp, 0.0) for lp in made_of["logprobs"])
            assert total == made_of["logprob_sum"]
            assert math.exp(total / made_of["content_tokens"]) == made_of["score"]
        else:
            assert made_of["score"] is made_of["logprob_sum"] is None
        reply = replies[request_id]
        tokens = reply["token_logprobs"]
        content = reply["text"] if tokens["content_same_as_text"] else tokens["content"]
        if made_of["byte_span"] is not None:
            start, end = made_of["byte_span"]
            literal = json.loads(content.encode("utf-8")[start:end].decode("utf-8"))
            assert literal == slot["answer"]
    return checked


@pytest.mark.parametrize("overrides, replies", [
    ({}, ()),
    ({"batch_sentences": 1, "concurrency": 3}, ()),
    ({}, (not_an_answer,)),                                          # retried
    ({"recovery_retries": 0}, (not_an_answer,)),                     # split
], ids=["one request", "three at once", "retry", "split"])
def test_every_score_can_be_made_again_from_the_trace(tmp_path, overrides, replies):
    events, (tokens, alignment) = traced(
        tmp_path / "t", normalizer(Model(*replies), **overrides), sids=[4, 8, 6])
    assert check_every_score(events) == 8
    slots = slots_of(events)
    for sid, record in zip([4, 8, 6], alignment):
        for i, token in enumerate(record["tokens"]):
            slot = slots[sid, i][1]
            assert (round(slot["score"], 4), slot["score_kind"]) == (token["score"], token["score_kind"])
    first = slots[4, 0][1]
    assert first["score"] == first["answer_score"]["score"] == pytest.approx(expected(4, 0, "you"))
    assert (first["answer_score"]["content_tokens"], first["answer_score"]["covering_tokens"]) == (1, 3)
    assert {e["versions"]["slot_score"] for e in of_kind(events, "request")} == {TOKEN_SLOT_SCORE_VERSION}


def test_a_slot_without_a_score_says_why(tmp_path):
    events, _ = traced(tmp_path / "t", normalizer(Model(shared=("r",), blind=("wanna",))))
    assert check_every_score(events) == 8
    slots = {address: slot for address, (_, slot) in slots_of(events).items()}
    for address, reason in {(0, 1): "shared_with_other_value", (1, 0): "logprob_not_reported"}.items():
        slot = slots[address]
        assert (slot["score"], slot["score_kind"], slot["source"]) == (0.0, "unavailable", "llm")
        assert (slot["answer_score"]["score"], slot["answer_score"]["reason"]) == (None, reason)
    # What the server reported is kept as it was.
    assert set(slots[1, 0]["answer_score"]["logprobs"]) == {-9999.0}


def test_a_reply_whose_tokens_do_not_spell_it(tmp_path):
    def other(user):
        tokens = reply_tokens(user)
        reply = respond(tokens)
        reply.token_logprobs = type(reply.token_logprobs).from_tokens(reply.text, [(b"x", -0.1)])
        return reply
    events, _ = traced(tmp_path / "t", normalizer(Model(other)), [["u"]])
    [reply] = of_kind(events, "response")
    assert reply["token_logprobs"] == {
        "problem": "token_text_mismatch", "tokens": None, "tokens_without_text": None,
        "content_same_as_text": True}
    [(_, slot)] = slots_of(events).values()
    assert slot["answer_score"]["reason"] == "token_text_mismatch"
    assert slot["answer_score"]["byte_span"] is None and slot["answer_score"]["logprobs"] == []


def test_tokens_are_counted_and_a_trimmed_reply_can_still_be_read(tmp_path):
    """
    The adapter trims the message; the positions are those of the message
    itself. A replay knows it too, and says the same about every slot.
    """
    sent = []

    def padded(user):
        sent[:] = [(b"\n ", -0.2), (b"", -3.0), *reply_tokens(user)]
        reply = respond(sent)
        reply.text = reply.text.strip()
        return reply
    seen = []
    for n in range(2):
        model = Model(padded)
        events, _ = traced(tmp_path / f"t{n}", normalizer(
            model, cache="sqlite", cache_path=str(tmp_path / "cache.sqlite")), [["u", "lol"]])
        assert len(model.calls) == 1 - n and check_every_score(events) == 2
        [reply] = of_kind(events, "response")
        assert reply["source"] == ("cache" if n else "provider")
        seen.append((reply["token_logprobs"], [s for _, s in slots_of(events).values()]))
    assert seen[0] == seen[1]
    tokens = seen[0][0]
    assert tokens["content"].strip() == reply["text"] and tokens["content"].startswith("\n ")
    assert not tokens["content_same_as_text"]
    assert (tokens["problem"], tokens["tokens"], tokens["tokens_without_text"]) == (None, len(sent), 1)
    for slot, literal in zip(seen[0][1], (b'"you"', b"null")):
        first, n = slot["answer_score"]["first_token"], slot["answer_score"]["covering_tokens"]
        assert b"".join(raw for raw, _ in sent[first:first + n]) == literal
    assert "message content" not in reply["cached_metadata"]["not_stored"]


def test_the_score_of_an_answer_the_token_guard_rejected(tmp_path):
    events, _ = traced(tmp_path / "t", normalizer(Model(), token_max_edit_ratio=0.3), [["wanna", "late"]])
    slots = [slot for _, slot in slots_of(events).values()]
    assert slots[0]["token_guard"]["rejected_answer"] == slots[0]["answer"] == "want to"
    assert (slots[0]["candidate"], slots[0]["score"], slots[0]["score_kind"]) == ("wanna", 1.0, "convention")
    assert slots[0]["answer_score"]["score"] == pytest.approx(expected(0, 0, "want to"))
    assert slots[1]["score_kind"] == "slot"


def test_a_fallback_copy_has_no_answer_to_score(tmp_path):
    events, _ = traced(tmp_path / "t", normalizer(Model(*[not_an_answer] * 2)), [["u"]], strict=False)
    [(_, slot)] = slots_of(events).values()
    assert (slot["source"], slot["score"], slot["score_kind"], slot["answer_score"]) == (
        "fallback", 0.0, "convention", None)


def test_the_trace_has_the_score_abstention_compared(tmp_path):
    """The other files show a reverted slot as a copy with a fixed number."""
    nz = normalizer(Model(shared=("r",)), options={"abstain_below": 0.015})
    events, (tokens, alignment) = traced(tmp_path / "t", nz, [["u", "r", "late"]])
    assert tokens == [["u", "r", "late"]]
    assert [t["score_kind"] for t in alignment[0]["tokens"]] == ["convention", "convention", "slot"]
    slots = [slot for _, slot in slots_of(events).values()]
    assert [(s["candidate"], s["score_kind"]) for s in slots] == [
        ("you", "slot"), ("are", "unavailable"), ("late", "slot")]
    assert slots[0]["score"] == pytest.approx(expected(0, 0, "you")) and slots[0]["score"] < 0.015
    [final] = of_kind(events, "final")
    assert [s["stages"][0]["reason"] is not None for s in final["slots"]] == [True, True, False]


def test_a_reply_through_the_openai_adapter(tmp_path):
    pytest.importorskip("openai", reason="needs openai: pip install 'mlnorm-kit[llm]'")
    pieces = [('{"items":[{"sid":0,"id":0,"src":"u', 1), ('","out":"', 1), ("you", .3), ('"}]}', .9)]
    reply = {"message": {"role": "assistant", "content": "".join(text for text, _ in pieces)},
             "logprobs": {"content": [baseline.entry(text, math.log(p)) for text, p in pieces]}}
    events, (tokens, _) = traced(tmp_path / "t", normalizer(baseline.openai_provider(reply, [])), [["u"]])
    assert tokens == [["you"]] and check_every_score(events) == 1
    [(_, slot)] = slots_of(events).values()
    assert slot["answer_score"]["score"] == pytest.approx(.27)
    assert of_kind(events, "response")[0]["token_logprobs"]["tokens"] == 4
    assert "not-a-key" not in (tmp_path / "t" / "events.jsonl").read_text(encoding="utf-8")


@pytest.mark.parametrize("scoring", ["logprobs", "none"])
def test_the_other_modes_trace_no_scores(tmp_path, scoring):
    path = str(tmp_path / "cache.sqlite")
    for n in range(2):
        events, _ = traced(tmp_path / f"t{n}", normalizer(
            Model(), scoring=scoring, cache="sqlite", cache_path=path))
        assert all(not SCORE_KEYS & set(slot) for _, slot in slots_of(events).values())
        [reply] = of_kind(events, "response")
        assert "token_logprobs" not in reply
        assert "slot_score" not in of_kind(events, "request")[0]["versions"]
    assert "raw message content" in reply["cached_metadata"]["not_stored"]


# ---------------------------------------------------------------------------
# Counts
# ---------------------------------------------------------------------------

def counts(slot=0, unavailable=0, convention=0, **reasons):
    assert set(reasons) <= set(UNAVAILABLE_REASONS)
    return {"by_kind": {"slot": slot, "unavailable": unavailable, "convention": convention},
            "unavailable_reasons": {**dict.fromkeys(UNAVAILABLE_REASONS, 0), **reasons}}


def test_slots_are_counted_before_abstention_and_taken_once():
    nz = normalizer(Model(shared=("r",), blind=("wanna",)), options={"abstain_below": 0.99})
    nz.normalize_tokens(SENTENCES)
    backend = nz._ensure_backend()
    assert backend.take_slot_score_counts() == counts(
        6, 2, 1, shared_with_other_value=1, logprob_not_reported=1)
    assert backend.take_slot_score_counts() == counts()
    other = normalizer(Model(), scoring="logprobs")
    other.normalize_tokens(SENTENCES)
    assert other._ensure_backend().take_slot_score_counts() == {}


def write(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return str(path)


RECORDS = [{"sentence_idx": i, "tokens": tokens} for i, tokens in enumerate(SENTENCES)]


def test_only_batches_that_were_written_are_counted(tmp_path, monkeypatch):
    """Not one that failed after its slots were predicted, nor an earlier call's."""
    source, target = write(tmp_path / "in.jsonl", RECORDS), str(tmp_path / "out.jsonl")
    nz = normalizer(Model())
    check, failing = runners._check_batch_output, [True]

    def fail_once(batch, *args):
        if failing and batch[0]["sentence_idx"] == 1:
            failing.clear()
            raise RuntimeError("stopped")
        check(batch, *args)
    monkeypatch.setattr(runners, "_check_batch_output", fail_once)
    report = FileReport(source, target)
    with pytest.raises(RuntimeError, match="stopped"):
        normalize_tokens_file(nz, source, target, lang="en", batch_sentences=1, report=report)
    assert report.status == "failed" and report.to_dict()["slot_scores"] == counts(3, 0, 1)

    report = FileReport(source, target)
    normalize_tokens_file(nz, source, target, lang="en", batch_sentences=2, report=report)
    assert report.to_dict()["slot_scores"] == counts(8, 0, 1)


@pytest.fixture
def run_cli(tmp_path, monkeypatch):
    yaml = pytest.importorskip("yaml", reason="needs PyYAML: pip install 'mlnorm-kit[yaml]'")
    # The model is a fake; the command still checks that the SDK is installed.
    pytest.importorskip("openai", reason="needs openai: pip install 'mlnorm-kit[llm]'")
    from mlnorm.cli import main

    def run(scoring, *arguments, **overrides):
        monkeypatch.setattr(LlmBackend, "_get_provider", lambda self: Model(shared=("r",)))
        config = tmp_path / "config.yaml"
        config.write_text(yaml.safe_dump(baseline.llm_config(scoring=scoring, **overrides)), encoding="utf-8")
        try:
            main(["normalize-tokens", *arguments, "--backend", "llm", "--backend-config", str(config),
                  "--lang", "en", "--require-ids"])
        except SystemExit as exc:
            assert exc.code in (0, None)
    return run


def test_the_manifest_counts_the_slots_of_every_file(run_cli, tmp_path):
    (tmp_path / "in").mkdir()
    write(tmp_path / "in" / "a.tokens.jsonl", RECORDS)
    write(tmp_path / "in" / "b.tokens.jsonl", RECORDS[:1])
    manifests = {}
    for scoring in ("logprobs", "slot_logprobs"):
        target = tmp_path / f"{scoring}.json"
        run_cli(scoring, "--input-dir", str(tmp_path / "in"), "--output-dir", str(tmp_path / scoring),
                "--manifest", str(target), "--abstain-below", "0.5")
        manifests[scoring] = json.loads(target.read_text(encoding="utf-8"))
    new, old = manifests["slot_logprobs"], manifests["logprobs"]
    one = dict(shared_with_other_value=1)
    assert [f["slot_scores"] for f in new["files"]] == [counts(7, 1, 1, **one), counts(2, 1, 1, **one)]
    assert new["totals"]["slot_scores"] == counts(9, 2, 2, shared_with_other_value=2)
    assert sum(new["totals"]["slot_scores"]["by_kind"].values()) == new["totals"]["tokens"] == 13
    # Nothing else is new, and the default mode has none of it.
    assert "slot_scores" not in json.dumps(old)
    assert set(new["totals"]) - set(old["totals"]) == {"slot_scores"}
    assert set(new["files"][0]) - set(old["files"][0]) == {"slot_scores"}


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------

def test_the_version_of_the_rule_is_part_of_the_identity_in_the_new_mode_only():
    for scoring, version in (("slot_logprobs", TOKEN_SLOT_SCORE_VERSION), ("logprobs", None), ("none", None)):
        nz = normalizer(Model(), scoring=scoring)
        for identity in (backend_identity(nz, lang="en"), api_identity(nz, lang="en")):
            assert identity["versions"].get("slot_score") == version
            assert ("slot_score" in identity["versions"]) is (version is not None)
        stage = {"name": "llm", **baseline.llm_config(scoring=scoring)}
        for stages in ([stage], [{"name": "cascade", "stages": [stage]}]):
            cascade = Normalizer(lang="en", backend="cascade", backend_config={"stages": stages})
            assert json.dumps(api_identity(cascade, lang="en")).count("slot_score") == (version is not None)


def interrupted(tmp_path, scoring):
    """A checkpoint with the first record of three; the run failed at the second."""
    source, path = write(tmp_path / "in.jsonl", RECORDS), str(tmp_path / f"{scoring}.ckpt")
    model = Model(lambda user: respond(reply_tokens(user)), not_an_answer, not_an_answer)
    with pytest.raises(Exception, match="items"):
        normalize_tokens_file(normalizer(model, scoring=scoring), source, str(tmp_path / "out.jsonl"),
                              lang="en", batch_sentences=1, require_ids=True, checkpoint=path)
    return source, path


def resume(tmp_path, source, path, scoring, model=None):
    report = FileReport(source, str(tmp_path / "out.jsonl"))
    normalize_tokens_file(
        normalizer(model or Model(), scoring=scoring), source, report.output_path, lang="en",
        batch_sentences=1, require_ids=True, checkpoint=str(tmp_path / "next.ckpt"),
        resume_checkpoint=path, report=report)
    return report


def test_a_run_of_the_new_mode_resumes_and_counts_its_own_records(tmp_path):
    source, path = interrupted(tmp_path, "slot_logprobs")
    model = Model()
    report = resume(tmp_path, source, path, "slot_logprobs", model)
    assert len(model.calls) == 2 and report.restored_records == 1
    assert report.slot_scores == counts(5)
    lines = (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["tokens"] for line in lines] == [
        ["you", "are", "late", "!"], ["want to", "go", ""], ["you", "you"]]


@pytest.mark.parametrize("before, after", [("logprobs", "slot_logprobs"), ("slot_logprobs", "logprobs")])
def test_the_scoring_cannot_change_on_resume(tmp_path, before, after):
    source, path = interrupted(tmp_path, before)
    model = Model()
    with pytest.raises(CheckpointError, match="scoring"):
        resume(tmp_path, source, path, after, model)
    assert model.calls == []


def test_another_version_of_the_rule_cannot_resume(tmp_path, monkeypatch):
    source, path = interrupted(tmp_path, "slot_logprobs")
    monkeypatch.setattr("mlnorm.backends.llm.slot_scores.TOKEN_SLOT_SCORE_VERSION", "token-slots-score/2")
    with pytest.raises(CheckpointError, match="slot_score"):
        resume(tmp_path, source, path, "slot_logprobs")


# ---------------------------------------------------------------------------
# The command: every file of one run
# ---------------------------------------------------------------------------

def test_a_traced_run_of_the_command(run_cli, tmp_path):
    """The scores are in the trace, readable per slot, and no file holds the key."""
    source = write(tmp_path / "in.jsonl", RECORDS)
    trace, target = tmp_path / "trace", tmp_path / "out.jsonl"
    run_cli("slot_logprobs", "--input", source, "--output", str(target), "--manifest",
            str(tmp_path / "manifest.json"), "--llm-trace-dir", str(trace),
            "--checkpoint", str(tmp_path / "run.ckpt"), "--abstain-below", "0",
            api_key="sk-fake-credential", cache="sqlite", cache_path=str(tmp_path / "cache.sqlite"))
    header, events = load_trace(str(trace))
    assert header["versions"]["slot_score"] == TOKEN_SLOT_SCORE_VERSION
    assert header["backend_settings"]["scoring"] == "slot_logprobs"
    assert check_every_score(events) == 8
    assert "score" not in target.read_text(encoding="utf-8")

    scored, unscored, copied = (format_slot_report(slot_report(str(trace), 0, i)) for i in (0, 1, 3))
    slot = slots_of(events)[0, 0][1]
    assert f"score:                {slot['score']} [slot], before abstention  (answer: exp(" in scored
    assert "3 token(s) from token " in scored
    assert "0.0 [unavailable], before abstention  (answer: no score, shared_with_other_value)" in unscored
    assert "1.0 [convention], before abstention\n" in copied
    assert slot_report(str(trace), 0, 0)["response"]["token_logprobs"]["problem"] is None

    written = [p for p in tmp_path.rglob("*") if p.is_file() and p.name != "config.yaml"]
    assert {p.name for p in written} >= {"events.jsonl", "trace.json", "manifest.json", "run.ckpt",
                                         "cache.sqlite", "out.jsonl"}
    for file in written:
        assert b"sk-fake-credential" not in Path(file).read_bytes(), file


def test_the_view_of_a_slot_in_the_default_mode_has_no_score(run_cli, tmp_path):
    source, trace = write(tmp_path / "in.jsonl", RECORDS), tmp_path / "trace"
    run_cli("logprobs", "--input", source, "--output", str(tmp_path / "out.jsonl"),
            "--llm-trace-dir", str(trace))
    assert "slot_score" not in load_trace(str(trace))[0]["versions"]
    report = slot_report(str(trace), 0, 0)
    assert "token_logprobs" not in report["response"]
    assert "score:" not in format_slot_report(report)
