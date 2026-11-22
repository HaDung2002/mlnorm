"""
Regression tests for L04 of the LLM token-normalization audit: empty cores and
legitimate deletions could not be represented.

The numbered-list protocol sent every slot to the model, including the empty
core ``strip_punct`` leaves of a punctuation token (``["ok", "."]`` went out as
``2. ``), and read "no text" as "no answer". A missing slot, an empty answer
and a deletion were one state; a response that skipped a slot and renumbered
the rest shifted every later answer into the wrong slot.

These tests go through ``Normalizer.normalize_tokens()`` with a fake provider
and look at both ends: what was asked of the model, and what the caller gets.
No real API call is made.

Section G covers L05: a duplicated, missing or foreign address must reject the
whole response in every request shape, not be overwritten, dropped or padded.
"""

from __future__ import annotations

import json

import pytest

from mlnorm.backend import (
    DELETION_SOURCE,
    Backend,
    BackendCapabilities,
    BackendContractError,
    Candidate,
    PredictOptions,
    SlotSource,
    TokenPrediction,
    _REGISTRY,
)
from mlnorm.backends.llm import LlmBackend
from mlnorm.backends.llm.cache import LlmCache, _make_cache_key
from mlnorm.backends.llm.parsing import TokenSlotProtocolError
from mlnorm.backends.llm.prompts import TOKEN_PROTOCOL, _format_token_slot_request
from mlnorm.backends.llm.providers import CompletionStatus, LlmProvider, LlmResponse
from mlnorm.models import Token, TokenKind
from mlnorm.normalizer import Normalizer
from mlnorm.runners import normalize_tokens_file


# ---------------------------------------------------------------------------
# Fakes and helpers
# ---------------------------------------------------------------------------

_ENDPOINT = "http://localhost:9999/v1"

# Token mode budgets every request against the model's limits, which have no
# default. These are generous enough for every fixture in this file.
_LIMITS = {"context_window_tokens": 32768, "max_output_tokens": 8192}


def _done(text):
    """A response whose generation the provider confirmed complete."""
    return LlmResponse(text=text, completion=CompletionStatus.COMPLETE,
                       finish_reason="stop")

LEXICON = {
    "u": "you", "r": "are", "wanna": "want to", "gdbye": "goodbye",
    "yr": "year", "pre": "preorder",
}


class EchoProvider(LlmProvider):
    """
    Answers every target of the request it receives: from LEXICON, else by
    echoing ``src``; ``None`` (JSON null) for sources listed in *delete*.

    Items come back in reverse order, so nothing may depend on response order.
    """

    def __init__(self, lexicon=None, delete=()):
        self.lexicon = LEXICON if lexicon is None else lexicon
        self.delete = set(delete)
        self.requests: list[dict] = []
        self.systems: list[str] = []

    def complete(self, system, user, *, temperature=0.0, seed=None,
                 max_tokens=256, logprobs=False, timeout=None):
        request = json.loads(user)
        self.requests.append(request)
        self.systems.append(system)
        items = []
        for sent in request["sentences"]:
            for target in sent["targets"]:
                src = target["src"]
                out = None if src in self.delete else self.lexicon.get(src, src)
                items.append({"sid": sent["sid"], "id": target["id"],
                              "src": src, "out": out})
        return _done(json.dumps({"items": items[::-1]}, ensure_ascii=False))


class ScriptedProvider(LlmProvider):
    """
    Returns the given response texts in order, the last one again once they
    run out — so a recovery retry (L09) meets the same answer; records each
    request.
    """

    def __init__(self, *texts):
        self.texts = list(texts)
        self.requests: list[dict] = []

    def complete(self, system, user, *, temperature=0.0, seed=None,
                 max_tokens=256, logprobs=False, timeout=None):
        self.requests.append(json.loads(user))
        return _done(self.texts.pop(0) if len(self.texts) > 1 else self.texts[0])


def _nz(provider, **cfg):
    config = {"provider": "local", "model": "Qwen2.5-72B-Instruct", "cache": "none", "on_reject": "copy", "endpoint": _ENDPOINT,
              **_LIMITS}
    config.update(cfg)
    nz = Normalizer(lang="en", backend="llm", backend_config=config)
    nz._ensure_backend()._provider = provider
    return nz


def _items(*items):
    """A response: one ``(sid, id, src, out)`` tuple per item."""
    return json.dumps({"items": [
        {"sid": sid, "id": slot, "src": src, "out": out}
        for sid, slot, src, out in items
    ]}, ensure_ascii=False)


def _targets(provider):
    """Every target sent, as ``(sid, id, src)``, over all requests."""
    return [
        (sent["sid"], t["id"], t["src"])
        for request in provider.requests
        for sent in request["sentences"]
        for t in sent["targets"]
    ]


def _entries(alignment, si):
    return {e["raw_idx"]: e for e in alignment[si]["tokens"]}


# ---------------------------------------------------------------------------
# A. Passthrough: nothing to normalize means nothing is asked
# ---------------------------------------------------------------------------

class TestPassthroughSlots:
    @pytest.mark.parametrize("strip", [False, True])
    def test_ok_period_keeps_period_and_never_targets_it(self, strip):
        fake = EchoProvider()
        out, _ = _nz(fake).normalize_tokens([["ok", "."]], strip_punct=strip)
        assert out == [["ok", "."]]
        assert _targets(fake) == [(0, 0, "ok")]
        # The "." is still there to read, as the raw token — not as "".
        assert fake.requests[0]["sentences"][0]["context"] == [[0, "ok"], [1, "."]]

    @pytest.mark.parametrize("strip", [False, True])
    @pytest.mark.parametrize("sentence, targets", [
        (["", "ok"], [(0, 1, "ok")]),                              # empty RAW
        (["...", "!!", "u"], [(0, 2, "u")]),                       # leading run
        (["u", ",", ";", "wanna"], [(0, 0, "u"), (0, 3, "wanna")]),  # middle run
        (["u", "?!", "..."], [(0, 0, "u")]),                       # trailing run
        (["$", "%", "→", "u"], [(0, 3, "u")]),                     # symbols
        (["😀", "👎🏻👎🏻", "❤️", "u"], [(0, 3, "u")]),                 # emoji
    ])
    def test_punctuation_symbols_emoji_and_empty_slots(self, strip, sentence, targets):
        fake = EchoProvider()
        out, _ = _nz(fake).normalize_tokens([sentence], strip_punct=strip)
        assert _targets(fake) == targets
        expected = [LEXICON.get(t, t) for t in sentence]
        assert out == [expected]

    @pytest.mark.parametrize("strip", [False, True])
    def test_sentence_of_passthrough_slots_makes_no_request(self, strip):
        fake = EchoProvider()
        out, alignment = _nz(fake).normalize_tokens(
            [[".", "!", "", "😀", "--"]], strip_punct=strip,
        )
        assert out == [[".", "!", "", "😀", "--"]]
        assert fake.requests == []
        assert {e["candidate_source"] for e in alignment[0]["tokens"]} == {"passthrough"}

    def test_mixed_batch_sends_only_sentences_with_targets(self):
        sentences = [[".", "!"], ["u", "..."], ["?"], ["gdbye", "!"]]
        fake = EchoProvider()
        out, _ = _nz(fake, batch_sentences=16).normalize_tokens(
            sentences, strip_punct=True, sentence_ids=[40, 41, 42, 43],
        )
        assert out == [[".", "!"], ["you", "..."], ["?"], ["goodbye", "!"]]
        assert len(fake.requests) == 1
        assert [s["sid"] for s in fake.requests[0]["sentences"]] == [41, 43]
        assert _targets(fake) == [(41, 0, "u"), (43, 0, "gdbye")]

    def test_mixed_batch_one_sentence_per_request(self):
        sentences = [[".", "!"], ["u", "..."], ["?"], ["gdbye", "!"]]
        fake = EchoProvider()
        out, _ = _nz(fake, batch_sentences=1).normalize_tokens(sentences)
        assert out == [[".", "!"], ["you", "..."], ["?"], ["goodbye", "!"]]
        assert len(fake.requests) == 2           # passthrough-only ones skipped
        assert _targets(fake) == [(1, 0, "u"), (3, 0, "gdbye")]

    def test_passthrough_is_a_result_not_a_fallback(self):
        fake = EchoProvider()
        _, alignment = _nz(fake).normalize_tokens([["u", "."]], strip_punct=True)
        entries = _entries(alignment, 0)
        assert entries[0]["candidate_source"] == "llm"
        assert entries[1]["candidate_source"] == "passthrough"
        assert entries[1]["raw"] == "." and entries[1]["norm"] == "."
        assert entries[1]["core"] == "" and entries[1]["changed"] is False


# ---------------------------------------------------------------------------
# B. Mapping by original address, never by position
# ---------------------------------------------------------------------------

class TestSlotAddressing:
    def test_ids_after_a_skipped_slot_do_not_shift(self):
        fake = EchoProvider()
        out, _ = _nz(fake).normalize_tokens([["u", ".", "wanna"]])
        assert _targets(fake) == [(0, 0, "u"), (0, 2, "wanna")]
        # The expansion stays in its own slot; the sentence keeps 3 slots.
        assert out == [["you", ".", "want to"]]

    def test_renumbered_response_is_rejected_not_shifted(self):
        # What the numbered protocol invited: skip the "." and renumber.
        fake = ScriptedProvider(_items(
            (0, 0, "u", "you"), (0, 1, "wanna", "want to"),
        ))
        with pytest.raises(TokenSlotProtocolError, match="not a target"):
            _nz(fake).normalize_tokens([["u", ".", "wanna"]])

    def test_repeated_sources_and_shuffled_items_map_by_address(self):
        # Distinct outputs per address prove the mapping uses (sid, id), not
        # src or item order.
        response = _items(
            (1, 1, "ok", "okay"), (0, 2, "r", "are"), (1, 0, "u", "YOU"),
            (0, 0, "u", "you"), (0, 1, "u", "You"),
        )
        fake = ScriptedProvider(response)
        out, _ = _nz(fake, batch_sentences=8).normalize_tokens(
            [["u", "u", "r"], ["u", "ok"]],
        )
        assert out == [["you", "You", "are"], ["YOU", "okay"]]
        assert len(fake.requests) == 1

    def test_split_and_strip_keep_original_slot_ids(self):
        fake = EchoProvider()
        out, alignment = _nz(fake, batch_sentences=8).normalize_tokens(
            [["u", "ok.", "wanna", "go!"]], strip_punct=True,
            split_sentences=True, sentence_ids=[7],
        )
        assert out == [["you", "ok.", "want to", "go!"]]
        sents = fake.requests[0]["sentences"]
        # Two sub-sentences, one sentence id, original slot ids.
        assert [s["sid"] for s in sents] == [7, 7]
        assert sents[0]["context"] == [[0, "u"], [1, "ok."]]
        assert sents[1]["context"] == [[2, "wanna"], [3, "go!"]]
        assert _targets(fake) == [
            (7, 0, "u"), (7, 1, "ok"), (7, 2, "wanna"), (7, 3, "go"),
        ]
        assert alignment[0]["sentence_idx"] == 0
        assert alignment[0]["sentence_id"] == 7
        entries = _entries(alignment, 0)
        assert [entries[i]["raw"] for i in range(4)] == ["u", "ok.", "wanna", "go!"]
        assert [entries[i]["norm"] for i in range(4)] == out[0]
        assert entries[3]["core"] == "go"

    def test_split_with_passthrough_slots_and_no_alignment(self):
        sentences = [["u", ".", "wanna", "!"], ["gdbye", "?"]]
        fake = EchoProvider()
        nz = _nz(fake, batch_sentences=8)
        out, alignment = nz.normalize_tokens(
            sentences, strip_punct=True, split_sentences=True,
            sentence_ids=[11, 12],
        )
        assert out == [["you", ".", "want to", "!"], ["goodbye", "?"]]
        assert _targets(fake) == [(11, 0, "u"), (11, 2, "wanna"), (12, 0, "gdbye")]
        entries = _entries(alignment, 0)
        assert entries[1]["candidate_source"] == "passthrough"
        assert entries[3]["candidate_source"] == "passthrough"
        assert (entries[3]["raw"], entries[3]["norm"]) == ("!", "!")

        fake2 = EchoProvider()
        out2, alignment2 = _nz(fake2, batch_sentences=8).normalize_tokens(
            sentences, strip_punct=True, split_sentences=True,
            sentence_ids=[11, 12], build_alignment=False,
        )
        assert out2 == out and alignment2 == []
        assert fake2.requests == fake.requests

    def test_sequential_and_batched_send_the_same_contract(self):
        sentences = [["u", "."], ["wanna", "go"], ["!"]]
        one, many = EchoProvider(), EchoProvider()
        out1, _ = _nz(one, batch_sentences=1).normalize_tokens(sentences)
        out2, _ = _nz(many, batch_sentences=16).normalize_tokens(sentences)
        assert out1 == out2 == [["you", "."], ["want to", "go"], ["!"]]
        assert len(one.requests) == 2 and len(many.requests) == 1
        assert [s for r in one.requests for s in r["sentences"]] \
            == many.requests[0]["sentences"]
        assert one.systems[0] == many.systems[0]

    def test_concurrent_requests_map_back_to_their_sentences(self):
        sentences = [["u"], ["."], ["wanna"], ["r", "!"], ["gdbye"]]
        fake = EchoProvider()
        out, _ = _nz(fake, batch_sentences=1, concurrency=3).normalize_tokens(
            sentences, sentence_ids=[5, 6, 7, 8, 9],
        )
        assert out == [["you"], ["."], ["want to"], ["are", "!"], ["goodbye"]]
        assert len(fake.requests) == 4

    def test_passthrough_slot_cannot_receive_a_neighbours_word(self):
        # D03's shape: "-" skipped, "year" answered at the "-" slot's number.
        fake = ScriptedProvider(_items((0, 0, "yr", "year")))
        with pytest.raises(TokenSlotProtocolError):
            _nz(fake).normalize_tokens([["-", "yr"]], strip_punct=True)

        fake = ScriptedProvider(_items((0, 1, "yr", "year")), )
        out, _ = _nz(fake).normalize_tokens([["-", "yr"]], strip_punct=True)
        assert out == [["-", "year"]]

    def test_values_that_start_with_punctuation_survive(self):
        # Overlap with L03: the numbered-list regex ate leading "-" / "...".
        sentence = ["-word", "...word", "-5", ":)", ")", "-"]
        fake = EchoProvider()
        out, _ = _nz(fake).normalize_tokens([sentence])
        assert out == [sentence]
        # "-5" is a protected signed number by default (L06): not sent.
        assert _targets(fake) == [(0, 0, "-word"), (0, 1, "...word")]
        # Sent as a target when protection is off, it still survives intact.
        fake = EchoProvider()
        out, _ = _nz(fake, enforce_passthrough=False).normalize_tokens([sentence])
        assert out == [sentence]
        assert _targets(fake) == [(0, 0, "-word"), (0, 1, "...word"), (0, 2, "-5")]

    def test_runner_puts_corpus_sentence_idx_on_the_wire(self, tmp_path):
        src = tmp_path / "in.tokens.jsonl"
        records = [
            {"sentence_idx": 100, "tokens": ["u", ",", "wanna"], "label": "x"},
            {"sentence_idx": 205, "tokens": ["...", "!"]},
            {"sentence_idx": 206, "tokens": ["gdbye", "."]},
        ]
        src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                               for r in records), encoding="utf-8")
        dst = tmp_path / "out.tokens.jsonl"
        fake = EchoProvider()
        normalize_tokens_file(_nz(fake, batch_sentences=8), str(src), str(dst),
                              lang="en", strip_punct=True)
        assert _targets(fake) == [(100, 0, "u"), (100, 2, "wanna"), (206, 0, "gdbye")]
        got = [json.loads(l) for l in dst.read_text(encoding="utf-8").splitlines()]
        assert [r["sentence_idx"] for r in got] == [100, 205, 206]
        assert [r["tokens"] for r in got] == [
            ["you", ",", "want to"], ["...", "!"], ["goodbye", "."],
        ]
        assert got[0]["label"] == "x"

    @pytest.mark.parametrize("ids, match", [
        ([1], "2 sentence"),
        ([3, 3], "unique"),
        ([True, 2], "ints"),
    ])
    def test_sentence_ids_are_validated(self, ids, match):
        with pytest.raises(ValueError, match=match):
            _nz(EchoProvider()).normalize_tokens([["u"], ["r"]], sentence_ids=ids)


# ---------------------------------------------------------------------------
# C. Presence is not value: invalid responses are rejected, never padded
# ---------------------------------------------------------------------------

# Targets for ["u", ".", "wanna"] are (0, 0, "u") and (0, 2, "wanna").
_GOOD = {"sid": 0, "id": 0, "src": "u", "out": "you"}
_TAIL = {"sid": 0, "id": 2, "src": "wanna", "out": "want to"}


def _raw(*items, **top):
    return json.dumps({"items": list(items), **top})


class TestResponseValidation:
    @pytest.mark.parametrize("response, match", [
        (_raw(_GOOD), "not answered"),                                    # missing id
        (_raw(_GOOD, _GOOD, _TAIL), "more than once"),                    # duplicate id
        (_raw(_GOOD, _TAIL, {**_TAIL, "id": 3}), "not a target"),         # extra id
        (_raw(_GOOD, _TAIL, {"sid": 0, "id": 1, "src": ".", "out": "."}),
         "not a target"),                                                 # read-only slot
        (_raw(_GOOD, {**_TAIL, "sid": 1}), "not a target"),               # wrong sentence
        (_raw(_GOOD, {**_TAIL, "src": "wana"}), "echoes src"),            # src mismatch
        (_raw(_GOOD, {**_TAIL, "src": "wanna "}), "echoes src"),          # src not trimmed
        (_raw(_GOOD, {"sid": 0, "id": 2, "src": "wanna"}), "missing"),    # no "out" field
        (_raw(_GOOD, {**_TAIL, "note": "x"}), "unexpected"),              # extra field
        (_raw(_GOOD, {**_TAIL, "out": ""}), "blank"),                     # "" is not deletion
        (_raw(_GOOD, {**_TAIL, "out": "   "}), "blank"),
        (_raw(_GOOD, {**_TAIL, "out": 5}), "type int"),
        (_raw(_GOOD, {**_TAIL, "id": "2"}), "non-integer"),
        (_raw(_GOOD, {**_TAIL, "id": True}), "non-integer"),
        (_raw(_GOOD, _TAIL, protocol="x"), "only an 'items'"),
        (json.dumps([_GOOD, _TAIL]), "only an 'items'"),
        (_raw(_GOOD, _TAIL) + "\nDone!", "not a single JSON object"),
        ("1. you\n2. .\n3. want to", "not a single JSON object"),       # no fallback
        ("", "not a single JSON object"),
        ("\n", "not a single JSON object"),
        ('{"items": [{"sid": 0, "id": 0, "id": 2, "src": "u", "out": "you"}]}',
         "repeats the key"),
    ])
    def test_invalid_response_is_rejected_under_strict(self, response, match):
        fake = ScriptedProvider(response)
        with pytest.raises(BackendContractError, match=match):
            _nz(fake).normalize_tokens([["u", ".", "wanna"]])
        # The first answer and one recovery retry (recovery_retries=1), both
        # rejected; a lone sentence is never split. Nothing else is asked.
        assert len(fake.requests) == 2
        with pytest.raises(BackendContractError, match=match):
            _nz(ScriptedProvider(response), recovery_retries=0).normalize_tokens(
                [["u", ".", "wanna"]])

    def test_reordered_and_fenced_response_is_accepted(self):
        fake = ScriptedProvider("```json\n" + _raw(_TAIL, _GOOD) + "\n```")
        out, _ = _nz(fake).normalize_tokens([["u", ".", "wanna"]])
        assert out == [["you", ".", "want to"]]

    def test_non_strict_invalid_response_is_a_marked_fallback(self):
        fake = ScriptedProvider(_raw(_GOOD))        # slot 2 unanswered
        out, alignment = _nz(fake).normalize_tokens(
            [["u", ".", "wanna"]], strict=False,
        )
        # Nothing from a rejected response is used — not even its valid item.
        assert out == [["u", ".", "wanna"]]
        sources = [e["candidate_source"] for e in alignment[0]["tokens"]]
        assert sources == ["fallback", "passthrough", "fallback"]

    def test_model_copy_is_distinct_from_passthrough_and_fallback(self):
        fake = ScriptedProvider(_items((0, 0, "ok", "ok"), (0, 2, "u", "you")))
        _, alignment = _nz(fake).normalize_tokens([["ok", ".", "u"]])
        sources = [e["candidate_source"] for e in alignment[0]["tokens"]]
        assert sources == ["copy", "passthrough", "llm"]


# ---------------------------------------------------------------------------
# D. Deletion: off by default, explicit when on, and it removes the slot
# ---------------------------------------------------------------------------

class TestDeletionPolicy:
    def test_deletion_is_off_by_default(self):
        assert LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", endpoint=_ENDPOINT).cfg.allow_deletion is False

    def test_prompt_states_the_policy(self):
        off, on = EchoProvider(), EchoProvider()
        _nz(off).normalize_tokens([["u"]])
        _nz(on, allow_deletion=True).normalize_tokens([["u"]])
        assert "never delete a slot" in off.systems[0]
        assert "null" in on.systems[0] and "never delete" not in on.systems[0]

    @pytest.mark.parametrize("value", ["yes", 1, "false"])
    def test_policy_must_be_a_boolean(self, value):
        with pytest.raises(ValueError, match="allow_deletion"):
            LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", endpoint=_ENDPOINT, allow_deletion=value)

    @pytest.mark.parametrize("strict", [True, False])
    def test_deletion_when_disabled_is_rejected(self, strict):
        fake = ScriptedProvider(_items((0, 0, "pre", "preorder"), (0, 1, "order", None)))
        if strict:
            with pytest.raises(TokenSlotProtocolError, match="deletion is disabled"):
                _nz(fake).normalize_tokens([["pre", "order"]])
        else:
            out, alignment = _nz(fake).normalize_tokens([["pre", "order"]], strict=False)
            assert out == [["pre", "order"]]
            assert {e["candidate_source"] for e in alignment[0]["tokens"]} == {"fallback"}

    def test_deletion_when_enabled_empties_the_right_slot(self):
        fake = EchoProvider(delete={"order"})
        out, alignment = _nz(fake, allow_deletion=True).normalize_tokens(
            [["u", ".", "pre", "order", "wanna"]],
        )
        assert out == [["you", ".", "preorder", "", "want to"]]
        entry = _entries(alignment, 0)[3]
        assert entry["candidate_source"] == DELETION_SOURCE
        assert (entry["raw"], entry["norm"], entry["changed"]) == ("order", "", True)

    @pytest.mark.parametrize("split", [False, True])
    def test_deletion_with_strip_removes_the_punctuation_too(self, split):
        # With split on, "(order)." also ends the first sub-sentence.
        fake = EchoProvider(delete={"order"})
        out, alignment = _nz(fake, allow_deletion=True).normalize_tokens(
            [["pre", "(order).", "u", "!"]], strip_punct=True,
            split_sentences=split,
        )
        assert out == [["preorder", "", "you", "!"]]
        entry = _entries(alignment, 0)[1]
        assert (entry["raw"], entry["core"], entry["norm"]) == ("(order).", "order", "")
        assert entry["candidate_source"] == DELETION_SOURCE

    def test_passthrough_slots_are_never_deletion_targets(self):
        fake = EchoProvider(delete={"", ".", "!"})
        out, _ = _nz(fake, allow_deletion=True).normalize_tokens(
            [["ok", ".", "!"]], strip_punct=True,
        )
        assert out == [["ok", ".", "!"]]
        assert _targets(fake) == [(0, 0, "ok")]

    @pytest.mark.parametrize("allow", [False, True])
    def test_string_null_and_literal_quotes_are_strings(self, allow):
        fake = ScriptedProvider(_items((0, 0, "u", "null"), (0, 1, "r", '""')))
        out, alignment = _nz(fake, allow_deletion=allow).normalize_tokens(
            [["u", "r,"]], strip_punct=True,
        )
        assert out == [["null", '"",']]
        assert all(e["candidate_source"] == "llm" for e in alignment[0]["tokens"])

    def test_missing_out_is_not_a_deletion_even_when_enabled(self):
        fake = ScriptedProvider(json.dumps(
            {"items": [{"sid": 0, "id": 0, "src": "u"}]}))
        with pytest.raises(TokenSlotProtocolError, match="missing"):
            _nz(fake, allow_deletion=True).normalize_tokens([["u"]])

    def test_abstention_reverting_a_deletion_is_labelled(self):
        # Shared abstention is a declared policy: it may revert a deletion,
        # and the alignment says so. It needs real scores (L07): a provider
        # reporting logprobs, here a low mean logprob.
        class Scored(EchoProvider):
            supports_logprobs = True

            def complete(self, system, user, **kwargs):
                response = super().complete(system, user, **kwargs)
                response.logprob = -5.0
                return response
        fake = Scored(delete={"order"})
        nz = _nz(fake, allow_deletion=True, scoring="logprobs")
        nz.abstain_below = 0.9
        out, alignment = nz.normalize_tokens([["order,"]], strip_punct=True)
        assert out == [["order,"]]
        entry = _entries(alignment, 0)[0]
        assert entry["abstained"] is True and entry["candidate_source"] == "abstention"


# ---------------------------------------------------------------------------
# E. Protocol identity in the cache
# ---------------------------------------------------------------------------

class TestProtocolCacheIdentity:
    def test_entry_without_the_protocol_identity_is_not_replayed(self, tmp_path):
        # Capture the exact request token mode sends.
        probe = EchoProvider()
        _nz(probe).normalize_tokens([["u", "."]])
        system = probe.systems[0]
        user = _format_token_slot_request(probe.requests[0]["sentences"])
        cfg = LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", endpoint=_ENDPOINT, **_LIMITS).cfg

        # The request format (prompt version + response format) the backend
        # keys this request under.
        request_format = LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", endpoint=_ENDPOINT, **_LIMITS)._response_format(1)[1]

        def scenario(name, protocol, completion=False):
            # Its own database: a miss stores the fresh answer, which must
            # not be what the next scenario finds.
            path = str(tmp_path / f"{name}.sqlite")
            cache = LlmCache(path)
            cache.put(cfg.provider, cfg.model, system, user, cfg.temperature,
                      cfg.seed, cfg.max_tokens,
                      _done(_items((0, 0, "u", "CACHED"))),
                      endpoint=_ENDPOINT, logprobs=False, protocol=protocol,
                      completion=completion,
                      request_format=request_format if completion else None)
            cache.close()
            fake = EchoProvider()
            nz = _nz(fake, cache="sqlite", cache_path=path)
            out, _ = nz.normalize_tokens([["u", "."]])
            nz._ensure_backend().unload("en")
            return out, len(fake.requests)

        # Same request, stored without a protocol (as the numbered protocol
        # stored everything): a miss, answered by the provider.
        assert scenario("legacy", None) == ([["you", "."]], 1)
        # Stored under the protocol but without completion metadata, as
        # token mode stored it before L08: also a miss (see test_llm_budget).
        assert scenario("pre_l08", TOKEN_PROTOCOL) == ([["you", "."]], 1)
        # Stored under the protocol and the completion cache contract it is a
        # hit — so the misses above were the identity, not another request.
        assert scenario("gated", TOKEN_PROTOCOL, completion=True) \
            == ([["CACHED", "."]], 0)

    def test_protocol_changes_the_key_and_only_when_set(self):
        args = ("local", "m", "sys", "user", 0.0, 0, 256)
        plain = _make_cache_key(*args)
        assert _make_cache_key(*args, protocol=None) == plain
        assert _make_cache_key(*args, protocol=TOKEN_PROTOCOL) != plain

    def test_string_mode_key_is_unchanged(self):
        import hashlib
        args = ("local", "m", "sys", "user", 0.0, 0, 256, "http://x", True)
        legacy = hashlib.sha256(json.dumps({
            "provider": "local", "model": "m", "system": "sys", "user": "user",
            "temperature": 0.0, "seed": 0, "max_tokens": 256,
            "endpoint": "http://x", "logprobs": True,
        }, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        assert _make_cache_key(*args) == legacy


# ---------------------------------------------------------------------------
# F. Shared code: other backends keep their semantics
# ---------------------------------------------------------------------------

class _EmptyCoreBackend(Backend):
    """Returns "" for every token, the way UFAL/MFR express a deletion."""

    name = "l04_empty"
    capabilities = BackendCapabilities(
        granularity="token", provides_scores=True, provides_candidates=False,
        uses_sentence_context=False, requires_network=False, deterministic=True,
    )
    seen_options: list = []

    def __init__(self, **kwargs):
        pass

    def predict(self, sentences, lang, options, context=None):
        type(self).seen_options.append(options)
        return [[TokenPrediction(i, [Candidate("", 1.0, "model")], self.name)
                 for i in range(len(sent))] for sent in sentences]


class _CopyUBackend(Backend):
    """Resolves "u" with high confidence and copies everything else."""

    name = "l04_fixed"
    capabilities = BackendCapabilities(
        granularity="token", provides_scores=True, provides_candidates=False,
        uses_sentence_context=False, requires_network=False, deterministic=True,
    )

    def __init__(self, **kwargs):
        pass

    def predict(self, sentences, lang, options, context=None):
        return [[
            TokenPrediction(i, [Candidate("you", 0.99, "fixed")
                                if t.text == "u" else Candidate(t.text, 0.1, "copy")],
                            self.name)
            for i, t in enumerate(sent)
        ] for sent in sentences]


_REGISTRY["l04_empty"] = _EmptyCoreBackend
_REGISTRY["l04_fixed"] = _CopyUBackend


class TestOtherBackendsUnchanged:
    def test_empty_output_elsewhere_keeps_its_old_meaning(self):
        # No global "empty means copy" or "empty means delete the slot": a
        # non-LLM backend's "" still gets its stripped punctuation back.
        nz = Normalizer(lang="en", backend="l04_empty")
        out, _ = nz.normalize_tokens([["u,", "(x)", "ok"]], strip_punct=True)
        assert out == [[",", "()", ""]]

    def test_mfr_empty_mapping_keeps_punctuation(self, tmp_path):
        from mlnorm.dictionary import NormDict

        nd = NormDict("en")
        nd.add_entry("u", "you", source="test")
        nd.add_entry("gone", "", source="test")
        d = tmp_path / "dicts"
        d.mkdir()
        nd.save(str(d / "en.normdict.json"))
        nz = Normalizer(lang="en", backend="mfr",
                        backend_config={"normdict_dir": str(d)})
        out, _ = nz.normalize_tokens([["u", "gone,", "."]], strip_punct=True,
                                     sentence_ids=[9])
        assert out == [["you", ",", "."]]

    def test_slot_sources_follow_the_sentences_backends_see(self):
        _EmptyCoreBackend.seen_options.clear()
        nz = Normalizer(lang="en", backend="l04_empty")
        nz.normalize_tokens([["a", "b."], ["c"]], split_sentences=True,
                            sentence_ids=[4, 8])
        (options,) = _EmptyCoreBackend.seen_options
        assert options.slot_sources == (
            SlotSource(4, (0, 1), ("a", "b.")),
            SlotSource(8, (0,), ("c",)),
        )

    def test_cascade_hands_the_llm_the_addresses_of_its_subset(self):
        fake = EchoProvider()
        nz = Normalizer(lang="en", backend="cascade", backend_config={"stages": [
            ("l04_fixed", {"min_confidence": 0.9}),
            ("llm", {"provider": "local", "model": "Qwen2.5-72B-Instruct", "mode": "token", "cache": "none", "on_reject": "copy",
                     "endpoint": _ENDPOINT, **_LIMITS}),
        ]})
        cascade = nz._ensure_backend()
        cascade._ensure_stages()[1][0]._provider = fake
        # Sentence 20 is settled by the first stage; the LLM sees 21 and 22.
        out, _ = nz.normalize_tokens(
            [["u"], ["u", "wanna", "."], ["gdbye"]], sentence_ids=[20, 21, 22],
        )
        assert out == [["you"], ["you", "want to", "."], ["goodbye"]]
        assert [s["sid"] for s in fake.requests[0]["sentences"]] == [21, 22]
        # Every slot of an active sentence is still a target for the LLM
        # stage, including "u" that the cascade already froze.
        assert _targets(fake) == [(21, 0, "u"), (21, 1, "wanna"), (22, 0, "gdbye")]

    def test_for_sentences_slices_addresses(self):
        a, b, c = (SlotSource(i, (0,), ("x",)) for i in range(3))
        options = PredictOptions(slot_sources=(a, b, c))
        assert options.for_sentences([2, 0]).slot_sources == (c, a)
        assert PredictOptions().for_sentences([1]).slot_sources is None

    def test_llm_refuses_addresses_that_do_not_match_the_call(self):
        backend = LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", endpoint=_ENDPOINT, cache="none", mode="token")
        backend._provider = EchoProvider()
        sent = [Token("u", 0, 1, TokenKind.WORD, False)]
        bad = PredictOptions(slot_sources=(SlotSource(0, (0,), ("u",)),) * 2)
        with pytest.raises(BackendContractError, match="slot source"):
            backend.predict([sent], "en", bad)
        dup = PredictOptions(slot_sources=(SlotSource(3, (0,), ("u",)),) * 2)
        with pytest.raises(BackendContractError, match="occurs twice"):
            backend.predict([sent, sent], "en", dup)


# ---------------------------------------------------------------------------
# G. L05 — coverage is checked by address, whatever the request shape
# ---------------------------------------------------------------------------
#
# The numbered batched parser wrote answers straight into per-sentence lists:
# a repeated token or header overwrote the earlier answer, an extra index was
# dropped, and the checker saw only the final, correctly shaped lists. These
# tests corrupt one request of a multi-sentence run in each of those ways and
# more, under every request shape, and require a rejection.

# Non-contiguous corpus ids; targets are
#   (10,0,"u") (10,2,"wanna") | (12,0,"u") (12,1,"r") | (15,0,"gdbye")
# with passthrough slots (10,1,".") and (12,2,"!").
_CORPUS = [["u", ".", "wanna"], ["u", "r", "!"], ["gdbye"]]
_IDS = [10, 12, 15]
_NORMALIZED = [["you", ".", "want to"], ["you", "are", "!"], ["goodbye"]]

# (batch_sentences, concurrency): one sentence per request; a request mixing
# two sentences followed by another; everything in one request; concurrent.
_SHAPES = [(1, 1), (2, 1), (8, 1), (1, 3)]
_SHAPE_IDS = ["one-per-request", "two-per-request", "one-request", "concurrent"]


class MutatingProvider(EchoProvider):
    """
    Answers like EchoProvider, then passes the items of every request that
    contains sentence *only_sid* through *mutate(items, request)*. *mutate*
    returns a new item list, or a raw response string.
    """

    def __init__(self, mutate, only_sid=None, **kwargs):
        super().__init__(**kwargs)
        self.mutate = mutate
        self.only_sid = only_sid

    def complete(self, system, user, **kwargs):
        response = super().complete(system, user, **kwargs)
        request = self.requests[-1]
        sids = {s["sid"] for s in request["sentences"]}
        if self.only_sid is not None and self.only_sid not in sids:
            return response
        mutated = self.mutate(json.loads(response.text)["items"], request)
        if not isinstance(mutated, str):
            mutated = json.dumps({"items": mutated}, ensure_ascii=False)
        return _done(mutated)


def _of(items, sid, slot=None):
    return [i for i in items if i["sid"] == sid and slot in (None, i["id"])]


def _dup_same_out(items, _):
    return items + [dict(_of(items, 12, 0)[0])]


def _dup_other_out(items, _):
    # The audit's case: a repeat that used to overwrite the first answer.
    return items + [{**_of(items, 12, 0)[0], "out": "BAD"}]


def _dup_far_apart(items, _):
    return [dict(_of(items, 12, 1)[0])] + items


def _repeated_group(items, _):
    return items + [dict(i) for i in _of(items, 12)]


def _missing_plus_dup(items, _):
    # Same number of items as targets: a count check would pass.
    first, second = _of(items, 12)
    return [i for i in items if i is not second] + [dict(first)]


def _sentence_missing(items, _):
    return [i for i in items if i["sid"] != 12]


def _extra_slot(items, _):
    return items + [{**_of(items, 12, 0)[0], "id": 7}]


def _unknown_sid(items, _):
    return items + [{**_of(items, 12, 0)[0], "sid": 11}]


def _target_of_another_request(items, _):
    # (15, 0) is a real target of this run; in a request without sentence 15
    # it is not a target of *this* request. Where 15 is in the same request,
    # the item is a duplicate instead.
    return items + [{"sid": 15, "id": 0, "src": "gdbye", "out": "goodbye"}]


def _passthrough_slot(items, _):
    return items + [{"sid": 12, "id": 2, "src": "!", "out": "!"}]


def _src_mismatch(items, _):
    return [{**i, "src": "R"} if (i["sid"], i["id"]) == (12, 1) else i
            for i in items]


def _duplicate_top_level_key(items, _):
    # json's default keeps the last value, which here is a valid list.
    return '{"items": [], "items": %s}' % json.dumps(items)


def _duplicate_item_key(items, _):
    # json's default keeps the last "out", which here is the valid one.
    rest = [json.dumps(i) for i in items if (i["sid"], i["id"]) != (12, 0)]
    bad = '{"sid": 12, "id": 0, "src": "u", "out": "BAD", "out": "you"}'
    return '{"items": [%s]}' % ", ".join(rest + [bad])


def _commentary_before_fence(items, _):
    return "Here you go:\n```json\n%s\n```" % json.dumps({"items": items})


_INVALID = [
    (_dup_same_out, "more than once"),
    (_dup_other_out, "more than once"),
    (_dup_far_apart, "more than once"),
    (_repeated_group, "more than once"),
    (_missing_plus_dup, "not answered"),
    (_sentence_missing, "not answered"),
    (_extra_slot, "not a target"),
    (_unknown_sid, "not a target"),
    (_target_of_another_request, "not a target|more than once"),
    (_passthrough_slot, "not a target"),
    (_src_mismatch, "echoes src"),
    (_duplicate_top_level_key, "repeats the key 'items'"),
    (_duplicate_item_key, "repeats the key 'out'"),
    (_commentary_before_fence, "not a single JSON object"),
]


class TestBatchedCoverage:
    @pytest.mark.parametrize("shape", _SHAPES, ids=_SHAPE_IDS)
    @pytest.mark.parametrize("mutate, match", _INVALID,
                             ids=[m.__name__.strip("_") for m, _ in _INVALID])
    def test_invalid_response_is_rejected_in_every_request_shape(
        self, mutate, match, shape,
    ):
        bs, workers = shape
        fake = MutatingProvider(mutate, only_sid=12)
        nz = _nz(fake, batch_sentences=bs, concurrency=workers)
        with pytest.raises(TokenSlotProtocolError, match=match):
            nz.normalize_tokens(_CORPUS, sentence_ids=_IDS)
        assert any(12 in {s["sid"] for s in r["sentences"]} for r in fake.requests)

    @pytest.mark.parametrize("shape", _SHAPES, ids=_SHAPE_IDS)
    def test_valid_response_in_any_order_is_accepted(self, shape):
        import random

        def shuffle(items, _):
            random.Random(len(items)).shuffle(items)
            return items

        bs, workers = shape
        fake = MutatingProvider(shuffle)
        out, _ = _nz(fake, batch_sentences=bs, concurrency=workers).normalize_tokens(
            _CORPUS, sentence_ids=_IDS,
        )
        assert out == _NORMALIZED
        assert sorted(_targets(fake)) == [
            (10, 0, "u"), (10, 2, "wanna"), (12, 0, "u"), (12, 1, "r"),
            (15, 0, "gdbye"),
        ]

    @pytest.mark.parametrize("bs", [1, 8])
    def test_explicit_deletion_counts_as_an_answer(self, bs):
        fake = EchoProvider(delete={"r"})
        out, alignment = _nz(fake, batch_sentences=bs, allow_deletion=True) \
            .normalize_tokens(_CORPUS, sentence_ids=_IDS)
        assert out == [["you", ".", "want to"], ["you", "", "!"], ["goodbye"]]
        assert _entries(alignment, 1)[1]["candidate_source"] == DELETION_SOURCE

    @pytest.mark.parametrize("bs", [1, 8])
    def test_fragments_sharing_a_sid_are_valid_but_stay_in_their_request(self, bs):
        sentence = [["u", "ok.", "wanna", "go!"]]
        out, _ = _nz(EchoProvider(), batch_sentences=bs).normalize_tokens(
            sentence, strip_punct=True, split_sentences=True, sentence_ids=[7],
        )
        assert out == [["you", "ok.", "want to", "go!"]]

        def answer_the_other_fragment(items, request):
            ids = {t["id"] for s in request["sentences"] for t in s["targets"]}
            if 2 in ids:
                return items
            return items + [{"sid": 7, "id": 2, "src": "wanna", "out": "want to"}]

        fake = MutatingProvider(answer_the_other_fragment)
        nz = _nz(fake, batch_sentences=bs)
        if bs == 1:
            # Fragment [0, 1] was asked alone: slot 2 is not its target.
            with pytest.raises(TokenSlotProtocolError, match="not a target"):
                nz.normalize_tokens(sentence, strip_punct=True,
                                    split_sentences=True, sentence_ids=[7])
        else:
            # Both fragments in one request: no extra item is added.
            assert nz.normalize_tokens(
                sentence, strip_punct=True, split_sentences=True,
                sentence_ids=[7],
            )[0] == [["you", "ok.", "want to", "go!"]]

    @pytest.mark.parametrize("bs, split, expected", [
        # Only the request holding sentence 12 is rejected — as a whole.
        (1, False, [["you", ".", "want to"], ["u", "r", "!"], ["goodbye"]]),
        (2, False, [["u", ".", "wanna"], ["u", "r", "!"], ["goodbye"]]),
        (8, False, [["u", ".", "wanna"], ["u", "r", "!"], ["gdbye"]]),
        # Recovery split (L09): the rejected request's sentences are asked
        # again one by one; 10 and 15 are answered by their own requests.
        (2, True, [["you", ".", "want to"], ["u", "r", "!"], ["goodbye"]]),
        (8, True, [["you", ".", "want to"], ["u", "r", "!"], ["goodbye"]]),
    ])
    def test_lenient_run_uses_nothing_from_a_rejected_request(
        self, bs, split, expected,
    ):
        fake = MutatingProvider(_dup_other_out, only_sid=12)
        out, alignment = _nz(fake, batch_sentences=bs,
                             recovery_split=split).normalize_tokens(
            _CORPUS, sentence_ids=_IDS, strict=False,
        )
        assert out == expected
        sources = [[e["candidate_source"] for e in record["tokens"]]
                   for record in alignment]
        assert sources[1] == ["fallback", "fallback", "passthrough"]
        if bs > 1 and not split:
            # Sentence 10's items were valid, but they came in the same
            # rejected response.
            assert sources[0] == ["fallback", "passthrough", "fallback"]
        if split:
            # Every answer used came from a request without sentence 12.
            accepted = [r for r in fake.requests
                        if [s["sid"] for s in r["sentences"]] in ([10], [15])]
            assert accepted and sources[0] == ["llm", "passthrough", "llm"]

    @pytest.mark.parametrize("old_output", [False, True])
    def test_runner_publishes_nothing_when_a_later_batch_is_invalid(
        self, tmp_path, old_output,
    ):
        from mlnorm.runners import FileReport

        src = tmp_path / "in.tokens.jsonl"
        src.write_text("".join(
            json.dumps({"sentence_idx": i, "tokens": t}, ensure_ascii=False) + "\n"
            for i, t in zip(_IDS, _CORPUS)
        ), encoding="utf-8")
        dst = tmp_path / "out.tokens.jsonl"
        if old_output:
            dst.write_text("old run\n", encoding="utf-8")
        # Runner batches of one record: 10 and 12 are normalized and written
        # to the temporary file before 15's response is rejected.
        fake = MutatingProvider(
            lambda items, _: items + [dict(items[0])], only_sid=15,
        )
        report = FileReport(str(src), str(dst))
        with pytest.raises(TokenSlotProtocolError, match="more than once"):
            normalize_tokens_file(_nz(fake), str(src), str(dst), lang="en",
                                  batch_sentences=1, report=report)
        # 15 is asked twice: the first answer and one recovery retry.
        assert [s["sid"] for r in fake.requests for s in r["sentences"]] == _IDS + [15]
        assert report.status == "failed"
        # No temporary output left behind, whatever its naming scheme.
        assert not [p.name for p in tmp_path.iterdir()
                    if p.name.endswith(".tmp") or ".tmp-" in p.name]
        if old_output:
            assert dst.read_text(encoding="utf-8") == "old run\n"
        else:
            assert not dst.exists()
