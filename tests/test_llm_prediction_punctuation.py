"""
Regression tests for L03 of the LLM token-normalization audit: the regex
parser removed part of the output value.

The numbered-list parser matched ``^(\\d+)[.:\\s)\\-]+\\s*(.*)``; its greedy
delimiter swallowed punctuation that belonged to the prediction
(``1. -word`` -> ``word``, ``1. -5`` -> ``5``) and turned punctuation-only
answers (``1. .``, ``1. )``) into missing slots. L04 replaced that parser with
the JSON slot protocol; these tests pin down that, in **token mode**, a
prediction's punctuation now survives parsing, prediction building, slot
reassembly, punctuation reattachment, the cache and the runner — and that a
numbered-list reply is rejected rather than rescued.

Everything goes through ``Normalizer.normalize_tokens()`` (or the runner)
with a fake provider that confirms a complete generation (L08), reports
ample model limits, answers in reverse order, and records its requests.
String mode is out of scope.
"""

from __future__ import annotations

import json
import unicodedata

import pytest

from mlnorm.backend import BackendContractError
from mlnorm.backends.llm.parsing import TokenSlotProtocolError
from mlnorm.backends.llm.providers import (
    CompletionStatus,
    LlmProvider,
    LlmResponse,
    ModelLimits,
)
from mlnorm.normalizer import Normalizer
from mlnorm.runners import normalize_tokens_file

_ENDPOINT = "http://localhost:9999/v1"

#: The L03 fixtures: predictions whose punctuation the old delimiter ate.
PUNCTUATED = ["-word", "...word", "-5", ".", ":", ")", "-", "...", ":)"]


class AnswerProvider(LlmProvider):
    """
    Answers every target with ``table[src]`` (``src`` itself when absent),
    in reverse order, confirmed complete; or returns *raw* verbatim.
    """

    def __init__(self, table=None, raw=None):
        self.table = table or {}
        self.raw = raw
        self.requests: list[dict] = []

    def model_limits(self):
        return ModelLimits(32768, 8192, "fake provider")

    def complete(self, system, user, **kwargs):
        request = json.loads(user)
        self.requests.append(request)
        if self.raw is not None:
            text = self.raw
        else:
            items = [
                {"sid": s["sid"], "id": t["id"], "src": t["src"],
                 "out": self.table.get(t["src"], t["src"])}
                for s in request["sentences"] for t in s["targets"]
            ]
            text = json.dumps({"items": items[::-1]}, ensure_ascii=False)
        return LlmResponse(text=text, completion=CompletionStatus.COMPLETE,
                           finish_reason="stop")


def _nz(provider, **cfg):
    # The fake provider also reports its limits; a provider that is not
    # huggingface must have them in the config (the smaller value wins).
    config = {"provider": "local", "model": "Qwen2.5-72B-Instruct", "cache": "none", "on_reject": "copy", "endpoint": _ENDPOINT,
              "context_window_tokens": 32768, "max_output_tokens": 8192}
    config.update(cfg)
    nz = Normalizer(lang="en", backend="llm", backend_config=config)
    nz._ensure_backend()._provider = provider
    return nz


def _targets(provider):
    return [(s["sid"], t["id"], t["src"])
            for r in provider.requests for s in r["sentences"] for t in s["targets"]]


def _entry(alignment, si, ti):
    return next(e for e in alignment[si]["tokens"] if e["raw_idx"] == ti)


# ---------------------------------------------------------------------------
# A. Punctuation in RAW is passthrough, never a target
# ---------------------------------------------------------------------------

_RAW_PUNCT = [".", ":", ")", "-", "...", ":)"]


class TestPunctuationInRaw:
    @pytest.mark.parametrize("strip", [True, False])
    def test_punctuation_only_sentence_makes_no_request(self, strip):
        fake = AnswerProvider()
        out, alignment = _nz(fake).normalize_tokens([_RAW_PUNCT], strip_punct=strip)
        assert out == [_RAW_PUNCT]
        assert fake.requests == []
        assert {e["candidate_source"] for e in alignment[0]["tokens"]} == {"passthrough"}

    @pytest.mark.parametrize("strip", [True, False])
    def test_mixed_batch_keeps_every_slot_in_place(self, strip):
        fake = AnswerProvider({"u": "you", "wanna": "want to"})
        corpus = [["u", ".", ":", "wanna", ")"], ["-", "...", ":)"], [":)", "u"]]
        out, _ = _nz(fake, batch_sentences=8).normalize_tokens(
            corpus, strip_punct=strip, sentence_ids=[4, 7, 9])
        assert out == [["you", ".", ":", "want to", ")"], ["-", "...", ":)"],
                       [":)", "you"]]
        assert _targets(fake) == [(4, 0, "u"), (4, 3, "wanna"), (9, 1, "u")]


# ---------------------------------------------------------------------------
# B. Punctuation that belongs to the model's prediction survives
# ---------------------------------------------------------------------------

class TestPunctuationInPrediction:
    @pytest.mark.parametrize("bs", [1, 8], ids=["one-per-request", "one-request"])
    @pytest.mark.parametrize("strip, raw", [(False, "wrd"), (True, "(wrd).")])
    @pytest.mark.parametrize("out", PUNCTUATED)
    def test_prediction_punctuation_is_kept(self, out, strip, raw, bs):
        # "wrd" is a lexical target whatever the policy; "u -> you" beside it
        # means copying everything cannot pass.
        fake = AnswerProvider({"wrd": out, "u": "you"})
        corpus = [[raw, "u"], ["u", "."]]
        got, alignment = _nz(fake, batch_sentences=bs).normalize_tokens(
            corpus, strip_punct=strip, sentence_ids=[10, 12])
        # Stripping reattaches the RAW prefix/suffix around the prediction.
        expected = f"({out})." if strip else out
        assert got == [[expected, "you"], ["you", "."]]
        assert len(fake.requests) == (2 if bs == 1 else 1)
        assert _targets(fake) == [(10, 0, "wrd"), (10, 1, "u"), (12, 0, "u")]
        entry = _entry(alignment, 0, 0)
        assert (entry["raw"], entry["norm"]) == (raw, expected)
        assert entry["candidate_source"] == "llm" and entry["changed"] is True

    def test_raw_wrapper_is_reattached_around_a_punctuated_prediction(self):
        fake = AnswerProvider({"u": "-you"})
        out, alignment = _nz(fake).normalize_tokens([["(u)."]], strip_punct=True)
        assert _targets(fake) == [(0, 0, "u")]
        assert out == [["(-you)."]]
        assert _entry(alignment, 0, 0)["norm"] == "(-you)."

    @pytest.mark.parametrize("strip, raw, src", [
        (False, "-word", "-word"), (False, "...word", "...word"),
        (True, "-word", "word"), (True, "...word", "word"),
    ])
    def test_identity_round_trip(self, strip, raw, src):
        fake = AnswerProvider()                       # echoes src as out
        out, alignment = _nz(fake).normalize_tokens([[raw, "u"]], strip_punct=strip)
        assert _targets(fake)[0] == (0, 0, src)
        assert out == [[raw, "u"]]
        assert _entry(alignment, 0, 0)["candidate_source"] == "copy"

    def test_signed_number_is_protected_by_default(self):
        fake = AnswerProvider({"-5": "5"})
        out, _ = _nz(fake).normalize_tokens([["-5"]])
        assert out == [["-5"]] and fake.requests == []

    @pytest.mark.parametrize("out", ["-5", "−5", "–5", "+5"])
    def test_signed_number_through_the_parser_when_unprotected(self, out):
        # With both protection flags off, "-5" is an ordinary target, so the
        # parser itself has to carry the sign through.
        fake = AnswerProvider({"-5": out, "u": "you"})
        got, alignment = _nz(fake, enforce_passthrough=False).normalize_tokens(
            [["-5", "u"]], protect_tokens=False)
        assert _targets(fake) == [(0, 0, "-5"), (0, 1, "u")]
        assert got == [[out, "you"]]
        assert _entry(alignment, 0, 0)["norm"] == out

    @pytest.mark.parametrize("out", [
        "—word", "–", "…", "«word»", "¿qué?", "¡sí!", "「word」", "‘word’",
        "“word”", "word!!", "(word)", "[word]", "word;", "‼", "⸮",
    ])
    def test_unicode_punctuation_is_kept(self, out):
        fake = AnswerProvider({"wrd": out, "u": "you"})
        got, _ = _nz(fake).normalize_tokens([["wrd", "u"]])
        assert got == [[out, "you"]]

    @pytest.mark.parametrize("out", [
        '"you"', "'you'", "`you`", "``you``", "```", "```you```",
        "Output: you", "Normalized: you", "Result:", '""', "''",
    ])
    def test_quotes_backticks_and_labels_inside_out_are_data(self, out):
        # String mode strips surrounding quotes, fences and "Output:" labels
        # from its sentence; none of that applies to a token-mode "out".
        fake = AnswerProvider({"wrd": out, "u": "you"})
        got, _ = _nz(fake).normalize_tokens([["wrd", "u"]])
        assert got == [[out, "you"]]

    def test_outer_fence_is_unwrapped_but_backticks_in_out_are_kept(self):
        body = json.dumps({"items": [
            {"sid": 0, "id": 0, "src": "wrd", "out": "```you```"},
            {"sid": 0, "id": 1, "src": "u", "out": "`you`"},
        ]})
        fake = AnswerProvider(raw=f"```json\n{body}\n```")
        got, _ = _nz(fake).normalize_tokens([["wrd", "u"]])
        assert got == [["```you```", "`you`"]]

    def test_outer_whitespace_is_trimmed_by_policy(self):
        fake = AnswerProvider({"wrd": "  -word  ", "u": "\tyou\n"})
        got, _ = _nz(fake).normalize_tokens([["wrd", "u"]])
        assert got == [["-word", "you"]]

    def test_vietnamese_output_is_nfc_and_src_must_match_verbatim(self):
        raw = unicodedata.normalize("NFD", "vậy")
        nfd_out = unicodedata.normalize("NFD", "không.")
        fake = AnswerProvider({raw: unicodedata.normalize("NFD", "vậy!"), "ko": nfd_out})
        got, _ = _nz(fake).normalize_tokens([[raw, "ko"]])
        # The src sent is the RAW (NFD) text; "out" comes back NFC.
        assert _targets(fake) == [(0, 0, raw), (0, 1, "ko")]
        assert got == [[unicodedata.normalize("NFC", "vậy!"),
                        unicodedata.normalize("NFC", "không.")]]
        # A reply echoing src in another normal form is not the same src.
        echo_nfc = json.dumps({"items": [
            {"sid": 0, "id": 0, "src": unicodedata.normalize("NFC", raw), "out": "vậy"},
            {"sid": 0, "id": 1, "src": "ko", "out": "không"},
        ]}, ensure_ascii=False)
        with pytest.raises(TokenSlotProtocolError, match="echoes src"):
            _nz(AnswerProvider(raw=echo_nfc)).normalize_tokens([[raw, "ko"]])


# ---------------------------------------------------------------------------
# C. A numbered list is rejected, not rescued
# ---------------------------------------------------------------------------

class TestNumberedListIsNotRescued:
    @pytest.mark.parametrize("raw", [
        "1. -word\n2. you", "1. ...word\n2. you", "1. -5\n2. you",
        "1. .\n2. you", "1) )\n2) you",
        '{"items": [{"sid": 0, "id": 0, "src": "wrd", "out": "-word"}',   # cut off
        '{"items": [{"sid": 0, "id": 0, "src": "wrd", "out": "-word"}, '
        '{"sid": 0, "id": 1, "src": "u", "out": "you"}]}\n1. -word',         # trailing list
    ])
    def test_strict_rejects(self, raw):
        with pytest.raises(BackendContractError, match="not a single JSON object"):
            _nz(AnswerProvider(raw=raw)).normalize_tokens([["wrd", "u"]])

    def test_lenient_falls_back_without_reading_the_list(self):
        fake = AnswerProvider(raw="1. -word\n2. you")
        got, alignment = _nz(fake).normalize_tokens([["wrd", "u"]], strict=False)
        assert got == [["wrd", "u"]]
        assert [e["candidate_source"] for e in alignment[0]["tokens"]] \
            == ["fallback", "fallback"]


# ---------------------------------------------------------------------------
# D. Cache replay and the runner keep the punctuation
# ---------------------------------------------------------------------------

_BATCH = {"w1": "-word", "w2": "...word", "w3": ":)", "w4": ")", "u": "you"}


class TestCacheAndRunner:
    def test_cache_hit_gives_the_same_punctuated_output(self, tmp_path):
        path = str(tmp_path / "cache.sqlite")
        corpus = [["w1", "w2", "(w3).", "u"], ["w4", "u", "."]]
        first = AnswerProvider(_BATCH)
        nz = _nz(first, cache="sqlite", cache_path=path, batch_sentences=8)
        fresh, _ = nz.normalize_tokens(corpus, strip_punct=True)
        nz._ensure_backend().unload("en")
        second = AnswerProvider({})                  # would echo, if asked
        nz = _nz(second, cache="sqlite", cache_path=path, batch_sentences=8)
        replayed, _ = nz.normalize_tokens(corpus, strip_punct=True)
        nz._ensure_backend().unload("en")
        assert fresh == [["-word", "...word", "(:)).", "you"], [")", "you", "."]]
        assert replayed == fresh
        assert len(first.requests) == 1 and second.requests == []

    def test_runner_writes_and_reads_back_the_punctuation(self, tmp_path):
        src = tmp_path / "in.tokens.jsonl"
        records = [
            {"sentence_idx": 5, "tokens": ["w1", "u", "."], "label": "pos"},
            {"sentence_idx": 9, "tokens": ["(w2),", ":)", "w3"]},
            {"sentence_idx": 14, "tokens": ["w4", "-"]},
        ]
        src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                               for r in records), encoding="utf-8")
        dst = tmp_path / "out.tokens.jsonl"
        fake = AnswerProvider(_BATCH)
        normalize_tokens_file(_nz(fake), str(src), str(dst), lang="en",
                              strip_punct=True, batch_sentences=2)
        got = [json.loads(line) for line in dst.read_text(encoding="utf-8").splitlines()]
        assert [r["sentence_idx"] for r in got] == [5, 9, 14]
        assert [r["tokens"] for r in got] == [
            ["-word", "you", "."], ["(...word),", ":)", ":)"], [")", "-"]]
        assert got[0]["label"] == "pos"
        assert _targets(fake) == [(5, 0, "w1"), (5, 1, "u"), (9, 0, "w2"),
                                  (9, 2, "w3"), (14, 0, "w4")]
