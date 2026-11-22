"""
Regression tests for L06 of the LLM token-normalization audit: the
passthrough guard did not recognize tokens that should be preserved.

Before the fix, protection in token mode was decided on ``Token.kind`` from
``tokenize_from_gold()``'s simple classifier, on the *stripped* core: ``@u``
reached the model as ``u`` and came back as ``@you``; ``-5`` stripped to
``5`` inherited the single-digit exception; ``1️⃣``, ``12.5`` and ``#tag``
were ordinary targets; and ``protect_tokens`` sent identifiers to the model
anyway, restoring them afterwards.

Every test here goes through ``Normalizer.normalize_tokens()`` (or the
runner) with a fake provider that reports a confirmed completion (L08),
declares its limits, rewrites or deletes whatever it is sent, and records
every request — so a protected slot that is sent and then restored cannot
pass: the tests look at the requests, not only at the output.
"""

from __future__ import annotations

import json
import unicodedata

import pytest

from mlnorm.backend import (
    Backend,
    BackendCapabilities,
    BackendContractError,
    Candidate,
    TokenPrediction,
    _REGISTRY,
)
from mlnorm.backends.llm.prompts import _token_slot_system_prompt
from mlnorm.backends.llm.providers import (
    CompletionStatus,
    LlmProvider,
    LlmResponse,
    ModelLimits,
    utf8_token_bound,
)
from mlnorm.normalizer import Normalizer
from mlnorm.runners import normalize_tokens_file

_ENDPOINT = "http://localhost:9999/v1"
LEXICON = {"u": "you", "r": "are", "wanna": "want to", "2": "to"}


class RewritingProvider(LlmProvider):
    """
    Confirms every generation complete and answers every target it is sent:
    from LEXICON, else ``src + "!!"`` — or ``null`` for sources in *delete*
    (and for everything with ``delete_all``). A protected token that reaches
    it therefore comes back changed. Reports its own model limits.
    """

    def __init__(self, delete=(), delete_all=False, limits=(32768, 8192), extra=None):
        self.delete = set(delete)
        self.delete_all = delete_all
        self.limits = limits
        self.extra = extra or (lambda request: [])
        self.requests: list[dict] = []
        self.users: list[str] = []

    def model_limits(self):
        if self.limits is None:
            return ModelLimits(None, None, "none")
        return ModelLimits(*self.limits, "fake provider")

    def complete(self, system, user, **kwargs):
        request = json.loads(user)
        self.requests.append(request)
        self.users.append(user)
        items = []
        for sent in request["sentences"]:
            for t in sent["targets"]:
                src = t["src"]
                out = (None if self.delete_all or src in self.delete
                       else LEXICON.get(src, src + "!!"))
                items.append({"sid": sent["sid"], "id": t["id"], "src": src, "out": out})
        items = items[::-1] + self.extra(request)      # reordered on purpose
        return LlmResponse(text=json.dumps({"items": items}, ensure_ascii=False),
                           completion=CompletionStatus.COMPLETE, finish_reason="stop")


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


def _target_srcs(provider):
    return [src for _, _, src in _targets(provider)]


def _sources(alignment, si=0):
    return [e["candidate_source"] for e in alignment[si]["tokens"]]


# ---------------------------------------------------------------------------
# A. The representative fixture
# ---------------------------------------------------------------------------

_RAW = ["@u", "u", ".", "-5", "2", "1️⃣", "wanna"]


class TestRepresentativeFixture:
    @pytest.mark.parametrize("strip", [True, False])
    def test_protected_slots_are_never_targets(self, strip):
        fake = RewritingProvider()
        out, alignment = _nz(fake).normalize_tokens(
            [_RAW], strip_punct=strip, sentence_ids=[70])
        assert out == [["@u", "you", ".", "-5", "to", "1️⃣", "want to"]]
        # Original, non-contiguous slot ids: filtering does not renumber.
        assert _targets(fake) == [(70, 1, "u"), (70, 4, "2"), (70, 6, "wanna")]
        # Every slot is still there, verbatim, as read-only context.
        assert fake.requests[0]["sentences"][0]["context"] == \
            [[i, t] for i, t in enumerate(_RAW)]
        assert _sources(alignment) == [
            "passthrough", "llm", "passthrough", "passthrough", "llm",
            "passthrough", "llm",
        ]

    def test_protected_only_sentence_makes_no_request_and_needs_no_limits(self):
        fake = RewritingProvider(limits=None)      # no limits from anywhere
        sentence = ["@u", "(#u)", "-5", "12.5", "1️⃣", "👍🏽", "http://x.y/z", "."]
        nz = _nz(fake, context_window_tokens=None, max_output_tokens=None)
        out, alignment = nz.normalize_tokens([sentence], strip_punct=True)
        assert out == [sentence]
        assert fake.requests == []
        assert set(_sources(alignment)) == {"passthrough"}


# ---------------------------------------------------------------------------
# B. enforce_passthrough x protect_tokens
# ---------------------------------------------------------------------------

_IDENTIFIERS = ["@u", "(#u)", "http://x.y/u", "<u@u.com>"]


class TestProtectionFlags:
    @pytest.mark.parametrize("strip", [True, False])
    @pytest.mark.parametrize("enforce, protect", [
        (True, False), (True, True), (False, True),
    ], ids=["enforce", "enforce+protect", "protect-only"])
    def test_identifiers_are_protected(self, strip, enforce, protect):
        fake = RewritingProvider()
        out, alignment = _nz(fake, enforce_passthrough=enforce).normalize_tokens(
            [_IDENTIFIERS + ["u"]], strip_punct=strip, protect_tokens=protect)
        assert out == [_IDENTIFIERS + ["you"]]
        assert _targets(fake) == [(0, 4, "u")]
        assert _sources(alignment)[:4] == ["passthrough"] * 4

    @pytest.mark.parametrize("strip, sent", [
        (True, ["u", "u", "http://x.y/u", "u@u.com", "u"]),
        (False, ["@u", "(#u)", "http://x.y/u", "<u@u.com>", "u"]),
    ])
    def test_neither_flag_makes_identifiers_targets(self, strip, sent):
        fake = RewritingProvider()
        out, _ = _nz(fake, enforce_passthrough=False).normalize_tokens(
            [_IDENTIFIERS + ["u"]], strip_punct=strip)
        # Deliberately unprotected: sent (as the stripped core when
        # stripping), and rewritten like any word.
        assert _target_srcs(fake) == sent
        assert out[0][:4] != _IDENTIFIERS

    def test_enforce_off_exposes_numbers_and_keycaps_but_not_symbol_only_slots(self):
        fake = RewritingProvider()
        sentence = ["-5", "12.5", "1️⃣", "ℹ️", "👍🏽", "!!", "@u"]
        out, _ = _nz(fake, enforce_passthrough=False).normalize_tokens(
            [sentence], protect_tokens=True)
        # protect_tokens covers identifiers only; emoji and numbers are the
        # enforce_passthrough layer. Symbol-only slots stay copied (L04).
        assert _target_srcs(fake) == ["-5", "12.5", "1️⃣", "ℹ️"]
        assert out == [["-5!!", "12.5!!", "1️⃣!!", "ℹ️!!", "👍🏽", "!!", "@u"]]


# ---------------------------------------------------------------------------
# C. What is recognized, and what is not
# ---------------------------------------------------------------------------

_PROTECTED = [
    # identifiers, bare and wrapped
    "@u", "@kicosh", "#u", "#kızkardeşlik", "(@u)", "[@u]", '"#u"', "@u.", "@u!",
    "http://www.nh-hoteles.es/", "https://u/x", "www.u", "t.co/abc",
    "u@u.com", "<u@u.com>", "(http://x.y/z).",
    # emoji sequences
    "1️⃣", "#️⃣", "*️⃣", "2️⃣", "👍🏽", "👨‍👩‍👧", "❤️", "🇻🇳", "ℹ️",
    # numeric forms
    "12", "-5", "+5", "−5", "12.5", "1,5", "1,234.50", "1.234,50",
    "-2", "+2", "2%", "$2", "12€", "12:30", "2024-01-05", "05/01/2024", "(12)", "12,",
]

_NOT_PROTECTED = [
    "d@mn", "amig@s", "t.i.", "t.o.i", "gr8", "4ever", "h2o", "u!", "(wanna)",
    "u😀", "1st", "A4", "example.com", "C#",
]


class TestRecognition:
    @pytest.mark.parametrize("strip", [True, False])
    @pytest.mark.parametrize("token", _PROTECTED)
    def test_protected_forms_are_copied_and_never_sent(self, token, strip):
        fake = RewritingProvider()
        out, _ = _nz(fake).normalize_tokens([[token, "u"]], strip_punct=strip)
        assert out == [[token, "you"]]
        assert _targets(fake) == [(0, 1, "u")]

    @pytest.mark.parametrize("protect", [False, True])
    @pytest.mark.parametrize("token", _NOT_PROTECTED)
    def test_words_that_merely_look_protected_stay_targets(self, token, protect):
        fake = RewritingProvider()
        _nz(fake).normalize_tokens([[token]], strip_punct=True, protect_tokens=protect)
        assert [target[:2] for target in _targets(fake)] == [(0, 0)]

    @pytest.mark.parametrize("token, sent, out", [
        ("2", "2", "to"),            # the single-digit exception
        ("2,", "2", "to,"),          # wrapper punctuation is not a sign
        ("(2)", "2", "(to)"),
    ])
    def test_single_digit_exception_is_kept(self, token, sent, out):
        fake = RewritingProvider()
        got, _ = _nz(fake).normalize_tokens([[token]], strip_punct=True)
        assert _target_srcs(fake) == [sent]
        assert got == [[out]]

    @pytest.mark.parametrize("strip", [True, False])
    @pytest.mark.parametrize("token", ["-2", "+2", "−2", "2%", "$2", "2️⃣"])
    def test_single_digit_exception_does_not_leak(self, token, strip):
        fake = RewritingProvider()
        out, _ = _nz(fake).normalize_tokens([[token]], strip_punct=strip)
        assert out == [[token]]
        assert fake.requests == []

    @pytest.mark.parametrize("form", ["NFC", "NFD"])
    @pytest.mark.parametrize("token", ["#kızkardeşlik", "@kićoša", "#ẩmthực"])
    def test_unicode_identifiers_keep_their_exact_representation(self, token, form):
        raw = unicodedata.normalize(form, token)
        fake = RewritingProvider()
        out, _ = _nz(fake).normalize_tokens([[raw, "u"]], strip_punct=True)
        assert out[0][0] == raw and out[0][0].encode() == raw.encode()
        assert _targets(fake) == [(0, 1, "u")]

    def test_mixed_word_and_emoji_is_a_target(self):
        fake = RewritingProvider()
        _nz(fake).normalize_tokens([["u😀"]])
        assert _target_srcs(fake) == ["u😀"]


# ---------------------------------------------------------------------------
# D. L04/L05/L08 guarantees hold for protected slots
# ---------------------------------------------------------------------------

class TestContractsStillHold:
    def test_an_answer_for_a_protected_slot_rejects_the_response(self):
        def smuggle(request):
            return [{"sid": 0, "id": 0, "src": "@u", "out": "@you"}]

        fake = RewritingProvider(extra=smuggle)
        with pytest.raises(BackendContractError, match="sid=0 id=0, which is not a target"):
            _nz(fake).normalize_tokens([["@u", "u"]])

    def test_deletion_cannot_reach_a_protected_slot(self):
        fake = RewritingProvider(delete_all=True)
        out, alignment = _nz(fake, allow_deletion=True).normalize_tokens(
            [["@u", "-5", "u", "1️⃣", "wanna"]], strip_punct=True)
        assert out == [["@u", "-5", "", "1️⃣", ""]]
        assert _target_srcs(fake) == ["u", "wanna"]
        assert _sources(alignment) == [
            "passthrough", "passthrough", "deletion", "passthrough", "deletion"]

        def delete_protected(request):
            return [{"sid": 0, "id": 0, "src": "@u", "out": None}]

        fake = RewritingProvider(extra=delete_protected)
        with pytest.raises(BackendContractError, match="not a target"):
            _nz(fake, allow_deletion=True).normalize_tokens([["@u", "u"]])

    def test_split_sentences_and_reordered_answers(self):
        fake = RewritingProvider()
        out, alignment = _nz(fake, batch_sentences=8).normalize_tokens(
            [["@u", "u.", "-5", "wanna!", "#tag"]], strip_punct=True,
            split_sentences=True, sentence_ids=[42])
        assert out == [["@u", "you.", "-5", "want to!", "#tag"]]
        assert _targets(fake) == [(42, 1, "u"), (42, 3, "wanna")]
        # Fragments keep their RAW context; the "#tag" fragment has no target
        # and is not sent at all.
        contexts = [s["context"] for s in fake.requests[0]["sentences"]]
        assert contexts == [[[0, "@u"], [1, "u."]], [[2, "-5"], [3, "wanna!"]]]

    def test_protected_context_counts_toward_the_budget(self):
        url = "http://example.org/" + "x" * 3000
        # The system prompt plus room for a short sentence, not for the URL
        # (4000 when the prompt was ~2.5 KB).
        tight = (utf8_token_bound(_token_slot_system_prompt(
            "English", allow_deletion=False)) + 1540, 1500)
        short = RewritingProvider(limits=tight)
        _nz(short).normalize_tokens([["u", "y"]])
        assert len(short.requests) == 1
        # Same single target ("u"), but a long protected URL in its context:
        # read-only, never a target — and still part of the prompt.
        long = RewritingProvider(limits=tight)
        from mlnorm.backends.llm.backend import TokenBudgetError
        with pytest.raises(TokenBudgetError):
            _nz(long).normalize_tokens([["u", url]])
        assert long.requests == []
        wide = RewritingProvider(limits=(32768, 8192))
        out, _ = _nz(wide).normalize_tokens([["u", url]])
        assert out == [["you", url]]
        assert _target_srcs(wide) == ["u"]
        assert url in wide.users[0]

    def test_direct_backend_call_uses_token_text(self):
        from mlnorm.backends.llm import LlmBackend
        from mlnorm.backend import PredictOptions
        from mlnorm.models import Token, TokenKind

        backend = LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", endpoint=_ENDPOINT, cache="none", mode="token",
                             context_window_tokens=32768, max_output_tokens=8192)
        fake = RewritingProvider()
        backend._provider = fake
        sentence = [Token(t, 0, len(t), TokenKind.WORD, True) for t in ["@u", "u", "-5"]]
        preds = backend.predict([sentence], "en", PredictOptions())
        assert [p.output for p in preds[0]] == ["@u", "you", "-5"]
        assert _targets(fake) == [(0, 1, "u")]


# ---------------------------------------------------------------------------
# E. Runner and cascade
# ---------------------------------------------------------------------------

class TestRunnerAndCascade:
    def test_runner_batches(self, tmp_path):
        records = [
            {"sentence_idx": 3, "tokens": ["@u", "u", "-5"]},
            {"sentence_idx": 9, "tokens": ["1️⃣", "#tag", "(@kicosh)"]},  # protected only
            {"sentence_idx": 11, "tokens": ["wanna", "12.5", "2"]},
        ]
        src = tmp_path / "in.tokens.jsonl"
        src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                               for r in records), encoding="utf-8")
        dst = tmp_path / "out.tokens.jsonl"
        fake = RewritingProvider()
        normalize_tokens_file(_nz(fake), str(src), str(dst), lang="en",
                              strip_punct=True, batch_sentences=1)
        got = [json.loads(l) for l in dst.read_text(encoding="utf-8").splitlines()]
        assert [r["tokens"] for r in got] == [
            ["@u", "you", "-5"], ["1️⃣", "#tag", "(@kicosh)"], ["want to", "12.5", "to"]]
        assert len(fake.requests) == 2                 # record 9: no request
        assert _targets(fake) == [(3, 1, "u"), (11, 0, "wanna"), (11, 2, "2")]

    def test_cascade_llm_stage_gets_raw_and_addresses_of_its_subset(self):
        class FirstStage(Backend):
            name = "l06_first"
            capabilities = BackendCapabilities(
                granularity="token", provides_scores=True, provides_candidates=False,
                uses_sentence_context=False, requires_network=False, deterministic=True)

            def __init__(self, **kwargs):
                pass

            def predict(self, sentences, lang, options, context=None):
                # Confident only about "r" (and, deliberately, "@u").
                table = {"r": "are", "@u": "@FIRST"}
                return [[TokenPrediction(i, [Candidate(table[t.text], 0.99, "fixed")
                                             if t.text in table else
                                             Candidate(t.text, 0.1, "copy")], self.name)
                         for i, t in enumerate(s)] for s in sentences]

        _REGISTRY["l06_first"] = FirstStage
        fake = RewritingProvider()
        nz = Normalizer(lang="en", backend="cascade", backend_config={"stages": [
            ("l06_first", {"min_confidence": 0.9}),
            ("llm", {"provider": "local", "model": "Qwen2.5-72B-Instruct", "mode": "token", "cache": "none", "on_reject": "copy",
                     "endpoint": _ENDPOINT, "context_window_tokens": 32768, "max_output_tokens": 8192}),
        ]})
        nz._ensure_backend()._ensure_stages()[1][0]._provider = fake
        corpus = [["r"], ["@u", "u", "-5"], ["wanna", "1️⃣"]]
        out, _ = nz.normalize_tokens(corpus, sentence_ids=[20, 21, 22])
        # Sentence 20 is settled by the first stage and never reaches the LLM.
        assert [s["sid"] for s in fake.requests[0]["sentences"]] == [21, 22]
        assert _targets(fake) == [(21, 1, "u"), (22, 0, "wanna")]
        # The LLM's default policy is not applied to other stages: the first
        # stage's confident "@u" -> "@FIRST" stands ...
        assert out == [["are"], ["@FIRST", "you", "-5"], ["want to", "1️⃣"]]
        # ... unless the caller asks for identifiers to be protected.
        out, _ = nz.normalize_tokens(corpus, sentence_ids=[20, 21, 22],
                                     protect_tokens=True)
        assert out == [["are"], ["@u", "you", "-5"], ["want to", "1️⃣"]]


# ---------------------------------------------------------------------------
# F. The shared identifier helper, and the other backends
# ---------------------------------------------------------------------------

class TestSharedIdentifierHelper:
    @pytest.mark.parametrize("token", ["d@mn", "amig@s", "t.i.", "t.o.i"])
    def test_false_positives_are_no_longer_identifiers(self, token):
        from mlnorm.normalizer import _is_protected_token
        assert _is_protected_token(token) is False

    def test_mfr_protect_tokens_now_normalizes_former_false_positives(self, tmp_path):
        # The one output change outside the LLM path: under protect_tokens,
        # MFR used to copy these words verbatim because the old regex matched
        # "@m" inside "d@mn" and "t.i" inside "t.i.". Identifiers keep being
        # copied; emoji and numbers were never part of protect_tokens.
        from mlnorm.dictionary import NormDict

        nd = NormDict("en")
        for raw, norm in {"d@mn": "damn", "t.i": "ti", "@u": "@other", "u": "you"}.items():
            nd.add_entry(raw, norm, source="test")
        d = tmp_path / "dicts"
        d.mkdir()
        nd.save(str(d / "en.normdict.json"))
        nz = Normalizer(lang="en", backend="mfr", backend_config={"normdict_dir": str(d)})
        out, _ = nz.normalize_tokens([["d@mn", "t.i.", "@u", "(@u)", "u"]],
                                     strip_punct=True, protect_tokens=True)
        assert out == [["damn", "ti.", "@u", "(@u)", "you"]]
        out, _ = nz.normalize_tokens([["@u", "-5"]], strip_punct=True)
        assert out == [["@you", "-5"]]         # MFR default unchanged: no protection

    def test_string_mode_prompt_keeps_its_passthrough_rule(self):
        from mlnorm.backends.llm import LlmBackend
        from mlnorm.backends.llm.prompts import _token_slot_system_prompt

        backend = LlmBackend(provider="local", model="Qwen2.5-72B-Instruct", endpoint=_ENDPOINT, cache="none")
        assert "Never change usernames" in backend._build_system_prompt("en")
        assert "Never change usernames" not in _token_slot_system_prompt(
            "English", allow_deletion=False)


# ---------------------------------------------------------------------------
# G. Identifier coverage: every script's combining marks, RFC 5322 local
#    parts, RFC 3986 schemes (review follow-up)
# ---------------------------------------------------------------------------

# Genuine identifiers the first L06 recognizer missed — all of which the
# searched regex before it protected: \w matches no combining mark (Thai tone
# marks, Indic vowel signs and viramas, Arabic harakat, Hebrew niqqud), the
# e-mail local part lacked most RFC 5322 atext, and "\w+://" lacked the "+",
# "-" and "." RFC 3986 allows in a scheme.
_GENUINE_IDENTIFIERS = [
    *[f"a{c}b@example.com" for c in "!#$%&'*+-/=?^_`{|}~"],
    "o'connor@example.com", "user%tag@example.com", "first.last@example.com",
    "a+b@mail.example.co.uk", "josé@example.com",
    unicodedata.normalize("NFD", "josé@example.com"),
    "user@bücher.de", "user@xn--bcher-kva.de", "ผู้ใช้@ตัวอย่าง.ไทย",
    "git+ssh://example.com/repo", "svn+ssh://h/r", "coap+tcp://h/x", "coap.tcp://h",
    "x-app://open", "HTTP://EXAMPLE.COM", "file:///etc/hosts",
    "https://en.wikipedia.org/wiki/Foo_(bar)", "WWW.EXAMPLE.COM", "T.CO/abc",
    "#ข่าว", "#หน้าที่", "#हिन्दी", "@कुमार", "#বাংলা", "#தமிழ்", "#తెలుగు",
    "#ಕನ್ನಡ", "#മലയാളം", "#ខ្មែរ", "#မြန်မာ", "#ລາວ", "#مَرحَبًا", "#שָׁלוֹם",
    "#می‌خواهم", "#한국어", "#日本語", "@user_name", "@a-b",
    unicodedata.normalize("NFD", "#ẩmthực"), unicodedata.normalize("NFD", "@kićoša"),
]


class TestIdentifierCoverage:
    @pytest.mark.parametrize("strip", [True, False])
    @pytest.mark.parametrize("enforce, protect", [
        (True, True), (True, False), (False, True),
    ], ids=["enforce+protect", "enforce", "protect-only"])
    @pytest.mark.parametrize("token", _GENUINE_IDENTIFIERS)
    def test_identifier_is_never_sent(self, token, enforce, protect, strip):
        fake = RewritingProvider()
        out, alignment = _nz(fake, enforce_passthrough=enforce).normalize_tokens(
            [[token]], strip_punct=strip, protect_tokens=protect)
        assert out == [[token]] and out[0][0].encode() == token.encode()
        assert fake.requests == []
        assert _sources(alignment) == ["passthrough"]

    @pytest.mark.parametrize("wrapped", [
        "(o'connor@example.com)", "<user%tag@example.com>.",
        '"git+ssh://example.com/repo"', "(#ข่าว)", "@कुमार!",
    ])
    def test_wrapped_forms_are_never_sent(self, wrapped):
        fake = RewritingProvider()
        out, _ = _nz(fake).normalize_tokens([[wrapped, "u"]], strip_punct=True)
        assert out == [[wrapped, "you"]]
        assert _targets(fake) == [(0, 1, "u")]

    @pytest.mark.parametrize("strip", [True, False])
    def test_thai_hashtag_under_thai_profile(self, strip):
        fake = RewritingProvider()
        nz = Normalizer(lang="th", backend="llm", backend_config={"provider": "local", "model": "Qwen2.5-72B-Instruct",
            "cache": "none", "on_reject": "copy", "endpoint": _ENDPOINT})
        nz._ensure_backend()._provider = fake
        out, _ = nz.normalize_tokens([["#ข่าว"]], strip_punct=strip, protect_tokens=True)
        assert out == [["#ข่าว"]]
        assert fake.requests == []

    @pytest.mark.parametrize("token", [
        "a..b@example.com", ".a@example.com", "a.@example.com", "a@example",
        "a@.example.com", "a b@example.com", "@-x", "#-x", "d@mn", "amig@s",
    ])
    def test_malformed_forms_are_not_identifiers(self, token):
        fake = RewritingProvider()
        _nz(fake).normalize_tokens([[token]], protect_tokens=True)
        assert [src for _, _, src in _targets(fake)] == [token]

    def test_keycaps_stay_emoji_not_hashtags(self):
        from mlnorm.protection import protected_category
        assert protected_category("#️⃣") == "emoji"
        assert protected_category("#⃣") == "emoji"

    def test_mfr_protect_tokens_keeps_these_identifiers_again(self, tmp_path):
        from mlnorm.dictionary import NormDict

        mapped = ["o'connor@example.com", "git+ssh://example.com/repo", "#ข่าว"]
        nd = NormDict("en")
        for token in mapped:
            nd.add_entry(token, "other", source="test")
        d = tmp_path / "dicts"
        d.mkdir()
        nd.save(str(d / "en.normdict.json"))
        nz = Normalizer(lang="en", backend="mfr", backend_config={"normdict_dir": str(d)})
        for strip in (True, False):
            out, _ = nz.normalize_tokens([mapped], strip_punct=strip, protect_tokens=True)
            assert out == [mapped]
