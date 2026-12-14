"""
Regression tests for the UFAL token-normalization audit (U01–U13).

The theme: a run that did not happen must not look like one that did. A copy
standing in for a failed call, a synthesised id, a truncated decode or a
later span's text all produce output of exactly the right shape, so every
downstream check passes while the result is wrong.
"""

import json
import os
import tempfile

import pytest

# The UFAL backend modules imported below need torch.
torch = pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[ufal]'")

from mlnorm.backend import BackendContractError, PredictOptions
from mlnorm.backends.ufal.backend import UfalBackend
from mlnorm.backends.ufal.inference import (
    DecodedOutput,
    InferenceEngine,
    ModelCompatibility,
    WordPrediction,
)
from mlnorm.backends.ufal.input_construction import (
    check_context_budget,
    estimate_materialized_bytes,
)
from mlnorm.models import Token, TokenKind


def _tok(text: str) -> Token:
    return Token(text=text, kind=TokenKind.WORD, start=0, end=len(text),
                 space_after=True)


def _wp(sent: int, word: int, out: str = "y") -> WordPrediction:
    return WordPrediction(sentence_id=sent, word_id=word, raw_token_text="x",
                          output=out, score=0.0, all_beams=[], source="model")


class _FakeTokenizer:
    """Byte tokenizer stand-in: id = ord(char) + 3, matching ByT5."""

    def decode(self, ids, skip_special_tokens=False):
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        return "".join(chr(i - 3) for i in ids if 3 <= i <= 258)


def _model_input(text: str, sent: int = 0, word: int = 0):
    from mlnorm.backends.ufal.input_construction import ModelInput

    return ModelInput(input_str="x", sentence_id=sent, word_id=word,
                      raw_token=_tok(text))


def _ids(*values):
    return torch.tensor(list(values))


def _bytes_of(text: str) -> list[int]:
    return [ord(c) + 3 for c in text]


# ---------------------------------------------------------------------------
# U12 — a copy must not stand in for a prediction that never happened
# ---------------------------------------------------------------------------

class TestPredictionIntegrity:
    def test_missing_prediction_raises(self):
        """The audit's fixture: [u, go] with a prediction only for `u`."""
        sents = [[_tok("u"), _tok("go")]]
        with pytest.raises(BackendContractError, match="without a prediction"):
            UfalBackend._reassemble(sents, [_wp(0, 0, "you")])

    def test_duplicate_prediction_raises(self):
        sents = [[_tok("u"), _tok("go")]]
        with pytest.raises(BackendContractError, match="duplicate"):
            UfalBackend._reassemble(sents, [_wp(0, 0), _wp(0, 0), _wp(0, 1)])

    def test_out_of_range_prediction_raises(self):
        sents = [[_tok("u")]]
        with pytest.raises(BackendContractError, match="outside the input"):
            UfalBackend._reassemble(sents, [_wp(0, 0), _wp(0, 9)])

    def test_complete_predictions_pass(self):
        sents = [[_tok("u"), _tok("go")]]
        out = UfalBackend._reassemble(sents, [_wp(0, 0, "you"), _wp(0, 1, "go")])
        assert [c.candidates[0].text for c in out[0]] == ["you", "go"]

    def test_multi_sentence_keys_are_checked_per_sentence(self):
        sents = [[_tok("a")], [_tok("b")]]
        # Two predictions, but both address sentence 0.
        with pytest.raises(BackendContractError):
            UfalBackend._reassemble(sents, [_wp(0, 0), _wp(0, 0)])

    def test_lenient_mode_keeps_the_old_fallback(self):
        sents = [[_tok("u"), _tok("go")]]
        out = UfalBackend._reassemble(sents, [_wp(0, 0, "you")], strict=False)
        assert [c.candidates[0].text for c in out[0]] == ["you", "go"]
        assert out[0][1].candidates[0].source == "copy"

    def test_empty_prediction_is_kept_not_treated_as_missing(self):
        """A deletion is a real prediction; only absence is a failure."""
        sents = [[_tok("na")]]
        out = UfalBackend._reassemble(sents, [_wp(0, 0, "")])
        assert out[0][0].candidates[0].text == ""

    def test_strict_is_the_default_option(self):
        assert PredictOptions().strict is True


# ---------------------------------------------------------------------------
# U02 / U04 — decoding must not invent content or publish a prefix
# ---------------------------------------------------------------------------

class TestDecoderContract:
    def test_empty_first_span_does_not_return_a_later_span(self):
        """
        The audit's fixture. An empty first span used to fail the truthiness
        test, fall back to decoding the whole sequence, and return a later
        span's text as if it were the target's.
        """
        seq = _ids(0, 383, 382, *_bytes_of("EXTRA"), 381, 1)
        decoded = InferenceEngine._decode_span_target(seq, _FakeTokenizer())
        assert decoded.text == ""
        assert decoded.complete is True

    def test_normal_span(self):
        seq = _ids(383, *_bytes_of("you"), 382, 1)
        assert InferenceEngine._decode_span_target(seq, _FakeTokenizer()).text == "you"

    def test_eos_only_is_a_complete_empty_prediction(self):
        decoded = InferenceEngine._decode_span_target(_ids(1), _FakeTokenizer())
        assert decoded.text == ""
        assert decoded.complete is True

    def test_unclosed_span_is_incomplete(self):
        """Stopped at the length limit: the text is a prefix, not a word."""
        seq = _ids(383, *_bytes_of("abcdef"))
        decoded = InferenceEngine._decode_span_target(seq, _FakeTokenizer())
        assert decoded.complete is False

    def test_plain_text_target(self):
        seq = _ids(*_bytes_of("you"), 1)
        decoded = InferenceEngine._decode_plain_target(seq, _FakeTokenizer())
        assert decoded.text == "you"
        assert decoded.complete is True

    def test_plain_text_without_eos_is_incomplete(self):
        seq = _ids(*_bytes_of("you"))
        assert InferenceEngine._decode_plain_target(seq, _FakeTokenizer()).complete is False

    def test_plain_eos_only_is_complete_and_empty(self):
        decoded = InferenceEngine._decode_plain_target(_ids(1), _FakeTokenizer())
        assert decoded.text == ""
        assert decoded.complete is True

    def test_legacy_wrapper_still_returns_text(self):
        seq = _ids(383, *_bytes_of("you"), 382, 1)
        assert InferenceEngine._extract_first_span(seq, _FakeTokenizer()) == "you"


# ---------------------------------------------------------------------------
# U06 — conventions belong to a checkpoint, not to the registry
# ---------------------------------------------------------------------------

class TestModelCompatibility:
    def test_record_serializes_for_the_manifest(self):
        compat = ModelCompatibility(
            model_path="ufal/de", revision="abc",
            sentinel_id_0_tokenizer=259, sentinel_id_0_model=383,
            needs_sentinel_remap=True, sentinel_remap_offset=642,
            target_format="span", tied_lm_head_repaired=False,
        )
        d = compat.to_dict()
        assert d["model_path"] == "ufal/de"
        assert d["needs_sentinel_remap"] is True
        assert d["target_format"] == "span"

    def test_target_format_defaults_to_span(self):
        assert ModelCompatibility(model_path="x").target_format == "span"

    def test_unknown_model_has_no_compatibility_record(self):
        """Guessing a convention is what this guard exists to stop."""
        from mlnorm.backends.ufal.inference import ModelRegistry

        registry = ModelRegistry(device="cpu")
        with pytest.raises(BackendContractError, match="no compatibility record"):
            registry.compat_for(object())

    def test_remap_uses_the_model_s_own_record(self):
        from mlnorm.backends.ufal.inference import ModelBundle, ModelRegistry

        registry = ModelRegistry(device="cpu")
        model_a, model_b = object(), object()
        registry._bundles[id(model_a)] = ModelBundle(
            model=model_a, tokenizer=None,
            compat=ModelCompatibility(
                model_path="a", needs_sentinel_remap=True,
                sentinel_remap_offset=642,
                sentinel_id_min=259, sentinel_id_max=383,
            ),
        )
        registry._bundles[id(model_b)] = ModelBundle(
            model=model_b, tokenizer=None,
            compat=ModelCompatibility(model_path="b", needs_sentinel_remap=False),
        )
        ids = torch.tensor([[259, 5]])
        # Same input, two checkpoints, two conventions — the first model
        # loaded must not decide for the second.
        assert registry.remap_input_ids(ids, model_a).tolist() == [[383, 5]]
        assert registry.remap_input_ids(ids, model_b).tolist() == [[259, 5]]

    def test_a_complete_declaration_is_kept(self):
        from mlnorm.backends.ufal.inference import ModelRegistry

        registry = ModelRegistry(
            device="cpu",
            compatibility_map={"ufal/xx": {
                "whitespace": "spaced", "target_format": "plain",
                "sentinel_id_0_model": 259}},
        )
        assert registry.compatibility_map["ufal/xx"]["target_format"] == "plain"

    @pytest.mark.parametrize("entry, needs", [
        ({"target_format": "plain"}, "whitespace, sentinel_id_0_model"),
        ({"whitespace": "legacy", "target_format": "plain"}, "sentinel_id_0_model"),
    ])
    def test_a_partial_declaration_is_refused(self, entry, needs):
        """The missing half of a convention would otherwise be guessed."""
        from mlnorm.backends.ufal.conventions import UfalConventionError
        from mlnorm.backends.ufal.inference import ModelRegistry

        with pytest.raises(UfalConventionError, match=f"declares no {needs}"):
            ModelRegistry(device="cpu", compatibility_map={"ufal/xx": entry})


# ---------------------------------------------------------------------------
# U03 — the quadratic materialization must be refused, not attempted
# ---------------------------------------------------------------------------

class TestContextBudget:
    def _sentence(self, n_tokens: int, width: int):
        return [_tok("x" * width) for _ in range(n_tokens)]

    def test_estimate_is_quadratic_in_sentence_length(self):
        _, n, context, cost = estimate_materialized_bytes(
            [self._sentence(100, 4)]
        )[0]
        assert n == 100
        assert cost == n * context

    def test_over_budget_raises_before_building(self):
        big = self._sentence(3743, 8)      # the audit's XED-de shape
        with pytest.raises(ValueError, match="materialize"):
            check_context_budget(big and [big], max_materialized_bytes=32 * 2**20)

    def test_error_names_the_worst_record(self):
        docs = [self._sentence(10, 4), self._sentence(2000, 10)]
        with pytest.raises(ValueError, match="sentence 1"):
            check_context_budget(docs, max_materialized_bytes=1024)

    def test_context_cap_is_opt_in(self):
        long_sentence = [self._sentence(2000, 10)]
        # No cap declared: the per-sentence length is not second-guessed.
        check_context_budget(long_sentence, max_materialized_bytes=None)
        with pytest.raises(ValueError, match="max_context_bytes"):
            check_context_budget(
                long_sentence, max_materialized_bytes=None,
                max_context_bytes=1024,
            )

    def test_ordinary_document_passes(self):
        check_context_budget([self._sentence(30, 6), self._sentence(12, 5)])


# ---------------------------------------------------------------------------
# U13 — ids and slots come from the input, and are checked before writing
# ---------------------------------------------------------------------------

class TestJsonlContract:
    def _write(self, path, records):
        with open(path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
        return path

    def test_missing_id_is_rejected_when_required(self, tmp_path):
        from mlnorm.runners import TokenJsonlError, _iter_token_records

        p = self._write(tmp_path / "a.jsonl", [{"tokens": ["u"]}])
        with pytest.raises(TokenJsonlError, match="no 'sentence_idx'"):
            list(_iter_token_records(str(p), require_ids=True))

    def test_missing_id_is_synthesised_by_default(self, tmp_path):
        from mlnorm.runners import _iter_token_records

        p = self._write(tmp_path / "a.jsonl", [{"tokens": ["u"]}])
        assert [r["sentence_idx"] for r in _iter_token_records(str(p))] == [0]

    def test_sorting_is_refused_when_ids_are_required(self, tmp_path):
        from mlnorm.runners import ORDER_SENTENCE_IDX, TokenJsonlError, _iter_token_records

        p = self._write(tmp_path / "a.jsonl", [{"sentence_idx": 0, "tokens": ["u"]}])
        with pytest.raises(TokenJsonlError, match="changes output order"):
            list(_iter_token_records(
                str(p), order=ORDER_SENTENCE_IDX, require_ids=True,
            ))

    def test_gapped_ids_are_preserved(self, tmp_path):
        from mlnorm.runners import _iter_token_records

        p = self._write(tmp_path / "a.jsonl", [
            {"sentence_idx": 0, "tokens": ["a"]},
            {"sentence_idx": 7, "tokens": ["b"]},
        ])
        got = [r["sentence_idx"] for r in _iter_token_records(str(p), require_ids=True)]
        assert got == [0, 7]

    @pytest.mark.parametrize("bad, match", [
        ([["you", "go"]], "record"),                       # too few records
        ([["you"], ["ok"]], "slot"),                       # too few slots
        ([["you", None], ["ok"]], "expected a string"),    # wrong slot type
        (["you go", ["ok"]], "expected a list"),           # string, not list
    ])
    def test_output_is_checked_before_writing(self, bad, match):
        from mlnorm.runners import TokenJsonlError, _check_batch_output

        batch = [{"sentence_idx": 0, "tokens": ["u", "go"]},
                 {"sentence_idx": 1, "tokens": ["ok"]}]
        with pytest.raises(TokenJsonlError, match=match):
            _check_batch_output(batch, bad, "f.jsonl")

    def test_matching_output_passes(self):
        from mlnorm.runners import _check_batch_output

        batch = [{"sentence_idx": 0, "tokens": ["u", "go"]}]
        _check_batch_output(batch, [["you", "go"]], "f.jsonl")

    def test_empty_and_expansion_slots_are_valid(self):
        """A deletion and an expansion each occupy exactly one slot."""
        from mlnorm.runners import _check_batch_output

        batch = [{"sentence_idx": 0, "tokens": ["gon", "na", "ctoi"]}]
        _check_batch_output(batch, [["gonna", "", "chúng tôi"]], "f.jsonl")

    def test_error_names_the_sentence(self):
        from mlnorm.runners import TokenJsonlError, _check_batch_output

        batch = [{"sentence_idx": 0, "tokens": ["a"]},
                 {"sentence_idx": 42, "tokens": ["b", "c"]}]
        with pytest.raises(TokenJsonlError, match="sentence_idx=42"):
            _check_batch_output(batch, [["a"], ["b"]], "f.jsonl")


# ---------------------------------------------------------------------------
# U10 — an unusable glob must not read as "nothing at stake"
# ---------------------------------------------------------------------------

class TestGlobEnumeration:
    @pytest.mark.parametrize("pattern", ["**x", "", "/abs/*.jsonl"])
    def test_invalid_patterns_are_rejected(self, pattern):
        from mlnorm.runners import GlobPatternError, validate_glob_pattern

        with pytest.raises(GlobPatternError):
            validate_glob_pattern(pattern)

    @pytest.mark.parametrize("pattern", ["*.tokens.jsonl", "**/*.tokens.jsonl"])
    def test_valid_patterns_are_accepted(self, pattern):
        from mlnorm.runners import validate_glob_pattern

        validate_glob_pattern(pattern)

    def test_enumeration_reports_incompleteness(self, tmp_path):
        from mlnorm.runners import enumerate_token_paths

        (tmp_path / "in").mkdir()
        paths, complete = enumerate_token_paths(
            str(tmp_path / "in"), str(tmp_path / "out"), glob_pattern="**x",
        )
        assert paths == []
        assert complete is False        # "could not look", not "nothing found"

    def test_enumeration_reports_completeness(self, tmp_path):
        from mlnorm.runners import enumerate_token_paths

        (tmp_path / "in").mkdir()
        (tmp_path / "in" / "a.tokens.jsonl").write_text("{}", encoding="utf-8")
        paths, complete = enumerate_token_paths(
            str(tmp_path / "in"), str(tmp_path / "out"),
            glob_pattern="*.tokens.jsonl",
        )
        assert complete is True
        assert len(paths) == 2

    def test_planner_rejects_the_same_patterns(self, tmp_path):
        from mlnorm.runners import GlobPatternError, plan_token_jobs

        (tmp_path / "in").mkdir()
        with pytest.raises(GlobPatternError):
            plan_token_jobs(
                str(tmp_path / "in"), str(tmp_path / "out"), glob_pattern="**x",
            )


# ---------------------------------------------------------------------------
# U11 — options that cannot work must fail where they are named
# ---------------------------------------------------------------------------

class TestOptionValidation:
    @pytest.mark.parametrize("bias", [0, -1, float("nan"), float("inf")])
    def test_unusable_bias_is_rejected(self, bias):
        from mlnorm.cli.normalizer_config import NormalizerConfig, validate_config

        with pytest.raises(ValueError, match="--bias"):
            validate_config(NormalizerConfig(lang="en", backend="ufal", bias=bias))

    @pytest.mark.parametrize("bias", [0.5, 1.0, 2.0])
    def test_usable_bias_is_accepted(self, bias):
        from mlnorm.cli.normalizer_config import NormalizerConfig, validate_config

        validate_config(NormalizerConfig(lang="en", backend="ufal", bias=bias))

    def test_warmup_auto_does_not_load_a_language_named_auto(self):
        """'auto' is a detection setting; no checkpoint answers to that name."""
        from mlnorm.normalizer import Normalizer

        loaded = []

        class _Backend:
            name = "fake"

            def load(self, lang):
                loaded.append(lang)

        nz = Normalizer(lang="auto", backend="mfr")
        nz._backend = _Backend()
        nz.warmup(lang="auto")
        assert loaded == []

        nz.warmup(lang="en")
        assert loaded == ["en"]


# ---------------------------------------------------------------------------
# Round 2 — regressions found reviewing the first pass
# ---------------------------------------------------------------------------

def _utf8_ids(data) -> list[int]:
    """Byte IDs (ByT5: byte + 3) of *data*, a str (UTF-8 encoded) or bytes."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return [b + 3 for b in raw]


class _IgnoringTokenizer:
    """Decodes like ByT5 in Transformers 5.9.0: invalid bytes are dropped."""

    def decode(self, ids, skip_special_tokens=False):
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        return bytes(i - 3 for i in ids if 3 <= i <= 258).decode("utf-8", errors="ignore")


class TestUtf8AndUnexpectedIds:
    """
    Validity is read from the IDs, never from the tokenizer's text: ByT5's
    decode drops invalid bytes, so the text of a broken output looks valid.
    The two shapes from diagnostic job 192198 are reproduced with made-up IDs.
    """

    def test_valid_multibyte_plain_target(self):
        seq = _ids(0, *_utf8_ids("không"), 1)
        decoded = InferenceEngine._decode_plain_target(seq, _IgnoringTokenizer())
        assert (decoded.text, decoded.complete, decoded.utf8_valid) == ("không", True, True)
        assert decoded.eos_index == 1 + len("không".encode())
        assert decoded.unexpected_ids == () and decoded.format_problem is False

    def test_eos_after_a_partial_character_is_invalid_utf8(self):
        """`ko` shape: EOS right after the first two bytes (e3 85) of a 3-byte character."""
        payload = ("ㅋ" * 3).encode() + b"\xe3\x85"
        seq = _ids(0, *_utf8_ids(payload), 1)
        decoded = InferenceEngine._decode_plain_target(seq, _IgnoringTokenizer())
        assert decoded.text == "ㅋ" * 3            # what the tokenizer reports
        assert decoded.complete is True
        assert decoded.utf8_valid is False
        assert "unexpected end of data at byte 9 of 11" in decoded.utf8_error

    def test_truncated_in_the_middle_of_a_character_is_incomplete(self):
        """`ja` shape: no EOS, the last character cut after e5 b1."""
        payload = "鍵山".encode() + b"\xe5\xb1"
        decoded = InferenceEngine._decode_plain_target(
            _ids(0, *_utf8_ids(payload)), _IgnoringTokenizer())
        assert decoded.complete is False and decoded.utf8_valid is False

    @pytest.mark.parametrize("payload, reason", [
        (b"\xc3\x28", "invalid continuation byte"),
        (b"\xff", "invalid start byte"),
        (b"\xc0\xaf", "invalid start byte"),           # overlong encoding
    ])
    def test_malformed_bytes_before_eos_are_invalid(self, payload, reason):
        decoded = InferenceEngine._decode_plain_target(
            _ids(0, *_utf8_ids(b"ok" + payload), 1), _IgnoringTokenizer())
        assert decoded.complete is True and decoded.utf8_valid is False
        assert reason in decoded.utf8_error

    @pytest.mark.parametrize("bad_id", [2, 259, 383])
    def test_unk_or_sentinel_in_a_plain_target_is_a_format_problem(self, bad_id):
        seq = _ids(0, *_utf8_ids("ab"), bad_id, *_utf8_ids("c"), 1)
        decoded = InferenceEngine._decode_plain_target(seq, _IgnoringTokenizer())
        assert decoded.unexpected_ids == ((3, bad_id),)
        assert decoded.format_problem is True

    def test_padding_inside_the_sequence_is_unexpected(self):
        seq = _ids(0, *_utf8_ids("ab"), 0, *_utf8_ids("c"), 1)
        assert InferenceEngine._decode_plain_target(
            seq, _IgnoringTokenizer()).unexpected_ids == ((3, 0),)

    def test_trailing_padding_is_not_unexpected(self):
        unfinished = _ids(0, *_utf8_ids("abc"), 0, 0)
        finished = _ids(0, *_utf8_ids("abc"), 1, 0, 0)
        for seq in (unfinished, finished):
            assert InferenceEngine._decode_plain_target(
                seq, _IgnoringTokenizer()).unexpected_ids == ()

    def test_content_after_eos_is_unexpected(self):
        seq = _ids(0, *_utf8_ids("ab"), 1, *_utf8_ids("x"), 0)
        decoded = InferenceEngine._decode_plain_target(seq, _IgnoringTokenizer())
        assert decoded.unexpected_ids == ((4, ord("x") + 3),)
        assert decoded.utf8_valid is True           # the payload before EOS is fine

    def test_eos_only_plain_target_is_a_valid_empty_prediction(self):
        decoded = InferenceEngine._decode_plain_target(_ids(0, 1), _IgnoringTokenizer())
        assert (decoded.text, decoded.complete, decoded.utf8_valid) == ("", True, True)

    def test_invalid_bytes_inside_a_span(self):
        seq = _ids(383, *_utf8_ids(b"ok\xe3\x85"), 382, 1)
        decoded = InferenceEngine._decode_span_target(seq, _IgnoringTokenizer())
        assert decoded.complete is True and decoded.utf8_valid is False

    def test_empty_span_is_valid(self):
        decoded = InferenceEngine._decode_span_target(_ids(383, 382, 1), _IgnoringTokenizer())
        assert (decoded.text, decoded.complete, decoded.utf8_valid) == ("", True, True)

    def test_check_names_each_failure_kind(self):
        from mlnorm.backends.ufal.inference import UfalGenerationFailure
        from mlnorm.profiles import get_profile

        profile = get_profile("ko")
        mi = _model_input("ㅋㅋㅋ", sent=20, word=14)
        tok = _IgnoringTokenizer()
        invalid = InferenceEngine._decode_plain_target(
            _ids(0, *_utf8_ids(("ㅋ" * 3).encode() + b"\xe3\x85"), 1), tok)
        with pytest.raises(UfalGenerationFailure, match="not valid UTF-8") as err:
            InferenceEngine._check_selected_decode(invalid, mi, profile, "plain")
        assert (err.value.kind, err.value.sentence_id, err.value.word_id) == (
            "invalid_utf8", 20, 14)

        unfinished = InferenceEngine._decode_plain_target(_ids(0, *_utf8_ids("ㅋㅋ")), tok)
        with pytest.raises(UfalGenerationFailure, match="did not finish") as err:
            InferenceEngine._check_selected_decode(unfinished, mi, profile, "plain")
        assert err.value.kind == "incomplete_generation"

        malformed = InferenceEngine._decode_plain_target(_ids(0, 3 + 97, 259, 1), tok)
        with pytest.raises(BackendContractError, match="cannot hold") as err:
            InferenceEngine._check_selected_decode(malformed, mi, profile, "plain")
        assert not isinstance(err.value, UfalGenerationFailure)


class TestPlainTextUnderSpanReader:
    """
    Content with no sentinel is a *format mismatch*, not an empty prediction.

    The first fix removed a `decode(skip_special_tokens=True)` fallback that
    was doing two jobs: wrongly rescuing a later span, and correctly handling
    plain-text targets. Removing it turned `als` into `""` — manufacturing the
    exact deletion the audit was written about.
    """

    def test_plain_text_is_not_reported_as_empty(self):
        seq = _ids(*_bytes_of("als"), 1)
        decoded = InferenceEngine._decode_span_target(seq, _FakeTokenizer())
        assert decoded.text == "als"
        assert decoded.content_without_span is True

    def test_eos_only_is_still_an_empty_prediction(self):
        decoded = InferenceEngine._decode_span_target(_ids(1), _FakeTokenizer())
        assert decoded.text == ""
        assert decoded.content_without_span is False

    def test_span_output_is_unaffected(self):
        seq = _ids(383, *_bytes_of("you"), 382, 1)
        decoded = InferenceEngine._decode_span_target(seq, _FakeTokenizer())
        assert decoded.text == "you"
        assert decoded.content_without_span is False

    def test_empty_first_span_still_wins_over_a_later_span(self):
        """The original U02 fix must survive this one."""
        seq = _ids(0, 383, 382, *_bytes_of("EXTRA"), 381, 1)
        decoded = InferenceEngine._decode_span_target(seq, _FakeTokenizer())
        assert decoded.text == ""
        assert decoded.content_without_span is False

    def test_strict_rejects_the_mismatch_with_a_pointer_to_the_fix(self):
        from mlnorm.profiles import get_profile

        decoded = DecodedOutput(
            text="als", complete=True, saw_span_start=False,
            saw_span_end=False, saw_eos=True, content_without_span=True,
        )
        mi = _model_input("als")
        with pytest.raises(BackendContractError, match="target_format='plain'"):
            InferenceEngine._check_selected_decode(
                decoded, mi, get_profile("de"), "span",
            )

    def test_plain_reader_accepts_the_same_sequence(self):
        seq = _ids(*_bytes_of("als"), 1)
        decoded = InferenceEngine._decode_plain_target(seq, _FakeTokenizer())
        assert decoded.text == "als"
        assert decoded.content_without_span is False


class TestCompletionOfSelectedCandidate:
    """
    Beam 0 is only the model's first choice; the postprocessor or a cleanup
    rule may select another. Checking beam 0 clears a truncated beam that then
    gets chosen.
    """

    def test_truncated_selected_beam_is_rejected(self):
        from mlnorm.profiles import get_profile

        truncated = DecodedOutput(
            text="abc", complete=False, saw_span_start=True,
            saw_span_end=False, saw_eos=False,
        )
        with pytest.raises(BackendContractError, match="did not finish"):
            InferenceEngine._check_selected_decode(
                truncated, _model_input("abcdef"), get_profile("de"), "span",
            )

    def test_complete_selected_beam_passes(self):
        from mlnorm.profiles import get_profile

        good = DecodedOutput(
            text="you", complete=True, saw_span_start=True,
            saw_span_end=True, saw_eos=True,
        )
        InferenceEngine._check_selected_decode(
            good, _model_input("u"), get_profile("de"), "span",
        )

    def test_error_names_the_slot(self):
        from mlnorm.profiles import get_profile

        truncated = DecodedOutput(
            text="ab", complete=False, saw_span_start=True,
            saw_span_end=False, saw_eos=False,
        )
        with pytest.raises(BackendContractError, match="sentence=3, token=7"):
            InferenceEngine._check_selected_decode(
                truncated, _model_input("abc", sent=3, word=7),
                get_profile("de"), "span",
            )


class TestTokenizerIsPerCheckpoint:
    def test_checkpoints_do_not_share_the_first_tokenizer(self, monkeypatch):
        from mlnorm.backends.ufal import inference as inf

        class _Tok:
            vocab_size = 384

            def __init__(self, source):
                self.source = source

            def convert_tokens_to_ids(self, token):
                return 259

        def fake(source, **kwargs):
            if source == "ufal/vi":
                raise OSError("no tokenizer files in this checkpoint")
            return _Tok(source)

        monkeypatch.setattr(inf.AutoTokenizer, "from_pretrained", fake)
        registry = inf.ModelRegistry(device="cpu")

        tok_de, src_de = registry._get_or_load_tokenizer("ufal/de")
        tok_vi, src_vi = registry._get_or_load_tokenizer("ufal/vi")

        assert src_de == "ufal/de"
        assert src_vi == inf.TOKENIZER_REPO_ID   # fell back to the base
        assert tok_de is not tok_vi

    def test_same_source_is_loaded_once(self, monkeypatch):
        from mlnorm.backends.ufal import inference as inf

        loads = []

        class _Tok:
            vocab_size = 384

        def fake(source, **kwargs):
            loads.append(source)
            return _Tok()

        monkeypatch.setattr(inf.AutoTokenizer, "from_pretrained", fake)
        registry = inf.ModelRegistry(device="cpu")
        first, _ = registry._get_or_load_tokenizer("ufal/de")
        again, _ = registry._get_or_load_tokenizer("ufal/de")
        assert first is again
        assert loads == ["ufal/de"]


class TestCompatibilityIsConfigurable:
    DECLARATION = {"whitespace": "legacy", "target_format": "plain",
                   "sentinel_id_0_model": 383}

    def test_backend_accepts_a_compatibility_map(self):
        backend = UfalBackend(compatibility_map={"ufal/de": dict(self.DECLARATION)})
        assert backend._compatibility_map["ufal/de"]["target_format"] == "plain"

    def test_backend_config_route_works(self):
        from mlnorm.backend import make_backend

        backend = make_backend(
            "ufal", compatibility_map={"ufal/de": dict(self.DECLARATION)},
        )
        assert backend._compatibility_map["ufal/de"]["whitespace"] == "legacy"

    def test_a_malformed_declaration_is_refused_when_the_backend_is_built(self):
        from mlnorm.backends.ufal.conventions import UfalConventionError

        with pytest.raises(UfalConventionError, match="unknown key"):
            UfalBackend(compatibility_map={"ufal/de": {**self.DECLARATION, "vocab": 384}})
        with pytest.raises(UfalConventionError, match="whitespace must be one of"):
            UfalBackend(compatibility_map={"ufal/de": {**self.DECLARATION, "whitespace": "tight"}})
        with pytest.raises(UfalConventionError, match="sentinel_id_0_model must be"):
            UfalBackend(compatibility_map={"ufal/de": {**self.DECLARATION, "sentinel_id_0_model": True}})

    def test_legacy_strips_whitespace_on_both_sides(self):
        """
        transformers 4.8.2 stripped whitespace on *both* sides of a string-form
        special token. Removing only the spaces inside the sentinel pair leaves
        two space bytes that the training encoding never had.
        """
        from mlnorm.backends.ufal.input_construction import build_sentinel_input

        sent = [_tok("das"), _tok("als"), _tok("gut")]
        assert build_sentinel_input(sent, 1, whitespace="spaced") == (
            "das <extra_id_0> als <extra_id_1> gut"
        )
        assert build_sentinel_input(sent, 1, whitespace="legacy") == (
            "das<extra_id_0>als<extra_id_1>gut"
        )

    @pytest.mark.parametrize("index, expected", [
        (0, "<extra_id_0>a<extra_id_1>b c d"),
        (2, "a b<extra_id_0>c<extra_id_1>d"),
        (3, "a b c<extra_id_0>d<extra_id_1>"),
    ], ids=["first", "middle", "last"])
    def test_legacy_at_sentence_edges(self, index, expected):
        """No stray space where a sentinel meets the sentence boundary."""
        from mlnorm.backends.ufal.input_construction import build_sentinel_input

        sent = [_tok("a"), _tok("b"), _tok("c"), _tok("d")]
        assert build_sentinel_input(sent, index, whitespace="legacy") == expected

    def test_legacy_single_token_sentence(self):
        from mlnorm.backends.ufal.input_construction import build_sentinel_input

        assert build_sentinel_input([_tok("x")], 0, whitespace="legacy") == (
            "<extra_id_0>x<extra_id_1>"
        )

    def test_unknown_whitespace_mode_is_rejected(self):
        from mlnorm.backends.ufal.input_construction import build_sentinel_input

        with pytest.raises(ValueError, match="unknown whitespace mode"):
            build_sentinel_input([_tok("a")], 0, whitespace="tight")

    def test_declared_convention_reaches_the_record(self):
        compat = ModelCompatibility(
            model_path="ufal/de", target_format="plain", whitespace="legacy",
        )
        assert compat.to_dict()["whitespace"] == "legacy"


class TestManifestKeepsBackendMetadata:
    def _registry_with(self, lang="de"):
        from mlnorm.backends.ufal.inference import ModelBundle, ModelRegistry

        registry = ModelRegistry(device="cpu")
        registry._lang_paths[lang] = "ufal/de"
        model = object()
        compat = ModelCompatibility(
            model_path="ufal/de", revision="abc123",
            tokenizer_source="ufal/de", target_format="plain",
            whitespace="legacy", needs_sentinel_remap=True,
        )
        registry._cache["ufal/de"] = ModelBundle(
            model=model, tokenizer=None, compat=compat,
        )
        # A real load records both; provenance outlives the weights cache.
        registry._compat_history["ufal/de"] = compat
        return registry

    def test_lazy_inference_still_reports_the_language(self):
        """predict() loads through the registry without calling load()."""
        backend = UfalBackend()
        backend._registry = self._registry_with()
        assert backend.loaded_languages() == ["de"]

    def test_provenance_survives_lru_eviction(self):
        """
        The weights cache evicts under memory pressure; a model it drops was
        still used. Losing its record leaves a manifest that names a language
        and cannot say which checkpoint served it.
        """
        from mlnorm.backends.ufal.inference import ModelBundle, ModelRegistry

        registry = ModelRegistry(device="cpu", max_models=3)
        backend = UfalBackend()
        backend._registry = registry

        for lang in ("de", "en", "vi", "id"):
            path = f"ufal/{lang}"
            registry._lang_paths[lang] = path
            while len(registry._cache) >= registry.max_models:
                _, evicted = registry._cache.popitem(last=False)
                registry._bundles.pop(id(evicted.model), None)
            model = object()
            compat = ModelCompatibility(model_path=path, revision=f"rev-{lang}")
            registry._cache[path] = ModelBundle(
                model=model, tokenizer=None, compat=compat,
            )
            registry._bundles[id(model)] = compat and ModelBundle(
                model=model, tokenizer=None, compat=compat,
            )
            registry._compat_history[path] = compat

        assert sorted(registry.cached_models()) == [
            "ufal/en", "ufal/id", "ufal/vi",
        ]
        # DE was evicted from the weights cache but still has provenance.
        assert backend.loaded_languages() == ["de", "en", "id", "vi"]
        assert backend.describe_source("de")["revision"] == "rev-de"

    def test_checkpoint_fields_survive_into_the_manifest(self):
        from mlnorm.cli.commands.normalize_tokens import _collect_artifact_info

        backend = UfalBackend()
        backend._registry = self._registry_with()

        class _Nz:
            def _ensure_backend(self):
                return backend

        artifact = _collect_artifact_info(_Nz(), "de")["artifact"]
        assert artifact["revision"] == "abc123"
        assert artifact["target_format"] == "plain"
        assert artifact["whitespace"] == "legacy"
        assert artifact["needs_sentinel_remap"] is True


class TestLlmResponseCoverage:
    """
    The LLM token protocol answers by slot address; coverage is checked on
    the whole response before any answer is used. The numbered-list parser
    these tests used to cover — which padded a missing slot with "" — is gone.
    """

    _EXPECTED = {(0, 0): "u", (0, 1): "go"}

    @staticmethod
    def _response(*items):
        return json.dumps({"items": [
            {"sid": sid, "id": slot, "src": src, "out": out}
            for sid, slot, src, out in items
        ]})

    def _parse(self, raw):
        from mlnorm.backends.llm.parsing import _parse_token_slot_response

        return _parse_token_slot_response(raw, self._EXPECTED, allow_deletion=False)

    def test_short_response_is_rejected(self):
        with pytest.raises(BackendContractError, match="not answered"):
            self._parse(self._response((0, 0, "u", "you")))

    def test_malformed_response_is_rejected(self):
        with pytest.raises(BackendContractError, match="not a single JSON object"):
            self._parse("###")

    def test_numbered_list_is_not_a_fallback(self):
        with pytest.raises(BackendContractError, match="not a single JSON object"):
            self._parse("1. you\n2. go")

    def test_duplicate_address_is_reported(self):
        with pytest.raises(BackendContractError, match="more than once"):
            self._parse(self._response(
                (0, 0, "u", "you"), (0, 0, "u", "yoo"), (0, 1, "go", "go"),
            ))

    def test_complete_response_passes(self):
        answers = self._parse(self._response(
            (0, 1, "go", "go"), (0, 0, "u", "you"),
        ))
        assert answers == {(0, 0): "you", (0, 1): "go"}


class TestEncoderLengthCeiling:
    def test_ceiling_is_opt_in(self):
        from mlnorm.backends.ufal.inference import InferenceEngine, ModelRegistry

        assert InferenceEngine(ModelRegistry(device="cpu")).max_encoded_length is None

    def test_backend_forwards_the_ceiling(self):
        backend = UfalBackend(max_encoded_length=2048)
        assert backend._max_encoded_length == 2048


# ---------------------------------------------------------------------------
# Round 3 — regressions found reviewing the second pass
# ---------------------------------------------------------------------------

def _two_beam_model(first_complete: str, second_truncated: str):
    """A model whose beam 0 finishes and whose beam 1 is cut short."""
    import torch
    from types import SimpleNamespace

    class _Model:
        config = SimpleNamespace(vocab_size=384)

        def generate(self, **kwargs):
            complete = [383] + _bytes_of(first_complete) + [382, 1]
            truncated = [383] + _bytes_of(second_truncated)
            # Pad to a rectangle, as generate() returns.
            width = max(len(complete), len(truncated))
            complete = complete + [0] * (width - len(complete))
            truncated = truncated + [0] * (width - len(truncated))
            return SimpleNamespace(
                sequences=torch.tensor([complete, truncated]),
                sequences_scores=torch.tensor([-0.1, -0.2]),
            )

    return _Model()


class _BatchTokenizer(_FakeTokenizer):
    def __call__(self, strings, **kwargs):
        import torch
        from types import SimpleNamespace

        return SimpleNamespace(
            input_ids=torch.tensor([[3, 4, 5]]),
            attention_mask=torch.tensor([[1, 1, 1]]),
        )


class TestCompletionFollowsCleanupSelection:
    """
    Cleanup — the dictionary pass in particular — can select a *different* beam
    than the postprocessor did. Validating the postprocessor's pick clears a
    truncated beam that is then returned as the prediction.
    """

    def _run(self, cleanup, strict=True):
        from mlnorm.backends.ufal.inference import InferenceEngine, ModelRegistry
        from mlnorm.postprocessor import AlnumPostprocessor
        from mlnorm.profiles import get_profile

        profile = get_profile("de")
        profile = type(profile)(**{**profile.__dict__, "beams": 2})
        engine = InferenceEngine(ModelRegistry(device="cpu"))
        return engine._run_batch(
            [_model_input("gud")], _two_beam_model("gut", "besser"),
            _BatchTokenizer(), profile, AlnumPostprocessor(bias=1.0),
            cleanup, enhance=True, strict=strict,
        )

    # Each fake says what decided its result, as CleanupRules.clean_with_source
    # does: the beam string the dictionary pass returned, or None when the
    # result rests on the postprocessor's pick (a safety rule rewrote it).
    class _PicksTruncated:
        def clean(self, raw, output, beam_pairs):
            return beam_pairs[1][0]

        def clean_with_source(self, raw, output, beam_pairs):
            return beam_pairs[1][0], beam_pairs[1][0]

        def safety_clean(self, raw, output):
            return output

    class _PicksComplete:
        def clean(self, raw, output, beam_pairs):
            return beam_pairs[0][0]

        def clean_with_source(self, raw, output, beam_pairs):
            return beam_pairs[0][0], beam_pairs[0][0]

        def safety_clean(self, raw, output):
            return output

    class _InventsAString:
        def clean(self, raw, output, beam_pairs):
            return "Gut"          # casing rule — matches no beam

        def clean_with_source(self, raw, output, beam_pairs):
            return "Gut", None

        def safety_clean(self, raw, output):
            return output

    class _SaysNothing:
        """Returns the truncated beam's string but cannot say what decided."""
        def clean(self, raw, output, beam_pairs):
            return beam_pairs[1][0]

        def safety_clean(self, raw, output):
            return output

    def test_truncated_beam_selected_by_cleanup_is_refused(self):
        with pytest.raises(BackendContractError, match="did not finish"):
            self._run(self._PicksTruncated())

    def test_complete_beam_selected_by_cleanup_passes(self):
        result = self._run(self._PicksComplete())
        assert result[0].output == "gut"

    def test_rule_invented_string_falls_back_to_the_model_candidate(self):
        """No beam produced it, so the candidate that fed the rule is checked."""
        result = self._run(self._InventsAString())
        assert result[0].output == "Gut"

    def test_lenient_mode_marks_the_truncated_beam_as_a_fallback(self):
        """strict=False no longer returns a prefix: the slot is a marked
        fallback (RAW text, source "fallback", failure recorded)."""
        result = self._run(self._PicksTruncated(), strict=False)
        assert result[0].output == "gud"
        assert result[0].source == "fallback"
        assert result[0].failure == "incomplete_generation"

    @pytest.mark.parametrize("strict", [True, False])
    def test_a_cleanup_that_cannot_name_its_source_stops_on_mixed_states(self, strict):
        """The result may rest on the postprocessor's pick (finished) or on the
        beam holding the string (truncated): no beam is chosen for the check."""
        with pytest.raises(BackendContractError, match="cannot tell which beam"):
            self._run(self._SaysNothing(), strict=strict)


class TestCompatibilityResolvedBeforeInput:
    """
    A load failure must not leave the input encoded one way and the manifest
    recording another. Falling back to a default here produced a run that
    looked clean and reproducible and was neither.
    """

    def test_predict_propagates_a_load_failure(self):
        backend = UfalBackend()

        class _Registry:
            def get_model(self, model_id, lang):
                raise RuntimeError("checkpoint temporarily unavailable")

        backend._registry = _Registry()
        backend._engine = object()          # _ensure_engine() must not rebuild

        with pytest.raises(RuntimeError, match="temporarily unavailable"):
            backend.predict([[_tok("als")]], "de", PredictOptions())

    def test_no_silent_default_remains_in_predict(self):
        """The swallowed-exception fallback is gone from the source."""
        import inspect

        source = inspect.getsource(UfalBackend.predict)
        assert 'whitespace = "spaced"' not in source


class TestLegacyWhitespaceMatchesReferenceIds:
    """
    Verified against the real tokenizer, not just the string form: in ByT5 a
    space is byte id 35, so the two conventions are different encoder inputs.
    """

    #: ids for 'das<extra_id_0>als<extra_id_1>gut' from the real ByT5
    #: tokenizer — what transformers 4.8.2 produced from the spaced string.
    REFERENCE = [103, 100, 118, 259, 100, 111, 118, 260, 106, 120, 119, 1]
    SPACED = [103, 100, 118, 35, 259, 35, 100, 111, 118, 35, 260, 35,
              106, 120, 119, 1]

    def _tokenizer(self):
        try:
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(
                "google/byt5-small", use_fast=False, local_files_only=True,
            )
        except Exception:                                     # noqa: BLE001
            pytest.skip("ByT5 tokenizer not available offline")

    def test_legacy_reproduces_the_reference_ids(self):
        from mlnorm.backends.ufal.input_construction import build_sentinel_input

        tokenizer = self._tokenizer()
        sent = [_tok("das"), _tok("als"), _tok("gut")]
        text = build_sentinel_input(sent, 1, whitespace="legacy")
        assert tokenizer(text, add_special_tokens=True).input_ids == self.REFERENCE

    def test_spaced_differs_by_exactly_the_space_bytes(self):
        from mlnorm.backends.ufal.input_construction import build_sentinel_input

        tokenizer = self._tokenizer()
        sent = [_tok("das"), _tok("als"), _tok("gut")]
        text = build_sentinel_input(sent, 1, whitespace="spaced")
        ids = tokenizer(text, add_special_tokens=True).input_ids
        assert ids == self.SPACED
        # Four extra bytes, all of them the space byte (35).
        assert len(ids) - len(self.REFERENCE) == 4
        assert [i for i in ids if i == 35] == [35] * 4


# ---------------------------------------------------------------------------
# Round 4 — legacy whitespace under --strip-punct
# ---------------------------------------------------------------------------

def _legacy_reference(words: list[str], target_index: int) -> str:
    """
    What transformers 4.8.2 produced from the spaced form.

    It rstripped the text before a string-form special token and lstripped the
    text after it, so *all* adjacent whitespace vanished — not one separator.
    Written independently of the implementation so the test compares against
    the rule, not against itself.
    """
    import re

    spaced = " ".join(
        words[:target_index]
        + ["<extra_id_0>", words[target_index], "<extra_id_1>"]
        + words[target_index + 1:]
    )
    out = re.sub(r"\s*<extra_id_0>\s*", "<extra_id_0>", spaced)
    return re.sub(r"\s*<extra_id_1>\s*", "<extra_id_1>", out)


class TestLegacyWhitespaceWithEmptySlots:
    """
    ``--strip-punct`` turns a punctuation-only token into an empty string, and
    ``" ".join`` then contributes a separator space that lands against the
    sentinel. The previous fix only removed the spaces written into the core,
    so 2,654 of German-GSD's 16,499 contexts still carried extra space bytes.
    """

    def _build(self, words: list[str], index: int) -> str:
        from mlnorm.backends.ufal.input_construction import build_sentinel_input

        return build_sentinel_input(
            [_tok(w) for w in words], index, whitespace="legacy",
        )

    @pytest.mark.parametrize("words, index, expected", [
        (["das", "", "als", "", "gut"], 2, "das<extra_id_0>als<extra_id_1>gut"),
        (["das", "", "", "als", "gut"], 3, "das<extra_id_0>als<extra_id_1>gut"),
        (["das", "", "gut"], 1, "das<extra_id_0><extra_id_1>gut"),
        (["", "als", "gut"], 1, "<extra_id_0>als<extra_id_1>gut"),
        (["das", "als", ""], 1, "das<extra_id_0>als<extra_id_1>"),
        (["das", "als", "gut"], 1, "das<extra_id_0>als<extra_id_1>gut"),
    ], ids=["empty-each-side", "consecutive-empties", "empty-target",
            "sentence-initial", "sentence-final", "no-empties"])
    def test_no_whitespace_touches_a_sentinel(self, words, index, expected):
        assert self._build(words, index) == expected

    def test_a_gap_inside_the_context_is_left_alone(self):
        """Only the sentinel boundary is stripped; the rest of the context is not."""
        assert self._build(["a", "", "b", "als", "c"], 3) == (
            "a  b<extra_id_0>als<extra_id_1>c"
        )

    @pytest.mark.parametrize("words, index", [
        (["das", "", "als", "", "gut"], 2),
        (["das", "", "", "als", "gut"], 3),
        (["das", "", "gut"], 1),
        (["", "als", "gut"], 1),
        (["das", "als", ""], 1),
    ])
    def test_matches_the_independently_derived_rule(self, words, index):
        assert self._build(words, index) == _legacy_reference(words, index)


class TestLegacyWhitespaceAtTheTokenizer:
    """
    String equality is what let the previous round's bug through: the form
    looked right and still encoded extra space bytes. These assert on ids.
    """

    def _tokenizer(self):
        try:
            from transformers import AutoTokenizer

            return AutoTokenizer.from_pretrained(
                "google/byt5-small", use_fast=False, local_files_only=True,
            )
        except Exception:                                     # noqa: BLE001
            pytest.skip("ByT5 tokenizer not available offline")

    def _ids(self, tokenizer, words, index):
        from mlnorm.backends.ufal.input_construction import build_sentinel_input

        text = build_sentinel_input(
            [_tok(w) for w in words], index, whitespace="legacy",
        )
        return tokenizer(text, add_special_tokens=True).input_ids

    def test_empty_slots_add_no_space_bytes(self):
        """Space is byte id 35 in ByT5; none may sit beside a sentinel."""
        tokenizer = self._tokenizer()
        with_empties = self._ids(tokenizer, ["das", "", "als", "", "gut"], 2)
        without = self._ids(tokenizer, ["das", "als", "gut"], 1)
        assert with_empties == without
        assert 35 not in with_empties        # no spaces at all in this fixture

    def test_consecutive_empties_add_no_space_bytes(self):
        tokenizer = self._tokenizer()
        assert self._ids(tokenizer, ["das", "", "", "als", "gut"], 3) == (
            self._ids(tokenizer, ["das", "als", "gut"], 1)
        )

    def test_ids_match_the_reference_encoding(self):
        tokenizer = self._tokenizer()
        words = ["das", "", "als", "", "gut"]
        reference = tokenizer(
            _legacy_reference(words, 2), add_special_tokens=True,
        ).input_ids
        assert self._ids(tokenizer, words, 2) == reference


class TestSpacedModeEmptySlotArtifact:
    """
    ``spaced`` has the same *class* of artifact and is deliberately unchanged.

    An empty slot leaves a double space that training data would not have
    contained. Unlike ``legacy`` there is no verified reference for what the
    spaced convention should do here, so the behaviour is pinned rather than
    guessed at — a change would alter predictions for every existing run.
    """

    def _build(self, words: list[str], index: int) -> str:
        from mlnorm.backends.ufal.input_construction import build_sentinel_input

        return build_sentinel_input(
            [_tok(w) for w in words], index, whitespace="spaced",
        )

    def test_empty_slots_currently_produce_double_spaces(self):
        assert self._build(["das", "", "als", "", "gut"], 2) == (
            "das  <extra_id_0> als <extra_id_1>  gut"
        )

    def test_without_empty_slots_spacing_is_single(self):
        assert self._build(["das", "als", "gut"], 1) == (
            "das <extra_id_0> als <extra_id_1> gut"
        )


class TestTiedWeightRepairReporting:
    """
    The three outcomes must stay distinguishable in the manifest: repaired,
    not needed, and could-not-verify. A repair that reports ``None`` reads as
    "unverified" and hides that the output projection was rebuilt.
    """

    def test_all_three_outcomes_are_reachable(self):
        import inspect
        import re

        from mlnorm.backends.ufal.inference import ModelRegistry

        source = inspect.getsource(ModelRegistry._fix_tied_lm_head)
        returns = set(re.findall(r"return (True|False|None)", source))
        assert returns == {"True", "False", "None"}

    def test_repair_branch_reports_success(self):
        """The branch that rewrites lm_head must return True, not fall through."""
        import inspect

        from mlnorm.backends.ufal.inference import ModelRegistry

        source = inspect.getsource(ModelRegistry._fix_tied_lm_head)
        marker = "model.config.tie_word_embeddings = False"
        assert marker in source
        after = source.split(marker, 1)[1]
        # The next statement after the repair is the report, not the handler.
        assert after.split("\n")[1].strip() == "return True"


# ---------------------------------------------------------------------------
# A checkpoint that cannot be loaded says why and what to do
# ---------------------------------------------------------------------------

class TestCheckpointAvailabilityMessages:
    def test_missing_local_checkpoint_directory(self, tmp_path):
        from mlnorm.normalizer import Normalizer
        nz = Normalizer("en", backend="ufal", model_map={"en": str(tmp_path / "missing")})
        with pytest.raises(FileNotFoundError,
                           match=r"checkpoint directory .* \(model_map\) does not exist"):
            nz.warmup("en")

    def test_empty_cache_offline_says_how_to_fetch_it(self, tmp_path, monkeypatch):
        from mlnorm.normalizer import Normalizer
        monkeypatch.setenv("MLNORM_NETWORK_POLICY", "offline")
        nz = Normalizer("en", backend="ufal", cache_dir=str(tmp_path / "empty-cache"))
        with pytest.raises(FileNotFoundError) as exc:
            nz.warmup("en")
        message = str(exc.value)
        assert "not in the local cache" in message and "'offline'" in message
        assert "mlnorm download --backend ufal --lang en" in message

    @pytest.mark.parametrize("where", ["local-directory", "cached-snapshot"])
    def test_a_checkpoint_that_fails_to_read_keeps_its_own_error(
            self, tmp_path, monkeypatch, where):
        # Not a cache miss: the "fetch it first" advice would send the user
        # after the wrong problem.
        import huggingface_hub
        from mlnorm.backends.ufal import inference
        from mlnorm.normalizer import Normalizer
        monkeypatch.setenv("MLNORM_NETWORK_POLICY", "offline")

        def unreadable(*args, **kwargs):
            raise OSError("simulated: the weights cannot be read")
        monkeypatch.setattr(inference.T5ForConditionalGeneration, "from_pretrained", unreadable)
        if where == "local-directory":
            ckpt = tmp_path / "ckpt"
            ckpt.mkdir()
            nz = Normalizer("en", backend="ufal", model_map={"en": str(ckpt)},
                            backend_config={"compatibility_map": {str(ckpt): {
                                "whitespace": "spaced", "target_format": "plain",
                                "sentinel_id_0_model": 259}}})
        else:
            monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                                lambda *a, **k: str(tmp_path / "config.json"))
            nz = Normalizer("en", backend="ufal", cache_dir=str(tmp_path / "cache"))
        with pytest.raises(OSError, match="simulated: the weights cannot be read") as exc:
            nz.warmup("en")
        assert "not in the local cache" not in str(exc.value)
