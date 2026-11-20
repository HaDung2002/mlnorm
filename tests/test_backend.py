"""Tests for backend contract types, ABC, and registry."""

import pytest
from mlnorm.backend import (
    Backend,
    BackendCapabilities,
    BackendContractError,
    Candidate,
    Context,
    PredictOptions,
    TextPrediction,
    TokenPrediction,
    apply_abstention,
    list_backends,
    make_backend,
    register_backend,
    validate_predictions,
    validate_text_predictions,
    _REGISTRY,
)
from mlnorm.models import Token, TokenKind


# ---------------------------------------------------------------------------
# Contract type tests
# ---------------------------------------------------------------------------

class TestCandidate:
    def test_frozen(self):
        c = Candidate(text="hello", score=0.9, source="model")
        with pytest.raises(AttributeError):
            c.text = "world"

    def test_fields(self):
        c = Candidate(text="", score=0.0, source="copy")
        assert c.text == ""
        assert c.score == 0.0
        assert c.source == "copy"

    def test_empty_text_for_merge(self):
        c = Candidate(text="", score=0.5, source="model")
        assert c.text == ""

    def test_split_text(self):
        c = Candidate(text="going to", score=0.8, source="model")
        assert c.text == "going to"


class TestTokenPrediction:
    def _make(self, text="hello", score=0.9):
        return TokenPrediction(
            token_index=0,
            candidates=[Candidate(text=text, score=score, source="model")],
            backend="test",
        )

    def test_output_property(self):
        pred = self._make("world", 0.8)
        assert pred.output == "world"

    def test_score_property(self):
        pred = self._make("world", 0.75)
        assert pred.score == 0.75

    def test_default_abstained_false(self):
        pred = self._make()
        assert pred.abstained is False

    def test_multiple_candidates(self):
        pred = TokenPrediction(
            token_index=0,
            candidates=[
                Candidate("best", 0.9, "model"),
                Candidate("good", 0.7, "model"),
                Candidate("ok", 0.3, "model"),
            ],
            backend="test",
        )
        assert pred.output == "best"
        assert pred.score == 0.9
        assert len(pred.candidates) == 3


class TestPredictOptions:
    def test_defaults(self):
        opt = PredictOptions()
        assert opt.bias is None
        assert opt.return_candidates is False
        assert opt.abstain_below is None
        assert opt.abstain_margin is None

    def test_custom_values(self):
        opt = PredictOptions(bias=1.3, abstain_below=0.5, abstain_margin=0.1)
        assert opt.bias == 1.3
        assert opt.abstain_below == 0.5
        assert opt.abstain_margin == 0.1


class TestBackendCapabilities:
    def test_token_granularity(self):
        cap = BackendCapabilities(
            granularity="token",
            provides_scores=True,
            provides_candidates=True,
            uses_sentence_context=False,
            requires_network=False,
            deterministic=True,
        )
        assert cap.granularity == "token"
        assert cap.languages is None  # default: all languages
        assert cap.batchable is True  # default

    def test_string_granularity(self):
        cap = BackendCapabilities(
            granularity="string",
            provides_scores=False,
            provides_candidates=False,
            uses_sentence_context=True,
            requires_network=True,
            deterministic=False,
            languages=frozenset({"en", "es"}),
        )
        assert cap.granularity == "string"
        assert cap.languages == frozenset({"en", "es"})
        assert cap.requires_network is True

    def test_frozen(self):
        cap = BackendCapabilities(
            granularity="token",
            provides_scores=True,
            provides_candidates=True,
            uses_sentence_context=False,
            requires_network=False,
            deterministic=True,
        )
        with pytest.raises(AttributeError):
            cap.granularity = "string"


class TestContext:
    def test_defaults(self):
        ctx = Context()
        assert ctx.doc_sentences is None
        assert ctx.sentence_index is None


# ---------------------------------------------------------------------------
# Backend ABC tests
# ---------------------------------------------------------------------------

class _DummyBackend(Backend):
    """Minimal backend for testing the ABC contract."""
    name = "dummy"
    capabilities = BackendCapabilities(
        granularity="token",
        provides_scores=True,
        provides_candidates=False,
        uses_sentence_context=False,
        requires_network=False,
        deterministic=True,
    )

    def predict(self, sentences, lang, options, context=None):
        result = []
        for sent in sentences:
            preds = []
            for i, tok in enumerate(sent):
                preds.append(TokenPrediction(
                    token_index=i,
                    candidates=[Candidate(tok.text, 1.0, "copy")],
                    backend=self.name,
                ))
            result.append(preds)
        return result


class TestBackendABC:
    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            Backend()

    def test_dummy_backend_instantiates(self):
        b = _DummyBackend()
        assert b.name == "dummy"
        assert b.capabilities.granularity == "token"

    def test_supports_all_languages_by_default(self):
        b = _DummyBackend()
        assert b.supports("en")
        assert b.supports("xx")

    def test_predict_returns_correct_shape(self):
        b = _DummyBackend()
        tok = Token(text="hello", kind=TokenKind.WORD, start=0, end=5,
                    space_after=True)
        result = b.predict([[tok]], "en", PredictOptions())
        assert len(result) == 1
        assert len(result[0]) == 1
        assert result[0][0].output == "hello"

    def test_predict_string_raises_by_default(self):
        b = _DummyBackend()
        tok = Token(text="hello", kind=TokenKind.WORD, start=0, end=5,
                    space_after=True)
        with pytest.raises(NotImplementedError):
            b.predict_string([[tok]], "en")

    def test_load_unload_are_noops(self):
        b = _DummyBackend()
        b.load("en")
        b.unload("en")


# ---------------------------------------------------------------------------
# Registry tests
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_ufal_is_registered(self):
        # Trigger registration by importing backends
        import mlnorm.backends  # noqa: F401
        assert "ufal" in _REGISTRY

    def test_make_backend_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown backend"):
            make_backend("nonexistent_backend_xyz")

    def test_list_backends_includes_ufal(self):
        import mlnorm.backends  # noqa: F401
        backends = list_backends()
        assert "ufal" in backends

    def test_register_custom_backend(self):
        @register_backend("_test_custom")
        class _CustomBackend(Backend):
            name = "_test_custom"
            capabilities = BackendCapabilities(
                granularity="token",
                provides_scores=False,
                provides_candidates=False,
                uses_sentence_context=False,
                requires_network=False,
                deterministic=True,
            )
            def predict(self, sentences, lang, options, context=None):
                return [[] for _ in sentences]

        b = make_backend("_test_custom")
        assert b.name == "_test_custom"

        # Cleanup
        del _REGISTRY["_test_custom"]


# ---------------------------------------------------------------------------
# Abstention tests
# ---------------------------------------------------------------------------

class TestApplyAbstention:
    def _pred(self, text, score, raw_text="hello", extra_candidates=None):
        candidates = [Candidate(text, score, "model")]
        if extra_candidates:
            candidates.extend(extra_candidates)
        return TokenPrediction(
            token_index=0, candidates=candidates, backend="test"
        )

    def test_no_abstention_when_already_copy(self):
        pred = self._pred("hello", 0.1)
        opt = PredictOptions(abstain_below=0.5)
        result = apply_abstention(pred, "hello", opt)
        assert result.output == "hello"
        assert result.abstained is False

    def test_abstain_below_triggers(self):
        pred = self._pred("world", 0.3)
        opt = PredictOptions(abstain_below=0.5)
        result = apply_abstention(pred, "hello", opt)
        assert result.output == "hello"
        assert result.abstained is True

    def test_abstain_below_does_not_trigger_above_threshold(self):
        pred = self._pred("world", 0.8)
        opt = PredictOptions(abstain_below=0.5)
        result = apply_abstention(pred, "hello", opt)
        assert result.output == "world"
        assert result.abstained is False

    def test_abstain_margin_triggers(self):
        pred = self._pred(
            "world", 0.8,
            extra_candidates=[Candidate("hello", 0.75, "model")]
        )
        opt = PredictOptions(abstain_margin=0.1)
        result = apply_abstention(pred, "hello", opt)
        assert result.output == "hello"
        assert result.abstained is True

    def test_abstain_margin_does_not_trigger_large_gap(self):
        pred = self._pred(
            "world", 0.9,
            extra_candidates=[Candidate("hello", 0.3, "model")]
        )
        opt = PredictOptions(abstain_margin=0.1)
        result = apply_abstention(pred, "hello", opt)
        assert result.output == "world"
        assert result.abstained is False

    def test_no_abstention_when_disabled(self):
        pred = self._pred("world", 0.1)
        opt = PredictOptions()  # both thresholds None
        result = apply_abstention(pred, "hello", opt)
        assert result.output == "world"
        assert result.abstained is False

    def test_margin_skipped_when_copy_score_unknown(self):
        """
        An unknown copy score disables the margin check, it does not fake 0.0.

        Treating "no identity score" as 0.0 silently turned abstain_margin
        into an absolute threshold on the backend's own score scale, so the
        same setting meant different things on UFAL (log-probs, identity
        beam available) and MFR/LLM (single candidate).
        """
        pred = self._pred("world", 0.8)  # no copy candidate, no copy_score
        opt = PredictOptions(abstain_margin=0.9)
        result = apply_abstention(pred, "hello", opt)
        assert result.output == "world"
        assert result.abstained is False

    def test_margin_uses_explicit_copy_score(self):
        """copy_score is honoured even with a single candidate."""
        pred = TokenPrediction(
            token_index=0,
            candidates=[Candidate("world", 0.8, "model")],
            backend="test",
            copy_score=0.75,
        )
        opt = PredictOptions(abstain_margin=0.1)
        result = apply_abstention(pred, "hello", opt)
        assert result.output == "hello"
        assert result.abstained is True

    def test_explicit_copy_score_allows_change(self):
        """A wide margin against a real copy score keeps the change."""
        pred = TokenPrediction(
            token_index=0,
            candidates=[Candidate("world", 0.9, "model")],
            backend="test",
            copy_score=0.3,
        )
        opt = PredictOptions(abstain_margin=0.1)
        result = apply_abstention(pred, "hello", opt)
        assert result.output == "world"
        assert result.abstained is False

    def test_abstain_below_works_without_copy_score(self):
        """abstain_below needs no identity score and is unaffected."""
        pred = self._pred("world", 0.3)
        opt = PredictOptions(abstain_below=0.5)
        result = apply_abstention(pred, "hello", opt)
        assert result.output == "hello"
        assert result.abstained is True

    def test_abstention_keeps_single_candidate_contract(self):
        """Without return_candidates, an abstained prediction has one candidate."""
        pred = self._pred("world", 0.3)
        opt = PredictOptions(abstain_below=0.5)
        result = apply_abstention(pred, "hello", opt)
        assert len(result.candidates) == 1
        assert result.candidates[0].source == "copy"

    def test_abstention_keeps_rejected_candidate_when_requested(self):
        """With return_candidates, the rejected prediction survives as a runner-up."""
        pred = self._pred("world", 0.3)
        opt = PredictOptions(abstain_below=0.5, return_candidates=True)
        result = apply_abstention(pred, "hello", opt)
        assert result.output == "hello"
        assert [c.text for c in result.alternatives] == ["world"]


# ---------------------------------------------------------------------------
# Contract validation
# ---------------------------------------------------------------------------

class TestValidatePredictions:
    def _sent(self, *words):
        return [
            Token(text=w, kind=TokenKind.WORD, start=i, end=i + len(w),
                  space_after=True)
            for i, w in enumerate(words)
        ]

    def _preds(self, *texts, start=0):
        return [
            TokenPrediction(i + start, [Candidate(t, 1.0, "x")], "b")
            for i, t in enumerate(texts)
        ]

    def test_valid_input_passes_through(self):
        sent = self._sent("a", "b")
        out = validate_predictions([sent], [self._preds("a", "b")], "b")
        assert [p.output for p in out[0]] == ["a", "b"]

    def test_sorts_by_token_index(self):
        sent = self._sent("a", "b")
        preds = list(reversed(self._preds("a", "b")))
        out = validate_predictions([sent], [preds], "b")
        assert [p.token_index for p in out[0]] == [0, 1]

    def test_empty_sentence_takes_empty_predictions(self):
        out = validate_predictions([[]], [[]], "b")
        assert out == [[]]

    def test_non_list_result_rejected(self):
        with pytest.raises(BackendContractError, match="expected a list"):
            validate_predictions([self._sent("a")], None, "b")

    def test_sentence_count_mismatch_rejected(self):
        with pytest.raises(BackendContractError, match="one prediction list per input sentence"):
            validate_predictions([self._sent("a"), self._sent("b")],
                                 [self._preds("a")], "b")

    def test_token_count_mismatch_rejected(self):
        with pytest.raises(BackendContractError, match="silently truncate"):
            validate_predictions([self._sent("a", "b")], [self._preds("a")], "b")

    def test_bool_index_rejected(self):
        sent = self._sent("a")
        preds = [TokenPrediction(True, [Candidate("a", 1.0, "x")], "b")]
        with pytest.raises(BackendContractError, match="expected int"):
            validate_predictions([sent], [preds], "b")

    def test_wrong_type_rejected(self):
        with pytest.raises(BackendContractError, match="expected TokenPrediction"):
            validate_predictions([self._sent("a")], [["not a prediction"]], "b")

    def test_error_message_names_backend_and_sentence(self):
        with pytest.raises(BackendContractError, match=r"Backend 'my_plugin', sentence 1"):
            validate_predictions(
                [self._sent("a"), self._sent("b", "c")],
                [self._preds("a"), self._preds("b")],
                "my_plugin",
            )


class TestValidateTextPredictions:
    def _sent(self, *words):
        return [
            Token(text=w, kind=TokenKind.WORD, start=i, end=i + len(w),
                  space_after=True)
            for i, w in enumerate(words)
        ]

    def _derived(self, *texts):
        return [
            TokenPrediction(i, [Candidate(t, 1.0, "llm")], "b")
            for i, t in enumerate(texts)
        ]

    def test_valid_passes(self):
        out = validate_text_predictions(
            [self._sent("a")],
            [TextPrediction(text="A", derived_tokens=self._derived("A"))],
            "b",
        )
        assert out[0].text == "A"

    def test_no_token_view_must_declare_unavailable(self):
        out = validate_text_predictions(
            [self._sent("a")],
            [TextPrediction(text="A", alignment_fidelity="unavailable")],
            "b",
        )
        assert out[0].derived_tokens == []

    def test_derived_without_tokens_rejected(self):
        """Claiming a token view without supplying one is a contract break."""
        with pytest.raises(BackendContractError, match="no derived_tokens"):
            validate_text_predictions(
                [self._sent("a")], [TextPrediction(text="A")], "b",
            )

    def test_tokens_with_unavailable_fidelity_rejected(self):
        bad = TextPrediction(
            text="A", derived_tokens=self._derived("A"),
            alignment_fidelity="unavailable",
        )
        with pytest.raises(BackendContractError, match="declared alignment_fidelity"):
            validate_text_predictions([self._sent("a")], [bad], "b")

    def test_unknown_fidelity_rejected(self):
        """A bogus fidelity must not reach NormalizationResult."""
        bad = TextPrediction(
            text="A", derived_tokens=self._derived("A"),
            alignment_fidelity="bogus",
        )
        with pytest.raises(BackendContractError, match="expected one of"):
            validate_text_predictions([self._sent("a")], [bad], "b")

    def test_non_finite_score_rejected(self):
        bad = TextPrediction(
            text="A", score=float("inf"), derived_tokens=self._derived("A"),
        )
        with pytest.raises(BackendContractError, match="expected a finite number"):
            validate_text_predictions([self._sent("a")], [bad], "b")

    def test_none_score_allowed(self):
        out = validate_text_predictions(
            [self._sent("a")],
            [TextPrediction(text="A", score=None, derived_tokens=self._derived("A"))],
            "b",
        )
        assert out[0].score is None

    def test_non_list_derived_tokens_rejected(self):
        bad = TextPrediction(text="A", derived_tokens=None)
        with pytest.raises(BackendContractError, match="expected a list"):
            validate_text_predictions([self._sent("a")], [bad], "b")

    def test_empty_sentence_needs_no_token_view(self):
        out = validate_text_predictions([[]], [TextPrediction(text="")], "b")
        assert out[0].text == ""

    def test_count_mismatch_rejected(self):
        with pytest.raises(BackendContractError, match="one per sentence"):
            validate_text_predictions(
                [self._sent("a"), self._sent("b")],
                [TextPrediction(text="A")],
                "b",
            )

    def test_non_string_text_rejected(self):
        with pytest.raises(BackendContractError, match="non-string text"):
            validate_text_predictions(
                [self._sent("a")], [TextPrediction(text=None)], "b",
            )

    def test_derived_tokens_are_validated(self):
        bad = TextPrediction(
            text="A",
            derived_tokens=[TokenPrediction(7, [Candidate("A", 1.0, "x")], "b")],
        )
        with pytest.raises(BackendContractError, match="outside the valid range"):
            validate_text_predictions([self._sent("a")], [bad], "b")


class TestCapabilityNaming:
    def _caps(self, **overrides):
        base = dict(
            granularity="token", provides_scores=True, provides_candidates=False,
            uses_sentence_context=True, requires_network=False, deterministic=True,
        )
        base.update(overrides)
        return BackendCapabilities(**base)

    def test_document_context_defaults_off(self):
        assert self._caps().supports_document_context is False

    def test_legacy_alias_reads_sentence_context(self):
        assert self._caps(uses_sentence_context=True).supports_context is True
        assert self._caps(uses_sentence_context=False).supports_context is False

    def test_two_notions_are_independent(self):
        cap = self._caps(uses_sentence_context=False, supports_document_context=True)
        assert cap.uses_sentence_context is False
        assert cap.supports_document_context is True


class TestPredictTextDefault:
    def test_default_adapts_predict_string(self):
        class _StringBackend(Backend):
            name = "strs"
            capabilities = BackendCapabilities(
                granularity="string", provides_scores=False,
                provides_candidates=False, uses_sentence_context=True,
                requires_network=False, deterministic=True,
                alignment_fidelity="unavailable",
            )

            def predict(self, sentences, lang, options, context=None):
                raise NotImplementedError

            def predict_string(self, sentences, lang):
                return ["normalized"] * len(sentences)

        tok = Token(text="x", kind=TokenKind.WORD, start=0, end=1, space_after=False)
        out = _StringBackend().predict_text([[tok]], "en")
        assert out[0].text == "normalized"
        assert out[0].alignment_fidelity == "unavailable"
        assert out[0].derived_tokens == []

    def test_default_raises_for_token_backend(self):
        b = _DummyBackend()
        tok = Token(text="x", kind=TokenKind.WORD, start=0, end=1, space_after=False)
        with pytest.raises(NotImplementedError):
            b.predict_text([[tok]], "en")
