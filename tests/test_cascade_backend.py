"""Tests for CascadeBackend — per-token routing, provenance, and stage parsing (Phase 4)."""

from __future__ import annotations

import pytest

from mlnorm.backend import (
    Backend,
    BackendCapabilities,
    BackendContractError,
    Candidate,
    Context,
    PredictOptions,
    TokenPrediction,
    _REGISTRY,
    register_backend,
)
from mlnorm.backends.cascade import CascadeBackend, _parse_stages
from mlnorm.models import Token, TokenKind


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tok(text, start=0, end=None, space_after=True):
    return Token(
        text=text,
        kind=TokenKind.WORD,
        start=start,
        end=end if end is not None else start + len(text),
        space_after=space_after,
    )


class FixedBackend(Backend):
    """A test backend that returns pre-configured predictions."""

    name = "fixed"
    capabilities = BackendCapabilities(
        granularity="token",
        provides_scores=True,
        provides_candidates=False,
        uses_sentence_context=False,
        requires_network=False,
        deterministic=True,
    )

    def __init__(self, *, predictions=None, score=1.0, **kwargs):
        # predictions: dict[str, (str, float)] mapping raw text -> (output, score)
        self._predictions = predictions or {}
        self._default_score = score

    def predict(self, sentences, lang, options, context=None):
        result = []
        for sent in sentences:
            preds = []
            for i, tok in enumerate(sent):
                if tok.text in self._predictions:
                    out, sc = self._predictions[tok.text]
                    cand = Candidate(out, sc, "fixed")
                else:
                    cand = Candidate(tok.text, self._default_score, "copy")
                preds.append(TokenPrediction(i, [cand], self.name))
            result.append(preds)
        return result


# Register the test backend so CascadeBackend can instantiate it
_REGISTRY["fixed_hi"] = lambda **kw: FixedBackend(
    predictions={"u": ("you", 0.99), "2": ("to", 0.98)}, score=0.5, **kw
)
_REGISTRY["fixed_lo"] = lambda **kw: FixedBackend(
    predictions={"bussin": ("bussin_lo", 0.3)}, score=0.1, **kw
)
_REGISTRY["fixed_catch_all"] = lambda **kw: FixedBackend(
    predictions={"bussin": ("bussin_final", 0.8), "fr": ("for", 0.7)},
    score=0.6, **kw,
)


class StringBackend(Backend):
    """A test backend with string granularity (not token)."""
    name = "string_test"
    capabilities = BackendCapabilities(
        granularity="string",
        provides_scores=True,
        provides_candidates=False,
        uses_sentence_context=False,
        requires_network=False,
        deterministic=True,
    )

    def predict(self, sentences, lang, options, context=None):
        return [[TokenPrediction(0, [Candidate("x", 1.0, "test")], self.name)]
                for _ in sentences]

_REGISTRY["string_test"] = lambda **kw: StringBackend(**kw)


class NoScoreBackend(Backend):
    """A test backend that does not provide scores."""
    name = "noscore_test"
    capabilities = BackendCapabilities(
        granularity="token",
        provides_scores=False,
        provides_candidates=False,
        uses_sentence_context=False,
        requires_network=False,
        deterministic=True,
    )

    def predict(self, sentences, lang, options, context=None):
        result = []
        for sent in sentences:
            preds = [TokenPrediction(i, [Candidate(t.text, 0.0, "copy")], self.name)
                     for i, t in enumerate(sent)]
            result.append(preds)
        return result

_REGISTRY["noscore_test"] = lambda **kw: NoScoreBackend(**kw)


# ---------------------------------------------------------------------------
# Test _parse_stages
# ---------------------------------------------------------------------------

class TestParseStages:
    def test_tuple_form(self):
        stages = [("mfr", {"min_confidence": 0.95})]
        parsed = _parse_stages(stages)
        assert len(parsed) == 1
        name, cfg, min_conf = parsed[0]
        assert name == "mfr"
        assert min_conf == 0.95
        assert "min_confidence" not in cfg  # extracted

    def test_dict_form(self):
        stages = [{"name": "mfr", "min_confidence": 0.95, "table_dir": "/data"}]
        parsed = _parse_stages(stages)
        name, cfg, min_conf = parsed[0]
        assert name == "mfr"
        assert min_conf == 0.95
        assert cfg == {"table_dir": "/data"}

    def test_dict_form_backend_key(self):
        stages = [{"backend": "ufal", "min_confidence": 0.7}]
        parsed = _parse_stages(stages)
        assert parsed[0][0] == "ufal"

    def test_no_threshold(self):
        stages = [("llm", {"provider": "local", "model": "Qwen2.5-72B-Instruct"})]
        parsed = _parse_stages(stages)
        assert parsed[0][2] is None  # no min_confidence

    def test_multiple_stages(self):
        stages = [
            ("mfr", {"min_confidence": 0.95}),
            {"name": "ufal", "min_confidence": 0.7},
            ("llm", {"provider": "local", "model": "Qwen2.5-72B-Instruct"}),
        ]
        parsed = _parse_stages(stages)
        assert len(parsed) == 3
        assert parsed[0][0] == "mfr"
        assert parsed[1][0] == "ufal"
        assert parsed[2][0] == "llm"

    def test_invalid_tuple_length(self):
        with pytest.raises(ValueError, match="Tuple-form stage"):
            _parse_stages([("a", "b", "c")])

    def test_dict_missing_name(self):
        with pytest.raises(ValueError, match="must have a 'name'"):
            _parse_stages([{"min_confidence": 0.5}])

    def test_invalid_entry(self):
        with pytest.raises(ValueError, match="Invalid stage config"):
            _parse_stages([42])


# ---------------------------------------------------------------------------
# Test CascadeBackend registration and attributes
# ---------------------------------------------------------------------------

class TestCascadeBackendAttributes:
    def test_registered(self):
        assert "cascade" in _REGISTRY
        assert _REGISTRY["cascade"] is CascadeBackend

    def test_name(self):
        b = CascadeBackend(stages=[("fixed_hi", {})])
        assert b.name == "cascade"

    def test_capabilities_default(self):
        b = CascadeBackend(stages=[("fixed_hi", {})])
        cap = b.capabilities
        assert cap.granularity == "token"
        assert cap.provides_scores is True
        assert cap.batchable is True

    def test_requires_stages(self):
        with pytest.raises(ValueError, match="requires a non-empty"):
            CascadeBackend(stages=[])

    def test_requires_stages_kwarg(self):
        with pytest.raises(ValueError, match="requires a non-empty"):
            CascadeBackend()


# ---------------------------------------------------------------------------
# Test CascadeBackend prediction routing
# ---------------------------------------------------------------------------

class TestCascadeBackendPredict:
    def test_single_stage_backstop(self):
        """Single stage with no threshold accepts everything."""
        b = CascadeBackend(stages=[("fixed_hi", {})])
        tokens = [_tok("u"), _tok("ok", space_after=False)]
        result = b.predict([tokens], "en", PredictOptions())

        assert len(result) == 1
        assert len(result[0]) == 2
        assert result[0][0].output == "you"
        assert result[0][0].backend == "cascade:fixed"
        assert result[0][1].output == "ok"

    def test_two_stage_routing(self):
        """High-confidence stage handles known tokens; backstop handles rest."""
        b = CascadeBackend(stages=[
            ("fixed_hi", {"min_confidence": 0.9}),
            ("fixed_catch_all", {}),
        ])
        tokens = [
            _tok("u", 0, 1),       # fixed_hi: score=0.99 >= 0.9 -> accepted
            _tok("bussin", 2, 8),  # fixed_hi: score=0.5 < 0.9 -> deferred to catch_all
            _tok("fr", 9, 11, space_after=False),  # fixed_hi: score=0.5 < 0.9 -> deferred
        ]
        result = b.predict([tokens], "en", PredictOptions())

        preds = result[0]
        # "u" handled by first stage
        assert preds[0].output == "you"
        assert preds[0].backend == "cascade:fixed"

        # "bussin" deferred to catch_all
        assert preds[1].output == "bussin_final"
        assert preds[1].backend == "cascade:fixed"

        # "fr" deferred to catch_all
        assert preds[2].output == "for"
        assert preds[2].backend == "cascade:fixed"

    def test_three_stage_routing(self):
        """Tokens cascade through until accepted."""
        b = CascadeBackend(stages=[
            ("fixed_hi", {"min_confidence": 0.9}),
            ("fixed_lo", {"min_confidence": 0.5}),
            ("fixed_catch_all", {}),
        ])
        tokens = [
            _tok("u", 0, 1),       # stage 1: 0.99 >= 0.9 -> accepted
            _tok("bussin", 2, 8),  # stage 1: 0.5 < 0.9, stage 2: 0.3 < 0.5, stage 3: accepted
        ]
        result = b.predict([tokens], "en", PredictOptions())
        preds = result[0]

        assert preds[0].output == "you"
        assert preds[1].output == "bussin_final"  # from catch_all (stage 3)

    def test_all_frozen_early_exit(self):
        """If all tokens are accepted by stage 1, later stages are skipped."""
        b = CascadeBackend(stages=[
            ("fixed_hi", {}),  # no threshold -> accepts everything
            ("fixed_catch_all", {}),
        ])
        tokens = [_tok("u"), _tok("2", space_after=False)]
        result = b.predict([tokens], "en", PredictOptions())

        # Both handled by first stage
        assert all(p.backend == "cascade:fixed" for p in result[0])

    def test_empty_sentences(self):
        b = CascadeBackend(stages=[("fixed_hi", {})])
        assert b.predict([], "en", PredictOptions()) == []

    def test_empty_sentence(self):
        b = CascadeBackend(stages=[("fixed_hi", {})])
        result = b.predict([[]], "en", PredictOptions())
        assert len(result) == 1
        assert result[0] == []

    def test_multiple_sentences(self):
        b = CascadeBackend(stages=[("fixed_hi", {})])
        sentences = [
            [_tok("u", 0, 1)],
            [_tok("2", 0, 1), _tok("ok", 2, 4, space_after=False)],
        ]
        result = b.predict(sentences, "en", PredictOptions())
        assert len(result) == 2
        assert result[0][0].output == "you"
        assert result[1][0].output == "to"
        assert result[1][1].output == "ok"

    def test_provenance_prefix(self):
        """All predictions have 'cascade:' provenance prefix."""
        b = CascadeBackend(stages=[("fixed_hi", {})])
        tokens = [_tok("u")]
        result = b.predict([tokens], "en", PredictOptions())
        assert result[0][0].backend.startswith("cascade:")

    def test_token_index_preserved(self):
        b = CascadeBackend(stages=[("fixed_hi", {})])
        tokens = [_tok("a", 0), _tok("b", 2), _tok("c", 4, space_after=False)]
        result = b.predict([tokens], "en", PredictOptions())
        for i, pred in enumerate(result[0]):
            assert pred.token_index == i


# ---------------------------------------------------------------------------
# Test CascadeBackend provenance_summary
# ---------------------------------------------------------------------------

class TestCascadeProvenanceSummary:
    def test_summary(self):
        b = CascadeBackend(stages=[
            ("fixed_hi", {"min_confidence": 0.9}),
            ("fixed_catch_all", {}),
        ])
        tokens = [
            _tok("u", 0, 1),       # stage 1
            _tok("bussin", 2, 8),  # stage 2
            _tok("fr", 9, 11, space_after=False),  # stage 2
        ]
        result = b.predict([tokens], "en", PredictOptions())
        summary = b.provenance_summary(result)
        assert "cascade:fixed" in summary
        total = sum(summary.values())
        assert total == 3


# ---------------------------------------------------------------------------
# Test CascadeBackend lifecycle
# ---------------------------------------------------------------------------

class TestCascadeBackendLifecycle:
    def test_supports_all_languages(self):
        b = CascadeBackend(stages=[("fixed_hi", {})])
        assert b.supports("en")
        assert b.supports("vi")

    def test_lazy_init(self):
        b = CascadeBackend(stages=[("fixed_hi", {})])
        assert b._stages is None  # not yet initialized
        b.predict([[_tok("test")]], "en", PredictOptions())
        assert b._stages is not None  # now initialized

    def test_unload(self):
        b = CascadeBackend(stages=[("fixed_hi", {})])
        b.predict([[_tok("test")]], "en", PredictOptions())
        b.unload("en")  # should not raise


# ---------------------------------------------------------------------------
# Test CascadeBackend capabilities recomputation
# ---------------------------------------------------------------------------

class TestCascadeCapabilities:
    def test_deterministic_when_all_deterministic(self):
        b = CascadeBackend(stages=[("fixed_hi", {})])
        # Trigger lazy init
        b.predict([[_tok("x")]], "en", PredictOptions())
        assert b.capabilities.deterministic is True

    def test_network_false_when_all_local(self):
        b = CascadeBackend(stages=[("fixed_hi", {})])
        b.predict([[_tok("x")]], "en", PredictOptions())
        assert b.capabilities.requires_network is False


# ---------------------------------------------------------------------------
# Test CascadeBackend validation
# ---------------------------------------------------------------------------

class TestCascadeValidation:
    def test_rejects_string_granularity_stage(self):
        """String-granularity backends must be rejected in cascade."""
        b = CascadeBackend(stages=[("string_test", {})])
        with pytest.raises(ValueError, match="token-granularity"):
            b.predict([[_tok("x")]], "en", PredictOptions())

    def test_rejects_min_confidence_without_scores(self):
        """A stage with min_confidence but provides_scores=False must fail."""
        b = CascadeBackend(stages=[
            ("noscore_test", {"min_confidence": 0.5}),
            ("fixed_hi", {}),
        ])
        with pytest.raises(ValueError, match="provides_scores"):
            b.predict([[_tok("x")]], "en", PredictOptions())

    def test_warns_unreachable_stage_logging(self, caplog):
        """Non-final stage without min_confidence logs a warning."""
        with caplog.at_level("WARNING"):
            b = CascadeBackend(stages=[
                ("fixed_hi", {}),         # no threshold
                ("fixed_catch_all", {}),  # unreachable
            ])
            b.predict([[_tok("x")]], "en", PredictOptions())

        assert any("unreachable" in r.message for r in caplog.records)

    def test_noscore_backend_without_threshold_is_ok(self):
        """A stage without min_confidence doesn't need scores."""
        b = CascadeBackend(stages=[("noscore_test", {})])
        result = b.predict([[_tok("x")]], "en", PredictOptions())
        assert len(result[0]) == 1


# ---------------------------------------------------------------------------
# Test sentence-level residue filtering
# ---------------------------------------------------------------------------

class TestSentenceLevelResidue:
    def test_fully_resolved_sentences_skipped(self):
        """Sentences where all tokens are frozen should not be sent to later stages."""
        # Track how many sentences each stage receives
        call_counts = {"stage1": 0, "stage2": 0}

        class CountingBackend(Backend):
            name = "counting"
            capabilities = BackendCapabilities(
                granularity="token", provides_scores=True,
                provides_candidates=False, uses_sentence_context=False,
                requires_network=False, deterministic=True,
            )

            def __init__(self, *, stage_name, score=1.0, **kw):
                self._stage_name = stage_name
                self._score = score

            def predict(self, sentences, lang, options, context=None):
                call_counts[self._stage_name] = len(sentences)
                result = []
                for sent in sentences:
                    preds = [
                        TokenPrediction(i, [Candidate(t.text, self._score, "test")],
                                        self.name)
                        for i, t in enumerate(sent)
                    ]
                    result.append(preds)
                return result

        _REGISTRY["counting_hi"] = lambda **kw: CountingBackend(stage_name="stage1", score=0.99, **kw)
        _REGISTRY["counting_lo"] = lambda **kw: CountingBackend(stage_name="stage2", score=0.5, **kw)

        try:
            b = CascadeBackend(stages=[
                ("counting_hi", {"min_confidence": 0.9}),
                ("counting_lo", {}),
            ])
            sentences = [
                [_tok("a", 0, 1), _tok("b", 2, 3)],  # all tokens score 0.99 >= 0.9 → fully resolved
                [_tok("c", 0, 1)],                      # also fully resolved
            ]
            b.predict(sentences, "en", PredictOptions())

            assert call_counts["stage1"] == 2  # both sentences sent to stage 1
            assert call_counts["stage2"] == 0  # no sentences need stage 2
        finally:
            del _REGISTRY["counting_hi"]
            del _REGISTRY["counting_lo"]

    def test_partial_sentences_forwarded(self):
        """Only sentences with pending tokens should reach later stages."""
        call_counts = {}

        class TrackingBackend(Backend):
            name = "tracking"
            capabilities = BackendCapabilities(
                granularity="token", provides_scores=True,
                provides_candidates=False, uses_sentence_context=False,
                requires_network=False, deterministic=True,
            )

            def __init__(self, *, stage_name, predictions=None, default_score=0.5, **kw):
                self._stage_name = stage_name
                self._predictions = predictions or {}
                self._default_score = default_score

            def predict(self, sentences, lang, options, context=None):
                call_counts[self._stage_name] = len(sentences)
                result = []
                for sent in sentences:
                    preds = []
                    for i, t in enumerate(sent):
                        if t.text in self._predictions:
                            out, sc = self._predictions[t.text]
                        else:
                            out, sc = t.text, self._default_score
                        preds.append(TokenPrediction(
                            i, [Candidate(out, sc, "test")], self.name))
                    result.append(preds)
                return result

        # Stage 1: high confidence for "a" only
        _REGISTRY["track_s1"] = lambda **kw: TrackingBackend(
            stage_name="s1", predictions={"a": ("A", 0.99)}, default_score=0.3, **kw)
        _REGISTRY["track_s2"] = lambda **kw: TrackingBackend(
            stage_name="s2", default_score=0.8, **kw)

        try:
            b = CascadeBackend(stages=[
                ("track_s1", {"min_confidence": 0.9}),
                ("track_s2", {}),
            ])
            sentences = [
                [_tok("a", 0, 1)],                      # fully resolved by stage 1
                [_tok("a", 0, 1), _tok("b", 2, 3)],    # "a" resolved, "b" pending
                [_tok("b", 0, 1)],                       # fully pending
            ]
            result = b.predict(sentences, "en", PredictOptions())

            assert call_counts["s1"] == 3  # all 3 sentences
            assert call_counts["s2"] == 2  # only sentences 1,2 (indices 1,2)

            # Verify outputs are correct
            assert result[0][0].output == "A"           # from stage 1
            assert result[1][0].output == "A"           # from stage 1
            assert result[1][1].output == "b"           # from stage 2
            assert result[2][0].output == "b"           # from stage 2
        finally:
            del _REGISTRY["track_s1"]
            del _REGISTRY["track_s2"]


# ---------------------------------------------------------------------------
# Test cascade provenance through Normalizer integration
# ---------------------------------------------------------------------------

class TestCascadeNormalizerIntegration:
    """Integration: CascadeBackend -> Normalizer.normalize() -> provenance."""

    def test_provenance_flows_to_normalization_result(self):
        """Cascade backend field should appear in NormalizationResult.tokens."""
        from mlnorm.normalizer import Normalizer

        nz = Normalizer(
            lang="en",
            backend="cascade",
            backend_config={
                "stages": [
                    ("fixed_hi", {"min_confidence": 0.9}),
                    ("fixed_catch_all", {}),
                ],
            },
        )
        result = nz.normalize("u go")

        # "u" → "you" by fixed_hi (score 0.99 >= 0.9)
        # "go" → copy by fixed_hi (score 0.5 < 0.9), then fixed_catch_all
        assert len(result.tokens) >= 2
        for tok in result.tokens:
            assert tok.backend.startswith("cascade:"), (
                f"Expected cascade: prefix, got {tok.backend!r}"
            )

    def test_provenance_summary_from_cascade(self):
        """provenance_summary() should reflect cascade stage distribution."""
        from mlnorm.normalizer import Normalizer

        nz = Normalizer(
            lang="en",
            backend="cascade",
            backend_config={
                "stages": [
                    ("fixed_hi", {"min_confidence": 0.9}),
                    ("fixed_catch_all", {}),
                ],
            },
        )
        result = nz.normalize("u go")
        summary = result.provenance_summary()
        assert isinstance(summary, dict)
        assert sum(summary.values()) == len(result.tokens)


# ---------------------------------------------------------------------------
# Capability aggregation and batchable stages
# ---------------------------------------------------------------------------

class _NonBatchableStage(Backend):
    """Stage that refuses multi-sentence calls, as its capability declares."""

    name = "nonbatch_stage"
    capabilities = BackendCapabilities(
        granularity="token",
        provides_scores=True,
        provides_candidates=False,
        uses_sentence_context=False,
        requires_network=False,
        deterministic=True,
        batchable=False,
    )

    def __init__(self, **kwargs):
        self.calls: list[int] = []

    def predict(self, sentences, lang, options, context=None):
        self.calls.append(len(sentences))
        if len(sentences) > 1:
            raise AssertionError(
                f"batchable=False stage received {len(sentences)} sentences"
            )
        return [
            [
                TokenPrediction(i, [Candidate(tok.text.upper(), 1.0, "x")], self.name)
                for i, tok in enumerate(sent)
            ]
            for sent in sentences
        ]


class TestCascadeBatchable:
    def _register(self):
        from mlnorm.backend import _REGISTRY
        _REGISTRY["_nonbatch_stage"] = _NonBatchableStage
        return "_nonbatch_stage"

    def _cleanup(self):
        from mlnorm.backend import _REGISTRY
        _REGISTRY.pop("_nonbatch_stage", None)

    def test_capability_is_false_when_any_stage_is(self):
        name = self._register()
        try:
            cascade = CascadeBackend(stages=[{"name": name}])
            assert cascade.capabilities.batchable is False
        finally:
            self._cleanup()

    def test_capability_is_true_when_all_stages_batch(self):
        cascade = CascadeBackend(stages=[("fixed_hi", {})])
        assert cascade.capabilities.batchable is True

    def test_capabilities_reflect_stages_before_predict(self):
        """Reading capabilities must not return the placeholder defaults."""
        name = self._register()
        try:
            cascade = CascadeBackend(stages=[{"name": name}])
            # No predict() call has happened yet.
            assert cascade.capabilities.batchable is False
            assert cascade.capabilities.provides_candidates is False
        finally:
            self._cleanup()

    def test_non_batchable_stage_called_per_sentence(self):
        name = self._register()
        try:
            cascade = CascadeBackend(stages=[{"name": name}])
            sentences = [
                [_tok("a"), _tok("b")],
                [_tok("c")],
                [_tok("d")],
            ]
            preds = cascade.predict(sentences, "en", PredictOptions())
            stage_backend = cascade._ensure_stages()[0][0]
            assert stage_backend.calls == [1, 1, 1]
            assert [[p.output for p in sent] for sent in preds] == [
                ["A", "B"], ["C"], ["D"],
            ]
        finally:
            self._cleanup()


class TestCascadeStageValidation:
    """Stage validation is the cascade's own integrity check."""

    class _BrokenStage(Backend):
        name = "broken_stage"
        capabilities = BackendCapabilities(
            granularity="token",
            provides_scores=True,
            provides_candidates=False,
            uses_sentence_context=False,
            requires_network=False,
            deterministic=True,
        )

        def __init__(self, **kwargs):
            pass

        def predict(self, sentences, lang, options, context=None):
            # One prediction for the whole sentence, whatever its length.
            return [
                [TokenPrediction(0, [Candidate("X", 1.0, "x")], self.name)]
                for _ in sentences
            ]

    def _register(self):
        from mlnorm.backend import _REGISTRY
        _REGISTRY["_broken_stage"] = self._BrokenStage
        return "_broken_stage"

    def _cleanup(self):
        from mlnorm.backend import _REGISTRY
        _REGISTRY.pop("_broken_stage", None)

    def test_broken_stage_names_itself(self):
        name = self._register()
        try:
            cascade = CascadeBackend(stages=[{"name": name}])
            sentences = [[_tok("a"), _tok("b")]]
            with pytest.raises(BackendContractError, match=r"stage 0"):
                cascade.predict(sentences, "en", PredictOptions())
        finally:
            self._cleanup()

    def test_validation_can_be_disabled_per_cascade(self):
        name = self._register()
        try:
            cascade = CascadeBackend(
                stages=[{"name": name}], validate_stages=False,
            )
            sentences = [[_tok("a"), _tok("b")]]
            preds = cascade.predict(sentences, "en", PredictOptions())
            # Unvalidated: token 1 falls through to the copy safety net.
            assert [p.output for p in preds[0]] == ["X", "b"]
        finally:
            self._cleanup()


# ---------------------------------------------------------------------------
# A refused configuration stays refused
# ---------------------------------------------------------------------------

class _CountingStage(FixedBackend):
    """Rewrites ``u`` and counts how often it is built and asked."""

    name = "counting_stage"
    built = 0
    asked = 0

    def __init__(self, **kwargs):
        super().__init__(predictions={"u": ("you", 0.99)}, score=0.99)
        type(self).built += 1

    def predict(self, sentences, lang, options, context=None):
        type(self).asked += 1
        return super().predict(sentences, lang, options, context)


_GOOD = ("counting_stage", {})
_GUARDED = ("counting_stage", {"min_confidence": 0.9})
_STRING = ("string_test", {})
_NO_SCORE = ("noscore_test", {"min_confidence": 0.5})
_UNKNOWN = ("no_such_backend", {})

# (stages, what the error says)
_REFUSED = {
    "first-string": ([_STRING, _GOOD], "stage 0 .*granularity"),
    "first-no-score": ([_NO_SCORE, _GOOD], "stage 0 .*does not provide scores"),
    "first-unknown": ([_UNKNOWN, _GOOD], "Unknown backend: 'no_such_backend'"),
    "only-string": ([_STRING], "stage 0 .*granularity"),
    "last-string": ([_GUARDED, _STRING], "stage 1 .*granularity"),
    "middle-no-score": ([_GUARDED, _NO_SCORE, _GOOD], "stage 1 .*does not provide scores"),
    "last-unknown": ([_GUARDED, _UNKNOWN], "Unknown backend: 'no_such_backend'"),
    "nested-first": ([("cascade", {"stages": [_STRING, _GOOD]}), _GOOD],
                     "stage 0 .*granularity"),
    "nested-later": ([_GUARDED, ("cascade", {"stages": [_GUARDED, _STRING]})],
                     "stage 1 .*granularity"),
    "beside-nested": ([("cascade", {"stages": [_GOOD], "min_confidence": 0.9}), _STRING],
                      "stage 1 .*granularity"),
}


class TestRefusedConfigurationStaysRefused:
    """
    A cascade whose stages are refused raises on every call. It used to keep
    the stages built before the refusal, so a second call ran with those, or
    with none and returned the input as its own output.
    """

    @pytest.fixture(autouse=True)
    def _stage(self, monkeypatch):
        monkeypatch.setitem(_REGISTRY, "counting_stage", _CountingStage)
        monkeypatch.setattr(_CountingStage, "built", 0)
        monkeypatch.setattr(_CountingStage, "asked", 0)

    @staticmethod
    def _normalizer(stages):
        from mlnorm.normalizer import Normalizer

        return Normalizer(lang="en", backend="cascade", backend_config={"stages": stages})

    @pytest.mark.parametrize("case", sorted(_REFUSED))
    def test_both_calls_raise_the_same_error(self, case):
        stages, says = _REFUSED[case]
        nz = self._normalizer(stages)
        errors = []
        for _ in range(3):
            with pytest.raises(ValueError, match=says) as caught:
                nz.normalize("u")
            errors.append(str(caught.value))
        assert len(set(errors)) == 1
        assert _CountingStage.asked == 0

    @pytest.mark.parametrize("case", sorted(_REFUSED))
    def test_every_way_in_raises_after_a_failure(self, case):
        """Whichever call came first, and whichever comes next."""
        stages, says = _REFUSED[case]
        calls = {
            "predict": lambda b: b.predict([[_tok("u")]], "en", PredictOptions()),
            "predict nothing": lambda b: b.predict([], "en", PredictOptions()),
            "capabilities": lambda b: b.capabilities,
            "alignment fidelity": lambda b: b.get_alignment_fidelity(),
            "supports": lambda b: b.supports("en"),
            "check_requirements": lambda b: b.check_requirements(),
            "load": lambda b: b.load("en"),
            "binding_stages": lambda b: b.binding_stages(),
            "abstention": lambda b: b.resolve_token_abstention(PredictOptions()),
        }
        for first in calls:
            backend = CascadeBackend(stages=stages)
            with pytest.raises(ValueError, match=says):
                calls[first](backend)
            assert backend._stages is None, first
            for name, call in calls.items():
                with pytest.raises(ValueError, match=says):
                    call(backend)
                    pytest.fail(f"{name} after {first} did not raise")
            backend.unload("en")          # nothing was kept, so nothing to unload

    def test_normalize_tokens_and_warmup_raise_after_a_failure(self):
        nz = self._normalizer([_GUARDED, _STRING])
        with pytest.raises(ValueError, match="granularity"):
            nz.normalize("u")
        for call in (lambda: nz.normalize_tokens([["u"]]),
                     lambda: nz.check_requirements(),
                     lambda: nz.warmup("en")):
            with pytest.raises(ValueError, match="granularity"):
                call()
        assert _CountingStage.asked == 0

    def test_a_stage_that_can_be_built_later_gives_the_full_cascade(self, monkeypatch):
        """E.g. a missing dependency installed, or a file put in place, since."""
        failures = [ImportError("not installed yet")]

        def flaky(**kwargs):
            if failures:
                raise failures.pop()
            return FixedBackend(predictions={"gr8": ("great", 0.8)}, score=0.6)

        monkeypatch.setitem(_REGISTRY, "flaky_stage", flaky)
        backend = CascadeBackend(
            stages=[("fixed_hi", {"min_confidence": 0.9}), ("flaky_stage", {})])
        sentence = [_tok("u"), _tok("gr8")]
        with pytest.raises(ImportError, match="not installed yet"):
            backend.predict([sentence], "en", PredictOptions())
        preds = backend.predict([sentence], "en", PredictOptions())
        assert [p.output for p in preds[0]] == ["you", "great"]

    @pytest.mark.parametrize("stages, built", [
        ([_GOOD], 1),
        ([_GUARDED, _GOOD], 2),
        ([("cascade", {"stages": [_GUARDED, _GOOD], "min_confidence": 0.9}), _GOOD], 3),
    ], ids=["one", "two", "nested"])
    def test_a_valid_cascade_is_built_once_and_kept(self, stages, built):
        nz = self._normalizer(stages)
        assert [nz.normalize("u").text for _ in range(3)] == ["you"] * 3
        backend = nz._ensure_backend()
        kept = backend._ensure_stages()
        assert backend.capabilities.granularity == "token"
        assert backend._ensure_stages() is kept and len(kept) == len(stages)
        assert (_CountingStage.built, _CountingStage.asked) == (built, 3)
