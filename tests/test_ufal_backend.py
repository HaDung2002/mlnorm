"""Tests for UfalBackend (Phase 1 — contract compliance and reassembly)."""

import importlib.util

import pytest
from mlnorm.backend import (
    BackendContractError,
    Candidate,
    PredictOptions,
    TokenPrediction,
)
from mlnorm.backends.ufal import UfalBackend
from mlnorm.models import Token, TokenKind


class TestUfalBackendAttributes:
    def test_name(self):
        b = UfalBackend()
        assert b.name == "ufal"

    def test_capabilities(self):
        b = UfalBackend()
        cap = b.capabilities
        assert cap.granularity == "token"
        assert cap.provides_scores is True
        assert cap.provides_candidates is True
        assert cap.supports_context is True
        assert cap.requires_network is False
        assert cap.deterministic is True
        assert cap.languages is None  # all languages

    def test_supports_all_languages(self):
        b = UfalBackend()
        assert b.supports("en")
        assert b.supports("vi")
        assert b.supports("ja")

    def test_registered(self):
        from mlnorm.backend import _REGISTRY
        assert "ufal" in _REGISTRY
        assert _REGISTRY["ufal"] is UfalBackend


class TestUfalBackendReassemble:
    """Test the _reassemble static method in isolation (no GPU needed)."""

    def _make_token(self, text, start=0, end=None):
        return Token(
            text=text,
            kind=TokenKind.WORD,
            start=start,
            end=end if end is not None else start + len(text),
            space_after=True,
        )

    def _make_word_prediction(self, sent_id, word_id, raw, output, score=0.5):
        """Create a mock object matching WordPrediction interface."""

        class MockWP:
            def __init__(self, sid, wid, raw_text, out, sc):
                self.sentence_id = sid
                self.word_id = wid
                self.raw_token_text = raw_text
                self.output = out
                self.score = sc
                self.all_beams = [(out, sc)]
                self.source = "model"

        return MockWP(sent_id, word_id, raw, output, score)

    def test_single_sentence_single_token(self):
        tokens = [self._make_token("hello")]
        wp = self._make_word_prediction(0, 0, "hello", "hello", 0.9)
        result = UfalBackend._reassemble([[tokens[0]]], [wp])

        assert len(result) == 1
        assert len(result[0]) == 1
        pred = result[0][0]
        assert pred.token_index == 0
        assert pred.output == "hello"
        assert pred.score == 0.9
        assert pred.backend == "ufal"

    def test_multiple_tokens_single_sentence(self):
        tokens = [
            self._make_token("u", 0, 1),
            self._make_token("wanna", 2, 7),
            self._make_token("go", 8, 10),
        ]
        wps = [
            self._make_word_prediction(0, 0, "u", "you", 0.95),
            self._make_word_prediction(0, 1, "wanna", "want to", 0.85),
            self._make_word_prediction(0, 2, "go", "go", 0.99),
        ]
        result = UfalBackend._reassemble([tokens], wps)

        assert len(result) == 1
        assert len(result[0]) == 3
        assert result[0][0].output == "you"
        assert result[0][1].output == "want to"
        assert result[0][2].output == "go"

    def test_multiple_sentences(self):
        sent1 = [self._make_token("hi", 0, 2)]
        sent2 = [self._make_token("bye", 0, 3)]
        wps = [
            self._make_word_prediction(0, 0, "hi", "hi", 0.9),
            self._make_word_prediction(1, 0, "bye", "bye", 0.8),
        ]
        result = UfalBackend._reassemble([sent1, sent2], wps)

        assert len(result) == 2
        assert result[0][0].output == "hi"
        assert result[1][0].output == "bye"

    def test_missing_prediction_is_a_contract_error(self):
        """
        A token with no prediction is an execution failure, not a copy.

        Filling the gap with the raw token produced output of exactly the right
        shape carrying a token no model ever saw, so every downstream shape
        check passed while the run was incomplete.
        """
        tokens = [
            self._make_token("hello", 0, 5),
            self._make_token("world", 6, 11),
        ]
        # Only provide prediction for word_id=0, not word_id=1
        wps = [self._make_word_prediction(0, 0, "hello", "hello", 0.9)]
        with pytest.raises(BackendContractError, match="without a prediction"):
            UfalBackend._reassemble([tokens], wps)

    def test_duplicate_prediction_is_a_contract_error(self):
        tokens = [
            self._make_token("hello", 0, 5),
            self._make_token("world", 6, 11),
        ]
        wps = [
            self._make_word_prediction(0, 0, "hello", "hello", 0.9),
            self._make_word_prediction(0, 0, "hello", "hallo", 0.8),
        ]
        with pytest.raises(BackendContractError, match="duplicate"):
            UfalBackend._reassemble([tokens], wps)

    def test_out_of_range_prediction_is_a_contract_error(self):
        tokens = [self._make_token("hello", 0, 5)]
        wps = [
            self._make_word_prediction(0, 0, "hello", "hello", 0.9),
            self._make_word_prediction(0, 7, "ghost", "ghost", 0.9),
        ]
        with pytest.raises(BackendContractError, match="outside the input"):
            UfalBackend._reassemble([tokens], wps)

    def test_lenient_mode_still_copies(self):
        """The historical behaviour stays available when asked for."""
        tokens = [
            self._make_token("hello", 0, 5),
            self._make_token("world", 6, 11),
        ]
        wps = [self._make_word_prediction(0, 0, "hello", "hello", 0.9)]
        result = UfalBackend._reassemble([tokens], wps, strict=False)

        assert len(result[0]) == 2
        assert result[0][0].output == "hello"
        assert result[0][1].output == "world"
        assert result[0][1].score == 0.0
        assert result[0][1].candidates[0].source == "copy"

    def test_empty_output_for_merge(self):
        """Merge: tail token has empty output."""
        tokens = [
            self._make_token("gon", 0, 3),
            self._make_token("na", 4, 6),
        ]
        wps = [
            self._make_word_prediction(0, 0, "gon", "gonna", 0.8),
            self._make_word_prediction(0, 1, "na", "", 0.7),
        ]
        result = UfalBackend._reassemble([tokens], wps)

        assert result[0][0].output == "gonna"
        assert result[0][1].output == ""

    def test_empty_sentences_returns_empty(self):
        result = UfalBackend._reassemble([], [])
        assert result == []

    @staticmethod
    def _mock_wp_with_beams():
        class MockWPWithBeams:
            def __init__(self):
                self.sentence_id = 0
                self.word_id = 0
                self.raw_token_text = "u"
                self.output = "you"
                self.score = 0.95
                self.all_beams = [("you", 0.95), ("u", 0.3), ("yu", 0.1)]
                self.source = "model"

        return MockWPWithBeams()

    def test_candidates_include_beams_when_requested(self):
        """With return_candidates, candidates are the final output + runner-up beams."""
        tokens = [self._make_token("u")]
        result = UfalBackend._reassemble(
            [tokens], [self._mock_wp_with_beams()], return_candidates=True,
        )

        pred = result[0][0]
        assert pred.output == "you"
        # candidates[0] is the final output; the beam equal to it is not
        # repeated, so the rest are genuine runners-up.
        assert [c.text for c in pred.candidates] == ["you", "u", "yu"]
        assert [c.text for c in pred.alternatives] == ["u", "yu"]

    def test_alternatives_exclude_the_chosen_candidate(self):
        """The chosen output must not reappear as its own alternative."""
        tokens = [self._make_token("u")]
        pred = UfalBackend._reassemble(
            [tokens], [self._mock_wp_with_beams()], return_candidates=True,
        )[0][0]
        assert pred.output not in [c.text for c in pred.alternatives]

    def test_duplicate_beams_collapsed(self):
        """Repeated beam texts are emitted once."""

        class MockWP:
            sentence_id = 0
            word_id = 0
            raw_token_text = "u"
            output = "you"
            score = 0.9
            all_beams = [("you", 0.9), ("yu", 0.2), ("yu", 0.1)]
            source = "model"

        tokens = [self._make_token("u")]
        pred = UfalBackend._reassemble(
            [tokens], [MockWP()], return_candidates=True,
        )[0][0]
        assert [c.text for c in pred.alternatives] == ["yu"]

    def test_beams_dropped_by_default(self):
        """Without return_candidates, only the chosen candidate is kept."""
        tokens = [self._make_token("u")]
        result = UfalBackend._reassemble([tokens], [self._mock_wp_with_beams()])

        pred = result[0][0]
        assert pred.output == "you"
        assert len(pred.candidates) == 1
        assert pred.alternatives == []

    def test_copy_score_reported_from_beams(self):
        """The identity beam's score travels in copy_score, beams or not."""
        tokens = [self._make_token("u")]
        for return_candidates in (False, True):
            result = UfalBackend._reassemble(
                [tokens], [self._mock_wp_with_beams()],
                return_candidates=return_candidates,
            )
            # "u" scored 0.3 in the beam list
            assert result[0][0].copy_score == 0.3

    def test_copy_score_none_when_identity_absent(self):
        """No identity beam → copy_score stays unknown rather than 0.0."""

        class MockWP:
            sentence_id = 0
            word_id = 0
            raw_token_text = "u"
            output = "you"
            score = 0.95
            all_beams = [("you", 0.95), ("yu", 0.1)]
            source = "model"

        tokens = [self._make_token("u")]
        result = UfalBackend._reassemble([tokens], [MockWP()])
        assert result[0][0].copy_score is None


# classify_source lives in the inference module, which imports torch.
@pytest.mark.skipif(importlib.util.find_spec("torch") is None,
                    reason="needs torch: pip install 'mlnorm-kit[ufal]'")
class TestSourceClassification:
    """Test the classify_source() function and is_passthrough() methods directly."""

    def test_classify_source_safety_rule(self):
        """Cleanup changed output → safety_rule."""
        from mlnorm.backends.ufal.inference import classify_source
        assert classify_source(False, "fixed", "original") == "safety_rule"

    def test_classify_source_passthrough(self):
        """Postprocessor guard forced copy → passthrough."""
        from mlnorm.backends.ufal.inference import classify_source
        assert classify_source(True, "123", "123") == "passthrough"

    def test_classify_source_model(self):
        """No override → model."""
        from mlnorm.backends.ufal.inference import classify_source
        assert classify_source(False, "you", "you") == "model"

    def test_safety_rule_takes_priority_over_passthrough(self):
        """If cleanup changes a passthrough output, safety_rule wins."""
        from mlnorm.backends.ufal.inference import classify_source
        assert classify_source(True, "fixed", "original") == "safety_rule"

    def test_alnum_passthrough_multidigit(self):
        """AlnumPostprocessor: multi-digit numbers are passthrough."""
        from mlnorm.postprocessor import AlnumPostprocessor
        pp = AlnumPostprocessor()
        assert pp.is_passthrough("123") is True
        assert pp.is_passthrough("5") is False  # single digit: not passthrough

    def test_alnum_passthrough_nonalnum(self):
        """AlnumPostprocessor: non-alphanumeric tokens are passthrough."""
        from mlnorm.postprocessor import AlnumPostprocessor
        pp = AlnumPostprocessor()
        assert pp.is_passthrough("!!!") is True
        assert pp.is_passthrough(",") is True
        assert pp.is_passthrough("hello") is False

    def test_alnum_bias_copy_is_not_passthrough(self):
        """When bias promotes identity candidate, source should be 'model' not 'passthrough'."""
        from mlnorm.postprocessor import AlnumPostprocessor
        pp = AlnumPostprocessor(bias=5.0)
        # "u" is alphanumeric, not multi-digit → not passthrough
        assert pp.is_passthrough("u") is False
        # Even if bias causes output == raw, the guard didn't force it
        output = pp("u", [("you", -0.1), ("u", -0.2)])
        # With high bias, "u" should be boosted above "you"
        assert output == "u"
        # But is_passthrough is still False → classify_source gives "model"
        from mlnorm.backends.ufal.inference import classify_source
        assert classify_source(pp.is_passthrough("u"), output, output) == "model"

    def test_none_passthrough(self):
        """NonePostprocessor: non-alphanumeric tokens are passthrough."""
        from mlnorm.postprocessor import NonePostprocessor
        pp = NonePostprocessor()
        assert pp.is_passthrough(",") is True
        assert pp.is_passthrough("hello") is False
        # NonePostprocessor does NOT have multi-digit guard
        assert pp.is_passthrough("123") is False


class TestUfalSourcePropagation:
    """Verify _reassemble propagates wp.source to Candidate.source."""

    def _make_token(self, text, start=0, end=None):
        from mlnorm.models import Token, TokenKind
        return Token(text, start, end or start + len(text), TokenKind.WORD, True)

    def test_source_propagated_to_candidate(self):
        """wp.source should end up in candidates[0].source."""

        class MockWP:
            def __init__(self, source_val):
                self.sentence_id = 0
                self.word_id = 0
                self.raw_token_text = "x"
                self.output = "x"
                self.score = 0.9
                self.all_beams = [("x", 0.9)]
                self.source = source_val

        tokens = [self._make_token("x")]
        for src in ["model", "safety_rule", "passthrough"]:
            result = UfalBackend._reassemble([tokens], [MockWP(src)])
            assert result[0][0].candidates[0].source == src


class TestAbstentionProvenance:
    """Verify abstention is reflected in provenance."""

    def test_abstention_sets_candidate_source(self):
        """After abstention, candidate_source should be 'abstention'."""
        from mlnorm.backend import (
            apply_abstention, Candidate, TokenPrediction, PredictOptions,
        )
        from mlnorm.reconstruction import reconstruct_normalized
        from mlnorm.models import Token, TokenKind
        from mlnorm.profiles import get_profile

        # Simulate a prediction that will be abstained
        pred = TokenPrediction(
            token_index=0,
            candidates=[Candidate("you", 0.3, "model")],
            backend="ufal",
        )
        raw = "u"
        opt = PredictOptions(abstain_below=0.5)
        abstained_pred = apply_abstention(pred, raw, opt)

        assert abstained_pred.abstained is True
        assert abstained_pred.output == raw  # reverted to copy

        # Thread through reconstruction
        profile = get_profile("en")
        tokens = [Token(raw, 0, 1, TokenKind.WORD, False)]
        result = reconstruct_normalized(
            tokens, [abstained_pred.output], [abstained_pred.score],
            profile,
            backends=[abstained_pred.backend],
            candidate_sources=["abstention"],
            abstained=[abstained_pred.abstained],
        )
        assert result.tokens[0].abstained is True
        assert result.tokens[0].candidate_source == "abstention"
        assert result.tokens[0].backend == "ufal"

    def test_abstention_end_to_end_through_normalizer(self):
        """Abstention should flow through the full Normalizer.normalize() path."""
        from unittest.mock import patch
        from mlnorm.backend import (
            Backend, BackendCapabilities, Candidate, TokenPrediction,
            PredictOptions, register_backend,
        )
        from mlnorm.normalizer import Normalizer
        from mlnorm.models import Token

        # Create a mock backend that returns a low-confidence normalization
        class _MockAbstainBackend(Backend):
            name = "mock_abstain"
            capabilities = BackendCapabilities(
                granularity="token",
                provides_scores=True,
                provides_candidates=True,
                uses_sentence_context=False,
                requires_network=False,
                deterministic=True,
            )

            def predict(self, sentences, lang, options, context=None):
                results = []
                for sent in sentences:
                    preds = []
                    for i, tok in enumerate(sent):
                        # Return a low-score normalization for "u" → "you"
                        if tok.text == "u":
                            preds.append(TokenPrediction(
                                token_index=i,
                                candidates=[Candidate("you", 0.3, "model")],
                                backend=self.name,
                            ))
                        else:
                            preds.append(TokenPrediction(
                                token_index=i,
                                candidates=[Candidate(tok.text, 1.0, "model")],
                                backend=self.name,
                            ))
                    results.append(preds)
                return results

        # Patch the registry so make_backend finds our mock
        from mlnorm.backend import _REGISTRY
        _REGISTRY["mock_abstain"] = _MockAbstainBackend

        try:
            nz = Normalizer(
                lang="en",
                backend="mock_abstain",
                abstain_below=0.5,
            )
            result = nz.normalize("u ok", return_alignment=True)

            # "u" has score 0.3 < 0.5 threshold → abstained, output = "u"
            u_tok = result.tokens[0]
            assert u_tok.abstained is True
            assert u_tok.output == "u"
            assert u_tok.candidate_source == "abstention"
            assert u_tok.backend == "mock_abstain"

            # "ok" has score 1.0 >= 0.5 → not abstained
            ok_tok = result.tokens[1]
            assert ok_tok.abstained is False
            assert ok_tok.candidate_source == "model"
        finally:
            del _REGISTRY["mock_abstain"]


class TestUfalBackendConfig:
    def test_default_config(self):
        b = UfalBackend()
        assert b._device is None
        assert b._batch_size == 32
        assert b._model_map is None
        assert b._cache_dir is None
        assert b._enhance is False

    def test_custom_config(self):
        b = UfalBackend(
            device="cpu",
            batch_size=16,
            model_map={"en": "/path/to/en"},
            cache_dir="/tmp/cache",
            enhance=True,
        )
        assert b._device == "cpu"
        assert b._batch_size == 16
        assert b._model_map == {"en": "/path/to/en"}
        assert b._cache_dir == "/tmp/cache"
        assert b._enhance is True

    def test_engine_lazy_init(self):
        """Engine should not be created at construction time."""
        b = UfalBackend()
        assert b._engine is None
        assert b._registry is None
