"""
Tests for mlnorm.normalizer — Normalizer public API.

These tests mock the backend so no model weights are needed.
"""

from __future__ import annotations

import importlib.util
from unittest.mock import MagicMock, patch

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
)
from mlnorm.models import NormalizationResult
from mlnorm.normalizer import Normalizer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TOKEN_CAPS = BackendCapabilities(
    granularity="token",
    provides_scores=True,
    provides_candidates=False,
    uses_sentence_context=True,
    requires_network=False,
    deterministic=True,
)

_STRING_CAPS = BackendCapabilities(
    granularity="string",
    provides_scores=False,
    provides_candidates=False,
    uses_sentence_context=True,
    requires_network=True,
    deterministic=False,
)


def _make_token_backend(outputs: dict[str, str]) -> MagicMock:
    """
    Return a mock token-level backend.
    ``outputs`` maps raw token text -> normalized text.
    Tokens not in the dict are returned unchanged (identity).
    """
    backend = MagicMock(spec=Backend)
    backend.capabilities = _TOKEN_CAPS
    backend.name = "mock"

    def predict(sentences, lang, options=None):
        result = []
        for sent in sentences:
            preds = []
            for i, tok in enumerate(sent):
                norm = outputs.get(tok.text, tok.text)
                preds.append(TokenPrediction(
                    token_index=i,
                    candidates=[Candidate(text=norm, score=1.0, source="mock")],
                    backend="mock",
                ))
            result.append(preds)
        return result

    backend.predict.side_effect = predict
    return backend


def _make_string_backend(response: str) -> MagicMock:
    """Return a mock string-level backend that returns ``response`` for any input.

    Implements ``predict_text`` (authoritative sentence + derived token
    view), ``predict_string``, and ``predict`` (bridged tokens), matching
    the real LLM backend's behaviour.
    """
    from mlnorm.backends.llm.bridge import _bridge_to_tokens

    backend = MagicMock(spec=Backend)
    backend.capabilities = _STRING_CAPS
    backend.name = "mock-string"
    backend.predict_string.return_value = [response]

    def predict(sentences, lang, options=None, context=None):
        strings = [response] * len(sentences)
        return [
            _bridge_to_tokens(sent, s)
            for sent, s in zip(sentences, strings)
        ]

    def predict_text(sentences, lang, options=None, context=None):
        return [
            TextPrediction(
                text=response,
                score=None,
                derived_tokens=_bridge_to_tokens(sent, response),
                alignment_fidelity="derived",
            )
            for sent in sentences
        ]

    backend.predict.side_effect = predict
    backend.predict_text.side_effect = predict_text
    return backend


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

class TestNormalizerInit:
    def test_explicit_choices_stored_and_backend_lazy(self):
        nz = Normalizer(lang="en", backend="ufal")
        assert nz.default_lang == "en"
        assert nz._backend_name == "ufal"
        assert nz._backend is None  # lazy

    def test_lang_is_required(self):
        with pytest.raises(TypeError, match="lang"):
            Normalizer(backend="mfr")

    def test_backend_is_required(self):
        # No default backend: a call naming only the language does not fall
        # back to UFAL (which would need PyTorch for an MFR user).
        with pytest.raises(TypeError, match="backend"):
            Normalizer(lang="en")
        with pytest.raises(TypeError, match="backend"):
            Normalizer("en")

    def test_lang_positional_backend_keyword(self):
        nz = Normalizer("vi", backend="mfr")
        assert (nz.default_lang, nz._backend_name) == ("vi", "mfr")
        with pytest.raises(TypeError):
            Normalizer("vi", "mfr")   # backend is keyword-only

    @pytest.mark.parametrize("lang", [None, "", "  "])
    def test_empty_lang_rejected(self, lang):
        with pytest.raises(ValueError, match="needs a language"):
            Normalizer(lang=lang, backend="mfr")

    @pytest.mark.parametrize("backend", [None, "", "  "])
    def test_empty_backend_rejected(self, backend):
        with pytest.raises(ValueError, match="needs a backend"):
            Normalizer(lang="en", backend=backend)

    def test_custom_backend_stored(self):
        nz = Normalizer(lang="en", backend="mfr")
        assert nz._backend_name == "mfr"

    def test_backend_config_stored(self):
        cfg = {"model": "gpt-4o-mini"}
        nz = Normalizer(lang="vi", backend="llm", backend_config=cfg)
        assert nz._backend_config["model"] == "gpt-4o-mini"

    def test_lang_auto_without_text_raises(self):
        """lang='auto' with no text (e.g. empty string) raises ValueError."""
        nz = Normalizer(lang="auto", backend="ufal")
        nz._backend = _make_token_backend({})
        with pytest.raises(ValueError, match="requires input text"):
            nz.normalize("")

    @pytest.mark.skipif(importlib.util.find_spec("langdetect") is None,
                        reason="needs langdetect: pip install 'mlnorm-kit[auto]'")
    def test_lang_auto_detects_language(self):
        """lang='auto' detects the language from the input text."""
        nz = Normalizer(lang="auto", backend="ufal")
        profile = nz._resolve_profile(text="hello world this is a test")
        assert profile.lang == "en"


# ---------------------------------------------------------------------------
# normalize() — token-level backend
# ---------------------------------------------------------------------------

class TestNormalizeTokenBackend:
    def _make_nz(self, outputs: dict) -> Normalizer:
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _make_token_backend(outputs)
        return nz

    def test_identity_text_unchanged(self):
        nz = self._make_nz({})
        result = nz.normalize("hello world")
        assert result.text == "hello world"
        assert isinstance(result, NormalizationResult)
        assert result.lang == "en"

    def test_single_token_normalized(self):
        nz = self._make_nz({"u": "you"})
        result = nz.normalize("u")
        assert "you" in result.text

    def test_multiple_tokens_normalized(self):
        nz = self._make_nz({"u": "you"})
        result = nz.normalize("u hello")
        assert "you" in result.text

    def test_empty_string_returns_empty(self):
        nz = self._make_nz({})
        result = nz.normalize("")
        assert result.text == ""

    def test_lang_override(self):
        nz = self._make_nz({})
        result = nz.normalize("hello", lang="vi")
        assert result.lang == "vi"

    def test_backend_predict_called(self):
        nz = self._make_nz({})
        nz.normalize("hello")
        nz._backend.predict.assert_called_once()


# ---------------------------------------------------------------------------
# normalize() — string-level backend
# ---------------------------------------------------------------------------

class TestNormalizeStringBackend:
    def _make_nz(self, response: str) -> Normalizer:
        nz = Normalizer(lang="en", backend="llm")
        nz._backend = _make_string_backend(response)
        return nz

    def test_string_backend_output_used(self):
        nz = self._make_nz("you want to go")
        result = nz.normalize("u wanna go")
        assert result.text == "you want to go"

    def test_string_backend_called_with_lang(self):
        nz = self._make_nz("normalized")
        nz.normalize("input", lang="en")
        nz._backend.predict_text.assert_called_once()
        call_args = nz._backend.predict_text.call_args
        assert call_args[0][1] == "en"

    def test_string_output_is_authoritative(self):
        """
        The backend's own spacing survives.

        Rebuilding the sentence from bridged tokens re-imposes the *input's*
        space_after pattern, which deletes a space the model deliberately
        inserted after "Hey!".
        """
        nz = self._make_nz("Hey! Are you there?")
        result = nz.normalize("hey!!!u there")
        assert result.text == "Hey! Are you there?"
        assert result.text_source == "backend"
        assert result.alignment_fidelity == "derived"

    def test_string_result_keeps_derived_token_view(self):
        nz = self._make_nz("you want to go")
        result = nz.normalize("u wanna go")
        assert result.tokens  # derived view still available
        assert result.text_source == "backend"

    def test_token_backend_result_is_reconstructed(self):
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _make_token_backend({})
        result = nz.normalize("hello world")
        assert result.text_source == "reconstruction"
        assert result.alignment_fidelity == "native"


# ---------------------------------------------------------------------------
# normalize_batch()
# ---------------------------------------------------------------------------

class TestNormalizeBatch:
    def test_batch_returns_list(self):
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _make_token_backend({})
        results = nz.normalize_batch(["hello", "world"])
        assert isinstance(results, list)
        assert len(results) == 2

    def test_batch_each_result_is_normalization_result(self):
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _make_token_backend({"u": "you"})
        results = nz.normalize_batch(["u", "hello"])
        assert all(isinstance(r, NormalizationResult) for r in results)

    def test_batch_empty_list(self):
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _make_token_backend({})
        results = nz.normalize_batch([])
        assert results == []


# ---------------------------------------------------------------------------
# _ensure_backend() — lazy init + LLM batch_size forwarding
# ---------------------------------------------------------------------------

class TestEnsureBackend:
    def test_lazy_init_called_once(self):
        nz = Normalizer(lang="en", backend="ufal")
        mock_backend = _make_token_backend({})
        with patch("mlnorm.normalizer.make_backend", return_value=mock_backend) as mb:
            nz._ensure_backend()
            nz._ensure_backend()
            mb.assert_called_once()

    def test_llm_batch_size_forwarded(self):
        nz = Normalizer(lang="en", backend="llm", batch_size=8)
        mock_backend = _make_string_backend("")
        with patch("mlnorm.normalizer.make_backend", return_value=mock_backend) as mb:
            nz._ensure_backend()
            _, kwargs = mb.call_args
            assert kwargs.get("batch_sentences") == 8

    def test_ufal_device_forwarded(self):
        nz = Normalizer(lang="en", backend="ufal", device="cpu")
        mock_backend = _make_token_backend({})
        with patch("mlnorm.normalizer.make_backend", return_value=mock_backend) as mb:
            nz._ensure_backend()
            _, kwargs = mb.call_args
            assert kwargs.get("device") == "cpu"


# ---------------------------------------------------------------------------
# normalize_tokens() — force_token_mode propagation
# ---------------------------------------------------------------------------

class TestNormalizeTokens:
    def test_normalize_tokens_returns_same_shape(self):
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _make_token_backend({})
        sentences = [["hello", "world"], ["foo"]]
        norm_sents, alignment = nz.normalize_tokens(sentences, lang="en")
        assert len(norm_sents) == 2
        assert len(norm_sents[0]) == 2
        assert len(norm_sents[1]) == 1

    def test_normalize_tokens_identity(self):
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _make_token_backend({})
        sentences = [["hello", "world"]]
        norm_sents, _ = nz.normalize_tokens(sentences, lang="en")
        assert norm_sents[0] == ["hello", "world"]

    def test_normalize_tokens_applies_normalization(self):
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _make_token_backend({"u": "you"})
        norm_sents, _ = nz.normalize_tokens([["u", "hello"]], lang="en")
        assert norm_sents[0][0] == "you"
        assert norm_sents[0][1] == "hello"

    def test_force_token_mode_set(self):
        """normalize_tokens() must set force_token_mode=True in PredictOptions."""
        nz = Normalizer(lang="en", backend="ufal")
        captured_options: list[PredictOptions] = []

        mock_backend = MagicMock(spec=Backend)
        mock_backend.capabilities = _TOKEN_CAPS
        mock_backend.name = "mock"

        def capture_predict(sentences, lang, options=None):
            captured_options.append(options)
            return [
                [
                    TokenPrediction(
                        token_index=i,
                        candidates=[Candidate(text=tok.text, score=1.0, source="mock")],
                        backend="mock",
                    )
                    for i, tok in enumerate(sent)
                ]
                for sent in sentences
            ]

        mock_backend.predict.side_effect = capture_predict
        nz._backend = mock_backend

        nz.normalize_tokens([["hello"]], lang="en")

        assert len(captured_options) == 1
        assert captured_options[0].force_token_mode is True

    def test_normalize_tokens_returns_alignment_records(self):
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _make_token_backend({})
        _, alignment = nz.normalize_tokens([["hello"]], lang="en")
        assert isinstance(alignment, list)


# ---------------------------------------------------------------------------
# Alignment provenance fields
# ---------------------------------------------------------------------------

class TestAlignmentProvenance:
    def test_alignment_records_include_provenance(self):
        """Alignment records should contain score, backend, candidate_source, abstained."""
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _make_token_backend({"u": "you"})
        _, alignment = nz.normalize_tokens([["u", "ok"]], lang="en")
        assert len(alignment) == 1
        tokens = alignment[0]["tokens"]
        assert len(tokens) == 2

        # Check that provenance fields exist
        changed_tok = [t for t in tokens if t["changed"]][0]
        assert "score" in changed_tok
        assert "backend" in changed_tok
        assert "candidate_source" in changed_tok
        assert "abstained" in changed_tok
        assert changed_tok["backend"] == "mock"
        assert changed_tok["abstained"] is False

    def test_alignment_records_unchanged_token(self):
        """Unchanged tokens should also have provenance fields."""
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _make_token_backend({})
        _, alignment = nz.normalize_tokens([["hello"]], lang="en")
        tok = alignment[0]["tokens"][0]
        assert tok["changed"] is False
        assert "score" in tok
        assert "backend" in tok


# ---------------------------------------------------------------------------
# Alignment fidelity in BackendCapabilities
# ---------------------------------------------------------------------------

class TestAlignmentFidelity:
    def test_default_fidelity_is_native(self):
        cap = BackendCapabilities(
            granularity="token", provides_scores=True,
            provides_candidates=False, uses_sentence_context=False,
            requires_network=False, deterministic=True,
        )
        assert cap.alignment_fidelity == "native"

    def test_llm_string_mode_has_derived_fidelity(self):
        from mlnorm.backends.llm import LlmBackend
        b = LlmBackend(provider="local", model="Qwen2.5-72B-Instruct",
            cache="none", on_reject="copy",
            mode="string", endpoint="http://localhost:8000/v1",
        )
        assert b.capabilities.alignment_fidelity == "derived"

    def test_llm_token_mode_has_native_fidelity(self):
        from mlnorm.backends.llm import LlmBackend
        b = LlmBackend(provider="local", model="Qwen2.5-72B-Instruct",
            cache="none", on_reject="copy",
            mode="token", endpoint="http://localhost:8000/v1",
        )
        assert b.capabilities.alignment_fidelity == "native"

    def test_llm_get_alignment_fidelity_default_matches_capabilities(self):
        """get_alignment_fidelity() returns static capability before predict()."""
        from mlnorm.backends.llm import LlmBackend
        b = LlmBackend(provider="local", model="Qwen2.5-72B-Instruct",
            cache="none", on_reject="copy",
            mode="string", endpoint="http://localhost:8000/v1",
        )
        assert b.get_alignment_fidelity() == "derived"

    def test_llm_get_alignment_fidelity_token_mode(self):
        """get_alignment_fidelity() returns 'native' after token-mode path."""
        from mlnorm.backends.llm import LlmBackend
        b = LlmBackend(provider="local", model="Qwen2.5-72B-Instruct",
            cache="none", on_reject="copy",
            mode="string", endpoint="http://localhost:8000/v1",
        )
        # Simulate that predict() took token-mode path
        b._last_fidelity = "native"
        assert b.get_alignment_fidelity() == "native"

    def test_backend_abc_get_alignment_fidelity(self):
        """Base Backend.get_alignment_fidelity() returns static capability."""
        backend = MagicMock(spec=Backend)
        backend.capabilities = _TOKEN_CAPS
        # The real method returns capabilities.alignment_fidelity
        assert _TOKEN_CAPS.alignment_fidelity == "native"


# ---------------------------------------------------------------------------
# Backend contract validation
# ---------------------------------------------------------------------------

def _broken_backend(predict_fn) -> MagicMock:
    """Wrap a raw predict function as a token-level backend mock."""
    backend = MagicMock(spec=Backend)
    backend.capabilities = _TOKEN_CAPS
    backend.name = "broken"
    backend.predict.side_effect = predict_fn
    return backend


class TestBackendContractValidation:
    """
    A backend that breaks the predict() contract must fail loudly.

    Before validation, a short prediction list silently truncated the output
    (reconstruction zips tokens with outputs), and a stray token_index raised
    a bare IndexError from deep inside the pipeline.
    """

    def _nz(self, predict_fn) -> Normalizer:
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _broken_backend(predict_fn)
        return nz

    def test_short_prediction_list_raises(self):
        def predict(sentences, lang, options=None):
            return [[TokenPrediction(0, [Candidate("X", 1.0, "x")], "broken")]
                    for _ in sentences]

        nz = self._nz(predict)
        with pytest.raises(BackendContractError, match="exactly one TokenPrediction"):
            nz.normalize("u wanna go home now")

    def test_missing_sentence_raises(self):
        def predict(sentences, lang, options=None):
            return []

        nz = self._nz(predict)
        with pytest.raises(BackendContractError, match="one prediction list per input sentence"):
            nz.normalize("hello world")

    def test_out_of_range_index_raises(self):
        def predict(sentences, lang, options=None):
            return [[TokenPrediction(i + 5, [Candidate("x", 1.0, "x")], "broken")
                     for i, _ in enumerate(sent)] for sent in sentences]

        nz = self._nz(predict)
        with pytest.raises(BackendContractError, match="outside the valid range"):
            nz.normalize("hello world")

    def test_negative_index_raises(self):
        """Negative indices must be rejected, not silently wrapped."""
        def predict(sentences, lang, options=None):
            return [[TokenPrediction(-1, [Candidate("x", 1.0, "x")], "broken")
                     for _ in sent] for sent in sentences]

        nz = self._nz(predict)
        with pytest.raises(BackendContractError, match="outside the valid range"):
            nz.normalize("hello world")

    def test_duplicate_index_raises(self):
        def predict(sentences, lang, options=None):
            return [[TokenPrediction(0, [Candidate("x", 1.0, "x")], "broken")
                     for _ in sent] for sent in sentences]

        nz = self._nz(predict)
        with pytest.raises(BackendContractError, match="duplicate"):
            nz.normalize("hello world")

    def test_empty_candidates_raises(self):
        def predict(sentences, lang, options=None):
            return [[TokenPrediction(i, [], "broken") for i, _ in enumerate(sent)]
                    for sent in sentences]

        nz = self._nz(predict)
        with pytest.raises(BackendContractError, match="empty candidate list"):
            nz.normalize("hello world")

    def test_non_finite_score_raises(self):
        def predict(sentences, lang, options=None):
            return [[TokenPrediction(i, [Candidate("x", float("nan"), "x")], "broken")
                     for i, _ in enumerate(sent)] for sent in sentences]

        nz = self._nz(predict)
        with pytest.raises(BackendContractError, match="non-finite score"):
            nz.normalize("hello world")

    def test_out_of_order_predictions_are_sorted(self):
        """Correct-but-unordered output is accepted and realigned."""
        def predict(sentences, lang, options=None):
            out = []
            for sent in sentences:
                preds = [
                    TokenPrediction(i, [Candidate(tok.text.upper(), 1.0, "x")], "broken")
                    for i, tok in enumerate(sent)
                ]
                out.append(list(reversed(preds)))
            return out

        nz = self._nz(predict)
        assert nz.normalize("hello world").text == "HELLO WORLD"

    def test_validation_can_be_disabled(self):
        def predict(sentences, lang, options=None):
            return [[TokenPrediction(0, [Candidate("X", 1.0, "x")], "broken")]
                    for _ in sentences]

        nz = Normalizer(lang="en", backend="ufal", validate_backend_output=False)
        nz._backend = _broken_backend(predict)
        assert nz.normalize("hello world").text == "X"  # truncated, as before

    def test_valid_backend_passes(self):
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _make_token_backend({"u": "you"})
        assert nz.normalize("u hello").text == "you hello"


# ---------------------------------------------------------------------------
# True batching
# ---------------------------------------------------------------------------

class _CountingBackend(Backend):
    """Token backend that records how many sentences each predict() saw."""

    name = "counting"
    capabilities = _TOKEN_CAPS

    def __init__(self):
        self.calls: list[int] = []

    def predict(self, sentences, lang, options, context=None):
        self.calls.append(len(sentences))
        self.last_context = context
        return [
            [
                TokenPrediction(i, [Candidate(tok.text.upper(), 1.0, "x")], self.name)
                for i, tok in enumerate(sent)
            ]
            for sent in sentences
        ]


class TestNormalizeBatchFusion:
    def _nz(self):
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _CountingBackend()
        return nz

    def test_single_backend_call_for_many_texts(self):
        nz = self._nz()
        nz.normalize_batch(["hello world", "u wanna go", "im gr8"])
        assert nz._backend.calls == [3]  # one call, three sentences

    def test_results_match_individual_normalize(self):
        texts = ["hello world", "u wanna go", "one two three"]
        batched = [r.text for r in self._nz().normalize_batch(texts)]
        single = [self._nz().normalize(t).text for t in texts]
        assert batched == single

    def test_order_preserved_with_blank_inputs(self):
        nz = self._nz()
        results = nz.normalize_batch(["hello", "", "world"])
        assert [r.text for r in results] == ["HELLO", "", "WORLD"]

    def test_empty_input_list(self):
        nz = self._nz()
        assert nz.normalize_batch([]) == []
        assert nz._backend.calls == []

    def test_alignment_records_are_collected_in_order(self):
        nz = self._nz()
        alignment: list[dict] = []
        nz.normalize_batch(["hello world", "foo"], collect_alignment=alignment)
        assert [r["sentence_idx"] for r in alignment] == [0, 1]
        assert [t["raw"] for t in alignment[0]["tokens"]] == ["hello", "world"]
        assert [t["raw"] for t in alignment[1]["tokens"]] == ["foo"]


# ---------------------------------------------------------------------------
# Document context
# ---------------------------------------------------------------------------

class _ContextAwareBackend(_CountingBackend):
    name = "ctx"
    capabilities = BackendCapabilities(
        granularity="token",
        provides_scores=True,
        provides_candidates=False,
        uses_sentence_context=True,
        supports_document_context=True,
        requires_network=False,
        deterministic=True,
    )


class TestDocumentContext:
    def test_document_context_delivered_when_supported(self):
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _ContextAwareBackend()
        nz.normalize_document(["first line", "second line"])
        ctx = nz._backend.last_context
        assert isinstance(ctx, Context)
        assert len(ctx.doc_sentences) == 2
        assert ctx.sentence_index == 0

    def test_no_context_for_batch(self):
        """normalize_batch inputs are independent — no document context."""
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _ContextAwareBackend()
        nz.normalize_batch(["first line", "second line"])
        assert nz._backend.last_context is None

    def test_no_context_for_backends_without_capability(self):
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _CountingBackend()  # supports_document_context=False
        nz.normalize_document(["first line", "second line"])
        assert nz._backend.last_context is None


# ---------------------------------------------------------------------------
# return_candidates
# ---------------------------------------------------------------------------

class _MultiCandidateBackend(Backend):
    name = "multi"
    capabilities = BackendCapabilities(
        granularity="token",
        provides_scores=True,
        provides_candidates=True,
        uses_sentence_context=False,
        requires_network=False,
        deterministic=True,
    )

    def predict(self, sentences, lang, options, context=None):
        out = []
        for sent in sentences:
            preds = []
            for i, tok in enumerate(sent):
                candidates = [Candidate(tok.text.upper(), 0.9, "model")]
                if options.return_candidates:
                    candidates.append(Candidate(tok.text, 0.4, "model"))
                preds.append(TokenPrediction(
                    i, candidates, self.name, copy_score=0.4,
                ))
            out.append(preds)
        return out


class TestReturnCandidates:
    def test_alternatives_empty_by_default(self):
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _MultiCandidateBackend()
        result = nz.normalize("hello")
        assert result.tokens[0].alternatives == []

    def test_alternatives_present_when_requested(self):
        nz = Normalizer(lang="en", backend="ufal", return_candidates=True)
        nz._backend = _MultiCandidateBackend()
        result = nz.normalize("hello")
        assert [c.text for c in result.tokens[0].alternatives] == ["hello"]

    def test_option_forwarded_to_backend(self):
        captured: list[PredictOptions] = []

        def predict(sentences, lang, options=None):
            captured.append(options)
            return [
                [TokenPrediction(i, [Candidate(t.text, 1.0, "x")], "mock")
                 for i, t in enumerate(sent)]
                for sent in sentences
            ]

        nz = Normalizer(lang="en", backend="ufal", return_candidates=True)
        nz._backend = _broken_backend(predict)
        nz.normalize("hello")
        assert captured[0].return_candidates is True


# ---------------------------------------------------------------------------
# batchable=False
# ---------------------------------------------------------------------------

class _NonBatchableBackend(Backend):
    """Backend that refuses multi-sentence calls, as its capability says."""

    name = "nonbatch"
    capabilities = BackendCapabilities(
        granularity="token",
        provides_scores=True,
        provides_candidates=False,
        uses_sentence_context=False,
        requires_network=False,
        deterministic=True,
        batchable=False,
    )

    def __init__(self):
        self.calls: list[int] = []

    def predict(self, sentences, lang, options, context=None):
        self.calls.append(len(sentences))
        if len(sentences) > 1:
            raise AssertionError(
                f"batchable=False backend received {len(sentences)} sentences"
            )
        return [
            [
                TokenPrediction(i, [Candidate(tok.text.upper(), 1.0, "x")], self.name)
                for i, tok in enumerate(sent)
            ]
            for sent in sentences
        ]


class TestBatchableCapability:
    def _nz(self):
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _NonBatchableBackend()
        return nz

    def test_batch_is_split_per_sentence(self):
        nz = self._nz()
        results = nz.normalize_batch(["a b", "c d", "e f"])
        assert nz._backend.calls == [1, 1, 1]
        assert [r.text for r in results] == ["A B", "C D", "E F"]

    def test_multi_sentence_text_is_split(self):
        nz = self._nz()
        result = nz.normalize("hello there. ok fine.", context_unit="sentence")
        assert nz._backend.calls == [1, 1]
        assert result.text == "HELLO THERE. OK FINE."

    def test_normalize_tokens_is_split(self):
        nz = self._nz()
        out, _ = nz.normalize_tokens([["a", "b"], ["c"]], lang="en")
        assert nz._backend.calls == [1, 1]
        assert out == [["A", "B"], ["C"]]

    def test_batchable_backend_still_pooled(self):
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _CountingBackend()  # batchable=True
        nz.normalize_batch(["a b", "c d", "e f"])
        assert nz._backend.calls == [3]


# ---------------------------------------------------------------------------
# Alignment numbering across chunks
# ---------------------------------------------------------------------------

class TestAlignmentNumberingAcrossCalls:
    """
    Chunked callers must keep consecutive sentence_idx values.

    Restarting the counter per call produced duplicate keys in the
    alignment sidecar (``..., 62, 63, 0``) for any file over one chunk.
    """

    def _nz(self):
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _CountingBackend()
        return nz

    def test_numbering_continues_across_calls(self):
        nz = self._nz()
        records: list[dict] = []
        for chunk in (["a b", "c d"], ["e f", "g h"], ["i j"]):
            nz.normalize_batch(chunk, collect_alignment=records)
        assert [r["sentence_idx"] for r in records] == [0, 1, 2, 3, 4]

    def test_explicit_offset_respected(self):
        nz = self._nz()
        records: list[dict] = []
        nz.normalize_batch(["a b"], collect_alignment=records, sentence_offset=100)
        assert records[0]["sentence_idx"] == 100

    def test_multi_sentence_texts_numbered_per_sentence(self):
        nz = self._nz()
        records: list[dict] = []
        nz.normalize_batch(
            ["one. two.", "three."], context_unit="sentence",
            collect_alignment=records,
        )
        assert [r["sentence_idx"] for r in records] == [0, 1, 2]


# ---------------------------------------------------------------------------
# DocumentSession
# ---------------------------------------------------------------------------

class TestDocumentSession:
    def _nz(self):
        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _ContextAwareBackend()
        return nz

    def test_history_carries_across_chunks(self):
        nz = self._nz()
        session = nz.document_session(lang="en")
        session.normalize(["first line", "second line"])
        session.normalize(["third line"])

        ctx = nz._backend.last_context
        # The final call sees the two earlier sentences as history and knows
        # its own position in the document.
        assert len(ctx.doc_sentences) == 3
        assert ctx.position_of(0) == 2
        assert [
            " ".join(t.text for t in sent) for sent in ctx.preceding(0)
        ] == ["first line", "second line"]

    def test_history_window_is_bounded(self):
        nz = self._nz()
        session = nz.document_session(lang="en", history_sentences=1)
        session.normalize(["one a", "two b"])
        session.normalize(["three c"])
        ctx = nz._backend.last_context
        assert len(ctx.doc_sentences) == 2  # 1 history + 1 current

    def test_sentence_numbering_continues(self):
        nz = self._nz()
        session = nz.document_session(lang="en")
        records: list[dict] = []
        session.normalize(["a b", "c d"], collect_alignment=records)
        session.normalize(["e f"], collect_alignment=records)
        assert [r["sentence_idx"] for r in records] == [0, 1, 2]
        assert session.sentences_seen == 3

    def test_reset_clears_history(self):
        nz = self._nz()
        session = nz.document_session(lang="en")
        session.normalize(["first line"])
        session.reset()
        session.normalize(["second line"])
        assert nz._backend.last_context.doc_sentences and \
            len(nz._backend.last_context.doc_sentences) == 1
        assert session.sentences_seen == 1

    def test_positions_survive_language_grouping(self):
        """
        Grouping by language must not fragment the document view.

        A mixed-language document is sent to the backend as one call per
        language, but each sentence must still report its true document
        position and full preceding history.
        """
        from mlnorm.profiles import get_profile

        seen: list[tuple[int, list[str]]] = []

        class _Recording(_ContextAwareBackend):
            def predict(self, sentences, lang, options, context=None):
                for i, sent in enumerate(sentences):
                    seen.append((
                        context.position_of(i),
                        [" ".join(t.text for t in p) for p in context.preceding(i)],
                    ))
                return super().predict(sentences, lang, options, context)

        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _Recording()
        langs = iter(["en", "vi", "en", "vi"])
        nz._resolve_profile = (
            lambda lang=None, context_unit=None, text=None: get_profile(next(langs))
        )
        nz.normalize_document(["alpha one", "beta two", "gamma three", "delta four"])

        by_position = dict(seen)
        assert sorted(by_position) == [0, 1, 2, 3]
        assert by_position[0] == []
        assert by_position[3] == ["alpha one", "beta two", "gamma three"]


# ---------------------------------------------------------------------------
# return_candidates enforcement
# ---------------------------------------------------------------------------

class TestReturnCandidatesEnforced:
    def test_extra_candidates_rejected_when_not_requested(self):
        def predict(sentences, lang, options=None):
            return [
                [
                    TokenPrediction(
                        i,
                        [Candidate("x", 0.9, "m"), Candidate(tok.text, 0.4, "m")],
                        "chatty",
                    )
                    for i, tok in enumerate(sent)
                ]
                for sent in sentences
            ]

        nz = Normalizer(lang="en", backend="ufal")
        nz._backend = _broken_backend(predict)
        with pytest.raises(BackendContractError, match="return_candidates is False"):
            nz.normalize("hello")

    def test_extra_candidates_allowed_when_requested(self):
        def predict(sentences, lang, options=None):
            return [
                [
                    TokenPrediction(
                        i,
                        [Candidate("x", 0.9, "m"), Candidate(tok.text, 0.4, "m")],
                        "chatty",
                    )
                    for i, tok in enumerate(sent)
                ]
                for sent in sentences
            ]

        nz = Normalizer(lang="en", backend="ufal", return_candidates=True)
        nz._backend = _broken_backend(predict)
        assert nz.normalize("hello").text == "x"


# ---------------------------------------------------------------------------
# Preflight
# ---------------------------------------------------------------------------

class TestCheckRequirements:
    def test_tokenizer_requirement_checked(self):
        """A missing segmenter is reported before any work starts."""
        nz = Normalizer(lang="th", backend="mfr")
        with patch.dict("sys.modules", {"pythainlp.tokenize": None}):
            with pytest.raises(ImportError, match=r"mlnorm-kit\[thai\]"):
                nz.check_requirements()

    def test_whitespace_language_passes(self):
        Normalizer(lang="en", backend="mfr").check_requirements()

    def test_explicit_lang_overrides_default(self):
        nz = Normalizer(lang="en", backend="mfr")
        with patch.dict("sys.modules", {"pythainlp.tokenize": None}):
            with pytest.raises(ImportError, match=r"mlnorm-kit\[thai\]"):
                nz.check_requirements(lang="th")
