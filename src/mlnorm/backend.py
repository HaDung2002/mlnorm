"""
Backend contract, types, and registry (§3 of PLUGGABLE_BACKENDS_PLAN.md).

Defines the abstract Backend interface, contract types (Candidate,
TokenPrediction, TextPrediction, PredictOptions, BackendCapabilities,
Context), a decorator-based registry for backend discovery, the
``validate_predictions`` contract checker, and the shared
``apply_abstention`` helper.

The contract *types* are defined in ``mlnorm.models`` (so that result
objects can carry them without a circular import) and re-exported here,
which remains their canonical import location::

    from mlnorm.backend import Candidate, TokenPrediction, TextPrediction
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Any, Optional, Sequence

from mlnorm.models import (
    DELETION_SOURCE, SCORE_CONVENTION, SCORE_UNAVAILABLE, Candidate,
    TextPrediction, Token, TokenPrediction,
)

logger = logging.getLogger(__name__)

__all__ = [
    "Backend",
    "BackendCapabilities",
    "BackendContractError",
    "Candidate",
    "Context",
    "DELETION_SOURCE",
    "PredictOptions",
    "SlotSource",
    "TextPrediction",
    "TokenPrediction",
    "apply_abstention",
    "list_backends",
    "make_backend",
    "meets_score_threshold",
    "register_backend",
    "validate_predictions",
    "validate_text_predictions",
]


# ---------------------------------------------------------------------------
# Contract types (§3.1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SlotSource:
    """
    Where one ``predict()`` sentence came from in the caller's input (§3.1).

    ``Normalizer.normalize_tokens()`` may strip punctuation off every slot and
    split one input sentence into several, so a backend sees the stripped
    cores of a sub-range of the original slots. A backend that addresses slots
    outside the process — the LLM token protocol puts slot addresses on the
    wire — uses this to name each slot by its *original* address, and to show
    the unstripped text as context. Other backends ignore it.

    Attributes:
        sentence_id: The caller's id for the original sentence: the corpus
            ``sentence_idx`` when the runner supplies one, otherwise the
            sentence's position in the ``normalize_tokens()`` call. It is not
            the sentence's position inside this ``predict()`` call.
        slots: Original slot index of each token, in token order.
        raw: Original (unstripped) text of each slot, in token order.
        protected: Per token, whether the caller will restore the RAW slot
            verbatim whatever the backend returns (``protect_tokens``). Empty
            means none. A backend that sends work elsewhere (LLM token mode)
            leaves these slots out of it; others may ignore the flag.
    """
    sentence_id: int
    slots: tuple[int, ...]
    raw: tuple[str, ...]
    protected: tuple[bool, ...] = ()


@dataclass(frozen=True)
class PredictOptions:
    """
    Per-call options passed to Backend.predict() (§3.1).

    Attributes:
        bias: Identity-score multiplier; None → inherit from LangProfile.bias.
        return_candidates: If True, backends keep their full beam/candidate
            list on each TokenPrediction. If False (default) they emit only
            the chosen candidate. This is a **contract**, not a hint:
            ``candidates`` always holds exactly one entry when False, so
            callers can rely on it either way. Abstention does not depend on
            it — the identity score travels in ``TokenPrediction.copy_score``.
        abstain_below: Score threshold for leave-as-is (None disables).
        abstain_margin: Min margin of the top candidate over the copy score.
            Requires a backend that reports ``copy_score`` (see §3.4).
        strict: Treat an execution failure as a failure rather than filling
            the gap with a copy. A missing, duplicate or out-of-range
            prediction, an exhausted provider, or a sentence that was never
            sent to the model are all *execution* failures: the output would
            have the right shape while carrying tokens no model ever saw.
            Legitimate copies — model identity, passthrough protection,
            declared abstention — are unaffected. Default True; set False only
            for a workflow that has explicitly chosen best-effort behaviour.
        force_token_mode: Ask string-level backends to produce genuine
            per-token predictions instead of a rewritten sentence.
        slot_sources: One :class:`SlotSource` per sentence of *this* call, in
            order, or ``None`` when the caller has no addresses beyond the
            call itself. Anything that calls a backend on a subset of its
            sentences must hand on the matching subset — use
            :meth:`for_sentences` — so the addresses never drift onto other
            sentences.
        trace: An LLM trace scope (``mlnorm.llm_trace.TraceBatch``) when the
            caller asked for ``--llm-trace-dir``, else ``None``. Only the LLM
            backend in token mode reads it; the Normalizer refuses any other
            backend before inference instead of running it untraced. It never
            changes what is predicted.
        slot_status: The caller keeps a per-slot status next to the
            predictions (``Normalizer.normalize_tokens(slot_status=[...])``,
            which the token-file runner and ``normalize-tokens`` use). A
            backend that records a generation failure in place of raising
            (UFAL ``generation_failures="record"``) refuses a strict call
            without it: the marked fallback would reach an output that has no
            place for the mark, and be read as a prediction.
    """
    bias: Optional[float] = None
    return_candidates: bool = False
    abstain_below: Optional[float] = None
    abstain_margin: Optional[float] = None
    force_token_mode: bool = False
    strict: bool = True
    slot_sources: Optional[tuple[SlotSource, ...]] = None
    trace: Optional[Any] = None
    slot_status: bool = False

    def for_sentences(self, indices: Sequence[int]) -> "PredictOptions":
        """Options for a call on ``[sentences[i] for i in indices]``."""
        if self.slot_sources is None:
            return self
        return replace(
            self, slot_sources=tuple(self.slot_sources[i] for i in indices),
        )


@dataclass(frozen=True)
class BackendCapabilities:
    """
    Declares what a backend can and cannot do (§3.1).

    Attributes:
        granularity: "token" or "string".
        provides_scores: If False, abstention margins are unavailable.
        provides_candidates: Whether >1 candidate per token is supported.
            Backends that declare False must still honour
            ``PredictOptions.return_candidates`` by emitting a single
            candidate; they simply never have runners-up to add.
        uses_sentence_context: Whether the backend conditions on neighbouring
            tokens *within* the sentence it is normalizing (e.g. UFAL's
            sentinel wrapping). This says nothing about cross-sentence input.
        supports_document_context: Whether the backend can make use of a
            ``Context`` describing the surrounding document (preceding and
            following sentences). Backends that declare True receive a
            ``Context`` from ``Normalizer.normalize_document()``.
        requires_network: Whether inference requires a network call.
        deterministic: Whether output is reproducible run-to-run.
        languages: Supported languages; None means all 17.
        batchable: Whether the backend supports batched predict calls.
        alignment_fidelity: Quality of token-level alignment.
            ``"native"`` — exact 1:1 token mapping (UFAL, MFR, token-mode LLM).
            ``"derived"`` — heuristic alignment from string output (LLM string-mode DP bridge).
            ``"unavailable"`` — no token alignment (custom string backend without bridge).

    Note:
        ``uses_sentence_context`` was previously named ``supports_context``,
        which conflated the two notions above. The old name remains readable
        as a property, but must not be used as a constructor keyword.
    """
    granularity: str
    provides_scores: bool
    provides_candidates: bool
    uses_sentence_context: bool
    requires_network: bool
    deterministic: bool
    languages: Optional[frozenset[str]] = None
    batchable: bool = True
    alignment_fidelity: str = "native"
    supports_document_context: bool = False

    @property
    def supports_context(self) -> bool:
        """Deprecated read-only alias for ``uses_sentence_context``."""
        return self.uses_sentence_context


@dataclass(frozen=True)
class Context:
    """
    Cross-sentence (document) context for a ``predict()`` call (§3.1).

    A ``Context`` tells the backend that the sentences it received are part
    of one continuous document rather than unrelated inputs, and where in
    that document they sit. Backends that declare
    ``supports_document_context=True`` may use it (e.g. to condition an LLM
    prompt on the preceding sentence); all others ignore it.

    ``Normalizer`` passes a Context only from ``normalize_document()`` and
    ``DocumentSession``. ``normalize()`` and ``normalize_batch()`` pass
    ``None``, because their inputs are independent items.

    Attributes:
        doc_sentences: The document's sentences in order, including those
            outside the current ``predict()`` call — sentences already
            processed in earlier calls (a rolling history) as well as
            sentences of the current one.
        sentence_index: Index into ``doc_sentences`` of the first sentence
            of the current call.
        sentence_positions: Index into ``doc_sentences`` for **each**
            sentence of the current call, in call order. Needed because a
            call's sentences are not necessarily contiguous in the document:
            ``Normalizer`` groups inputs by language profile, so a
            mixed-language document yields calls that skip positions. When
            ``None``, positions are ``sentence_index + i``.
    """
    doc_sentences: Optional[list[list[Token]]] = None
    sentence_index: Optional[int] = None
    sentence_positions: Optional[tuple[int, ...]] = None

    def position_of(self, call_index: int) -> Optional[int]:
        """Document position of the *call_index*-th sentence of this call."""
        if self.sentence_positions is not None:
            if 0 <= call_index < len(self.sentence_positions):
                return self.sentence_positions[call_index]
            return None
        if self.sentence_index is None:
            return None
        return self.sentence_index + call_index

    def preceding(self, call_index: int) -> list[list[Token]]:
        """
        Document sentences that come before this call's *call_index*-th one.

        Returns ``[]`` when there is no document information, so a
        context-free call and a document call at position 0 behave alike.
        """
        if self.doc_sentences is None:
            return []
        position = self.position_of(call_index)
        if position is None:
            return []
        return self.doc_sentences[:position]


# ---------------------------------------------------------------------------
# Contract validation (§3.2)
# ---------------------------------------------------------------------------

class BackendContractError(ValueError):
    """
    Raised when a backend's ``predict()`` output violates the contract.

    The contract is: one ``TokenPrediction`` per input token, per sentence,
    with in-range non-duplicate ``token_index`` values and a non-empty
    ``candidates`` list. Violations used to surface either as a bare
    ``IndexError`` deep inside reconstruction or — worse — as silently
    truncated output, because reconstruction ``zip()``s tokens with outputs.
    """


def _describe(backend_name: str, sentence_idx: Optional[int] = None) -> str:
    """Build the ``Backend 'x' (sentence N)`` prefix used in error messages."""
    where = f"Backend {backend_name!r}"
    if sentence_idx is not None:
        where += f", sentence {sentence_idx}"
    return where


def validate_predictions(
    sentences: list[list[Token]],
    predictions,
    backend_name: str,
    options: Optional[PredictOptions] = None,
) -> list[list[TokenPrediction]]:
    """
    Validate and canonicalize a backend's ``predict()`` output (§3.2).

    Every backend result — built-in, cascade stage, or third-party plugin —
    passes through here before the pipeline touches it, so a broken backend
    fails loudly at its own boundary instead of silently dropping tokens
    during reconstruction.

    Checks, per call:
      * the result is a list with exactly one entry per input sentence;
      * each sentence's entry is a list of ``TokenPrediction`` objects;
      * ``token_index`` is a real ``int`` in ``[0, len(sentence))`` —
        negative indices are rejected rather than silently wrapping;
      * indices are unique and cover the sentence exactly once;
      * ``candidates`` is non-empty, each ``text`` is a ``str`` and each
        ``score`` is a finite number;
      * when *options* is given and ``return_candidates`` is False, exactly
        one candidate is returned — so callers can rely on
        ``len(candidates) == 1`` rather than hoping backends comply.

    Args:
        sentences: The tokenized input handed to ``predict()``.
        predictions: Whatever the backend returned.
        backend_name: Name used in error messages.
        options: The options the backend was called with. Optional so that
            the validator stays usable standalone; pass it to enforce the
            option-dependent parts of the contract.

    Returns:
        The predictions, with each sentence's list sorted by ``token_index``
        so downstream code can rely on positional order.

    Raises:
        BackendContractError: On any violation, naming backend, sentence,
        and token.
    """
    want_single = options is not None and not options.return_candidates
    if not isinstance(predictions, list):
        raise BackendContractError(
            f"{_describe(backend_name)} returned {type(predictions).__name__}, "
            f"expected a list of per-sentence prediction lists."
        )

    if len(predictions) != len(sentences):
        raise BackendContractError(
            f"{_describe(backend_name)} returned {len(predictions)} sentence(s) "
            f"for {len(sentences)} input sentence(s). predict() must return "
            f"one prediction list per input sentence, in the same order."
        )

    validated: list[list[TokenPrediction]] = []

    for si, (sent_tokens, sent_preds) in enumerate(zip(sentences, predictions)):
        if not isinstance(sent_preds, list):
            raise BackendContractError(
                f"{_describe(backend_name, si)} returned "
                f"{type(sent_preds).__name__}, expected a list of TokenPrediction."
            )

        n_tokens = len(sent_tokens)
        if len(sent_preds) != n_tokens:
            raise BackendContractError(
                f"{_describe(backend_name, si)} returned {len(sent_preds)} "
                f"prediction(s) for {n_tokens} token(s). predict() must return "
                f"exactly one TokenPrediction per input token — a short list "
                f"would silently truncate the output text."
            )

        seen: list[bool] = [False] * n_tokens
        for pred in sent_preds:
            if not isinstance(pred, TokenPrediction):
                raise BackendContractError(
                    f"{_describe(backend_name, si)} returned "
                    f"{type(pred).__name__}, expected TokenPrediction."
                )

            idx = pred.token_index
            # bool is a subclass of int — reject it explicitly.
            if not isinstance(idx, int) or isinstance(idx, bool):
                raise BackendContractError(
                    f"{_describe(backend_name, si)} has token_index="
                    f"{idx!r} ({type(idx).__name__}), expected int."
                )
            if not 0 <= idx < n_tokens:
                raise BackendContractError(
                    f"{_describe(backend_name, si)} has token_index={idx}, "
                    f"outside the valid range [0, {n_tokens})."
                )
            if seen[idx]:
                raise BackendContractError(
                    f"{_describe(backend_name, si)} has duplicate "
                    f"token_index={idx}; each token must be predicted once."
                )
            seen[idx] = True

            if not isinstance(pred.candidates, list) or not pred.candidates:
                raise BackendContractError(
                    f"{_describe(backend_name, si)} token {idx} has an empty "
                    f"candidate list; candidates[0] is the chosen output and "
                    f"is required (use a copy candidate to decline)."
                )
            if want_single and len(pred.candidates) > 1:
                raise BackendContractError(
                    f"{_describe(backend_name, si)} token {idx} returned "
                    f"{len(pred.candidates)} candidates although "
                    f"PredictOptions.return_candidates is False; emit only "
                    f"the chosen candidate and report the identity score via "
                    f"TokenPrediction.copy_score."
                )
            for ci, cand in enumerate(pred.candidates):
                if not isinstance(cand, Candidate):
                    raise BackendContractError(
                        f"{_describe(backend_name, si)} token {idx} "
                        f"candidate {ci} is {type(cand).__name__}, "
                        f"expected Candidate."
                    )
                if not isinstance(cand.text, str):
                    raise BackendContractError(
                        f"{_describe(backend_name, si)} token {idx} "
                        f"candidate {ci} has non-string text "
                        f"{cand.text!r}."
                    )
                if not isinstance(cand.score, (int, float)) or not math.isfinite(cand.score):
                    raise BackendContractError(
                        f"{_describe(backend_name, si)} token {idx} "
                        f"candidate {ci} has non-finite score {cand.score!r}."
                    )

            if pred.copy_score is not None and (
                not isinstance(pred.copy_score, (int, float))
                or not math.isfinite(pred.copy_score)
            ):
                raise BackendContractError(
                    f"{_describe(backend_name, si)} token {idx} has non-finite "
                    f"copy_score {pred.copy_score!r}."
                )

        # Sort so downstream code may treat position == token_index.
        validated.append(sorted(sent_preds, key=lambda p: p.token_index))

    return validated


VALID_ALIGNMENT_FIDELITIES = frozenset({"native", "derived", "unavailable"})


def validate_text_predictions(
    sentences: list[list[Token]],
    predictions,
    backend_name: str,
    options: Optional[PredictOptions] = None,
) -> list[TextPrediction]:
    """
    Validate a string-level backend's ``predict_text()`` output.

    Checks, per call:
      * exactly one ``TextPrediction`` per input sentence, in order;
      * ``text`` is a ``str``;
      * ``score`` is ``None`` or a finite number;
      * ``alignment_fidelity`` is one of ``native``/``derived``/
        ``unavailable`` — the field is copied straight onto
        ``NormalizationResult``, so an unknown value would mislead every
        downstream consumer;
      * ``derived_tokens`` is a list, and is consistent with the declared
        fidelity: a token view must come with a real fidelity, and a
        non-``unavailable`` fidelity must come with a token view;
      * ``derived_tokens``, when present, satisfies the full
        ``predict()`` contract against the input tokens.

    Raises:
        BackendContractError: On any violation.
    """
    if not isinstance(predictions, list):
        raise BackendContractError(
            f"{_describe(backend_name)} predict_text() returned "
            f"{type(predictions).__name__}, expected a list of TextPrediction."
        )
    if len(predictions) != len(sentences):
        raise BackendContractError(
            f"{_describe(backend_name)} predict_text() returned "
            f"{len(predictions)} result(s) for {len(sentences)} input "
            f"sentence(s); one per sentence is required, in the same order."
        )

    for si, (sent_tokens, pred) in enumerate(zip(sentences, predictions)):
        if not isinstance(pred, TextPrediction):
            raise BackendContractError(
                f"{_describe(backend_name, si)} predict_text() returned "
                f"{type(pred).__name__}, expected TextPrediction."
            )
        if not isinstance(pred.text, str):
            raise BackendContractError(
                f"{_describe(backend_name, si)} predict_text() produced "
                f"non-string text {pred.text!r}."
            )
        if pred.score is not None and (
            not isinstance(pred.score, (int, float))
            or isinstance(pred.score, bool)
            or not math.isfinite(pred.score)
        ):
            raise BackendContractError(
                f"{_describe(backend_name, si)} predict_text() produced "
                f"score {pred.score!r}; expected a finite number or None."
            )
        if pred.alignment_fidelity not in VALID_ALIGNMENT_FIDELITIES:
            raise BackendContractError(
                f"{_describe(backend_name, si)} predict_text() declared "
                f"alignment_fidelity={pred.alignment_fidelity!r}; expected "
                f"one of {sorted(VALID_ALIGNMENT_FIDELITIES)}."
            )
        if not isinstance(pred.derived_tokens, list):
            raise BackendContractError(
                f"{_describe(backend_name, si)} predict_text() produced "
                f"derived_tokens of type "
                f"{type(pred.derived_tokens).__name__}; expected a list "
                f"(empty when no token view is available)."
            )
        if pred.derived_tokens and pred.alignment_fidelity == "unavailable":
            raise BackendContractError(
                f"{_describe(backend_name, si)} predict_text() supplied "
                f"derived_tokens but declared alignment_fidelity="
                f"'unavailable'; declare 'native' or 'derived' instead."
            )
        if (
            not pred.derived_tokens
            and sent_tokens
            and pred.alignment_fidelity != "unavailable"
        ):
            raise BackendContractError(
                f"{_describe(backend_name, si)} predict_text() declared "
                f"alignment_fidelity={pred.alignment_fidelity!r} but supplied "
                f"no derived_tokens for a {len(sent_tokens)}-token sentence; "
                f"declare 'unavailable' when there is no token view."
            )
        if pred.derived_tokens:
            validate_predictions(
                [sent_tokens], [pred.derived_tokens], backend_name, options,
            )

    return predictions


# ---------------------------------------------------------------------------
# Backend ABC (§3.2)
# ---------------------------------------------------------------------------

class Backend(ABC):
    """
    Abstract base class for normalization backends (§3.2).

    A backend's job is to produce, for each input token, a TokenPrediction
    containing the normalized output (copy, substitution, split, or merge/
    deletion). All token-level backends emit the same shape, so reconstruction
    and evaluation are unchanged and uniform.

    Subclasses must set ``name`` and ``capabilities`` as class attributes and
    implement ``predict()``.

    **The predict() contract** (enforced by ``validate_predictions``):

    * return one list per input sentence, in input order;
    * within a sentence, return exactly one ``TokenPrediction`` per input
      token, with a unique in-range ``token_index``;
    * never return an empty ``candidates`` list — emit a copy candidate to
      decline;
    * honour ``options.return_candidates``: emit only the chosen candidate
      when it is False, and report the identity score via ``copy_score``
      rather than by smuggling a copy candidate into the list.

    Backends whose natural unit is a whole sentence set
    ``capabilities.granularity = "string"`` and implement ``predict_text()``
    in addition to ``predict()``.
    """

    name: str
    capabilities: BackendCapabilities

    def load(self, lang: str) -> None:
        """Lazy, idempotent per-language initialization (e.g. load checkpoint)."""

    def unload(self, lang: str) -> None:
        """Release per-language resources (e.g. evict model from GPU)."""

    def check_requirements(self) -> None:
        """
        Verify this backend's optional dependencies are importable.

        Backends built on optional extras (torch, provider SDKs) override
        this so that ``Normalizer.check_requirements()`` can fail fast with
        the exact ``pip install`` command, instead of surfacing the error
        only once real work has started. The default is a no-op.
        """

    def supports(self, lang: str) -> bool:
        """Check whether this backend supports a given language."""
        return (
            self.capabilities.languages is None
            or lang in self.capabilities.languages
        )

    def exports_score_kind(self) -> bool:
        """
        Whether a file that records this backend's scores also says what each
        one stands for (``score_kind`` next to ``score``). False: the records
        keep the fields they always had. True for a mode whose scores cannot be
        read without it (LLM ``scoring: slot_logprobs``).
        """
        return False

    #: With ``Normalizer.normalize_tokens(strip_punct=True)``: whether the
    #: stripped RAW prefix/suffix is put back only where a changed prediction
    #: does not already reproduce it at its edge (boundary-overlap policy,
    #: ``mlnorm.normalizer._reattach_punctuation``). False keeps the original
    #: behaviour — prefix + prediction + suffix — for backends whose outputs
    #: were benchmarked that way (MFR, UFAL). The LLM backend sets True: a
    #: model given ``e.a`` for RAW ``e.a.`` may itself answer ``e.a.``.
    overlap_aware_reattachment: bool = False

    def overlap_aware_prediction(self, pred: TokenPrediction) -> bool:
        """
        Whether *pred*'s stripped punctuation is put back with the
        boundary-overlap policy. Decided by the backend that produced the
        prediction: the policy recorded on it by a meta-backend (cascade,
        at any nesting depth) when present, else this backend's own
        ``overlap_aware_reattachment``.
        """
        if pred.overlap_aware_reattachment is not None:
            return pred.overlap_aware_reattachment is True
        return type(self).overlap_aware_reattachment is True

    def resolve_token_abstention(self, options: PredictOptions) -> PredictOptions:
        """
        The abstention settings that actually apply to this backend's
        token-level predictions. The default is *options* unchanged; a
        backend with its own abstention setting (LLM ``abstain_below``)
        applies its precedence rule here, and refuses — before inference — a
        setting it could not honour.
        """
        return options

    def get_alignment_fidelity(self) -> str:
        """Return the effective alignment fidelity for the last predict() call.

        By default returns the static capability value. Backends where the
        fidelity depends on runtime options (e.g. LLM with
        ``force_token_mode``) should override this to reflect the actual
        code path taken.
        """
        return self.capabilities.alignment_fidelity

    @abstractmethod
    def predict(
        self,
        sentences: list[list[Token]],
        lang: str,
        options: PredictOptions,
        context: Optional[Context] = None,
    ) -> list[list[TokenPrediction]]:
        """
        Primary contract — batch-level prediction (§3.2).

        Args:
            sentences: Tokenized input as a list of sentences, each a list of
                       Token objects.
            lang: Language code.
            options: Per-call options (bias, abstention thresholds, etc.).
            context: Optional cross-sentence context.

        Returns:
            A list of lists of TokenPrediction, 1:1 aligned with the input
            sentences and tokens.
        """
        ...

    def predict_string(
        self,
        sentences: list[list[Token]],
        lang: str,
    ) -> list[str]:
        """
        Optional string-level prediction for ``granularity="string"`` backends.

        Raises NotImplementedError by default.
        """
        raise NotImplementedError(
            f"Backend '{self.name}' does not support string-level prediction."
        )

    def predict_text(
        self,
        sentences: list[list[Token]],
        lang: str,
        options: Optional[PredictOptions] = None,
        context: Optional[Context] = None,
    ) -> list[TextPrediction]:
        """
        Authoritative string-level prediction for ``granularity="string"``
        backends — one ``TextPrediction`` per input sentence.

        ``Normalizer`` calls this instead of ``predict()`` for string-level
        backends and returns ``TextPrediction.text`` verbatim, so a backend
        that re-spaces, re-punctuates, or reorders a sentence keeps that
        output intact. Running such a backend through the token pipeline
        instead re-imposes the *input's* spacing on it, turning
        ``"Hey! Are you there?"`` back into ``"Hey!Are you there?"``.

        The default implementation adapts a legacy ``predict_string()``
        backend and reports ``alignment_fidelity="unavailable"`` because no
        token-level view is available. Backends with an aligner (e.g. the
        LLM backend's DP bridge) should override this and fill in
        ``derived_tokens`` with fidelity ``"derived"``.
        """
        strings = self.predict_string(sentences, lang)
        return [
            TextPrediction(
                text=text,
                score=None,
                derived_tokens=[],
                alignment_fidelity="unavailable",
            )
            for text in strings
        ]


# ---------------------------------------------------------------------------
# Registry (§9 of PLUGGABLE_BACKENDS_PLAN.md)
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, type[Backend]] = {}
_plugins_loaded: bool = False


def register_backend(name: str):
    """
    Class decorator that registers a Backend subclass under *name*.

    Usage::

        @register_backend("ufal")
        class UfalBackend(Backend):
            ...
    """
    def decorator(cls: type[Backend]) -> type[Backend]:
        _REGISTRY[name] = cls
        return cls
    return decorator


def _load_builtin_backends() -> None:
    """
    Import the built-in backends package so that ``@register_backend``
    decorators fire and populate ``_REGISTRY``.

    Called lazily on first ``make_backend`` call — keeps startup fast
    and avoids circular imports.
    """
    global _builtins_loaded
    if _builtins_loaded:
        return
    _builtins_loaded = True

    try:
        import mlnorm.backends  # noqa: F401 — triggers @register_backend
    except ImportError as exc:
        logger.warning("Failed to import built-in backends: %s", exc)


_builtins_loaded = False


def _load_entry_point_plugins() -> None:
    """
    Discover third-party backends registered via the ``mlnorm.backends``
    entry-point group.

    Called lazily on first ``make_backend`` miss — keeps startup fast.
    """
    global _plugins_loaded
    if _plugins_loaded:
        return
    _plugins_loaded = True

    try:
        # Python 3.9+
        from importlib.metadata import entry_points

        # entry_points() API differs between 3.9 and 3.12+
        try:
            eps = entry_points(group="mlnorm.backends")
        except TypeError:
            eps = entry_points().get("mlnorm.backends", [])

        for ep in eps:
            if ep.name not in _REGISTRY:
                try:
                    ep.load()  # triggers module import → @register_backend fires
                except Exception as exc:
                    logger.warning(
                        "Failed to load backend plugin %r: %s", ep.name, exc
                    )
    except ImportError:
        pass


def has_backend(name: str) -> bool:
    """
    Whether *name* is a registered backend.

    Looks the name up as :func:`make_backend` does: built-in backends first,
    third-party entry-point plugins only when the name is not among them, so
    checking a built-in name never imports an unrelated plugin.
    """
    _load_builtin_backends()
    if name not in _REGISTRY:
        _load_entry_point_plugins()
    return name in _REGISTRY


def make_backend(name: str, **cfg) -> Backend:
    """
    Instantiate a backend by registered name.

    Consults the decorator-based registry first, then entry-point plugins.

    Args:
        name: Registered backend name (e.g. "ufal", "mfr", "llm").
        **cfg: Backend-specific constructor keyword arguments.

    Returns:
        An initialized Backend instance.

    Raises:
        ValueError: If no backend is registered under *name*.
    """
    if not has_backend(name):
        available = ", ".join(sorted(_REGISTRY)) or "(none)"
        raise ValueError(
            f"Unknown backend: {name!r}. Available: {available}."
        )
    return _REGISTRY[name](**cfg)


def list_backends() -> list[str]:
    """Return sorted list of registered backend names."""
    _load_builtin_backends()
    _load_entry_point_plugins()
    return sorted(_REGISTRY)


# ---------------------------------------------------------------------------
# Shared abstention (§3.4)
# ---------------------------------------------------------------------------

def resolve_copy_score(pred: TokenPrediction, raw: str) -> Optional[float]:
    """
    Return the backend's score for keeping *raw*, or ``None`` if unknown.

    Prefers the explicit ``copy_score`` field; falls back to an identity
    candidate in the candidate list (which only exists when the caller
    asked for candidates). ``None`` means "this backend cannot score the
    identity option" — it is deliberately *not* coerced to 0.0, and the number
    of a candidate without a score is not one either.
    """
    if pred.copy_score is not None:
        return pred.copy_score
    return next((c.score for c in pred.candidates
                 if c.text == raw and c.score_kind != SCORE_UNAVAILABLE), None)


def exports_score_kind(backend) -> bool:
    """:meth:`Backend.exports_score_kind`, False for an object without it."""
    # Read from the class, so a stand-in object cannot answer in its place.
    method = getattr(type(backend), "exports_score_kind", None)
    return callable(method) and method(backend) is True


def meets_score_threshold(pred: TokenPrediction, threshold: float) -> bool:
    """
    Whether *pred* has a score and it is at least *threshold*.

    A prediction without a score (``score_kind`` ``"unavailable"``) meets no
    threshold, zero and negative ones included: the number it carries is not a
    score, so comparing it would let through what nothing vouches for. Every
    decision that needs a score asks here, so that all of them agree.
    """
    return (getattr(pred, "score_kind", None) != SCORE_UNAVAILABLE
            and pred.score >= threshold)


# Backends already warned about for an unusable abstain_margin.
_margin_warned: set[str] = set()


def apply_abstention(
    pred: TokenPrediction,
    raw: str,
    opt: PredictOptions,
) -> TokenPrediction:
    """
    Apply abstention logic *after* predict, uniformly across backends (§3.4).

    If the top candidate differs from the raw token and its score is
    too low (below ``abstain_below``) or its margin over the copy score is
    too small (below ``abstain_margin``), the prediction is reverted to a
    copy of the raw token. With ``abstain_below`` set, a change without a
    score is reverted too (:func:`meets_score_threshold`).

    ``abstain_margin`` needs a real identity score. When the backend cannot
    supply one (``copy_score is None`` and no identity candidate), the
    margin check is **skipped** with a one-time warning rather than
    evaluated against a fabricated 0.0 — which silently turned
    "distance between two candidates" into an absolute threshold on a
    backend-specific score scale. ``abstain_below`` is unaffected.

    Args:
        pred: The backend's prediction for one token.
        raw: The original surface form of the token.
        opt: PredictOptions with abstention thresholds.

    Returns:
        The (possibly modified) TokenPrediction, with ``abstained=True``
        if a fallback was applied.
    """
    top = pred.candidates[0]
    if top.text == raw:
        return pred  # already a copy — nothing to abstain from

    copy_score = resolve_copy_score(pred, raw)

    below = opt.abstain_below is not None and not (
        meets_score_threshold(pred, opt.abstain_below)
        # No score is below NaN, so with it scored changes were always kept.
        or (math.isnan(opt.abstain_below)
            and top.score_kind != SCORE_UNAVAILABLE)
    )

    margin = False
    if opt.abstain_margin is not None:
        if copy_score is None:
            if pred.backend not in _margin_warned:
                _margin_warned.add(pred.backend)
                logger.warning(
                    "abstain_margin=%s is inactive for backend %r: it does not "
                    "report a copy_score, so there is no identity score to "
                    "measure a margin against. Use abstain_below for an "
                    "absolute threshold on this backend's score scale.",
                    opt.abstain_margin, pred.backend,
                )
        else:
            margin = (top.score - copy_score) < opt.abstain_margin

    if below or margin:
        # The copy candidate carries the backend's identity score when it has
        # one, and 0.0 ("unscored copy") when it does not.
        copy_cand = Candidate(
            raw, copy_score if copy_score is not None else 0.0, "copy",
            None if top.score_kind is None else SCORE_CONVENTION,
        )
        # Keep the rejected prediction as a runner-up only when the caller
        # asked for candidates — otherwise the single-candidate contract holds.
        # It keeps its own score_kind.
        candidates = (
            [copy_cand, *pred.candidates] if opt.return_candidates else [copy_cand]
        )
        return replace(pred, candidates=candidates, abstained=True)

    return pred
