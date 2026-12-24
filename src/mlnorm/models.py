"""
Core data structures for the mlnorm pipeline.

Defines the Token, NormalizedToken, Alignment, and NormalizationResult models
that flow through the 5-stage pipeline as specified in TOOLKIT_TECHNICAL_DESIGN.md §6.2, §9.1, §10.

The backend contract types (``Candidate``, ``TokenPrediction``,
``TextPrediction``) also live here so that ``NormalizedToken`` can carry
candidate objects without a circular import.  They are re-exported from
``mlnorm.backend``, which remains their canonical import location.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Optional


class TokenKind(enum.Enum):
    """Classification of a surface token (§6.2)."""
    WORD = "WORD"
    PUNCT = "PUNCT"
    URL = "URL"
    MENTION = "MENTION"
    HASHTAG = "HASHTAG"
    EMOTICON = "EMOTICON"
    EMOJI = "EMOJI"
    NUMBER = "NUMBER"


class EditOp(enum.Enum):
    """Edit operation classifying how a token was normalized (§9.1)."""
    COPY = "COPY"
    SUB = "SUB"
    SPLIT = "SPLIT"
    MERGE = "MERGE"
    DELETE = "DELETE"


@dataclass(frozen=True)
class Token:
    """
    A single surface token from the front-end tokenizer (§6.2).

    Attributes:
        text: Surface form as it appears in the (NFC-normalized) raw string.
        start: Character offset into the NFC-normalized raw string (inclusive).
        end: Character offset into the NFC-normalized raw string (exclusive).
        kind: Token type classification.
        space_after: Whether whitespace immediately followed this token in the raw string.
    """
    text: str
    start: int
    end: int
    kind: TokenKind
    space_after: bool


# ---------------------------------------------------------------------------
# Backend contract types (re-exported from mlnorm.backend)
# ---------------------------------------------------------------------------

#: ``Candidate.score_kind``: what the number in ``score`` stands for.
#: ``slot``: made from the log-probabilities of this slot's own answer.
SCORE_SLOT = "slot"
#: Made from the mean log-probability of a whole reply, so every slot that the
#: reply changed has the same one.
SCORE_RESPONSE = "response"
#: Fixed by a rule and not made from log-probabilities: a slot the model was not
#: asked about, a fallback, the copy that abstention puts in place of an answer
#: or, unless the slots have scores of their own, an answer equal to the input.
SCORE_CONVENTION = "convention"
#: There is no score. The number only keeps the field a number and must not be
#: compared with a threshold (``mlnorm.backend.meets_score_threshold``). A score
#: can be 0.0 too, so only this label tells the two apart.
SCORE_UNAVAILABLE = "unavailable"
#: The fixed 0.5 of an answer without log-probabilities. It is compared with a
#: threshold like a score, as it always was.
SCORE_PLACEHOLDER = "placeholder"


@dataclass(frozen=True)
class Candidate:
    """
    A single normalization candidate for one token.

    Attributes:
        text: Normalized output — "", a copy, a 1→1 substitution, or a
              space-joined 1→N split.
        score: The backend's score, on its own scale (see §3.3). Not the
            probability that ``text`` is correct.
        source: Provenance tag — "model", "lookup", "copy", "passthrough",
                "llm", :data:`DELETION_SOURCE`, etc.
        score_kind: What ``score`` stands for: one of the ``SCORE_*`` values.
            ``None``: the backend does not say (MFR, UFAL).
    """
    text: str
    score: float
    source: str
    score_kind: Optional[str] = None


#: ``Candidate.source`` of an *explicit* deletion: the backend's protocol could
#: say "remove this slot" as a value of its own (the LLM token protocol's JSON
#: ``null``, and only when its deletion policy allows it). ``text`` is ``""``
#: and ``normalize_tokens()`` removes the whole original slot — punctuation
#: stripped off before prediction is *not* reattached.
#:
#: An empty ``text`` under any other source keeps its old meaning, so backends
#: that never emit this tag (UFAL, MFR) are unaffected.
DELETION_SOURCE = "deletion"

#: ``Candidate.source`` of a slot the model produced no usable prediction for,
#: recorded instead of raised. Its text is the RAW token, but it is not a
#: COPY decision of the model: :attr:`TokenPrediction.generation_failure`
#: says why, and a scorer counts the slot as wrong whatever the text.
FALLBACK_SOURCE = "fallback"

#: Generation failures a backend may record instead of raising. Bytes that are
#: not valid UTF-8, and a selected candidate that never finished within the
#: decoder budget once every configured retry is spent. Nothing else.
GENERATION_FAILURE_INVALID_UTF8 = "invalid_utf8"
GENERATION_FAILURE_INCOMPLETE = "incomplete_generation"
GENERATION_FAILURES = (GENERATION_FAILURE_INVALID_UTF8, GENERATION_FAILURE_INCOMPLETE)

#: Per-slot status written next to the tokens when failures are recorded:
#: ``{"version": SLOT_STATUS_VERSION, "values": [...]}``, one value per slot,
#: ``SLOT_STATUS_OK`` or one of :data:`GENERATION_FAILURES`.
SLOT_STATUS_FIELD = "slot_status"
SLOT_STATUS_VERSION = 1
SLOT_STATUS_OK = "ok"


@dataclass
class TokenPrediction:
    """
    Prediction result for a single input token (§3.1).

    The backend returns exactly one TokenPrediction per input token;
    ``candidates[0]`` is the chosen output.

    Attributes:
        token_index: Index into the sentence's input token list (1:1 alignment).
        candidates: Ranked list of candidates; candidates[0] is the top pick.
            When ``PredictOptions.return_candidates`` is False (the default)
            backends emit only the chosen candidate — the list is never empty.
        backend: Which engine produced this prediction (e.g. "ufal", "mfr").
        abstained: True if the backend declined to commit (see §3.4).
        copy_score: The backend's score for *keeping the raw token*, on the
            same scale as ``candidates[*].score``.  ``None`` means "this
            backend cannot score the identity option" — which is different
            from "the identity option scored zero".  ``apply_abstention``
            relies on this distinction: ``abstain_margin`` is only
            meaningful when a real copy score exists (§3.4).
        overlap_aware_reattachment: The punctuation-reattachment policy of
            the backend that actually produced this prediction, recorded by
            a meta-backend (cascade) that relabels it (``cascade:cascade``
            hides the ``llm`` underneath). ``None``: not recorded — the
            backend that returned the prediction decides
            (``Backend.overlap_aware_prediction``).
        generation_failure: Why the model produced no usable prediction for
            this slot, when the backend recorded the failure instead of
            raising: ``"invalid_utf8"`` or ``"incomplete_generation"``
            (:data:`GENERATION_FAILURES`). The candidate is then a marked
            fallback (source ``"fallback"``), never a prediction. ``None``
            for every prediction the model actually made.
    """
    token_index: int
    candidates: list[Candidate]
    backend: str
    abstained: bool = False
    copy_score: Optional[float] = None
    overlap_aware_reattachment: Optional[bool] = None
    generation_failure: Optional[str] = None

    @property
    def output(self) -> str:
        """The chosen normalization (top candidate's text)."""
        return self.candidates[0].text

    @property
    def score(self) -> float:
        """The chosen normalization's score (top candidate's score).

        Compare it with a threshold through
        ``mlnorm.backend.meets_score_threshold``, which knows its kind.
        """
        return self.candidates[0].score

    @property
    def score_kind(self) -> Optional[str]:
        """What ``score`` stands for (top candidate's ``score_kind``)."""
        return self.candidates[0].score_kind

    @property
    def alternatives(self) -> list[Candidate]:
        """Candidates other than the chosen one (empty unless requested)."""
        return self.candidates[1:]


@dataclass
class TextPrediction:
    """
    Prediction result for one whole sentence from a string-level backend.

    String-level backends (e.g. the LLM backend with ``mode="string"``,
    chosen explicitly) rewrite a sentence as free text: they may reorder
    words, change spacing, and re-punctuate.  ``text`` is therefore the
    **authoritative** output — it must be handed to the caller verbatim
    rather than rebuilt from ``derived_tokens``.

    Attributes:
        text: The normalized sentence, exactly as the backend produced it.
        score: Optional sentence-level score (``None`` if unavailable).
        derived_tokens: Best-effort token-level view of ``text``, produced by
            an aligner. Useful for token metrics, provenance, and alignment
            records; **not** sufficient to reconstruct ``text``.
        alignment_fidelity: Quality of ``derived_tokens`` — ``"native"``,
            ``"derived"`` (heuristic alignment), or ``"unavailable"``.
    """
    text: str
    score: Optional[float] = None
    derived_tokens: list[TokenPrediction] = field(default_factory=list)
    alignment_fidelity: str = "derived"


@dataclass(frozen=True)
class StageDecision:
    """One cascade stage's decision for a single token (provenance trace)."""
    stage: str          # e.g. "cascade:mfr"
    raw_score: float    # backend's raw score
    accepted: bool      # whether the cascade accepted this prediction
    output: str         # the prediction text at this stage


@dataclass
class NormalizedToken:
    """
    A token after normalization, carrying the edit operation and alignment info (§9.1).

    Attributes:
        source: Input token(s) this corresponds to (len > 1 only for MERGE).
        raw: Source surface text (joined if merged).
        output: ÚFAL output string for the head token.
        op: The edit operation classification.
        score: The score of ``output``, on the scale of its backend.
        backend: Which backend produced this prediction (e.g. "ufal", "cascade:mfr").
        candidate_source: Who produced the final output. This is an open
            namespace — backends may define their own values. Known values:
            UFAL: "model" (beam search), "safety_rule" (cleanup override),
                  "passthrough" (postprocessor guard: number/non-alnum).
            MFR:  "lookup" (dictionary hit), "known" (frequency table match).
            LLM:  "llm" (LLM-generated output), "passthrough" (token-mode
                  slot the model was not asked about), "deletion"
                  (explicit deletion), "fallback" (best-effort copy for a
                  slot with no valid answer; non-strict runs only).
            Shared: "copy" (fallback copy, token not in predictions),
                    "abstention" (shared abstention reverted to original).
            Note: this field captures the *producer*, not every decision
            reason. When merge_repair converts a token to MERGE, the
            original candidate_source is preserved (the producer didn't
            change, the heuristic consumed it differently). For full
            decision traces, use decision_trace (opt-in).
        abstained: Whether shared abstention reverted this token.
        decision_trace: Per-stage cascade history (opt-in, empty by default).
        alternatives: Runner-up candidates for this token. Populated only
            when the caller asks for them (``Normalizer(return_candidates=
            True)``); empty otherwise.
        score_kind: What ``score`` stands for (``Candidate.score_kind``): with
            the LLM backend one of the ``SCORE_*`` values, of which
            ``"unavailable"`` means that there is no score. ``None``: the
            backend does not say.
    """
    source: list[Token]
    raw: str
    output: str
    op: EditOp
    score: float = 0.0
    backend: str = ""
    candidate_source: str = ""
    abstained: bool = False
    decision_trace: list[StageDecision] = field(default_factory=list)
    alternatives: list[Candidate] = field(default_factory=list)
    score_kind: Optional[str] = None


@dataclass(frozen=True)
class Alignment:
    """
    Maps a span in the NFC-normalized input to a span in the normalized output (§10.3).

    Note: offsets refer to the Unicode NFC-normalized input string (after
    ``normalize_unicode()``), not the original raw input.  If the original
    text contains decomposed characters or exotic whitespace, these offsets
    will not correspond 1:1 with the raw byte/code-point positions.

    Attributes:
        src_start: Character offset in the NFC-normalized input (inclusive).
        src_end: Character offset in the NFC-normalized input (exclusive).
        out_start: Character offset in the normalized output string (inclusive).
        out_end: Character offset in the normalized output string (exclusive).
        op: The edit operation for this alignment unit.
    """
    src_start: int
    src_end: int
    out_start: int
    out_end: int
    op: EditOp


@dataclass
class NormalizationResult:
    """
    The complete result of normalizing a single input string (§10.1).

    ``text`` is always authoritative.  ``tokens`` and ``alignment`` are
    authoritative too when ``text_source == "reconstruction"``, but are
    best-effort derived artifacts when ``text_source == "backend"`` — see
    the field docs below.

    Attributes:
        text: The normalized output string (authoritative).
        lang: Language code used.
        tokens: Per-token normalization details.
        alignment: Input-to-output character span alignments, referring to
            offsets in ``text``.
        text_source: How ``text`` was produced.
            ``"reconstruction"`` — assembled from per-token backend outputs
            (token-level backends). ``tokens`` fully explain ``text``.
            ``"backend"`` — emitted verbatim by a string-level backend.
            ``tokens`` are a derived view and must **not** be re-joined to
            rebuild ``text``; doing so re-imposes the input's spacing on
            output the backend deliberately re-spaced.
        alignment_fidelity: Quality of ``tokens``/``alignment`` —
            ``"native"`` (exact 1:1), ``"derived"`` (heuristic alignment
            from a string-level output), or ``"unavailable"``.
    """
    text: str
    lang: str
    tokens: list[NormalizedToken] = field(default_factory=list)
    alignment: list[Alignment] = field(default_factory=list)
    text_source: str = "reconstruction"
    alignment_fidelity: str = "native"

    def edits(self) -> list[NormalizedToken]:
        """Return only non-COPY operations, for diff/inspection."""
        return [t for t in self.tokens if t.op != EditOp.COPY]

    def provenance_summary(self) -> dict[str, int]:
        """Count how many tokens were handled by each backend (derived from tokens)."""
        counts: dict[str, int] = {}
        for tok in self.tokens:
            if tok.backend:
                counts[tok.backend] = counts.get(tok.backend, 0) + 1
        return counts
