"""
Postprocessors adapted from ÚFAL (§2.3, §8).

Implements the AlnumPostprocessor and NonePostprocessor with bias rebalancing,
exactly matching ÚFAL's behavior. Adapted (not imported) from ufal/utility/postprocessor.py
to keep mlnorm self-contained.

Also implements ConfidenceTriage (Idea 8 from POSTPROCESSING_IDEAS.md) with
edit-distance safety net (Idea 2) and CleanupRules (Idea 6) as the optional
"enhance" layer.

DictValidator lives in ``mlnorm.dict_validator`` and is re-exported here
for backward compatibility.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

from mlnorm.dict_validator import DictValidator, load_dict_validator

logger = logging.getLogger(__name__)


class AbstractPostprocessor:
    """Base postprocessor with score rebalancing via bias (§2.3)."""

    def __init__(self, bias: float = 1.0):
        self.bias = bias

    def __call__(self, raw: str, predictions: list[tuple[str, float]]) -> str:
        raise NotImplementedError

    def is_passthrough(self, raw: str) -> bool:
        """Return True if this token would be force-copied by guard rules."""
        return False

    def rebalance(
        self, raw: str, predictions: list[tuple[str, float]]
    ) -> list[tuple[str, float]]:
        """
        Rebalance prediction scores using the bias parameter.

        Adds ``log(bias)`` to the identity/copy candidate's score.
        Because UFAL scores are negative log-probs (higher = better),
        this works correctly regardless of score sign:

          - bias > 1.0 → ``log(bias) > 0`` → identity score increases
            → more conservative (favors keeping the original)
          - bias < 1.0 → ``log(bias) < 0`` → identity score decreases
            → more aggressive (favors normalization)
          - bias == 1.0 → ``log(1) == 0`` → no change (default)
        """
        log_bias = math.log(self.bias) if self.bias != 1.0 else 0.0
        predictions = [
            (w, s + log_bias) if w == raw else (w, s)
            for w, s in predictions
        ]
        predictions.sort(key=lambda item: item[1], reverse=True)
        return predictions

    def select_index(
        self, raw: str, predictions: list[tuple[str, float]]
    ) -> Optional[int]:
        """
        Index into *predictions* of the candidate ``__call__`` returns.

        ``None`` for a passthrough (the output is RAW, no beam is used) or an
        empty list. Mirrors :meth:`rebalance` followed by "pick the top": the
        identity candidate gets ``log(bias)``, candidates are ordered by score
        with ties kept in their original order (both sorts are stable), and
        the first one wins.

        The index names the beam that was chosen. Looking a beam up by its
        text cannot: two beams may decode to the same string — a truncated
        beam and a finished one, or a beam whose invalid bytes the tokenizer
        dropped and a valid one — and a check on the wrong one passes or
        fails for a reason that has nothing to do with the output.
        """
        if self.is_passthrough(raw) or not predictions:
            return None
        log_bias = math.log(self.bias) if self.bias != 1.0 else 0.0
        order = sorted(
            range(len(predictions)),
            key=lambda i: (predictions[i][1] + log_bias
                           if predictions[i][0] == raw else predictions[i][1]),
            reverse=True,
        )
        return order[0]


class AlnumPostprocessor(AbstractPostprocessor):
    """
    Default postprocessor with safety rules (§2.3).

    Passes through unchanged:
      1. Multi-digit numbers (raw.isdigit() and len(raw) > 1)
      2. Non-alphanumeric tokens (not raw.replace("'", "").isalnum())

    For other tokens, applies bias rebalancing and selects the top candidate.
    """

    def is_passthrough(self, raw: str) -> bool:
        if raw.isdigit() and len(raw) > 1:
            return True
        if not raw.replace("'", "").isalnum():
            return True
        return False

    def __call__(self, raw: str, predictions: list[tuple[str, float]]) -> str:
        if self.is_passthrough(raw):
            return raw
        # Normal case: rebalance and pick top
        predictions = self.rebalance(raw, predictions)
        return predictions[0][0]


class NonePostprocessor(AbstractPostprocessor):
    """
    Postprocessor with minimal safety rules (used for Danish) (§2.3).

    Passes through non-alphanumeric tokens unchanged (punctuation, symbols).
    For alphanumeric tokens, applies bias rebalancing and selects the top candidate.
    """

    def is_passthrough(self, raw: str) -> bool:
        if not raw.replace("'", "").isalnum():
            return True
        return False

    def __call__(self, raw: str, predictions: list[tuple[str, float]]) -> str:
        if self.is_passthrough(raw):
            return raw
        predictions = self.rebalance(raw, predictions)
        return predictions[0][0]


def get_postprocessor(name: str, bias: float = 1.0) -> AbstractPostprocessor:
    """
    Factory for postprocessors.

    Args:
        name: "alnum" or "none".
        bias: Conservativeness bias.

    Returns:
        The appropriate postprocessor instance.
    """
    if name == "alnum":
        return AlnumPostprocessor(bias)
    elif name == "none":
        return NonePostprocessor(bias)
    else:
        raise ValueError(f"Unknown postprocessor: {name}. Use 'alnum' or 'none'.")


# ---------------------------------------------------------------------------
# Rule-based cleanup layer (Idea 6 from POSTPROCESSING_IDEAS.md)
# ---------------------------------------------------------------------------

# Varieties whose model input is lowercased but whose normalization adds
# capitals a token never had: in Turkish-German, German nouns are capitalized
# (``schule`` → ``Schule``). The lowercased input cannot have produced such a
# capital, so for these a case-only prediction is kept when the raw token is
# all lowercase. A case-only prediction for a token that already has capitals
# (``Haha`` → ``haha``, ``:D`` → ``:d``) is still reverted: there the model is
# echoing its lowercased input.
_KEEPS_ADDED_UPPERCASE: frozenset[str] = frozenset({"trde"})

# Per-language sets of common function words that should never produce empty
# output (false MERGE). Kept intentionally small — only common pronouns,
# conjunctions, adverbs, and particles that are clearly standalone words.
_PROTECTED_WORDS: dict[str, set[str]] = {
    "de": {
        # pronouns
        "ich", "du", "er", "sie", "es", "wir", "ihr",
        # conjunctions / particles
        "und", "oder", "aber", "auch", "denn", "weil",
        # adverbs / common words
        "noch", "schon", "mal", "ja", "so", "da", "echt",
        "sehr", "ganz", "doch", "halt", "nur", "nicht",
        # interrogatives
        "was", "wer", "wie", "wo",
        # additional common words
        "dann", "die", "das", "ist", "den", "dem", "ein",
    },
    "trde": {
        # German function words
        "ich", "du", "er", "sie", "es", "wir", "ihr",
        "und", "oder", "aber", "auch", "da", "echt", "nicht",
        "was", "wer", "wie", "wo",
        "ist", "das", "denn", "die", "den", "dem", "ein",
        # Turkish function words
        "ben", "sen", "biz", "siz", "seni",
        "ve", "ya", "ama", "ile",
        "var", "yok", "çok", "bir", "bu", "ne",
    },
    "sr": {
        # pronouns
        "ja", "ti", "on", "ona", "mi", "vi", "oni",
        # clitics / particles
        "je", "su", "se", "da", "ne", "ni", "li",
        # conjunctions
        "i", "a", "ali", "ili", "pa",
        # interrogatives
        "ko", "šta", "što", "gde", "kad",
    },
    "da": {
        # pronouns
        "jeg", "du", "han", "hun", "vi", "de", "den", "det",
        # common function words
        "er", "og", "i", "at", "en", "et", "til", "på",
        "med", "af", "for", "som", "var", "har", "kan",
        "skal", "vil", "ikke", "men", "så",
    },
    "iden": {
        # Indonesian function words
        "di", "ke", "ya", "dan", "ini", "itu",
        "ada", "aku", "kamu", "dia",
        # English function words
        "i", "a", "the", "is", "it", "to", "in", "on",
        "he", "she", "we", "you", "they", "do", "be",
    },
}


# ---------------------------------------------------------------------------
# Edit-distance helpers (Idea 2 from POSTPROCESSING_IDEAS.md)
# ---------------------------------------------------------------------------

def _levenshtein(a: str, b: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if len(a) < len(b):
        return _levenshtein(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j] + 1, prev[j + 1] + 1, prev[j] + cost))
        prev = curr
    return prev[-1]


def edit_ratio(a: str, b: str) -> float:
    """Normalized edit distance: levenshtein(a, b) / max(len(a), len(b)).

    Returns 0.0 for identical strings, 1.0 for completely different strings.
    Returns 0.0 if both are empty.
    """
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 0.0
    return _levenshtein(a, b) / max_len


# ---------------------------------------------------------------------------
# Confidence-based triage (Idea 8 from POSTPROCESSING_IDEAS.md)
# ---------------------------------------------------------------------------

class ConfidenceTriage:
    """
    Confidence-based selective processing framework (Idea 8) with
    edit-distance safety net (Idea 2).

    Classifies each token's prediction into confidence levels based on the
    score gap between the top two beam search candidates:

        HIGH   — beam #1 dominates (gap ≥ high_gap). The model is very sure.
        MEDIUM — moderate gap. Standard cleanup rules are appropriate.
        LOW    — beam #1 barely leads (gap ≤ low_gap). The model is uncertain.

    For low-confidence normalizations (output ≠ raw), if the model actively
    considered COPY (raw appears among beams), falls back to COPY — **unless**
    the normalization is a small edit (edit ratio < max_edit_ratio). Small
    edits like elongation reduction (``joeer`` → ``joder``) and diacritic
    addition (``oduziti`` → ``odužiti``) are almost always correct, so they
    are trusted even at low confidence. Large edits like hallucinations
    (``Italia`` → ``Unione Europea``) are still blocked.

    Cleanup rules (6a–6d) always run regardless of confidence level — they
    fix systematic artifacts, not confidence-dependent errors. The triage
    runs *after* cleanup as the final gate.
    """

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

    def __init__(
        self,
        *,
        high_gap: float = 5.0,
        low_gap: float = 1.0,
        max_edit_ratio: float = 0.5,
    ):
        """
        Args:
            high_gap: Score gap (beam #1 − beam #2) at or above which
                confidence is HIGH. Default 5.0 log-prob units.
            low_gap: Score gap at or below which confidence is LOW.
                Default 1.0 log-prob units.
            max_edit_ratio: Normalized edit distance threshold (Idea 2).
                Normalizations with edit_ratio(raw, output) below this
                value are trusted even at low confidence — they represent
                small, predictable edits (elongation, diacritics) rather
                than hallucinations. Default 0.5.
        """
        self.high_gap = high_gap
        self.low_gap = low_gap
        self.max_edit_ratio = max_edit_ratio

    def score_gap(self, beam_pairs: list[tuple[str, float]]) -> float:
        """Compute the score gap between beam #1 and beam #2."""
        if len(beam_pairs) < 2:
            return float("inf")
        return beam_pairs[0][1] - beam_pairs[1][1]

    def classify(self, beam_pairs: list[tuple[str, float]]) -> str:
        """Classify a token's confidence level from its beam scores."""
        gap = self.score_gap(beam_pairs)
        if gap >= self.high_gap:
            return self.HIGH
        if gap <= self.low_gap:
            return self.LOW
        return self.MEDIUM

    def should_fallback_to_copy(
        self,
        raw: str,
        output: str,
        beam_pairs: list[tuple[str, float]],
    ) -> bool:
        """
        Determine whether a low-confidence normalization should revert to COPY.

        Returns True only when ALL of these hold:
          1. output differs from raw (it's a normalization, not already COPY)
          2. output is not empty (not a MERGE/DELETE — handled by rule 6d)
          3. confidence is LOW (score gap ≤ low_gap)
          4. the raw token appears somewhere in the beam list, meaning the
             model actively considered COPY but chose normalization by a
             slim margin
          5. the edit distance between raw and output is large (ratio ≥
             max_edit_ratio), meaning this is NOT a small predictable edit
             like elongation reduction or diacritic addition

        Condition 4 is critical: if raw never appears in any beam, the model
        is unanimously in favour of normalizing — even at low confidence the
        normalization is likely correct. We only fall back when the model was
        genuinely torn between COPY and SUB.

        Condition 5 (Idea 2) prevents reverting correct small edits like
        ``joeer`` → ``joder`` (ratio 0.40) or ``oduziti`` → ``odužiti``
        (ratio 0.14), while still blocking hallucinations like
        ``Italia`` → ``Unione Europea`` (ratio 0.86).
        """
        if output == raw or output == "":
            return False
        if self.classify(beam_pairs) != self.LOW:
            return False
        if not any(text == raw for text, _ in beam_pairs):
            return False
        # Idea 2: trust small edits even at low confidence
        if edit_ratio(raw, output) < self.max_edit_ratio:
            return False
        return True


class CleanupRules:
    """
    Rule-based cleanup layer applied after the base postprocessor.

    Combines deterministic per-language rules (Idea 6) with confidence-based
    triage (Idea 8) and optional dictionary validation (Tier-1, §8 of
    DICTIONARY_VALIDATION_DISCUSSION.md) to fix known systematic errors in
    ByT5 output without retraining.

    Cleanup rules (always applied):
        6a. Serbian hyphen-prefix removal
        6b. Casing-only difference → treat as COPY, only when
            ``revert_casing_only`` is True (the UFAL backend enables it only
            for profiles that lowercase the model input, where the model never
            saw the original casing). For the varieties in
            ``_KEEPS_ADDED_UPPERCASE`` (``trde``), a case-only prediction for
            an all-lowercase raw token is kept (``schule`` → ``Schule``).
        6c. Alphabetic input → non-alphabetic output → COPY
        6d. Empty output for protected function words → COPY

    Dictionary validation (optional, between cleanup and triage):
        Soft-reranks beam candidates using dictionary/frequency signal.

    Confidence triage (applied last):
        8.  Low-confidence normalization where COPY was considered → COPY
    """

    def __init__(
        self,
        lang: str,
        *,
        high_gap: float = 5.0,
        low_gap: float = 1.0,
        max_edit_ratio: float = 0.5,
        dict_validator: Optional[DictValidator] = None,
        revert_casing_only: bool = True,
    ):
        self.lang = lang
        self._revert_casing_only = revert_casing_only
        self._protected = _PROTECTED_WORDS.get(lang, set())
        self._triage = ConfidenceTriage(
            high_gap=high_gap, low_gap=low_gap, max_edit_ratio=max_edit_ratio
        )
        self._dict_validator = dict_validator

    def safety_clean(
        self, raw: str, output: str
    ) -> str:
        """Apply only deterministic safety rules (no dict validation or triage).

        These rules fix known systematic errors that should be caught
        regardless of the ``enhance`` setting:
            6a. Serbian hyphen-prefix removal
            6b. Casing-only difference → COPY (only if ``revert_casing_only``;
                ``trde`` keeps capitals added to an all-lowercase token)
            6c. Alphabetic input → non-alphabetic output → COPY
            6d. Empty output for protected function words → COPY
        """
        output = self._hyphen_prefix(raw, output)
        output = self._false_merge(raw, output)
        output = self._punctuation_only(raw, output)
        if self._revert_casing_only:
            output = self._casing_only(raw, output)
        return output

    def clean(
        self, raw: str, output: str, beam_pairs: list[tuple[str, float]]
    ) -> str:
        """Apply safety rules, dict validation, then confidence triage."""
        return self.clean_with_source(raw, output, beam_pairs)[0]

    def clean_with_source(
        self, raw: str, output: str, beam_pairs: list[tuple[str, float]]
    ) -> tuple[str, Optional[str]]:
        """:meth:`clean`, and the beam string the result rests on.

        Returns ``(result, dict_choice)``. ``dict_choice`` is the beam string
        the dictionary reranking put first when it replaced the output, else
        ``None``: the result then rests on *output* — the postprocessor's pick,
        possibly rewritten by a safety rule. Confidence triage may still turn
        either into *raw*; the decision rested on the same beam.

        A caller that checks the beam behind the result needs this: a safety
        rule can rewrite the pick into a string that another beam also holds,
        and looking the result up by its string would then check that other
        beam.
        """
        # Safety rules (Idea 6) — always applied
        output = self.safety_clean(raw, output)
        dict_choice: Optional[str] = None

        # Dictionary validation (Tier-1) — soft-rerank beams, but only
        # override the current output when it is OOV. If the model+enhance
        # already chose a known word, trust it — prevents frequency-based
        # regressions where a common word overtakes a correct rare one.
        if self._dict_validator is not None and output != "" and raw.replace("'", "").isalnum():
            if not self._dict_validator.is_known(output):
                beam_pairs = self._dict_validator.rerank(raw, beam_pairs)
                if beam_pairs:
                    output = dict_choice = beam_pairs[0][0]

        # Confidence triage (Idea 8) — conservative fallback for low confidence
        if self._triage.should_fallback_to_copy(raw, output, beam_pairs):
            output = raw
        return output, dict_choice

    def _hyphen_prefix(self, raw: str, output: str) -> str:
        """6a: Remove spurious hyphen prefix (observed in Serbian)."""
        if (
            self.lang in ("sr",)
            and output.startswith("-")
            and not raw.startswith("-")
            and len(output) > 1
        ):
            return output[1:]
        return output

    def _casing_only(self, raw: str, output: str) -> str:
        """
        6b: If only casing differs, treat as COPY.

        Except, for the varieties in ``_KEEPS_ADDED_UPPERCASE``, when the raw
        token is all lowercase: the prediction can only have added capitals,
        which the lowercased model input cannot account for, so it is kept.
        """
        if output and output.lower() == raw.lower() and output != raw:
            if self.lang in _KEEPS_ADDED_UPPERCASE and raw == raw.lower():
                return output
            return raw
        return output

    def _punctuation_only(self, raw: str, output: str) -> str:
        """6c: Alphabetic input producing non-alphabetic output → COPY."""
        if output and raw.isalpha() and not any(c.isalpha() for c in output):
            return raw
        return output

    def _false_merge(self, raw: str, output: str) -> str:
        """6d: Empty output for a protected function word → COPY."""
        if output == "" and raw.lower() in self._protected:
            return raw
        return output


# Re-export for backward compatibility — canonical location is
# ``mlnorm.dict_validator``.
__all__ = [
    "AbstractPostprocessor",
    "AlnumPostprocessor",
    "NonePostprocessor",
    "get_postprocessor",
    "CleanupRules",
    "ConfidenceTriage",
    "edit_ratio",
    # Re-exported from mlnorm.dict_validator
    "DictValidator",
    "load_dict_validator",
]
