"""
Hallucination and over-normalization guards for the LLM backend (SS10 of LLM_BACKEND_SPEC.md).
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Optional

from mlnorm.models import Token, TokenKind

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protected token kinds (SS10.1)
# ---------------------------------------------------------------------------

_PASSTHROUGH_KINDS = frozenset({
    TokenKind.URL,
    TokenKind.MENTION,
    TokenKind.HASHTAG,
    TokenKind.EMOJI,
    TokenKind.NUMBER,
})


# ---------------------------------------------------------------------------
# Edit-distance ratio (SS10.3)
# ---------------------------------------------------------------------------

def _edit_ratio(src: str, tgt: str) -> float:
    """Normalized character edit distance (Levenshtein / max(len_src, len_tgt))."""
    if src == tgt:
        return 0.0
    n, m = len(src), len(tgt)
    if n == 0 or m == 0:
        return 1.0
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if src[i - 1] == tgt[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m] / max(n, m)


# ---------------------------------------------------------------------------
# Passthrough enforcement (SS10.1)
# ---------------------------------------------------------------------------

def _enforce_passthrough(
    input_text: str,
    output_text: str,
    tokens: list[Token],
) -> tuple[str, bool]:
    """
    Enforce passthrough for protected tokens (SS10.1).

    Checks that URLs, mentions, hashtags, emoji, and numbers from the
    input still appear in the output.  If any protected token was dropped,
    the output is rejected and the caller should fall back to a
    deterministic baseline.

    Returns ``(output_text, accepted)``.  When ``accepted`` is ``False``,
    the caller should route the sentence to the ``on_reject`` fallback.
    """
    # Count required occurrences of each protected token text
    required: Counter[str] = Counter()
    for tok in tokens:
        if tok.kind not in _PASSTHROUGH_KINDS:
            continue
        if tok.kind == TokenKind.NUMBER and len(tok.text) <= 1:
            continue
        required[tok.text] += 1

    for text, needed in required.items():
        # Word-boundary-aware count: (?<!\w) and (?!\w) prevent substring
        # matches (e.g. @ann must not match @anna, 100 must not match 2100).
        pattern = r"(?<!\w)" + re.escape(text) + r"(?!\w)"
        found = len(re.findall(pattern, output_text))
        if found < needed:
            logger.warning(
                "Guard REJECT (passthrough): %r needs %d occurrence(s) "
                "but found %d in LLM output %r, rejecting entire sentence.",
                text, needed, found, output_text,
            )
            return input_text, False
    return output_text, True


# ---------------------------------------------------------------------------
# Compound guard (SS10)
# ---------------------------------------------------------------------------

def _apply_guards(
    cfg,
    input_text: str,
    output_text: str,
    lang: str,
    score: float,
    tokens: Optional[list[Token]] = None,
) -> tuple[str, bool]:
    """
    Apply hallucination and over-normalization guards (SS10).

    ``cfg`` is an ``LlmConfig`` instance (duck-typed to avoid circular import).
    Returns ``(output_text, accepted)``.  When rejected the caller routes
    the sentence to the ``on_reject`` fallback.
    """
    # Guard 1: Passthrough enforcement (SS10.1)
    if cfg.enforce_passthrough and tokens:
        output_text, pt_accepted = _enforce_passthrough(
            input_text, output_text, tokens,
        )
        if not pt_accepted:
            return input_text, False

    # Guard 2: Edit/length sanity (SS10.3)
    if cfg.max_edit_ratio is not None:
        ratio = _edit_ratio(input_text, output_text)
        if ratio > cfg.max_edit_ratio:
            logger.info(
                "Guard REJECT (edit_ratio=%.2f > %.2f): %r -> %r",
                ratio, cfg.max_edit_ratio, input_text, output_text,
            )
            return input_text, False

    if cfg.max_len_ratio is not None and len(input_text) > 0:
        len_ratio = len(output_text) / len(input_text)
        if len_ratio > cfg.max_len_ratio:
            logger.info(
                "Guard REJECT (len_ratio=%.2f > %.2f): %r -> %r",
                len_ratio, cfg.max_len_ratio, input_text, output_text,
            )
            return input_text, False

    # Guard 3: Semantic floor (SS10.2) -- requires LaBSE/SONAR embedder.
    # Not yet implemented; enable by setting sem_floor to a float and
    # providing a sentence-embedding model.  Placeholder for future work.

    # Guard 4: Sentence-level abstention (SS10.5)
    if cfg.abstain_below is not None and score < cfg.abstain_below:
        logger.info(
            "Guard ABSTAIN (score=%.3f < %.3f): %r",
            score, cfg.abstain_below, input_text,
        )
        return input_text, False

    return output_text, True
