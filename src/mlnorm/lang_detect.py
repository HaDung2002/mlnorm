"""
Automatic language detection for the ``lang="auto"`` path.

Uses ``langdetect`` (a port of Google's language-detection library) to
identify the most likely language of an input string, then maps the
result to one of mlnorm's supported language codes.

Gracefully degrades: if ``langdetect`` is not installed, importing this
module succeeds but ``detect_language()`` raises ``ImportError`` with
an install hint.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from mlnorm.profiles import SUPPORTED_LANGUAGES

logger = logging.getLogger(__name__)

# Map from langdetect ISO 639-1 codes to mlnorm profile codes.
# Most map 1:1.  The code-switching varieties (iden, trde) cannot be
# detected directly — they are only reachable via explicit lang= or
# when detect_langs() returns a mixed signal (see _detect_codeswitching).
_LANGDETECT_TO_MLNORM: dict[str, str] = {
    "en": "en",
    "es": "es",
    "hr": "hr",
    "da": "da",
    "de": "de",
    "it": "it",
    "nl": "nl",
    "sl": "sl",
    "sr": "sr",
    "tr": "tr",
    "id": "id",
    "vi": "vi",
    "ja": "ja",
    "ko": "ko",
    "th": "th",
}

# Supported mlnorm codes that are simple (non-code-switching)
_SIMPLE_CODES = set(_LANGDETECT_TO_MLNORM.values())

# Code-switching pair definitions: if both constituent languages appear
# in the top-N detection results, prefer the code-switching profile.
_CODESWITCHING_PAIRS: dict[str, tuple[str, str]] = {
    "iden": ("id", "en"),
    "trde": ("tr", "de"),
}


@dataclass(frozen=True)
class LanguageDetection:
    """Result of language detection with confidence metadata.

    Attributes:
        lang: Detected mlnorm language code (e.g. ``"en"``, ``"iden"``).
        confidence: Detection probability (0.0–1.0).
        alternatives: Other plausible (lang, prob) pairs.
        uncertain: ``True`` when confidence is below the threshold.
    """
    lang: str
    confidence: float
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    uncertain: bool = False


_SEED_SET = False


def _check_langdetect():
    """Import langdetect and fix the seed for reproducibility."""
    global _SEED_SET
    try:
        from langdetect import detect_langs as _dl  # noqa: F401
    except ImportError:
        raise ImportError(
            "lang='auto' requires the 'langdetect' package, which ships in "
            "the optional 'auto' extra. Install it with: "
            "pip install mlnorm-kit[auto] — or pass an explicit language "
            "(e.g. Normalizer(lang='en', backend=...))."
        )
    if not _SEED_SET:
        from langdetect import DetectorFactory
        DetectorFactory.seed = 0
        _SEED_SET = True


def detect_language_full(
    text: str,
    *,
    threshold: float = 0.3,
) -> LanguageDetection:
    """
    Detect the language of *text* and return a full result with confidence.

    Unlike ``detect_language()``, this never raises on low confidence —
    it returns a ``LanguageDetection`` with ``uncertain=True`` instead,
    letting the caller decide the policy.

    Args:
        text: Input string to detect.
        threshold: Probability below which the result is marked uncertain.

    Returns:
        A ``LanguageDetection`` with lang, confidence, alternatives, and
        uncertain flag.

    Raises:
        ImportError: If ``langdetect`` is not installed.
        ValueError: If *text* is empty or detection fails entirely.
    """
    _check_langdetect()
    from langdetect import detect_langs, LangDetectException

    text = text.strip()
    if not text:
        raise ValueError("Cannot detect language of empty text.")

    try:
        results = detect_langs(text)
    except LangDetectException as e:
        raise ValueError(f"Language detection failed: {e}") from e

    if not results:
        raise ValueError("Language detection returned no results.")

    # Build alternatives list (all supported languages in results).
    alternatives: list[tuple[str, float]] = []
    for r in results:
        if r.lang in _LANGDETECT_TO_MLNORM:
            alternatives.append((_LANGDETECT_TO_MLNORM[r.lang], r.prob))

    # Check for code-switching patterns first.
    cs_code = _detect_codeswitching(results, threshold=threshold)
    if cs_code is not None:
        # Combined confidence of the two components.
        _, (lang_a, lang_b) = next(
            (c, pair) for c, pair in _CODESWITCHING_PAIRS.items()
            if c == cs_code
        )
        prob_map = {r.lang: r.prob for r in results}
        combined = prob_map.get(lang_a, 0.0) + prob_map.get(lang_b, 0.0)
        logger.info("Detected code-switching language: %s (from %s)",
                     cs_code, results[:3])
        return LanguageDetection(
            lang=cs_code,
            confidence=combined,
            alternatives=alternatives,
            uncertain=combined < threshold,
        )

    # Single-language detection: find the best supported language.
    for result in results:
        iso_code = result.lang
        if iso_code in _LANGDETECT_TO_MLNORM:
            mlnorm_code = _LANGDETECT_TO_MLNORM[iso_code]
            uncertain = result.prob < threshold
            logger.info("Detected language: %s (prob=%.3f, uncertain=%s)",
                        mlnorm_code, result.prob, uncertain)
            return LanguageDetection(
                lang=mlnorm_code,
                confidence=result.prob,
                alternatives=alternatives,
                uncertain=uncertain,
            )

    # No supported language found — return top result as uncertain.
    top = results[0]
    return LanguageDetection(
        lang=top.lang,
        confidence=top.prob,
        alternatives=alternatives,
        uncertain=True,
    )


def detect_language(
    text: str,
    *,
    threshold: float = 0.3,
    on_uncertain: str = "error",
    fallback_lang: Optional[str] = None,
) -> str:
    """
    Detect the language of *text* and return an mlnorm profile code.

    Args:
        text: Input string to detect.
        threshold: Minimum probability for the top language to be accepted.
        on_uncertain: Policy when confidence is below *threshold*:

            - ``"error"`` (default): raise ``ValueError``.
            - ``"fallback"``: return *fallback_lang* (must be provided).
            - ``"best_effort"``: return the best guess despite low confidence.

        fallback_lang: Language code to use when *on_uncertain* is
            ``"fallback"``.

    Returns:
        An mlnorm language code (e.g. ``"en"``, ``"vi"``, ``"iden"``).

    Raises:
        ImportError: If ``langdetect`` is not installed.
        ValueError: If detection confidence is too low (when policy is
            ``"error"``), *text* is empty, or the detected language is
            not supported by mlnorm.
    """
    detection = detect_language_full(text, threshold=threshold)

    # Check for unsupported language first — regardless of confidence.
    # An unsupported language (e.g. "zh") should always raise "not supported",
    # not "confidence too low".
    if detection.lang not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Detected language '{detection.lang}' "
            f"(prob={detection.confidence:.2f}) is not supported by "
            f"mlnorm. Supported: {', '.join(SUPPORTED_LANGUAGES)}"
        )

    if detection.uncertain:
        if on_uncertain == "fallback":
            if fallback_lang is None:
                raise ValueError(
                    "on_uncertain='fallback' requires fallback_lang to be set."
                )
            logger.info(
                "Low confidence (%.2f) for '%s'; falling back to '%s'",
                detection.confidence, detection.lang, fallback_lang,
            )
            return fallback_lang
        elif on_uncertain == "best_effort":
            logger.warning(
                "Low confidence (%.2f) for '%s'; proceeding anyway (best_effort)",
                detection.confidence, detection.lang,
            )
            return detection.lang
        else:
            # "error" policy (default)
            raise ValueError(
                f"Language detection confidence too low: "
                f"{detection.lang} at {detection.confidence:.2f} "
                f"(threshold={threshold}). "
                f"Please specify lang= explicitly."
            )

    return detection.lang


def _detect_codeswitching(
    results: list,
    *,
    threshold: float = 0.3,
) -> Optional[str]:
    """
    Check whether detection results suggest a code-switching variety.

    Both constituent languages must appear in the top results, each above
    a minimum floor (0.1), and their combined probability must meet the
    caller's *threshold* so that ambiguous low-confidence signals don't
    bypass the single-language confidence check.
    """
    # Build a quick lookup of detected language probabilities
    prob_map: dict[str, float] = {}
    for r in results:
        prob_map[r.lang] = r.prob

    min_component_prob = 0.1  # each constituent must have at least this

    for cs_code, (lang_a, lang_b) in _CODESWITCHING_PAIRS.items():
        prob_a = prob_map.get(lang_a, 0.0)
        prob_b = prob_map.get(lang_b, 0.0)
        if (prob_a >= min_component_prob
                and prob_b >= min_component_prob
                and prob_a + prob_b >= threshold):
            return cs_code

    return None
