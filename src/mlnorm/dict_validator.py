"""
Dictionary validator — Tier-1 dictionary/frequency validation.

Soft-reranks beam candidates using dictionary presence and corpus
frequency signal. Split out from ``postprocessor.py`` because it has a
clear independent boundary: its own resources, its own loading logic,
and consumers beyond the postprocessor (e.g. the ÚFAL backend loads
validators directly).

See DICTIONARY_VALIDATION_DISCUSSION.md §8 for the design rationale.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Default resource paths — resolved via resource_manager: an installed copy,
# or a download in a release that provides the managed resources.
def _get_dict_dir() -> Path:
    from mlnorm.resource_manager import get_resource_dir
    return get_resource_dir("dict")

def _get_wortschatz_dir() -> Path:
    from mlnorm.resource_manager import get_resource_dir
    return get_resource_dir("wortschatz")


class DictValidator:
    """
    Tier-1 dictionary/frequency validator (DICTIONARY_VALIDATION_DISCUSSION.md §8).

    Soft-reranks beam candidates using a combination of model score and
    dictionary frequency signal:

        score'(c) = S_model(c) + lambda_freq * freq_score(c)

    The dictionary is built from two sources:
    - LLM-generated dict JSONL files (word set for existence check)
    - Wortschatz word frequency lists (frequency signal)

    For 1→N splits (space-separated output), each word is validated
    independently (§9).

    Empty outputs (merge/delete) are always exempt (§9).
    """

    def __init__(
        self,
        lang: str,
        *,
        dict_path: Optional[str] = None,
        freq_path: Optional[str] = None,
        normdict: Optional["NormDict"] = None,
        lambda_freq: float = 0.5,
        oov_penalty: float = -5.0,
        min_freq_for_bonus: int = 2,
    ):
        """
        Args:
            lang: Language code.
            dict_path: Path to *-dict.jsonl file. Auto-detected if None.
            freq_path: Path to wortschatz *-words.txt file. Auto-detected if None.
            normdict: Optional unified NormDict instance. When provided,
                uses its ``known_words`` and ``word_freqs`` instead of
                loading from separate files. Fully backward-compatible:
                without this parameter, existing file-based loading works.
            lambda_freq: Weight for the frequency reranking term (§8).
                Higher values let the dictionary override the model more.
            oov_penalty: Log-frequency penalty for out-of-vocabulary words.
                Applied when a word is in neither the dict nor the freq list.
            min_freq_for_bonus: Minimum wortschatz frequency for a word to
                receive a positive frequency score (filters hapax).
        """
        self.lang = lang
        self.lambda_freq = lambda_freq
        self.oov_penalty = oov_penalty
        self.min_freq_for_bonus = min_freq_for_bonus

        self._dict_words: set[str] = set()
        self._word_freqs: dict[str, int] = {}
        self._max_log_freq: float = 1.0  # for normalization

        if normdict is not None:
            # Use unified NormDict as the data source
            self._dict_words = normdict.known_words
            self._word_freqs = normdict.word_freqs
            self._max_log_freq = normdict._max_log_freq
            logger.info(
                "DictValidator(%s): initialized from NormDict (%d words, %d freqs)",
                lang, len(self._dict_words), len(self._word_freqs),
            )
        else:
            # Legacy: load from separate files
            self._load_dict(dict_path)
            self._load_freq(freq_path)

    def _load_dict(self, path: Optional[str]) -> None:
        """Load word set from dict JSONL file."""
        if path is None:
            try:
                candidate = _get_dict_dir() / f"{self.lang}.jsonl"
                if candidate.exists():
                    path = str(candidate)
            except (FileNotFoundError, ImportError) as exc:
                logger.info("DictValidator(%s): %s", self.lang, exc)
        if path is None or not Path(path).exists():
            logger.info("DictValidator(%s): no dict file found, using freq-only mode.", self.lang)
            return

        count = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    word = obj.get("word", "").strip()
                    if word:
                        self._dict_words.add(word)
                        self._dict_words.add(word.lower())
                        count += 1
                except json.JSONDecodeError:
                    continue
        logger.info("DictValidator(%s): loaded %d dict words from %s", self.lang, count, path)

    def _load_freq(self, path: Optional[str]) -> None:
        """Load word frequencies from wortschatz *-words.txt."""
        if path is None:
            try:
                lang_dir = _get_wortschatz_dir() / self.lang
                if lang_dir.is_dir():
                    candidates = list(lang_dir.glob("*-words.txt"))
                    if candidates:
                        path = str(candidates[0])
            except (FileNotFoundError, ImportError) as exc:
                logger.info("DictValidator(%s): %s", self.lang, exc)
        if path is None or not Path(path).exists():
            logger.info("DictValidator(%s): no freq file found, using dict-only mode.", self.lang)
            return

        count = 0
        max_freq = 1
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 3:
                    continue
                _, word, freq_str = parts
                freq = int(freq_str)
                if not any(c.isalnum() for c in word):
                    continue
                self._word_freqs[word] = freq
                self._word_freqs[word.lower()] = max(
                    self._word_freqs.get(word.lower(), 0), freq
                )
                if freq > max_freq:
                    max_freq = freq
                count += 1
        self._max_log_freq = math.log1p(max_freq)
        logger.info("DictValidator(%s): loaded %d freq entries (max_freq=%d)", self.lang, count, max_freq)

    @property
    def is_available(self) -> bool:
        """True if at least one resource (dict or freq) was loaded."""
        return bool(self._dict_words) or bool(self._word_freqs)

    def is_known(self, word: str) -> bool:
        """Check if a word is in the dictionary or frequency list."""
        w = word.strip()
        return (
            w in self._dict_words
            or w.lower() in self._dict_words
            or self._word_freqs.get(w, 0) >= self.min_freq_for_bonus
            or self._word_freqs.get(w.lower(), 0) >= self.min_freq_for_bonus
        )

    def freq_score(self, word: str) -> float:
        """
        Compute normalized frequency score for a word.

        Returns:
            A value in roughly [-5.0, 1.0]:
            - Words in dict but not freq: 0.0 (neutral, no penalty)
            - Words in freq list: log1p(freq) / max_log_freq (0..1)
            - Words in neither (OOV): oov_penalty (default -5.0)
        """
        w = word.strip()
        freq = max(
            self._word_freqs.get(w, 0),
            self._word_freqs.get(w.lower(), 0),
        )
        if freq >= self.min_freq_for_bonus:
            return math.log1p(freq) / self._max_log_freq
        # In dict but not in freq -> neutral
        if w in self._dict_words or w.lower() in self._dict_words:
            return 0.0
        # OOV: not in dict, not in freq
        return self.oov_penalty

    def score_candidate(self, candidate_text: str) -> float:
        """
        Compute combined freq_score for a candidate (handles splits).

        For multi-word output ("going to"), averages per-word scores.
        Empty output -> 0.0 (exempt).
        """
        if not candidate_text:
            return 0.0
        words = candidate_text.split()
        if not words:
            return 0.0
        return sum(self.freq_score(w) for w in words) / len(words)

    def rerank(
        self,
        raw: str,
        beam_pairs: list[tuple[str, float]],
    ) -> list[tuple[str, float]]:
        """
        Soft-rerank beam candidates using dictionary/frequency signal.

        score'(c) = S_model(c) + lambda_freq * freq_score(c)

        The COPY candidate (text == raw) is never penalized -- it always
        gets freq_score = 0.0 at minimum, so the dictionary can only
        promote COPY, never demote it.

        Args:
            raw: Original surface form of the token.
            beam_pairs: List of (text, model_score) beam candidates.

        Returns:
            Reranked beam pairs sorted by combined score (descending).
        """
        if not beam_pairs:
            return beam_pairs

        reranked = []
        for text, model_score in beam_pairs:
            if text == raw:
                # COPY candidate: never penalize (§5 risk mitigation)
                fs = max(0.0, self.score_candidate(text))
            else:
                fs = self.score_candidate(text)
            combined = model_score + self.lambda_freq * fs
            reranked.append((text, combined))

        reranked.sort(key=lambda x: -x[1])
        return reranked


def load_dict_validator(
    lang: str,
    *,
    dict_path: Optional[str] = None,
    freq_path: Optional[str] = None,
    normdict: Optional["NormDict"] = None,
    lambda_freq: float = 0.5,
    oov_penalty: float = -5.0,
) -> Optional[DictValidator]:
    """
    Factory that loads a DictValidator for a language if resources exist.

    When *normdict* is provided, uses its vocabulary and frequency data
    instead of loading from separate files.

    Returns None if no dictionary or frequency data is available.
    """
    validator = DictValidator(
        lang,
        dict_path=dict_path,
        freq_path=freq_path,
        normdict=normdict,
        lambda_freq=lambda_freq,
        oov_penalty=oov_penalty,
    )
    if not validator.is_available:
        # Asked for, yet off: say so, and how to supply the files.
        logger.warning(
            "DictValidator(%s): no dictionary or frequency file found, so "
            "dictionary validation is off. Pass your own files with dict_path "
            "and/or freq_path (CLI: --dict-path/--freq-path).", lang,
        )
        return None
    return validator
