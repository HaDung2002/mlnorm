"""
Wortschatz (Leipzig Corpora Collection) frequency source adapter.

Reads word frequency lists (``*-words.txt``) from the Wortschatz resource
directory. These are standard-form words with corpus frequencies — NOT
(raw, norm) normalization pairs.

This adapter populates ``NormDict.known_words`` and ``NormDict.word_freqs``
via ``merge_vocab_source()``, replacing the separate frequency loading
that ``DictValidator._load_freq()`` currently does.

File format (tab-separated, 3 columns):
    Word_ID \\t Word \\t Frequency

Tier: N/A (vocabulary-only source, no normalization entries).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Iterator, Optional

from mlnorm.dict_sources.base import DictSource, RawEntry

logger = logging.getLogger(__name__)

def _default_wortschatz_dir() -> Path:
    """Resolve wortschatz directory via resource manager."""
    from mlnorm.resource_manager import get_resource_dir
    return get_resource_dir("wortschatz")


class WortschatzFreqSource(DictSource):
    """
    Reads Wortschatz word frequency lists as vocabulary entries.

    Each entry has ``raw == norm`` (standard form) and ``weight`` = corpus
    frequency. Use with ``NormDict.merge_vocab_source()`` to populate
    the vocabulary index without creating normalization entries.

    Args:
        wortschatz_dir: Root directory containing ``{lang}/`` subdirectories
            with ``*-words.txt`` files.
        paths: Explicit mapping from language code to frequency file path.
            Takes precedence over ``wortschatz_dir``.
        min_freq: Minimum frequency to include a word (filters noise).

    Input rule: with *paths* alone, only those files are used — also for
    ``available_languages()`` — and the resource manager is never consulted;
    an empty mapping is an explicit, empty list of files. With a directory as
    well, *paths* decides the file of each language it names and the directory
    supplies the other languages. The installed ``wortschatz`` resource is used
    only when both are omitted (``None``); an empty directory string is an
    error.
    """

    name = "wortschatz"
    tier = 3  # nominal; only used if someone calls merge_source instead of merge_vocab_source

    def __init__(
        self,
        *,
        wortschatz_dir: Optional[str] = None,
        paths: Optional[dict[str, str]] = None,
        min_freq: int = 1,
    ):
        self._paths = dict(paths or {})
        self._dir: Optional[Path]
        if wortschatz_dir is not None:
            if wortschatz_dir == "":
                raise ValueError("wortschatz_dir must be a non-empty path")
            self._dir = Path(wortschatz_dir)
        elif paths is not None:
            self._dir = None                 # explicit files only, possibly none
        else:
            self._dir = _default_wortschatz_dir()
        self._min_freq = min_freq

    def available_languages(self) -> list[str]:
        """Languages with a Wortschatz word frequency file."""
        langs = set(self._paths.keys())
        if self._dir is not None and self._dir.is_dir():
            for name in os.listdir(self._dir):
                lang_dir = self._dir / name
                if lang_dir.is_dir():
                    word_files = list(lang_dir.glob("*-words.txt"))
                    if word_files:
                        langs.add(name)
        return sorted(langs)

    def _resolve_file(self, lang: str) -> Optional[str]:
        """Resolve the word frequency file for a language."""
        if lang in self._paths:
            return self._paths[lang]
        if self._dir is None:
            return None
        lang_dir = self._dir / lang
        if lang_dir.is_dir():
            candidates = list(lang_dir.glob("*-words.txt"))
            if candidates:
                return str(candidates[0])
        return None

    def iter_entries(self, lang: str) -> Iterator[RawEntry]:
        """
        Yield vocabulary entries (raw == norm, weight = frequency).

        Only words containing at least one alphanumeric character are
        included (skips pure punctuation/symbols).
        """
        path = self._resolve_file(lang)
        if path is None:
            logger.warning(
                "WortschatzFreqSource: no word file found for '%s'", lang,
            )
            return

        logger.info("WortschatzFreqSource: reading %s", path)
        count = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != 3:
                    continue
                _, word, freq_str = parts
                try:
                    freq = int(freq_str)
                except ValueError:
                    continue
                if freq < self._min_freq:
                    continue
                if not any(c.isalnum() for c in word):
                    continue
                yield RawEntry(raw=word, norm=word, weight=float(freq))
                count += 1

        logger.info(
            "WortschatzFreqSource: yielded %d entries for '%s'", count, lang,
        )

    def description(self) -> str:
        return (
            f"Wortschatz (Leipzig Corpora) word frequency lists "
            f"(min_freq={self._min_freq})"
        )
