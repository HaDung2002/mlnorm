"""
Hunspell vocabulary source adapter — reads ``.dic`` word lists.

Parses Hunspell ``.dic`` files to extract standard-form words for the
vocabulary index (``known_words``). This is a vocabulary-only source:
it does NOT generate normalization pairs.

``.dic`` file format:
  - Line 1: approximate word count (integer)
  - Remaining lines: ``word[/FLAGS]`` — one word per line, optionally
    followed by affix flags separated by ``/``.
  - We strip the ``/FLAGS`` suffix and use the word stem.

No ``pyhunspell`` dependency is required — the ``.dic`` file is parsed
as plain text.

Tier: N/A (vocabulary-only source, no normalization entries).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Iterator, Optional

from mlnorm.dict_sources.base import DictSource, RawEntry

logger = logging.getLogger(__name__)

def _default_hunspell_dir() -> Path:
    """Resolve hunspell directory via resource manager."""
    from mlnorm.resource_manager import get_resource_dir
    return get_resource_dir("hunspell")


def _parse_dic_file(path: str) -> Iterator[str]:
    """
    Yield word stems from a Hunspell ``.dic`` file.

    Skips the first line (word count), strips ``/FLAGS`` suffixes,
    and filters out blank lines and pure-punctuation tokens.
    """
    with open(path, encoding="utf-8", errors="replace") as f:
        # Skip first line (word count)
        first_line = f.readline().strip()
        if not first_line.isdigit():
            # Not a standard .dic header — treat as a word line
            word = first_line.split("/")[0].strip()
            if word and any(c.isalnum() for c in word):
                yield word

        for line in f:
            line = line.rstrip("\n\r")
            if not line:
                continue
            # Strip affix flags: "word/ABC" → "word"
            word = line.split("/")[0].strip()
            if not word:
                continue
            if not any(c.isalnum() for c in word):
                continue
            yield word


class HunspellVocabSource(DictSource):
    """
    Reads Hunspell ``.dic`` files as vocabulary entries.

    Each entry has ``raw == norm`` (standard form) and ``weight = 1.0``
    (no frequency information in ``.dic`` files). Use with
    ``NormDict.merge_vocab_source()`` to expand the ``known_words``
    set for standard-token detection.

    Args:
        hunspell_dir: Root directory containing ``{lang}/`` subdirectories
            with ``{lang}.dic`` files.
        paths: Explicit mapping from language code to ``.dic`` file path.
            Takes precedence over ``hunspell_dir``.

    Input rule: with *paths* alone, only those files are used — also for
    ``available_languages()`` — and the resource manager is never consulted;
    an empty mapping is an explicit, empty list of files. With a directory as
    well, *paths* decides the file of each language it names and the directory
    supplies the other languages. The installed ``hunspell`` resource is used
    only when both are omitted (``None``); an empty directory string is an
    error.
    """

    name = "hunspell"
    tier = 3  # nominal; only used if someone calls merge_source

    def __init__(
        self,
        *,
        hunspell_dir: Optional[str] = None,
        paths: Optional[dict[str, str]] = None,
    ):
        self._paths = dict(paths or {})
        self._dir: Optional[Path]
        if hunspell_dir is not None:
            if hunspell_dir == "":
                raise ValueError("hunspell_dir must be a non-empty path")
            self._dir = Path(hunspell_dir)
        elif paths is not None:
            self._dir = None                 # explicit files only, possibly none
        else:
            self._dir = _default_hunspell_dir()

    def available_languages(self) -> list[str]:
        """Languages with a Hunspell .dic file."""
        langs = set(self._paths.keys())
        if self._dir is not None and self._dir.is_dir():
            for name in os.listdir(self._dir):
                lang_dir = self._dir / name
                if lang_dir.is_dir():
                    dic_file = lang_dir / f"{name}.dic"
                    if dic_file.is_file():
                        langs.add(name)
        return sorted(langs)

    def _resolve_file(self, lang: str) -> Optional[str]:
        """Resolve the .dic file path for a language."""
        if lang in self._paths:
            return self._paths[lang]
        if self._dir is None:
            return None
        dic_file = self._dir / lang / f"{lang}.dic"
        if dic_file.is_file():
            return str(dic_file)
        return None

    def iter_entries(self, lang: str) -> Iterator[RawEntry]:
        """
        Yield vocabulary entries (raw == norm, weight = 1.0).

        Each word stem from the ``.dic`` file becomes a known-word entry.
        """
        path = self._resolve_file(lang)
        if path is None:
            logger.warning(
                "HunspellVocabSource: no .dic file found for '%s'", lang,
            )
            return

        if not os.path.isfile(path):
            logger.warning(
                "HunspellVocabSource: file not found: %s", path,
            )
            return

        logger.info("HunspellVocabSource: reading %s", path)
        count = 0
        seen: set[str] = set()
        for word in _parse_dic_file(path):
            lower = word.lower()
            if lower in seen:
                continue
            seen.add(lower)
            yield RawEntry(raw=word, norm=word, weight=1.0)
            count += 1

        logger.info(
            "HunspellVocabSource: yielded %d unique words for '%s'",
            count, lang,
        )

    def description(self) -> str:
        return "Hunspell .dic vocabulary (standard-word detection)"
