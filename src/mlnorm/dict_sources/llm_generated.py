"""
LLM-generated dictionary source adapter.

Reads JSONL files produced by ``resources/generate_dict.py`` and yields
entries for NormDict. The generation script prompts an LLM to produce
definitions and examples for standard-form words seeded from Wortschatz.

Currently, the generated JSONL files contain *definitions* of standard
words (not slang→standard normalization pairs). This adapter therefore
acts as a **vocabulary source**: each word in the JSONL becomes a known
standard word. Future extensions of the generation script may produce
actual normalization pairs, which this adapter will also support via the
``"normalization"`` format.

JSONL format (current — vocabulary/definitions)::

    {"word_id": 101, "word": "và", "meanings": [{"definition": "...", "example": "..."}]}

JSONL format (future — normalization pairs)::

    {"raw": "u", "norm": "you", "confidence": 0.95}

Tier: 4 (generated — lowest trust, highest coverage).
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Iterator, Optional

from mlnorm.dict_sources.base import DictSource, RawEntry

logger = logging.getLogger(__name__)

def _default_dict_dir() -> Path:
    """Resolve LLM-generated dict directory via resource manager."""
    from mlnorm.resource_manager import get_resource_dir
    return get_resource_dir("dict")


class LlmGeneratedSource(DictSource):
    """
    Reads LLM-generated dictionary JSONL files.

    Supports two formats:

    - **vocabulary** (default, current): Each JSONL line has ``word_id``,
      ``word``, ``meanings``. The ``word`` field is a standard-form word
      yielded as a vocabulary entry (``raw == norm``).
    - **normalization**: Each JSONL line has ``raw``, ``norm``, and
      optionally ``confidence``. Yielded as normalization pairs.

    The format is auto-detected from the first non-empty line.

    Args:
        dict_dir: Directory containing ``{lang}.jsonl`` files.
        paths: Explicit mapping from language code to JSONL file path(s).
            Accepts a single path string or a list of paths.

    Input rule: with *paths* alone, only those files are used — also for
    ``available_languages()`` — and the resource manager is never consulted;
    an empty mapping is an explicit, empty list of files. With *dict_dir* as
    well, *paths* decides the files of each language it names and *dict_dir*
    supplies the other languages. The installed ``dict`` resource is used
    only when both are omitted (``None``); an empty *dict_dir* string is an
    error.
    """

    name = "llm_generated"
    tier = 4

    def __init__(
        self,
        *,
        dict_dir: Optional[str] = None,
        paths: Optional[dict[str, str | list[str]]] = None,
    ):
        self._dir: Optional[Path]
        if dict_dir is not None:
            if dict_dir == "":
                raise ValueError("dict_dir must be a non-empty path")
            self._dir = Path(dict_dir)
        elif paths is not None:
            self._dir = None                 # explicit files only, possibly none
        else:
            self._dir = _default_dict_dir()
        self._paths: dict[str, list[str]] = {}
        for lang, p in (paths or {}).items():
            self._paths[lang] = [p] if isinstance(p, str) else list(p)

    def available_languages(self) -> list[str]:
        """Languages with an LLM-generated JSONL file."""
        langs = set(self._paths.keys())
        if self._dir is not None and self._dir.is_dir():
            for f in os.listdir(self._dir):
                if f.endswith(".jsonl"):
                    lang = f.rsplit(".", 1)[0]
                    langs.add(lang)
        return sorted(langs)

    def _resolve_files(self, lang: str) -> list[str]:
        """
        Resolve JSONL file paths for a language. *paths* decides for every
        language it names, even with an empty list; *dict_dir* supplies only
        the languages *paths* does not name.
        """
        if lang in self._paths:
            return list(self._paths[lang])
        if self._dir is not None:
            candidate = self._dir / f"{lang}.jsonl"
            if candidate.is_file():
                return [str(candidate)]
        return []

    def iter_entries(self, lang: str) -> Iterator[RawEntry]:
        """Yield entries from LLM-generated JSONL files."""
        files = self._resolve_files(lang)
        if not files:
            logger.warning(
                "LlmGeneratedSource: no JSONL files found for '%s'", lang,
            )
            return

        for fpath in files:
            if not os.path.isfile(fpath):
                logger.warning(
                    "LlmGeneratedSource: file not found: %s", fpath,
                )
                continue
            yield from self._read_jsonl(fpath)

    def _read_jsonl(self, path: str) -> Iterator[RawEntry]:
        """Read a single JSONL file, auto-detecting format."""
        logger.info("LlmGeneratedSource: reading %s", path)
        count = 0

        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug(
                        "LlmGeneratedSource: skipping malformed line %d in %s",
                        line_no, path,
                    )
                    continue

                entry = self._parse_entry(obj)
                if entry is not None:
                    yield entry
                    count += 1

        logger.info(
            "LlmGeneratedSource: yielded %d entries from %s", count, path,
        )

    @staticmethod
    def _parse_entry(obj: dict) -> Optional[RawEntry]:
        """
        Parse a single JSONL object into a RawEntry.

        Auto-detects format:
        - Has "raw" + "norm" keys → normalization pair
        - Has "word" key → vocabulary entry (word is standard form)
        """
        # Normalization format: {"raw": "u", "norm": "you", "confidence": 0.9}
        if "raw" in obj and "norm" in obj:
            raw = str(obj["raw"]).strip()
            norm = str(obj["norm"]).strip()
            weight = float(obj.get("confidence", obj.get("weight", 1.0)))
            if raw and norm:
                return RawEntry(raw=raw, norm=norm, weight=weight)
            return None

        # Vocabulary format: {"word_id": 101, "word": "và", "meanings": [...]}
        if "word" in obj:
            word = str(obj["word"]).strip()
            if word and any(c.isalnum() for c in word):
                return RawEntry(raw=word, norm=word, weight=1.0)
            return None

        return None

    def description(self) -> str:
        return f"LLM-generated dictionary entries (tier {self.tier})"
