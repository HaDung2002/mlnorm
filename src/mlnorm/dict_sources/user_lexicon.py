"""
User lexicon source adapter — reads hand-curated normalization pairs.

Supports two formats:
  - **TSV**: tab-separated ``raw\\tnorm`` lines (same as .norm but without
    sentence boundaries). Lines starting with ``#`` are comments.
  - **JSON**: a JSON object ``{"raw": "norm", ...}`` or a JSON array of
    ``{"raw": "...", "norm": "..."}`` objects.

Tier: 1 (curated — highest trust, hand-verified by the user).
"""

from __future__ import annotations

import json
import logging
import os
from typing import Iterator, Optional

from mlnorm.dict_sources.base import DictSource, RawEntry

logger = logging.getLogger(__name__)


class UserLexiconSource(DictSource):
    """
    Reads user-provided normalization lexicons.

    Args:
        paths: Mapping from language code to file path(s).
            Accepts a single path string or a list of paths per language.
            Example: ``{"en": "custom/en_slang.tsv"}`` or
            ``{"en": ["custom/en_slang.tsv", "custom/en_domain.json"]}``.
    """

    name = "user_lexicon"
    tier = 1

    def __init__(
        self,
        *,
        paths: Optional[dict[str, "str | list[str]"]] = None,
    ):
        self._paths: dict[str, list[str]] = {}
        for lang, p in (paths or {}).items():
            if isinstance(p, str):
                self._paths[lang] = [p]
            else:
                self._paths[lang] = list(p)

    def available_languages(self) -> list[str]:
        return sorted(self._paths.keys())

    def iter_entries(self, lang: str) -> Iterator[RawEntry]:
        """Yield (raw, norm) pairs from all lexicon files for this language."""
        files = self._paths.get(lang, [])
        if not files:
            return

        for fpath in files:
            if not os.path.isfile(fpath):
                logger.warning(
                    "UserLexiconSource: file not found: %s", fpath,
                )
                continue

            ext = os.path.splitext(fpath)[1].lower()
            if ext == ".json":
                yield from self._read_json(fpath)
            else:
                # Default: TSV format
                yield from self._read_tsv(fpath)

    @staticmethod
    def _read_tsv(path: str) -> Iterator[RawEntry]:
        """Read tab-separated raw\\tnorm lines."""
        logger.info("UserLexiconSource: reading TSV %s", path)
        count = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line.strip() or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                raw, norm = parts[0], parts[1]
                if raw:
                    yield RawEntry(raw=raw, norm=norm, weight=1.0)
                    count += 1
        logger.info("UserLexiconSource: yielded %d entries from %s", count, path)

    @staticmethod
    def _read_json(path: str) -> Iterator[RawEntry]:
        """
        Read JSON lexicon.

        Supports two formats:
          - Object: ``{"raw1": "norm1", "raw2": "norm2", ...}``
          - Array:  ``[{"raw": "...", "norm": "..."}, ...]``
        """
        logger.info("UserLexiconSource: reading JSON %s", path)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        count = 0
        if isinstance(data, dict):
            for raw, norm in data.items():
                if raw and isinstance(norm, str):
                    yield RawEntry(raw=raw, norm=norm, weight=1.0)
                    count += 1
        elif isinstance(data, list):
            for obj in data:
                raw = obj.get("raw", "")
                norm = obj.get("norm", "")
                if raw:
                    yield RawEntry(raw=raw, norm=norm, weight=1.0)
                    count += 1

        logger.info("UserLexiconSource: yielded %d entries from %s", count, path)

    def description(self) -> str:
        return f"User-curated lexicon (tier {self.tier})"
