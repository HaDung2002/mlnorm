"""
Base interface for dictionary source adapters.

Each adapter yields ``RawEntry`` objects from a specific data source
(MultiLexNorm .norm files, Wortschatz frequency lists, user lexicons, etc.).
The ``NormDict`` class consumes these entries via ``merge_source()``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator


@dataclass
class RawEntry:
    """
    A single (raw, norm) pair yielded by a source adapter.

    Attributes:
        raw: Surface form (noisy token).
        norm: Normalized / standard form.
        weight: Source-specific confidence or frequency count.
            For normalization sources, typically 1.0 per observation.
            For frequency sources, the corpus frequency.
    """

    raw: str
    norm: str
    weight: float = 1.0


class DictSource(ABC):
    """
    Abstract base class for dictionary source adapters.

    Subclasses implement ``iter_entries()`` to yield ``RawEntry`` objects
    from their specific data format. The ``NormDict.merge_source()`` method
    consumes these entries and merges them into the unified dictionary.

    Attributes:
        name: Identifier for this source (e.g. "multilexnorm", "wortschatz").
        tier: Default trust tier for entries from this source.
            1 = curated (user lexicons, hand-verified)
            2 = benchmark (MultiLexNorm annotated data)
            3 = mined (Hunspell, Wiktionary, corpus-extracted)
            4 = generated (LLM-produced pairs)
    """

    name: str = ""
    tier: int = 2

    @abstractmethod
    def available_languages(self) -> list[str]:
        """Return list of language codes this source can provide data for."""

    @abstractmethod
    def iter_entries(self, lang: str) -> Iterator[RawEntry]:
        """
        Yield (raw, norm) entries for the given language.

        For normalization sources, each entry represents one observation of
        a ``raw → norm`` mapping (weight = 1.0 by default).

        For vocabulary/frequency sources, entries have ``raw == norm`` and
        ``weight`` = corpus frequency.
        """

    def description(self) -> str:
        """Human-readable description of this source."""
        return f"{self.name} (tier {self.tier})"
