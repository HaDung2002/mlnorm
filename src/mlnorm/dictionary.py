"""
Unified normalization dictionary (§ Production Dictionary Plan).

A single ``NormDict`` class that stores both:
  1. Normalization entries (raw != norm): noisy → standard pairs
  2. Vocabulary entries: standard-form words with corpus frequency

This module replaces the separate MFR table format and DictValidator's
frequency loading with a single, shared data layer consumed by:
  - MfrBackend (token lookup)
  - DictValidator (is_known / freq_score)
  - Future features (user dictionary management, interactive correction)
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Iterator, Optional

from mlnorm.dict_provenance import (
    ArtifactVerdict,
    BuildProvenance,
    verify_provenance,
)

if TYPE_CHECKING:
    from mlnorm.dict_sources.base import DictSource

logger = logging.getLogger(__name__)

# Current on-disk *schema* version. This says how the file is shaped, not how
# it was built: a schema-v2 file can still have been built from a masked test
# split. Build policy is recorded separately, in ``_meta.provenance``.
_FORMAT_VERSION = 2


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class DictEntry:
    """A single normalization entry: raw_token → best normalized form."""

    norm: str
    count: float                        # observations of this (raw, norm) pair
    total: float                        # total observations of this raw token
    tier: int                           # 1=curated, 2=benchmark, 3=mined, 4=generated
    sources: list[str] = field(default_factory=list)
    alternatives: dict[str, float] = field(default_factory=dict)


@dataclass
class MergeStats:
    """Statistics returned by ``NormDict.merge_source()``."""

    added: int = 0
    updated: int = 0
    alternatives: int = 0
    vocab_added: int = 0


# ---------------------------------------------------------------------------
# NormDict
# ---------------------------------------------------------------------------

class NormDict:
    """
    Unified normalization dictionary for one language.

    Stores two distinct categories:

    - **Normalization entries** (``entries``): raw → DictEntry where raw != norm.
      These are the (noisy, standard) pairs used by MFR lookup.
    - **Vocabulary** (``known_words``, ``word_freqs``): standard-form words
      with corpus frequency, used by DictValidator for is_known/freq_score.

    Usage::

        nd = NormDict("en")
        nd.merge_source(multilexnorm_source)
        nd.merge_source(wortschatz_source)
        nd.save("dict/en.normdict.json")

        # Later
        nd = NormDict.load("dict/en.normdict.json")
        entry = nd.lookup("u")       # DictEntry(norm="you", ...)
        nd.is_known("hello")         # True
        nd.freq_score("hello")       # 0.85
    """

    def __init__(self, lang: str):
        self.lang = lang
        self.entries: dict[str, DictEntry] = {}
        self.known_words: set[str] = set()
        self.word_freqs: dict[str, int] = {}
        self.sources_merged: list[str] = []
        self._max_log_freq: float = 1.0
        #: How this dictionary was built. ``None`` for artifacts predating
        #: provenance recording — which is not the same as "clean".
        self.provenance: Optional[BuildProvenance] = None

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def lookup(self, raw: str) -> Optional[DictEntry]:
        """Look up a raw token. Returns None if not in dictionary."""
        return self.entries.get(raw)

    def is_known(self, word: str) -> bool:
        """Check if *word* is a known standard-form word."""
        w = word.strip()
        return (
            w in self.known_words
            or w.lower() in self.known_words
            or self.word_freqs.get(w, 0) >= 2
            or self.word_freqs.get(w.lower(), 0) >= 2
        )

    def freq_score(self, word: str, oov_penalty: float = -5.0) -> float:
        """
        Compute normalized frequency score for a word.

        Returns roughly [-5.0, 1.0]:
          - In freq list: log1p(freq) / max_log_freq  (0..1)
          - In known_words but not freq list: 0.0
          - OOV: oov_penalty
        """
        w = word.strip()
        freq = max(
            self.word_freqs.get(w, 0),
            self.word_freqs.get(w.lower(), 0),
        )
        if freq >= 2:
            return math.log1p(freq) / self._max_log_freq
        if w in self.known_words or w.lower() in self.known_words:
            return 0.0
        return oov_penalty

    # ------------------------------------------------------------------
    # Building / merging
    # ------------------------------------------------------------------

    def add_entry(
        self,
        raw: str,
        norm: str,
        *,
        weight: float = 1.0,
        source: str = "",
        tier: int = 2,
        conflict: str = "weighted",
    ) -> None:
        """
        Add or merge a single (raw, norm) pair into the dictionary.

        Args:
            raw: Surface form (noisy token).
            norm: Normalized form.
            weight: Source-specific confidence weight.
            source: Provenance tag.
            tier: Trust tier (1=curated, 2=benchmark, 3=mined, 4=generated).
            conflict: Resolution strategy ("tier_priority" or "weighted").
        """
        existing = self.entries.get(raw)

        if existing is None:
            self.entries[raw] = DictEntry(
                norm=norm,
                count=weight,
                total=weight,
                tier=tier,
                sources=[source] if source else [],
                alternatives={},
            )
            return

        # Merge into existing entry
        existing.total += weight
        if source and source not in existing.sources:
            existing.sources.append(source)

        if norm == existing.norm:
            # Same normalization — just increment count
            existing.count += weight
            return

        # Different normalization — conflict resolution
        if conflict == "tier_priority":
            if tier < existing.tier:
                # Higher trust: promote new norm, demote old to alternatives
                existing.alternatives[existing.norm] = existing.count
                existing.norm = norm
                existing.count = weight
                existing.tier = tier
            else:
                # Lower or same trust: record as alternative
                existing.alternatives[norm] = (
                    existing.alternatives.get(norm, 0) + weight
                )
        else:
            # "weighted": same tier → higher count wins
            new_count = existing.alternatives.get(norm, 0) + weight
            existing.alternatives[norm] = new_count

            if tier < existing.tier or (
                tier == existing.tier and new_count > existing.count
            ):
                # New norm wins — swap
                old_norm, old_count = existing.norm, existing.count
                existing.alternatives[old_norm] = old_count
                existing.norm = norm
                existing.count = new_count
                existing.tier = min(existing.tier, tier)
                del existing.alternatives[norm]

    def add_vocab(self, word: str, freq: float = 0) -> None:
        """
        Add a standard-form word (with optional frequency) to the vocabulary.

        This populates ``known_words`` and ``word_freqs`` but does NOT create
        a normalization entry (since raw == norm for vocabulary words).
        """
        self.known_words.add(word)
        self.known_words.add(word.lower())
        if freq > 0:
            self.word_freqs[word] = max(self.word_freqs.get(word, 0), freq)
            self.word_freqs[word.lower()] = max(
                self.word_freqs.get(word.lower(), 0), freq,
            )
            log_freq = math.log1p(freq)
            if log_freq > self._max_log_freq:
                self._max_log_freq = log_freq

    def merge_source(
        self,
        source: "DictSource",
        *,
        conflict: str = "weighted",
    ) -> MergeStats:
        """
        Merge all entries from a source adapter into this dictionary.

        Args:
            source: A ``DictSource`` instance.
            conflict: Conflict resolution ("tier_priority" or "weighted").

        Returns:
            MergeStats with counts of added/updated/alternative entries.
        """
        stats = MergeStats()
        n_before = len(self.entries)
        keys_before = set(self.entries.keys())
        vocab_before = len(self.known_words)

        for raw_entry in source.iter_entries(self.lang):
            self.add_entry(
                raw_entry.raw,
                raw_entry.norm,
                weight=raw_entry.weight,
                source=source.name,
                tier=source.tier,
                conflict=conflict,
            )

        stats.added = len(self.entries) - n_before
        # Entries that existed before but received new data from this source
        stats.updated = sum(
            1 for k in self.entries if k in keys_before
            and source.name in self.entries[k].sources
        )
        stats.vocab_added = len(self.known_words) - vocab_before

        if source.name not in self.sources_merged:
            self.sources_merged.append(source.name)

        logger.info(
            "NormDict(%s): merged source '%s' — %d new entries, %d vocab words",
            self.lang, source.name, stats.added, stats.vocab_added,
        )
        return stats

    def merge_vocab_source(self, source: "DictSource") -> MergeStats:
        """
        Merge a vocabulary-only source (e.g. Wortschatz frequency lists).

        Unlike ``merge_source()``, this only populates ``known_words`` and
        ``word_freqs`` — it does NOT create normalization entries.

        The source should yield RawEntry objects where ``raw == norm`` and
        ``weight`` is the corpus frequency.
        """
        stats = MergeStats()
        for raw_entry in source.iter_entries(self.lang):
            self.add_vocab(raw_entry.raw, freq=raw_entry.weight)
            stats.vocab_added += 1

        if source.name not in self.sources_merged:
            self.sources_merged.append(source.name)

        logger.info(
            "NormDict(%s): merged vocab source '%s' — %d vocab words",
            self.lang, source.name, stats.vocab_added,
        )
        return stats

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """
        Save dictionary to a ``.normdict.json`` file.

        Format::

            {
              "_meta": {"lang": "en", "version": 2, ...},
              "entries": {"raw": {"norm": "...", "count": N, ...}},
              "_vocab": {"word": freq, ...}
            }

        Vocabulary words that already appear as normalization targets in
        ``entries`` are excluded from ``_vocab`` to reduce file size.
        """
        # Collect all norm targets so we can skip them in _vocab
        norm_targets: set[str] = set()
        for entry in self.entries.values():
            norm_targets.add(entry.norm)
            norm_targets.add(entry.norm.lower())

        entries_json: dict = {}
        for raw, entry in self.entries.items():
            obj: dict = {
                "norm": entry.norm,
                "count": entry.count,
                "total": entry.total,
                "tier": entry.tier,
            }
            if entry.sources:
                obj["sources"] = entry.sources
            if entry.alternatives:
                obj["alt"] = entry.alternatives
            entries_json[raw] = obj

        # Vocab: only words not already covered by entries' norm targets
        vocab_json: dict[str, int] = {}
        for word, freq in self.word_freqs.items():
            if word not in norm_targets and freq > 0:
                vocab_json[word] = freq

        meta: dict = {
            "lang": self.lang,
            "version": _FORMAT_VERSION,
            "sources": self.sources_merged,
            "entry_count": len(self.entries),
            "vocab_count": len(vocab_json),
            "created": datetime.now(timezone.utc).isoformat(),
            # Mapping distribution, so a reader can spot a table of deletion
            # rules without re-reading every entry.
            "mapping_stats": self.audit(),
        }
        if self.provenance is not None:
            meta["provenance"] = self.provenance.to_dict()

        data = {
            "_meta": meta,
            "entries": entries_json,
            "_vocab": vocab_json,
        }

        import os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)

        logger.info(
            "NormDict(%s): saved to '%s' (%d entries, %d vocab)",
            self.lang, path, len(self.entries), len(vocab_json),
        )

    @classmethod
    def load(
        cls,
        path: str,
        *,
        verify: bool = True,
        require_provenance: bool = False,
        require_eval_independence: bool = False,
    ) -> "NormDict":
        """Load a dictionary from a ``.normdict.json`` file.

        Args:
            path: Path to the ``.normdict.json`` file.
            verify: Check the recorded build provenance and log any issue.
                Artifacts built from held-out or unlabelled data are reported
                here rather than silently trusted. Issues that make an artifact
                unusable outright are raised even when this is False.
            require_provenance: Refuse to load an artifact whose build
                provenance is missing or fails verification.
            require_eval_independence: Refuse an artifact that counted a
                held-out split, even one that declared it. Use when the
                dictionary will score the benchmark it was built from.

        Raises:
            ValueError: If the file's format version is unsupported.
            ContaminatedArtifactError: If *require_provenance* is set and the
                artifact cannot be shown to follow the gold/split policy.
        """
        with open(path, "rb") as f:
            raw = f.read()
        return cls.from_bytes(
            raw, path, verify=verify, require_provenance=require_provenance,
            require_eval_independence=require_eval_independence,
        )

    @classmethod
    def from_bytes(
        cls,
        raw: bytes,
        path: str,
        *,
        verify: bool = True,
        require_provenance: bool = False,
        require_eval_independence: bool = False,
    ) -> "NormDict":
        """Load a dictionary from the bytes of a ``.normdict.json`` file.

        For a caller that read the file itself, so that what it records about
        the file (a checksum) and what is loaded come from the same read.
        *path* names the file in messages. Otherwise as :meth:`load`.
        """
        data = json.loads(raw.decode("utf-8"))

        meta = data.get("_meta", {})
        version = meta.get("version")
        if version is not None and version > _FORMAT_VERSION:
            raise ValueError(
                f"NormDict file '{path}' has format version {version}, "
                f"but this version of mlnorm only supports up to "
                f"version {_FORMAT_VERSION}. Please upgrade mlnorm."
            )
        if version is not None and version < _FORMAT_VERSION:
            logger.warning(
                "NormDict file '%s' has format version %d (current: %d). "
                "It will be loaded but may be missing newer fields.",
                path, version, _FORMAT_VERSION,
            )

        lang = meta.get("lang", "unknown")
        nd = cls(lang)
        nd.sources_merged = meta.get("sources", [])
        prov_data = meta.get("provenance")
        if isinstance(prov_data, dict):
            nd.provenance = BuildProvenance.from_dict(prov_data)

        # Load entries
        for raw, obj in data.get("entries", {}).items():
            nd.entries[raw] = DictEntry(
                norm=obj["norm"],
                count=obj["count"],
                total=obj["total"],
                tier=obj.get("tier", 2),
                sources=obj.get("sources", []),
                alternatives=obj.get("alt", {}),
            )

        # Load vocab
        max_freq = 1
        for word, freq in data.get("_vocab", {}).items():
            nd.known_words.add(word)
            nd.known_words.add(word.lower())
            nd.word_freqs[word] = freq
            nd.word_freqs[word.lower()] = max(
                nd.word_freqs.get(word.lower(), 0), freq,
            )
            if freq > max_freq:
                max_freq = freq
        nd._max_log_freq = math.log1p(max_freq)

        # Also mark all norm targets as known words
        for entry in nd.entries.values():
            for w in entry.norm.split():
                nd.known_words.add(w)
                nd.known_words.add(w.lower())

        logger.info(
            "NormDict(%s): loaded from '%s' (%d entries, %d vocab)",
            lang, path, len(nd.entries), len(nd.known_words),
        )

        # Always check for issues that make an artifact unusable outright —
        # a corrupt record, or one built under a data policy this code does
        # not implement. Leniency can excuse an undocumented artifact; it
        # cannot excuse one that cannot be interpreted.
        always = nd.verify(
            require_provenance=require_provenance,
            require_eval_independence=require_eval_independence,
        )
        always.raise_if_fatal(path)

        if verify or require_provenance or require_eval_independence:
            if require_provenance or require_eval_independence:
                always.raise_if_errors(path)
            for issue in always.errors:
                logger.error("NormDict '%s': %s", path, issue)
            for issue in always.warnings:
                logger.warning("NormDict '%s': %s", path, issue)

        return nd

    # ------------------------------------------------------------------
    # Backward compatibility with MfrTable
    # ------------------------------------------------------------------

    def to_mfr_table(
        self, *, include_identity: bool = False,
    ) -> dict[str, tuple[str, float, float]]:
        """
        Convert to the legacy MfrTable format.

        By default, identity entries (where ``raw == norm``) are excluded
        because MFR already returns a copy for unseen tokens. Standard-token
        detection should use :meth:`is_known` via the NormDict vocabulary
        instead.

        Args:
            include_identity: If True, include entries where raw == norm.

        Returns:
            ``{raw: (best_norm, count_best, count_total)}``
        """
        return {
            raw: (entry.norm, entry.count, entry.total)
            for raw, entry in self.entries.items()
            if include_identity or raw != entry.norm
        }

    @classmethod
    def from_mfr_table(
        cls,
        table: dict[str, tuple[str, float, float]],
        lang: str,
        source: str = "mfr_table",
    ) -> "NormDict":
        """
        Create a NormDict from a legacy MfrTable.

        Args:
            table: ``{raw: (best_norm, count_best, count_total)}``
            lang: Language code.
            source: Provenance tag for the imported entries.
        """
        nd = cls(lang)
        for raw, (norm, count_best, count_total) in table.items():
            nd.entries[raw] = DictEntry(
                norm=norm,
                count=count_best,
                total=count_total,
                tier=2,
                sources=[source],
                alternatives={},
            )
        nd.sources_merged.append(source)
        return nd

    # ------------------------------------------------------------------
    # Copying
    # ------------------------------------------------------------------

    def clone(self) -> "NormDict":
        """
        Return an independent copy.

        Every mutable container is rebuilt — including each entry's
        ``sources`` list and ``alternatives`` dict — so that merging into the
        copy cannot reach back into the original. A shallow copy would share
        those per-entry containers, which is exactly where merge writes.

        Used to build incrementally on temporary state: a build that fails
        partway must leave its base untouched rather than half-merged.

        The build provenance is shared by reference, since records are only
        ever replaced, never mutated in place.
        """
        nd = NormDict(self.lang)
        nd.entries = {
            raw: DictEntry(
                norm=e.norm,
                count=e.count,
                total=e.total,
                tier=e.tier,
                sources=list(e.sources),
                alternatives=dict(e.alternatives),
            )
            for raw, e in self.entries.items()
        }
        nd.known_words = set(self.known_words)
        nd.word_freqs = dict(self.word_freqs)
        nd.sources_merged = list(self.sources_merged)
        nd._max_log_freq = self._max_log_freq
        nd.provenance = self.provenance
        return nd

    def _adopt_state(self, other: "NormDict") -> None:
        """
        Take over *other*'s contents in place.

        Lets an incremental build hand its finished result back to the
        dictionary the caller passed in, so ``base`` is updated only once the
        whole build has succeeded.
        """
        self.lang = other.lang
        self.entries = other.entries
        self.known_words = other.known_words
        self.word_freqs = other.word_freqs
        self.sources_merged = other.sources_merged
        self._max_log_freq = other._max_log_freq
        self.provenance = other.provenance

    # ------------------------------------------------------------------
    # Auditing
    # ------------------------------------------------------------------

    def audit(self) -> dict[str, float]:
        """
        Summarize the mapping distribution.

        ``empty_target`` counts entries whose winning normalization is the
        empty string. Some of those are legitimate merge-tail and deletion
        labels, so a non-zero count is not by itself a defect — but a large
        *ratio* is the signature of unlabelled data having been counted as
        supervision, which is what this number exists to surface.

        ``empty_alternatives`` counts entries where the empty string appears
        only as a losing alternative. Those still distort ``total`` and hence
        the confidence reported by MFR.
        """
        n = len(self.entries)
        n_empty = 0
        n_empty_alt = 0
        n_identity = 0
        n_split = 0
        for raw, e in self.entries.items():
            if e.norm == "":
                n_empty += 1
            elif "" in e.alternatives:
                n_empty_alt += 1
            if raw == e.norm:
                n_identity += 1
            if " " in e.norm:
                n_split += 1
        return {
            "entries": n,
            "empty_target": n_empty,
            "empty_target_ratio": round(n_empty / n, 6) if n else 0.0,
            "empty_alternatives": n_empty_alt,
            "identity": n_identity,
            "split": n_split,
            "vocab": len(self.word_freqs),
        }

    def empty_target_entries(self) -> list[str]:
        """Raw tokens whose winning normalization is the empty string."""
        return sorted(
            raw for raw, e in self.entries.items() if e.norm == ""
        )

    def eval_independent(self) -> bool:
        """
        Whether this dictionary can score the benchmark it was built from.

        Authoritative: the accounting check runs against ``len(self.entries)``,
        the dictionary's real content, rather than against the entry count the
        provenance records about itself. A record claiming zero mappings
        cannot make a dictionary full of them look accounted for.

        ``False`` whenever independence cannot be demonstrated — no
        provenance, an unproven ancestor, a malformed record, or held-out data
        anywhere in the chain.
        """
        if self.provenance is None:
            return False
        return self.provenance.eval_independent(
            n_mapping_entries=len(self.entries),
        )

    def verify(
        self,
        *,
        require_provenance: bool = False,
        require_eval_independence: bool = False,
    ) -> "ArtifactVerdict":
        """
        Check this dictionary's build provenance against the gold/split policy.

        Verification walks the whole build chain, so a dictionary layered on an
        unproven base stays flagged for every later generation.

        Pass *require_eval_independence* when the dictionary will be used to
        score the benchmark it was built from: a deliberately declared
        held-out contribution then becomes an error rather than a warning.

        Returns an :class:`~mlnorm.dict_provenance.ArtifactVerdict`; it never
        modifies the dictionary. Silently dropping empty-target entries would
        leave the remaining counts wrong, so cleaning is a rebuild, not a
        repair.
        """
        return verify_provenance(
            self.provenance,
            require_provenance=require_provenance,
            require_eval_independence=require_eval_independence,
            n_mapping_entries=len(self.entries),
        )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Return a human-readable summary of the dictionary."""
        n_identity = sum(
            1 for raw, e in self.entries.items() if raw == e.norm
        )
        n_change = len(self.entries) - n_identity
        return (
            f"NormDict(lang={self.lang}, "
            f"entries={len(self.entries)} "
            f"[{n_change} norm + {n_identity} identity], "
            f"vocab={len(self.known_words)}, "
            f"sources={self.sources_merged})"
        )

    def __repr__(self) -> str:
        return (
            f"NormDict(lang={self.lang!r}, "
            f"entries={len(self.entries)}, "
            f"vocab={len(self.known_words)})"
        )
