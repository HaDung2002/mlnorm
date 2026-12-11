"""
Dictionary build pipeline — merges multiple sources into a NormDict.

Orchestrates source discovery, conflict resolution, and serialization.
Used by the ``mlnorm dict-build`` CLI subcommand.
"""

from __future__ import annotations

import logging
from typing import Optional

from mlnorm.dictionary import NormDict
from mlnorm.dict_provenance import (
    BUILDER_VERSION,
    EVAL_HELD_OUT_SPLITS,
    KIND_ENTRIES,
    KIND_VOCAB,
    BaseRecord,
    BuildProvenance,
    ContaminatedArtifactError,
    SourceFileRecord,
    chain_observation_policy,
)
from mlnorm.dict_sources.observation_policy import POLICY_CONTEXT_FREE, POLICY_INDEPENDENT
from mlnorm.dict_sources.base import DictSource
from mlnorm.dict_sources.multilexnorm import MultiLexNormSource
from mlnorm.dict_sources.wortschatz import WortschatzFreqSource
from mlnorm.dict_sources.user_lexicon import UserLexiconSource
from mlnorm.dict_sources.hunspell_vocab import HunspellVocabSource
from mlnorm.dict_sources.llm_generated import LlmGeneratedSource

logger = logging.getLogger(__name__)

# Source names that are vocabulary-only (merged via merge_vocab_source).
# llm_generated is NOT in this set because it can contain normalization
# pairs (raw -> norm) that would be silently discarded by merge_vocab_source.
_VOCAB_SOURCES = {"wortschatz", "hunspell"}

# Registry of source factories by name
_SOURCE_FACTORIES: dict[str, type[DictSource]] = {
    "multilexnorm": MultiLexNormSource,
    "wortschatz": WortschatzFreqSource,
    "user_lexicon": UserLexiconSource,
    "hunspell": HunspellVocabSource,
    "llm_generated": LlmGeneratedSource,
}


def list_source_names() -> list[str]:
    """Return all available source adapter names."""
    return sorted(_SOURCE_FACTORIES.keys())


def make_source(name: str, **kwargs) -> DictSource:
    """
    Instantiate a source adapter by name.

    Args:
        name: Source name (e.g. "multilexnorm", "wortschatz").
        **kwargs: Passed to the source constructor.

    Raises:
        ValueError: If the source name is not registered.
    """
    if name not in _SOURCE_FACTORIES:
        raise ValueError(
            f"Unknown source '{name}'. "
            f"Available: {', '.join(sorted(_SOURCE_FACTORIES))}"
        )
    return _SOURCE_FACTORIES[name](**kwargs)


def build_dict(
    lang: str,
    sources: list[DictSource],
    *,
    conflict: str = "weighted",
    base: Optional[NormDict] = None,
    allow_dirty_base: bool = False,
    allow_undeclared_held_out: bool = False,
) -> NormDict:
    """
    Build a NormDict by merging multiple sources.

    Sources are processed in tier order (highest trust first), so that
    curated entries are established before lower-trust sources can
    challenge them.

    The build records its own provenance on the result: which files were read,
    which were rejected and why, under what policy. That record is what makes
    a released dictionary auditable — the schema version alone cannot show
    that an artifact avoided held-out or unlabelled data.

    Args:
        lang: Language code.
        sources: List of source adapter instances.
        conflict: Conflict resolution strategy ("tier_priority" or "weighted").
        base: Optional existing NormDict to merge into (for incremental
            builds). Updated in place only once the whole build has succeeded;
            a build that fails partway leaves it untouched.
        allow_dirty_base: Permit building on a *base* whose provenance is
            missing or failing. Off by default: merging adds observations, so
            an incremental build can never remove contamination already in the
            base.
        allow_undeclared_held_out: Permit this build to count a held-out split
            without declaring it. Off by default, so every entry point — CLI,
            YAML config, explicit paths — fails here rather than writing an
            artifact that only the verifier would reject later. Scoped to this
            build's own sources; an inherited leak is governed by
            *allow_dirty_base*.

    Returns:
        A merged NormDict, with ``provenance`` populated.

    Raises:
        ContaminatedArtifactError: If *base* fails verification and
            *allow_dirty_base* is False, or if held-out data was counted
            without ``include_held_out`` and *allow_undeclared_held_out* is
            False.
    """
    base_record: Optional[BaseRecord] = None
    if base is not None:
        # require_provenance=True so a base that cannot account for itself is
        # an error, but *not* require_eval_independence: a base that openly
        # declared held-out data is a legitimate starting point. The derived
        # dictionary inherits the declaration through the chain either way.
        verdict = base.verify(require_provenance=True)
        # The base's own provenance is nested in full, so the resulting
        # artifact carries its entire ancestry rather than a claim about it.
        base_record = BaseRecord(
            lang=base.lang,
            entry_count=len(base.entries),
            provenance=base.provenance,
        )
        for issue in verdict.warnings:
            logger.warning("build_dict(%s): base dictionary — %s", lang, issue)
        if verdict.errors and not allow_dirty_base:
            raise ContaminatedArtifactError(
                f"Refusing to build on the base dictionary for '{lang}': "
                f"{verdict.describe()}\n"
                f"Merging only adds observations — it cannot subtract the "
                f"counts already in the base — so an incremental build is not "
                f"a way to clean a contaminated artifact. Rebuild from the "
                f"sources, or pass allow_dirty_base=True if you accept the "
                f"base as-is (the result stays flagged for every later build)."
            )

    # A context-free build cannot start from a base built otherwise: the base's
    # counts already include merge-like heads and tails, and merging can only
    # add observations. The result would carry the old context-dependent rules
    # under a label that says there are none.
    requested = {
        p.get("observation_policy") for p in (
            s.policy() for s in sources if hasattr(s, "policy")
        ) if p.get("observation_policy") is not None
    }
    if base is not None and POLICY_CONTEXT_FREE in requested and base.entries:
        base_policy = chain_observation_policy(base.provenance)
        if base_policy != POLICY_CONTEXT_FREE and not allow_dirty_base:
            raise ContaminatedArtifactError(
                f"Refusing to build '{lang}' under {POLICY_CONTEXT_FREE} on a "
                f"base built under {base_policy or 'an unrecorded policy'}: the "
                f"base's counts include observations that {POLICY_CONTEXT_FREE} "
                f"withholds, and an incremental build cannot subtract them. "
                f"Either rebuild from the sources without --base (to get "
                f"{POLICY_CONTEXT_FREE}), or keep the base's build by choosing "
                f"--observation-policy {POLICY_INDEPENDENT} "
                f"(observation_policy={POLICY_INDEPENDENT!r}) for this build."
            )

    # Build on a private copy. Sources are read lazily during the merge, so a
    # file that turns out to be unreadable or unlabelled can abort the build
    # after earlier sources have already been counted. Working on a clone
    # means such a failure leaves the caller's base exactly as it was, rather
    # than half-merged but still carrying its old, now-untrue provenance.
    nd = base.clone() if base is not None else NormDict(lang)

    # Sort by tier (lowest number = highest trust = processed first)
    sorted_sources = sorted(sources, key=lambda s: s.tier)

    file_records: list[SourceFileRecord] = []
    policy: dict = {"conflict": conflict, "sources": {}}
    used: list[str] = []

    for source in sorted_sources:
        if lang not in source.available_languages():
            logger.info(
                "build_dict(%s): source '%s' has no data for this language, skipping.",
                lang, source.name,
            )
            continue

        if source.name in _VOCAB_SOURCES:
            nd.merge_vocab_source(source)
        else:
            nd.merge_source(source, conflict=conflict)

        used.append(source.name)
        # Every source records what kind of data it contributed, so a later
        # verifier can tell whether the artifact's mappings are accounted for.
        entry: dict = {
            "kind": KIND_VOCAB if source.name in _VOCAB_SOURCES else KIND_ENTRIES,
            "tier": source.tier,
        }
        # Sources that read annotated files also report their gold policy.
        if hasattr(source, "policy"):
            entry.update(source.policy())
        policy["sources"][source.name] = entry
        if hasattr(source, "file_records"):
            file_records.extend(source.file_records(lang))

    nd.provenance = BuildProvenance(
        builder_version=BUILDER_VERSION,
        policy=policy,
        files=file_records,
        stats={
            "lang": lang,
            "sources_used": used,
            "incremental": base is not None,
            **nd.audit(),
        },
        base=base_record,
    )

    # Refuse undeclared held-out data here, in the one path every entry point
    # shares, so no caller can produce such an artifact and discover the
    # problem only when something else verifies it.
    #
    # Scoped to *this* build's own sources: a leak inherited from the base is
    # already governed by allow_dirty_base, and it stays visible in the
    # artifact's provenance chain either way.
    if not allow_undeclared_held_out and not nd.provenance.declares_held_out():
        leaked = sorted({
            f.split for f in file_records
            if f.accepted and f.split in EVAL_HELD_OUT_SPLITS
        })
        if leaked:
            raise ContaminatedArtifactError(
                f"Refusing to build '{lang}': held-out split(s) "
                f"{', '.join(leaked)} contributed mappings without being "
                f"declared.\n"
                f"Pass include_held_out (CLI: --include-test) to record the "
                f"trade-off, or drop the held-out split from the source."
            )

    # Commit: the build succeeded, so the caller's base may now be updated.
    if base is not None:
        base._adopt_state(nd)
        return base
    return nd


def build_dict_from_config(
    lang: str,
    config: dict,
    *,
    conflict: str = "weighted",
    base: Optional[NormDict] = None,
    allow_dirty_base: bool = False,
    allow_undeclared_held_out: bool = False,
) -> NormDict:
    """
    Build a NormDict from a YAML/dict configuration.

    Config format::

        sources:
          multilexnorm:
            enabled: true
            data_dir: "path/to/data"
            # Held-out splits must stay out of a dictionary that will be used
            # to evaluate on the same benchmark. "test" is excluded by default.
            splits: ["train", "dev"]
            # "skip" (default) warns and drops files with no usable gold
            # label; "error" fails the build instead.
            on_masked: "skip"
            # Opt into annotated held-out (test) splits, trading evaluation
            # independence on this benchmark for coverage. Adds "test" to
            # `splits`, is recorded in the build provenance, and never
            # resurrects masked test data. Must be an unquoted boolean.
            include_held_out: false
          wortschatz:
            enabled: true
            # Without a directory (or paths), an installed copy of the managed
            # resource is looked up; none is downloaded by this release.
            wortschatz_dir: "path/to/wortschatz"
          user_lexicon:
            enabled: false
            paths:
              en: "custom/en_slang.tsv"

        conflict_resolution: "weighted"

    Args:
        lang: Language code.
        config: Configuration dict.
        conflict: Default conflict resolution (overridden by config if present).
        base: Optional existing NormDict to merge into.
        allow_dirty_base: Permit an unverified *base* (see :func:`build_dict`).

    Returns:
        A merged NormDict.
    """
    conflict = config.get("conflict_resolution", conflict)
    sources_config = config.get("sources", {})

    sources: list[DictSource] = []
    for source_name, source_cfg in sources_config.items():
        if source_name not in _SOURCE_FACTORIES:
            logger.warning("Unknown source '%s' in config, skipping.", source_name)
            continue
        if not source_cfg.get("enabled", True):
            continue

        # Extract constructor kwargs (exclude 'enabled' and 'tier')
        kwargs = {
            k: v for k, v in source_cfg.items()
            if k not in ("enabled", "tier")
        }
        source = make_source(source_name, **kwargs)

        # Override tier if specified in config
        if "tier" in source_cfg:
            source.tier = source_cfg["tier"]

        sources.append(source)

    return build_dict(
        lang, sources, conflict=conflict,
        base=base, allow_dirty_base=allow_dirty_base,
        allow_undeclared_held_out=allow_undeclared_held_out,
    )
