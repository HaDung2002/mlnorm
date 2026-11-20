"""
Build provenance for normalization dictionaries.

A ``NormDict`` file records *what it is* (schema version, entry counts) but
historically not *how it came to be*. That gap is what allowed dictionaries
built from masked test splits to circulate indistinguishably from clean ones:
``version=2`` says nothing about which files were read.

This module adds the missing half — an auditable record of the inputs and the
policy under which a dictionary was built — plus the checks that consume it.

What a provenance record must survive
-------------------------------------
Three properties matter, and each corresponds to a way an earlier design let
an unsafe artifact through:

1. **It must be complete.** A record that merely *exists* proves nothing. An
   empty object, an unrecognized builder, or an unsupported data-policy
   version is treated as absent, not as clean.
2. **It must be inherited.** An incremental build cannot subtract observations
   from its base, so a dictionary is only as trustworthy as its whole
   ancestry. Provenance therefore forms a chain, and verification walks every
   generation instead of trusting a ``verified`` flag written at build time.
3. **It must account for the mappings, generation by generation.** A build
   that introduces entries must record a source for them. The accounting is
   deliberately local: a clean source added by a descendant explains only the
   descendant's own entries, never the ones it inherited, so layering a good
   build on top of an unaccounted one cannot launder it.

Note on the word "provenance"
-----------------------------
Elsewhere in mlnorm, *provenance* means runtime attribution (which backend
produced a token). Here it means *build* provenance. The module name keeps
the two apart.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from mlnorm.norm_data import DATA_POLICY_VERSION, GoldStatus, NormFileReport

logger = logging.getLogger(__name__)

#: Identifies builds produced by this package's dictionary pipeline.
BUILDER_PREFIX = "mlnorm-dictbuild/"

#: Bumped when the build pipeline's data policy changes in a way that makes
#: older artifacts non-comparable. Distinct from ``NormDict``'s schema version.
BUILDER_VERSION = f"{BUILDER_PREFIX}{DATA_POLICY_VERSION}"

#: Data-policy versions this code knows how to reason about. Version 0 means
#: "unstated", which is not a policy.
MIN_DATA_POLICY_VERSION = 1

#: Splits that must never contribute mapping statistics to a dictionary that
#: will be used to evaluate on that same benchmark.
EVAL_HELD_OUT_SPLITS = frozenset({"test"})

#: Source kinds recorded in ``policy["sources"][name]["kind"]``.
KIND_ENTRIES = "entries"
KIND_VOCAB = "vocab"

#: Policy key by which a build declares that held-out splits may contribute.
#: Its presence is what separates a deliberate coverage build from a leak.
POLICY_INCLUDE_HELD_OUT = "include_held_out"

#: Issues that make an artifact unusable whatever the caller's strictness.
#: An artifact built under rules this code cannot interpret must not be used
#: on the assumption that it is probably fine.
ALWAYS_FATAL_CODES = frozenset({"unsupported_data_policy", "malformed_provenance"})


def _policy_sources(policy: Any) -> dict:
    """
    Return ``policy["sources"]`` when it is a well-formed mapping, else ``{}``.

    Provenance is untrusted input: ``sources`` may be a string, a list, or
    anything else. Every reader goes through here so that a wrong-typed
    container degrades to "declares nothing" instead of raising — the parser
    records it as malformed, and the verifier reports it.
    """
    if not isinstance(policy, dict):
        return {}
    sources = policy.get("sources")
    if not isinstance(sources, dict):
        return {}
    return {k: v for k, v in sources.items() if isinstance(v, dict)}


def _as_count(
    value: Any,
    errors: list[str],
    field_name: str,
    *,
    required: bool = False,
) -> int:
    """
    Read a non-negative integer count from untrusted metadata.

    Counts gate the per-generation accounting check, so every way of arriving
    at a plausible-looking number has to be closed rather than coerced:

    * ``True`` is not ``1`` — a boolean is a wrong-typed field, not a count.
    * ``0.5`` is not ``0`` — truncating a float invents a count nobody wrote.
    * ``-1`` is not a count at all.
    * a missing or null *required* field is not ``0`` — and ``0`` is precisely
      the value that makes an ancestor look as though it added no mappings.

    Failures are recorded in *errors* rather than raised: a malformed artifact
    must fail verification, not crash the loader before verification can run.
    Callers must pass a live list; discarding it restores the silent-default
    behaviour this function exists to prevent.
    """
    if value is None:
        if required:
            errors.append(f"{field_name} is required but missing")
        return 0
    # bool is a subclass of int, so it has to be rejected before the int check.
    if isinstance(value, bool) or not isinstance(value, int):
        errors.append(
            f"{field_name}={value!r} is not an integer "
            f"(got {type(value).__name__})"
        )
        return 0
    if value < 0:
        errors.append(f"{field_name}={value!r} is negative")
        return 0
    return value


def _as_str(
    value: Any, errors: list[str], field_name: str, *, allow_none: bool = False,
) -> Any:
    """Read a string from untrusted metadata, recording any type mismatch."""
    if value is None and allow_none:
        return None
    if isinstance(value, str):
        return value
    errors.append(f"{field_name}={value!r} is not a string")
    return None if allow_none else ""


def _as_bool(value: Any, errors: list[str], field_name: str) -> bool:
    """Read a boolean from untrusted metadata, recording any type mismatch."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    errors.append(f"{field_name}={value!r} is not a boolean")
    return False


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

@dataclass
class SourceFileRecord:
    """One input file, and what the build did with it."""

    path: str
    checksum: str = ""
    split: Optional[str] = None
    gold_status: str = GoldStatus.EMPTY.value
    accepted: bool = False
    #: Why the file was rejected, when it was.
    reason: Optional[str] = None
    n_tokens: int = 0
    n_gold: int = 0
    n_empty_target: int = 0
    n_missing_column: int = 0
    suspicious: bool = False
    #: Observation policy applied to this file (see
    #: :mod:`mlnorm.dict_sources.observation_policy`). ``None`` for records
    #: written before policies existed, which read every labelled line as an
    #: independent observation.
    observation_policy: Optional[str] = None
    #: Labelled observations read, kept, and withheld from lookup statistics.
    #: Only meaningful when *observation_policy* is set.
    n_observations: int = 0
    n_accepted: int = 0
    n_excluded: int = 0
    #: One entry per withheld observation — line, sentence, slot, RAW, gold
    #: target and reason — so every exclusion can be traced to the file.
    excluded: list[dict] = field(default_factory=list)
    #: Fields that could not be read when this record was deserialized.
    parse_errors: list[str] = field(default_factory=list)

    @classmethod
    def from_report(
        cls,
        report: NormFileReport,
        *,
        accepted: bool,
        reason: Optional[str] = None,
    ) -> "SourceFileRecord":
        """Build a record from a :class:`NormFileReport`."""
        return cls(
            path=report.path,
            checksum=report.checksum,
            split=report.split,
            gold_status=report.gold_status.value,
            accepted=accepted,
            reason=reason,
            n_tokens=report.n_tokens,
            n_gold=report.n_gold,
            n_empty_target=report.n_empty_target,
            n_missing_column=report.n_missing_column,
            suspicious=report.suspicious,
        )

    def to_dict(self) -> dict:
        d = {
            "path": self.path,
            "checksum": self.checksum,
            "split": self.split,
            "gold_status": self.gold_status,
            "accepted": self.accepted,
            "n_tokens": self.n_tokens,
            "n_gold": self.n_gold,
            "n_empty_target": self.n_empty_target,
            "n_missing_column": self.n_missing_column,
        }
        if self.reason:
            d["reason"] = self.reason
        if self.suspicious:
            d["suspicious"] = True
        # Written only when a policy was applied, so records of artifacts
        # built without one round-trip byte for byte.
        if self.observation_policy is not None:
            d["observation_policy"] = self.observation_policy
            d["n_observations"] = self.n_observations
            d["n_accepted"] = self.n_accepted
            d["n_excluded"] = self.n_excluded
            d["excluded"] = [dict(x) for x in self.excluded]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SourceFileRecord":
        """
        Deserialize one file record, collecting rather than raising on
        malformed fields. The caller folds ``parse_errors`` into the owning
        :class:`BuildProvenance`, where they become a fatal verification issue.
        """
        errors: list[str] = []
        return cls(
            path=_as_str(d.get("path", ""), errors, "path"),
            checksum=_as_str(d.get("checksum", ""), errors, "checksum"),
            split=_as_str(d.get("split"), errors, "split", allow_none=True),
            gold_status=_as_str(
                d.get("gold_status", GoldStatus.EMPTY.value), errors, "gold_status",
            ),
            accepted=_as_bool(d.get("accepted", False), errors, "accepted"),
            reason=_as_str(d.get("reason"), errors, "reason", allow_none=True),
            n_tokens=_as_count(d.get("n_tokens"), errors, "n_tokens"),
            n_gold=_as_count(d.get("n_gold"), errors, "n_gold"),
            n_empty_target=_as_count(
                d.get("n_empty_target"), errors, "n_empty_target",
            ),
            n_missing_column=_as_count(
                d.get("n_missing_column"), errors, "n_missing_column",
            ),
            suspicious=_as_bool(d.get("suspicious", False), errors, "suspicious"),
            observation_policy=_as_str(
                d.get("observation_policy"), errors, "observation_policy",
                allow_none=True,
            ),
            n_observations=_as_count(
                d.get("n_observations"), errors, "n_observations"),
            n_accepted=_as_count(d.get("n_accepted"), errors, "n_accepted"),
            n_excluded=_as_count(d.get("n_excluded"), errors, "n_excluded"),
            excluded=_as_exclusions(d.get("excluded", []), errors),
            parse_errors=errors,
        )


def _as_exclusions(value: Any, errors: list[str]) -> list[dict]:
    """Read an ``excluded`` list, collecting malformed items as errors."""
    if not isinstance(value, list):
        errors.append(f"excluded: expected a list, got {type(value).__name__}")
        return []
    out: list[dict] = []
    for i, item in enumerate(value):
        if not isinstance(item, dict):
            errors.append(f"excluded[{i}]: expected an object")
            continue
        for key in ("line", "sentence", "slot"):
            _as_count(item.get(key), errors, f"excluded[{i}].{key}", required=True)
        for key in ("raw", "gold", "reason"):
            _as_str(item.get(key), errors, f"excluded[{i}].{key}")
        out.append(dict(item))
    return out


@dataclass
class BaseRecord:
    """
    The dictionary an incremental build started from.

    ``provenance`` is the base's own record, nested in full so that the whole
    ancestry travels with the artifact. ``None`` means the base could not
    account for itself — which the verifier treats as an unproven ancestor, not
    as a clean one.
    """

    lang: str = ""
    entry_count: int = 0
    provenance: Optional["BuildProvenance"] = None
    #: Fields of *this* record that could not be read. The nested
    #: ``provenance``'s own parse errors are reported at its own generation.
    parse_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "lang": self.lang,
            "entry_count": self.entry_count,
            "provenance": (
                self.provenance.to_dict() if self.provenance is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BaseRecord":
        # Records written before provenance chaining carried only a
        # ``verified`` boolean. A claim is not a record: such a base is read
        # as having no provenance of its own.
        errors: list[str] = []
        prov = d.get("provenance")
        return cls(
            lang=_as_str(d.get("lang", ""), errors, "base.lang"),
            # A corrupt entry_count must not become a silent 0: that is the
            # value that makes the ancestor look as though it added nothing.
            # Required: a base record that cannot say how many entries it
            # held cannot be checked against what its descendants added.
            entry_count=_as_count(
                d.get("entry_count"), errors, "base.entry_count", required=True,
            ),
            provenance=(
                BuildProvenance.from_dict(prov) if isinstance(prov, dict) else None
            ),
            parse_errors=errors,
        )


@dataclass
class BuildProvenance:
    """
    Auditable record of how a dictionary was built.

    Answers the questions the audit found unanswerable for the shipped
    artifacts: which files, which splits, under what policy, and how many
    observations were accepted versus skipped — for this build *and* every
    build it was layered on top of.
    """

    builder_version: str = BUILDER_VERSION
    data_policy_version: int = DATA_POLICY_VERSION
    created: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    #: Build policy: requested splits, one-column handling, masked-file policy,
    #: conflict strategy, and the sources that took part.
    policy: dict[str, Any] = field(default_factory=dict)
    #: Source-file records for *this* build only, in read order.
    files: list[SourceFileRecord] = field(default_factory=list)
    #: Aggregate counters (tokens read/accepted/skipped, empty labels kept…).
    stats: dict[str, Any] = field(default_factory=dict)
    #: The dictionary this build merged into, if any.
    base: Optional[BaseRecord] = None
    #: Fields that could not be read when this record was deserialized,
    #: including those of every nested file and base record. Non-empty means
    #: the stored provenance is corrupt. Never serialized: it describes a
    #: failed *read*, not the build.
    parse_errors: list[str] = field(default_factory=list)

    # -- chain ---------------------------------------------------------------

    def chain(self) -> list["BuildProvenance"]:
        """This build's provenance followed by each ancestor, newest first."""
        out = [self]
        node = self
        seen = {id(self)}
        while node.base is not None and node.base.provenance is not None:
            node = node.base.provenance
            if id(node) in seen:      # defensive: never loop on malformed input
                break
            seen.add(id(node))
            out.append(node)
        return out

    @property
    def generations(self) -> int:
        """Number of builds in the recorded ancestry, including this one."""
        return len(self.chain())

    def has_unproven_ancestor(self) -> bool:
        """True if any generation was built on a base with no provenance."""
        return any(
            gen.base is not None and gen.base.provenance is None
            for gen in self.chain()
        )

    # -- queries -------------------------------------------------------------

    def all_files(self) -> list[SourceFileRecord]:
        """Source-file records from this build and every recorded ancestor."""
        out: list[SourceFileRecord] = []
        for gen in self.chain():
            out.extend(gen.files)
        return out

    @property
    def accepted_files(self) -> list[SourceFileRecord]:
        """Accepted source files across the whole chain."""
        return [f for f in self.all_files() if f.accepted]

    @property
    def splits_used(self) -> list[str]:
        """Splits that contributed mapping statistics, anywhere in the chain."""
        return sorted({f.split for f in self.accepted_files if f.split})

    def declares_held_out(self) -> bool:
        """
        True when *this* build declared that held-out splits may contribute.

        Only a real ``True`` counts. A truthy stand-in such as the string
        ``"false"`` is not a declaration — it is a malformed record, reported
        as such by :meth:`from_dict` — so it can never turn a leak into a
        sanctioned opt-in.
        """
        for cfg in _policy_sources(self.policy).values():
            if cfg.get(POLICY_INCLUDE_HELD_OUT) is True:
                return True
        return False

    def includes_held_out_data(
        self, held_out: frozenset[str] = EVAL_HELD_OUT_SPLITS,
    ) -> bool:
        """True when any generation actually counted a held-out split."""
        return bool(self.held_out_splits_used(held_out))

    def eval_independent(
        self,
        held_out: frozenset[str] = EVAL_HELD_OUT_SPLITS,
        *,
        n_mapping_entries: Optional[int] = None,
    ) -> bool:
        """
        True when this dictionary can score the benchmark it was built from.

        False as soon as a held-out split contributed anywhere in the chain —
        whether that was declared or accidental. Declaring the trade-off makes
        it legitimate, not invisible.

        Also false when any generation cannot account for itself: independence
        is a claim that needs evidence, and an unproven ancestor may have held
        anything. "Not known to be independent" is reported as not independent.

        The answer is computed by running the verifier at its strictest over
        the whole chain, so this runtime query cannot disagree with what
        ``dict-verify --strict --require-eval-independent`` would say.

        Args:
            held_out: Splits that cost independence.
            n_mapping_entries: The artifact's **actual** entry count. Pass it
                whenever it is known — :meth:`mlnorm.dictionary.NormDict.eval_independent`
                does — so the accounting check runs against the dictionary
                rather than against what the record claims about itself.

        Without an authoritative count this falls back to the recorded
        ``stats["entries"]``, and returns ``False`` when that is absent or
        malformed: the accounting check is part of the verdict, so skipping it
        would answer "independent" on strictly less evidence than the verifier
        uses. A recorded count cannot be checked against reality from here,
        which is why callers holding the dictionary should supply the real one.
        """
        if n_mapping_entries is None:
            recorded = self.stats.get("entries")
            if (
                isinstance(recorded, int)
                and not isinstance(recorded, bool)
                and recorded >= 0
            ):
                n_mapping_entries = recorded
            else:
                return False

        verdict = verify_provenance(
            self,
            held_out=held_out,
            require_provenance=True,
            require_eval_independence=True,
            n_mapping_entries=n_mapping_entries,
        )
        return not verdict.errors

    def entry_sources(self) -> list[str]:
        """Names of mapping-producing sources recorded anywhere in the chain."""
        names: set[str] = set()
        for gen in self.chain():
            for name, cfg in _policy_sources(gen.policy).items():
                if cfg.get("kind") == KIND_ENTRIES:
                    names.add(name)
        return sorted(names)

    def held_out_splits_used(
        self, held_out: frozenset[str] = EVAL_HELD_OUT_SPLITS,
    ) -> list[str]:
        """Held-out splits that contributed data — i.e. evaluation leakage."""
        return sorted(set(self.splits_used) & set(held_out))

    def masked_files_accepted(self) -> list[SourceFileRecord]:
        """Accepted files that carry no usable supervision (must be empty)."""
        return [
            f for f in self.accepted_files
            if f.gold_status == GoldStatus.MASKED.value
        ]

    # -- serialization -------------------------------------------------------

    def to_dict(self) -> dict:
        d: dict[str, Any] = {
            "builder_version": self.builder_version,
            "data_policy_version": self.data_policy_version,
            "created": self.created,
            "policy": self.policy,
            "files": [f.to_dict() for f in self.files],
            "stats": self.stats,
        }
        if self.base is not None:
            d["base"] = self.base.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "BuildProvenance":
        errors: list[str] = []
        base = d.get("base")

        raw_files = d.get("files")
        if not isinstance(raw_files, list):
            if raw_files is not None:
                errors.append(f"files={type(raw_files).__name__}, expected a list")
            raw_files = []
        files: list[SourceFileRecord] = []
        for i, raw in enumerate(raw_files):
            if not isinstance(raw, dict):
                errors.append(f"files[{i}]={raw!r} is not an object")
                continue
            record = SourceFileRecord.from_dict(raw)
            # Nested corruption travels up: a file record nobody checks is a
            # file record that can quietly report zero tokens.
            errors.extend(f"files[{i}].{e}" for e in record.parse_errors)
            files.append(record)

        builder = d.get("builder_version", "")
        if not isinstance(builder, str):
            errors.append(f"builder_version={builder!r} is not a string")
            builder = ""

        policy = d.get("policy") or {}
        if not isinstance(policy, dict):
            errors.append(f"policy={type(policy).__name__}, expected an object")
            policy = {}
        else:
            raw_sources = policy.get("sources")
            if raw_sources is not None and not isinstance(raw_sources, dict):
                errors.append(
                    f"policy.sources={type(raw_sources).__name__}, "
                    f"expected an object"
                )
                raw_sources = {}
            for name, cfg in (raw_sources or {}).items():
                if not isinstance(cfg, dict):
                    errors.append(
                        f"policy.sources.{name}={cfg!r} is not an object"
                    )
                    continue
                # The held-out declaration decides whether counted test data
                # is a sanctioned trade-off or a leak, so a wrong-typed value
                # must be rejected rather than read for truthiness.
                if POLICY_INCLUDE_HELD_OUT not in cfg:
                    continue
                flag = cfg[POLICY_INCLUDE_HELD_OUT]
                if not isinstance(flag, bool):
                    errors.append(
                        f"policy.sources.{name}.{POLICY_INCLUDE_HELD_OUT}="
                        f"{flag!r} is not a boolean"
                    )

        stats = d.get("stats") or {}
        if not isinstance(stats, dict):
            errors.append(f"stats={type(stats).__name__}, expected an object")
            stats = {}
        elif "entries" in stats:
            # A count is only useful as evidence if it is a count.
            _as_count(stats["entries"], errors, "stats.entries")

        base_record = BaseRecord.from_dict(base) if isinstance(base, dict) else None
        if base_record is not None:
            errors.extend(base_record.parse_errors)

        return cls(
            builder_version=builder,
            data_policy_version=_as_count(
                d.get("data_policy_version"), errors, "data_policy_version",
            ),
            created=d.get("created", "") if isinstance(d.get("created", ""), str) else "",
            policy=policy,
            files=files,
            stats=stats,
            base=base_record,
            parse_errors=errors,
        )

    def describe(self) -> str:
        """Multi-line human-readable summary."""
        lines: list[str] = []
        for depth, gen in enumerate(self.chain()):
            label = "build" if depth == 0 else f"base (generation -{depth})"
            indent = "  " * depth
            lines.append(
                f"{indent}{label}: {gen.builder_version} "
                f"(data policy v{gen.data_policy_version}), created {gen.created}"
            )
            lines.append(f"{indent}  policy: {gen.policy}")
            lines.append(
                f"{indent}  files:  "
                f"{sum(1 for f in gen.files if f.accepted)} accepted / "
                f"{len(gen.files)} seen"
            )
            for f in gen.files:
                mark = "+" if f.accepted else "-"
                note = f"  [{f.reason}]" if f.reason else ""
                lines.append(
                    f"{indent}    {mark} {f.path} "
                    f"({f.gold_status}, {f.n_tokens} tokens){note}"
                )
            if gen.base is not None and gen.base.provenance is None:
                lines.append(
                    f"{indent}  base: {gen.base.entry_count} entries, "
                    f"NO PROVENANCE"
                )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Artifact verification
# ---------------------------------------------------------------------------

@dataclass
class ArtifactIssue:
    """A single problem found while verifying a dictionary artifact."""

    code: str
    severity: str          # "error" | "warning"
    message: str

    def __str__(self) -> str:
        return f"[{self.severity}] {self.code}: {self.message}"


@dataclass
class ArtifactVerdict:
    """Outcome of :func:`verify_provenance`."""

    issues: list[ArtifactIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when nothing at all was flagged."""
        return not self.issues

    @property
    def errors(self) -> list[ArtifactIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def fatal(self) -> list[ArtifactIssue]:
        """Issues that make the artifact unusable in any mode."""
        return [i for i in self.issues if i.code in ALWAYS_FATAL_CODES]

    def raise_if_fatal(self, path: str = "") -> None:
        """
        Raise if the artifact cannot be interpreted at all.

        Unlike :meth:`raise_if_errors`, this fires regardless of the caller's
        strictness: a record written under rules this code does not implement,
        or one that does not parse, cannot be reasoned about at any level of
        leniency.
        """
        if self.fatal:
            where = f" '{path}'" if path else ""
            detail = "\n  ".join(str(i) for i in self.fatal)
            raise ContaminatedArtifactError(
                f"Dictionary artifact{where} cannot be used:\n  {detail}"
            )

    @property
    def warnings(self) -> list[ArtifactIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    def raise_if_errors(self, path: str = "") -> None:
        """Raise :class:`ContaminatedArtifactError` if any error was found."""
        if self.errors:
            where = f" '{path}'" if path else ""
            detail = "\n  ".join(str(i) for i in self.errors)
            raise ContaminatedArtifactError(
                f"Dictionary artifact{where} failed provenance verification:\n"
                f"  {detail}\n"
                f"Rebuild it with 'mlnorm dict-build' (train/dev splits only)."
            )

    def describe(self) -> str:
        if self.ok:
            return "provenance OK"
        return "\n".join(str(i) for i in self.issues)


class ContaminatedArtifactError(ValueError):
    """Raised when an artifact is known or declared to be contaminated."""


def _sev(require_provenance: bool, require_eval_independence: bool = False) -> str:
    """
    Severity for issues that mean 'cannot be shown to be clean'.

    Requiring evidence of independence implies requiring evidence at all: a
    dictionary whose origin is unknown cannot be shown to be free of held-out
    data, so it must not pass an independence check by staying silent.
    """
    return "error" if (require_provenance or require_eval_independence) else "warning"


def _check_schema(
    prov: BuildProvenance,
    *,
    label: str,
    require_provenance: bool,
    require_eval_independence: bool = False,
) -> list[ArtifactIssue]:
    """
    Validate that a provenance record is substantive.

    An object that exists but states nothing is evidence of nothing, so these
    are graded like a missing record rather than like a clean one.
    """
    issues: list[ArtifactIssue] = []
    sev = _sev(require_provenance, require_eval_independence)

    if not prov.builder_version.startswith(BUILDER_PREFIX):
        issues.append(ArtifactIssue(
            code="unrecognized_builder",
            severity=sev,
            message=(
                f"{label}builder_version="
                f"{prov.builder_version or '(absent)'!r} is not a known mlnorm "
                f"dictionary builder, so its data policy is unknown"
            ),
        ))

    if prov.data_policy_version < MIN_DATA_POLICY_VERSION:
        issues.append(ArtifactIssue(
            code="unstated_data_policy",
            severity=sev,
            message=(
                f"{label}no data-policy version recorded "
                f"(got {prov.data_policy_version}); the gold/split rules this "
                f"artifact was built under are unknown"
            ),
        ))
    elif prov.data_policy_version > DATA_POLICY_VERSION:
        issues.append(ArtifactIssue(
            code="unsupported_data_policy",
            severity="error",
            message=(
                f"{label}data policy v{prov.data_policy_version} is newer than "
                f"this build of mlnorm understands (max v{DATA_POLICY_VERSION}); "
                f"upgrade rather than assuming the artifact is compatible"
            ),
        ))

    if not prov.policy:
        issues.append(ArtifactIssue(
            code="missing_policy",
            severity=sev,
            message=f"{label}no build policy recorded (splits, sources, masked-file handling)",
        ))

    return issues


def _check_files(
    prov: BuildProvenance,
    *,
    label: str,
    held_out: frozenset[str],
    require_eval_independence: bool = False,
) -> list[ArtifactIssue]:
    """Validate this generation's own file records."""
    issues: list[ArtifactIssue] = []

    accepted = [f for f in prov.files if f.accepted]

    leaked = sorted({f.split for f in accepted if f.split} & set(held_out))
    if leaked:
        if prov.declares_held_out():
            # A deliberate coverage build. Legitimate, but it costs evaluation
            # independence on this benchmark, so it is always reported — and
            # it is an error for a caller that needs an independent dictionary.
            issues.append(ArtifactIssue(
                code="held_out_split_declared",
                severity="error" if require_eval_independence else "warning",
                message=(
                    f"{label}held-out split(s) {', '.join(leaked)} contributed "
                    f"by explicit request (include_held_out); this dictionary "
                    f"must not be used to evaluate on that benchmark"
                ),
            ))
        else:
            issues.append(ArtifactIssue(
                code="held_out_split_used",
                severity="error",
                message=(
                    f"{label}mapping statistics include held-out split(s) "
                    f"{', '.join(leaked)} without declaring it; evaluation on "
                    f"that benchmark is not independent. If this was "
                    f"intended, rebuild with include_held_out so the "
                    f"trade-off is recorded"
                ),
            ))

    masked = [
        f for f in accepted if f.gold_status == GoldStatus.MASKED.value
    ]
    if masked:
        issues.append(ArtifactIssue(
            code="masked_source_accepted",
            severity="error",
            message=(
                f"{label}{len(masked)} source file(s) without usable gold labels "
                f"were accepted: {', '.join(f.path for f in masked)}"
            ),
        ))

    # A record claiming to be gold while reporting no gold token contradicts
    # itself; trusting the label over the counts is how masked data got in.
    inconsistent = [
        f for f in accepted
        if f.n_tokens > 0 and f.n_gold == 0
        and f.gold_status != GoldStatus.MASKED.value
    ]
    if inconsistent:
        issues.append(ArtifactIssue(
            code="inconsistent_file_record",
            severity="error",
            message=(
                f"{label}{len(inconsistent)} accepted file(s) report tokens but "
                f"zero gold labels: {', '.join(f.path for f in inconsistent)}"
            ),
        ))

    unchecksummed = [f for f in accepted if not f.checksum]
    if unchecksummed:
        issues.append(ArtifactIssue(
            code="missing_checksum",
            severity="warning",
            message=(
                f"{label}{len(unchecksummed)} accepted file(s) have no checksum, "
                f"so the inputs cannot be pinned"
            ),
        ))

    suspicious = [f for f in accepted if f.suspicious]
    if suspicious:
        issues.append(ArtifactIssue(
            code="suspicious_source",
            severity="warning",
            message=(
                f"{label}{len(suspicious)} accepted file(s) have an unusually high "
                f"share of empty or absent labels: "
                f"{', '.join(f.path for f in suspicious)}"
            ),
        ))

    issues.extend(_check_observation_accounting(accepted, label=label))
    return issues


def _check_observation_accounting(
    accepted: list[SourceFileRecord], *, label: str,
) -> list[ArtifactIssue]:
    """
    Check that a file's observation policy accounts for every observation.

    A record claiming a policy must add up: observations read = kept +
    withheld; observations read = the file's labelled lines as scanned; one
    exclusion entry per withheld observation. Under ``context_free_v1`` every
    empty observation must be among the withheld ones — that is the property
    that stops this file from contributing a deletion rule, so it is checked
    against the counts rather than taken on the record's word.
    """
    # Local import: dict_sources imports this module.
    from mlnorm.dict_sources.observation_policy import (
        EMPTY_REASONS, EXCLUSION_REASONS, OBSERVATION_POLICIES,
        POLICY_CONTEXT_FREE,
    )

    problems: list[str] = []
    for f in accepted:
        policy = f.observation_policy
        if policy is None:
            continue
        where = f.path or "<unnamed file>"
        if policy not in OBSERVATION_POLICIES:
            problems.append(f"{where}: unknown observation policy {policy!r}")
            continue
        if f.n_accepted + f.n_excluded != f.n_observations:
            problems.append(
                f"{where}: {f.n_accepted} kept + {f.n_excluded} withheld "
                f"!= {f.n_observations} observations read")
        if f.n_observations != f.n_gold + f.n_empty_target:
            problems.append(
                f"{where}: {f.n_observations} observations read, but the file "
                f"scan found {f.n_gold + f.n_empty_target} labelled lines")
        if len(f.excluded) != f.n_excluded:
            problems.append(
                f"{where}: {f.n_excluded} withheld but {len(f.excluded)} "
                f"exclusion entries recorded")
        unknown = sorted({str(x.get("reason")) for x in f.excluded
                          if x.get("reason") not in EXCLUSION_REASONS})
        if unknown:
            problems.append(f"{where}: unknown exclusion reason(s) {unknown}")
        if policy == POLICY_CONTEXT_FREE:
            withheld_empty = sum(
                1 for x in f.excluded if x.get("reason") in EMPTY_REASONS)
            if withheld_empty != f.n_empty_target:
                problems.append(
                    f"{where}: {f.n_empty_target} empty observations but "
                    f"{withheld_empty} withheld; under {POLICY_CONTEXT_FREE} "
                    f"none may reach the lookup statistics")
    if not problems:
        return []
    return [ArtifactIssue(
        code="inconsistent_observation_accounting",
        severity="error",
        message=f"{label}observation policy does not account for its data: "
                + "; ".join(problems),
    )]


#: Returned by :func:`chain_observation_policy` when generations or sources
#: disagree, so no single policy describes the artifact's mappings.
MIXED_OBSERVATION_POLICY = "mixed"


def chain_observation_policy(provenance: Optional[BuildProvenance]) -> Optional[str]:
    """
    The observation policy behind *every* mapping-producing source in the chain.

    Walks every generation, because an incremental build keeps its base's
    observations: a clean top layer does not make inherited rules context-free.
    A source that records no policy predates policies and read every labelled
    line independently, so it counts as ``independent``.

    Returns:
        The single policy name; :data:`MIXED_OBSERVATION_POLICY` when sources or
        generations differ; ``None`` when there is no provenance or no
        generation recorded a mapping-producing source.
    """
    if provenance is None:
        return None
    found: set[str] = set()
    for gen in provenance.chain():
        for cfg in _policy_sources(gen.policy).values():
            if cfg.get("kind") != KIND_ENTRIES:
                continue
            value = cfg.get("observation_policy", "independent")
            found.add(value if isinstance(value, str) else repr(value))
    if not found:
        return None
    if len(found) == 1:
        return next(iter(found))
    return MIXED_OBSERVATION_POLICY


def _own_accounting(prov: BuildProvenance) -> bool:
    """
    True when *this* build records something that could have produced mappings.

    Deliberately local: a source added by a descendant explains that
    descendant's own entries, never the ones it inherited.
    """
    if any(f.accepted for f in prov.files):
        return True
    for cfg in _policy_sources(prov.policy).values():
        if cfg.get("kind") == KIND_ENTRIES:
            return True
    return False


def _generation_entry_counts(
    chain: list[BuildProvenance], n_mapping_entries: Optional[int],
) -> list[Optional[int]]:
    """
    How many mapping entries each generation's artifact held.

    The newest generation's count comes from the caller (it can read the
    dictionary). Every older generation's count comes from the child's
    ``BaseRecord.entry_count`` — the child recorded how big its base was, so
    an ancestor cannot understate its own contents.
    """
    counts: list[Optional[int]] = [n_mapping_entries]
    for parent in chain[:-1]:
        counts.append(parent.base.entry_count if parent.base is not None else None)
    return counts


def verify_provenance(
    provenance: Optional[BuildProvenance],
    *,
    held_out: frozenset[str] = EVAL_HELD_OUT_SPLITS,
    require_provenance: bool = False,
    require_eval_independence: bool = False,
    n_mapping_entries: Optional[int] = None,
) -> ArtifactVerdict:
    """
    Check a dictionary's build provenance against the gold/split policy.

    Verification walks the whole ancestry: an incremental build inherits every
    observation in its base, so it inherits the base's problems too. Each
    generation is re-checked here rather than trusting any ``verified`` flag
    stored at build time.

    An artifact with **no** provenance is not assumed clean: it is exactly the
    state the contaminated releases were in. The same applies to a record that
    exists but states nothing. Whether that is an error or a warning is the
    caller's policy decision (*require_provenance*).

    Args:
        provenance: The artifact's recorded build provenance, if any.
        held_out: Splits that must not contribute mapping statistics.
        require_provenance: Treat "cannot be shown to be clean" as an error.
        require_eval_independence: Treat a *declared* held-out contribution as
            an error too. Use it when the dictionary will score the benchmark
            it was built from. An undeclared one is an error either way.
        n_mapping_entries: Number of mapping entries in the artifact. When
            given, each generation must account for the entries it added —
            its own count minus what its base already held.

    Returns:
        An :class:`ArtifactVerdict` listing every issue found.
    """
    verdict = ArtifactVerdict()
    sev = _sev(require_provenance, require_eval_independence)

    if provenance is None:
        verdict.issues.append(ArtifactIssue(
            code="missing_provenance",
            severity=sev,
            message=(
                "no build provenance recorded — the source files and splits "
                "behind this dictionary are unknown, so it cannot be shown to "
                "be free of held-out data"
            ),
        ))
        return verdict

    chain = provenance.chain()
    counts = _generation_entry_counts(chain, n_mapping_entries)

    for depth, gen in enumerate(chain):
        label = "" if depth == 0 else f"inherited from base (generation -{depth}): "

        if gen.parse_errors:
            verdict.issues.append(ArtifactIssue(
                code="malformed_provenance",
                severity="error",
                message=(
                    f"{label}the stored record could not be read: "
                    f"{'; '.join(gen.parse_errors)}"
                ),
            ))

        verdict.issues.extend(
            _check_schema(
                gen, label=label, require_provenance=require_provenance,
                require_eval_independence=require_eval_independence,
            )
        )
        verdict.issues.extend(
            _check_files(
                gen, label=label, held_out=held_out,
                require_eval_independence=require_eval_independence,
            )
        )

        # Each generation must account for the mappings *it* introduced. Its
        # base's entry count is subtracted first, so a clean source added by a
        # descendant can never explain entries inherited from an ancestor.
        entries_here = counts[depth]
        inherited = gen.base.entry_count if gen.base is not None else 0
        if entries_here is not None and entries_here > inherited:
            if not _own_accounting(gen):
                added = entries_here - inherited
                noun = (
                    "1 mapping entry was" if added == 1
                    else f"{added} mapping entries were"
                )
                verdict.issues.append(ArtifactIssue(
                    code="unaccounted_mappings",
                    severity=sev,
                    message=(
                        f"{label}{noun} introduced by this build, but it "
                        f"records no contributing source; their origin is "
                        f"undocumented"
                    ),
                ))

        # A base that could not account for itself taints every descendant:
        # merging adds observations and can never remove them.
        if gen.base is not None and gen.base.provenance is None:
            verdict.issues.append(ArtifactIssue(
                code="unverified_base",
                severity=sev,
                message=(
                    f"{label}built on a base dictionary "
                    f"({gen.base.entry_count} entries) with no build provenance; "
                    f"an incremental build cannot remove observations already "
                    f"present in the base, so this artifact inherits whatever "
                    f"the base contained"
                ),
            ))

    return verdict
