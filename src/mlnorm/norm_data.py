"""
Gold-aware ``.norm`` data layer — the single parser/validator for
MultiLexNorm-style two-column files.

Why this module exists
----------------------
``.norm`` files encode three *different* situations in a way that a naive
``line.split("\\t")`` collapses into one:

===========================  ====================================================
Line                         Meaning
===========================  ====================================================
``raw<TAB>norm``             A supervised observation: ``raw`` normalizes to ``norm``.
``raw<TAB>``                 An **empty target**. Either a legitimate merge-tail /
                             deletion label, or a *masked* (withheld) gold label.
``raw``                      No target column at all. Genuinely **unlabelled** —
                             unless the caller declares the file to be in an
                             identity format.
===========================  ====================================================

The historical parsers mapped ``raw<TAB>`` to ``""`` and bare ``raw`` to
``raw``, so unlabelled data entered the mapping statistics as if it were
supervision. On the MultiLexNorm++ ``id``/``vi``/``th``/``ja``/``ko`` test
splits — where *every* target is withheld — that turned whole vocabularies
into deletion rules.

The fix is to keep "no label" and "empty label" distinct all the way from
the file to the counter:

* ``norm=None``  → no usable label; never counted as an observation.
* ``norm=""``    → an empty label that a human annotator actually wrote;
                   preserved, because merge-tails and deletions need it.

Both :class:`~mlnorm.dict_sources.multilexnorm.MultiLexNormSource` and the
legacy :func:`~mlnorm.backends.mfr_table.build_mfr_table` read through this
module, so the two build paths cannot drift apart again.

A note on what can and cannot be proven
---------------------------------------
Scanning the whole file removes one class of error and only that class.
Sampling the first N lines produced wrong answers about the *file*; a full
scan fixes those. It does **not** establish that any particular empty target
is a genuine annotation.

What is decidable from the bytes alone:

* whether a target column is present (``raw⇥…``) or absent (``raw``);
* whether the file contains any usable supervision at all.

What is not:

* whether a given ``raw⇥`` was written by an annotator as a merge-tail or
  deletion, or blanked by the benchmark organisers.

So a file that mixes genuine annotations with withheld labels is still
accepted — it has gold, and there is no signal in the format that separates
the two kinds of empty target. :attr:`NormFileReport.suspicious` flags files
whose label distribution looks like that case, but it is a heuristic offered
for reporting, never a proof and never a reason to silently drop data.

Closing that gap needs information the ``.norm`` format does not carry:
per-file or per-line metadata declaring gold-annotation status. Banning empty
targets outright is not the alternative — it would discard the legitimate
merge and deletion labels that ``ja`` and ``vi`` carry in their train and dev
splits.

Accordingly, :attr:`NormFileReport.gold_status` — the decidable part — is the
only thing used to accept or reject a file.
"""

from __future__ import annotations

import enum
import hashlib
import logging
import os
from dataclasses import dataclass, field
from typing import Iterator, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Versioning
# ---------------------------------------------------------------------------

#: Version of the *data policy* implemented here (which observations are
#: counted, how masked files are handled). Deliberately distinct from
#: ``NormDict``'s on-disk schema version: a file can use schema v2 and still
#: have been produced by an unsafe builder.
DATA_POLICY_VERSION = 1

#: Ratio of empty targets above which a file is flagged as *possibly* masked.
SUSPICIOUS_EMPTY_RATIO = 0.5


# ---------------------------------------------------------------------------
# Policies and statuses
# ---------------------------------------------------------------------------

class OneColumnPolicy(str, enum.Enum):
    """How to interpret a line that has no tab at all.

    ``MISSING`` (default)
        The label is absent, so the line carries no supervision. This is the
        safe reading: a one-column file is not evidence that every token
        normalizes to itself.
    ``IDENTITY``
        The caller declares the file to be in a one-column identity format,
        so ``raw`` is its own label. Must be requested explicitly.
    ``ERROR``
        One-column lines are a format violation; raise.
    """

    MISSING = "missing"
    IDENTITY = "identity"
    ERROR = "error"


class GoldStatus(str, enum.Enum):
    """Whether a file carries usable supervision."""

    #: Contains at least one non-empty target: usable for supervised build.
    GOLD = "gold"
    #: Contains tokens, but not one usable label. Never build mappings from it.
    MASKED = "masked"
    #: No token lines at all.
    EMPTY = "empty"


class MaskedDataError(ValueError):
    """Raised when a build is asked to learn mappings from unlabelled data."""


class NormFormatError(ValueError):
    """Raised when a ``.norm`` file violates the declared format."""


# ---------------------------------------------------------------------------
# Line-level model
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NormLine:
    """One token line of a ``.norm`` file.

    Attributes:
        raw: Surface form (first column).
        norm: The label, or ``None`` when the file carries no label for this
            token. ``""`` means an empty label that is actually present.
        lineno: 1-based line number, for error messages.
        n_columns: Number of tab-separated columns on the line.
    """

    raw: str
    norm: Optional[str]
    lineno: int
    n_columns: int

    @property
    def is_labelled(self) -> bool:
        """True when this line carries a usable label (possibly empty)."""
        return self.norm is not None


# ---------------------------------------------------------------------------
# File-level report
# ---------------------------------------------------------------------------

@dataclass
class NormFileReport:
    """Result of a full-file scan of a ``.norm`` file.

    Every count comes from reading the file end to end — there is no
    sampling, so ``gold_status`` cannot be fooled by the first N lines.
    """

    path: str
    n_tokens: int = 0
    n_sentences: int = 0
    #: Labelled with a non-empty target.
    n_gold: int = 0
    #: Labelled with an explicitly empty target (merge-tail / deletion / masked).
    n_empty_target: int = 0
    #: No target column at all, under ``OneColumnPolicy.MISSING``.
    n_missing_column: int = 0
    #: Lines with more than two columns (kept, extra columns ignored).
    n_extra_columns: int = 0
    gold_status: GoldStatus = GoldStatus.EMPTY
    one_column_policy: OneColumnPolicy = OneColumnPolicy.MISSING
    checksum: str = ""
    #: Heuristic: the file has gold, but an unusually large share of empty or
    #: absent labels — the shape a partially-masked file would have. Reported,
    #: never acted on automatically, and never a proof of masking.
    suspicious: bool = False

    @property
    def n_labelled(self) -> int:
        """Observations that carry a usable label."""
        return self.n_gold + self.n_empty_target

    @property
    def n_unlabelled(self) -> int:
        """Observations skipped for want of a label."""
        return self.n_missing_column

    @property
    def empty_target_ratio(self) -> float:
        """Share of token lines whose target is empty."""
        if self.n_tokens == 0:
            return 0.0
        return self.n_empty_target / self.n_tokens

    @property
    def has_gold(self) -> bool:
        """True when the file may be used for a supervised build."""
        return self.gold_status is GoldStatus.GOLD

    @property
    def split(self) -> Optional[str]:
        """Split name inferred from the filename stem (``train.norm`` → ``train``)."""
        return split_from_path(self.path)

    def describe(self) -> str:
        """One-line human-readable summary."""
        return (
            f"{self.path}: {self.gold_status.value} — {self.n_tokens} tokens, "
            f"{self.n_gold} gold, {self.n_empty_target} empty target, "
            f"{self.n_missing_column} unlabelled"
        )

    def to_dict(self) -> dict:
        """Serializable form, for embedding in build provenance."""
        return {
            "path": self.path,
            "checksum": self.checksum,
            "split": self.split,
            "gold_status": self.gold_status.value,
            "one_column_policy": self.one_column_policy.value,
            "n_tokens": self.n_tokens,
            "n_sentences": self.n_sentences,
            "n_gold": self.n_gold,
            "n_empty_target": self.n_empty_target,
            "n_missing_column": self.n_missing_column,
            "n_extra_columns": self.n_extra_columns,
            "suspicious": self.suspicious,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def split_from_path(path: str) -> Optional[str]:
    """Infer the split name from a ``.norm`` path (``…/en/train.norm`` → ``train``)."""
    base = os.path.basename(path)
    if not base.endswith(".norm"):
        return None
    return base[: -len(".norm")] or None


def file_checksum(path: str, *, algorithm: str = "sha256") -> str:
    """Return ``"<algorithm>:<hexdigest>"`` for *path*."""
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return f"{algorithm}:{h.hexdigest()}"


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def iter_norm_lines(
    path: str,
    *,
    one_column: OneColumnPolicy = OneColumnPolicy.MISSING,
) -> Iterator[NormLine]:
    """
    Parse a ``.norm`` file into :class:`NormLine` objects.

    Blank lines are sentence boundaries and are not yielded. Unlike the
    historical parsers, a line without a target column yields ``norm=None``
    rather than silently inventing an identity label.

    Args:
        path: Path to the ``.norm`` file.
        one_column: How to read lines that have no tab.

    Raises:
        NormFormatError: If *one_column* is ``ERROR`` and such a line occurs.
    """
    one_column = OneColumnPolicy(one_column)
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.rstrip("\n")
            if not line.strip():
                continue  # sentence boundary
            parts = line.split("\t")
            raw = parts[0]
            if len(parts) > 1:
                norm: Optional[str] = parts[1]
            elif one_column is OneColumnPolicy.IDENTITY:
                norm = raw
            elif one_column is OneColumnPolicy.ERROR:
                raise NormFormatError(
                    f"{path}:{lineno}: line has no target column "
                    f"(raw={raw!r}). Pass one_column='identity' if this file "
                    f"is a declared identity list, or fix the file."
                )
            else:
                norm = None
            yield NormLine(raw=raw, norm=norm, lineno=lineno, n_columns=len(parts))


def scan_norm_file(
    path: str,
    *,
    one_column: OneColumnPolicy = OneColumnPolicy.MISSING,
    checksum: bool = True,
) -> NormFileReport:
    """
    Read *path* end to end and report its label statistics.

    The whole file is scanned, so ``gold_status`` is a statement about the
    entire file rather than a sampled prefix. It answers only "is there any
    usable supervision here?" — not whether each individual empty target is a
    real annotation, which the format cannot express. See the module
    docstring.

    Args:
        path: Path to the ``.norm`` file.
        one_column: How to read lines that have no tab.
        checksum: Compute a SHA-256 checksum for provenance (adds one pass).
    """
    one_column = OneColumnPolicy(one_column)
    report = NormFileReport(path=path, one_column_policy=one_column)

    in_sentence = False
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.rstrip("\n")
            if not line.strip():
                if in_sentence:
                    report.n_sentences += 1
                    in_sentence = False
                continue
            in_sentence = True
            report.n_tokens += 1
            parts = line.split("\t")
            if len(parts) > 2:
                report.n_extra_columns += 1
            if len(parts) > 1:
                if parts[1] == "":
                    report.n_empty_target += 1
                else:
                    report.n_gold += 1
            elif one_column is OneColumnPolicy.IDENTITY:
                report.n_gold += 1
            elif one_column is OneColumnPolicy.ERROR:
                raise NormFormatError(
                    f"{path}:{lineno}: line has no target column "
                    f"(raw={parts[0]!r})."
                )
            else:
                report.n_missing_column += 1
    if in_sentence:
        report.n_sentences += 1

    if report.n_tokens == 0:
        report.gold_status = GoldStatus.EMPTY
    elif report.n_gold == 0:
        # Every token is either unlabelled or has an empty target: there is
        # no supervision to learn from, whatever the reason.
        report.gold_status = GoldStatus.MASKED
    else:
        report.gold_status = GoldStatus.GOLD
        report.suspicious = (
            report.empty_target_ratio >= SUSPICIOUS_EMPTY_RATIO
            or report.n_missing_column > 0
        )

    if checksum:
        report.checksum = file_checksum(path)
    return report


def require_gold_file(
    path: str,
    *,
    one_column: OneColumnPolicy = OneColumnPolicy.MISSING,
    allow_empty: bool = True,
) -> NormFileReport:
    """
    Scan *path* and raise unless it can be used for a supervised build.

    Args:
        path: Path to the ``.norm`` file.
        one_column: How to read lines that have no tab.
        allow_empty: Permit a file with no token lines (returns an ``EMPTY``
            report). A truly empty file yields an empty table rather than a
            wrong one, so it is harmless.

    Raises:
        MaskedDataError: If the file has tokens but no usable label.
    """
    report = scan_norm_file(path, one_column=one_column)
    if report.gold_status is GoldStatus.MASKED:
        raise MaskedDataError(
            f"'{path}' has {report.n_tokens} tokens but no usable gold label "
            f"({report.n_empty_target} empty targets, "
            f"{report.n_missing_column} without a target column). "
            f"Building a mapping table from it would turn every token into a "
            f"deletion rule. This is the expected shape of a MultiLexNorm "
            f"test split with withheld labels — use the train/dev splits "
            f"instead."
        )
    if report.gold_status is GoldStatus.EMPTY and not allow_empty:
        raise MaskedDataError(f"'{path}' contains no token lines.")
    return report


def iter_norm_sentences(
    path: str,
    *,
    one_column: OneColumnPolicy = OneColumnPolicy.MISSING,
) -> Iterator[list[NormLine]]:
    """
    Parse a ``.norm`` file into sentences of :class:`NormLine` objects.

    A sentence is a maximal run of non-blank lines; blank lines separate
    sentences and are not yielded. Every line keeps its ``lineno``, and the
    ``None``-versus-``""`` label distinction is exactly that of
    :func:`iter_norm_lines` — this only adds the boundaries that a flat
    iterator discards.

    Needed wherever the meaning of an observation depends on its neighbours:
    in the two-column format a merge is written as the merged form in one slot
    and ``""`` in the next, so the two halves are only interpretable together.

    Args:
        path: Path to the ``.norm`` file.
        one_column: How to read lines that have no tab.
    """
    sentence: list[NormLine] = []
    previous: Optional[int] = None
    for line in iter_norm_lines(path, one_column=one_column):
        # iter_norm_lines skips exactly the blank lines, so a gap in the line
        # numbers is a sentence boundary.
        if previous is not None and line.lineno != previous + 1:
            yield sentence
            sentence = []
        sentence.append(line)
        previous = line.lineno
    if sentence:
        yield sentence


def iter_gold_pairs(
    path: str,
    *,
    one_column: OneColumnPolicy = OneColumnPolicy.MISSING,
    report: Optional[NormFileReport] = None,
) -> Iterator[tuple[str, str]]:
    """
    Yield ``(raw, norm)`` pairs for labelled observations only.

    Unlabelled lines are skipped. Empty *labels* (``raw<TAB>``) are yielded
    as ``(raw, "")`` because merge-tails and deletions depend on them.

    This does **not** itself check whether the file is masked; callers that
    build mapping statistics should validate first via
    :func:`require_gold_file`.

    Args:
        path: Path to the ``.norm`` file.
        one_column: How to read lines that have no tab.
        report: Optional report to reuse; only used to skip re-deriving the
            policy, never to skip reading the file.
    """
    del report  # accepted for call-site symmetry; parsing always reads the file
    for line in iter_norm_lines(path, one_column=one_column):
        if line.norm is None:
            continue
        yield line.raw, line.norm
