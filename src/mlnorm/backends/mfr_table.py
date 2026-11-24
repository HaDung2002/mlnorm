"""
MFR table building, serialization, and loading.

Offline tooling for constructing Most-Frequent-Replacement lookup tables
from ``.norm`` training files. Split out from the runtime ``MfrBackend``
so that the backend module contains only inference logic.

Table formats (JSON)
--------------------
*Flat* (legacy, still written when there is no provenance to record)::

    { "raw_token": ["best_norm", count_best, count_total], ... }

*Wrapped* (written whenever provenance is recorded)::

    {
      "_format": "mlnorm-mfr-table/2",
      "_meta":   { ...build provenance... },
      "table":   { "raw_token": ["best_norm", count_best, count_total], ... }
    }

Metadata lives outside the token map, so no token can collide with a metadata
key — a table containing a token literally named ``_meta`` round-trips with its
provenance intact. The two layouts are told apart by ``_format`` holding a
*string*; in a flat table every value is an array, so the discriminator is
unambiguous in both directions.
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from typing import Iterator, Optional, Union

from mlnorm.norm_data import (
    MaskedDataError,
    OneColumnPolicy,
    iter_gold_pairs,
    iter_norm_lines,
    require_gold_file,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# MFR table type: raw_token → (best_norm, count_best, count_total)
# ---------------------------------------------------------------------------

MfrTable = dict[str, tuple[str, int, int]]


# ---------------------------------------------------------------------------
# .norm file iteration
# ---------------------------------------------------------------------------

def iter_norm_pairs(
    path: str,
    *,
    one_column: str = OneColumnPolicy.IDENTITY.value,
) -> Iterator[tuple[str, str]]:
    """
    Iterate over (raw, norm) pairs from a ``.norm`` file.

    .. deprecated::
        This is the permissive legacy reader. It cannot tell a withheld gold
        label from an annotated empty target, so it must not be used to build
        mapping statistics — use :func:`mlnorm.norm_data.iter_gold_pairs`
        together with :func:`mlnorm.norm_data.require_gold_file` instead.
        Kept for callers that need the raw file contents.

    The ``.norm`` format is tab-separated ``raw\\tnorm`` lines with blank-line
    sentence boundaries. The normalized column may be empty (``""``),
    representing a merge tail or a deletion.

    Args:
        path: Path to the ``.norm`` file.
        one_column: How to read lines with no target column. Defaults to
            ``"identity"`` for backward compatibility, which is *not* a safe
            assumption for unlabelled data.

    Yields:
        ``(raw_token, norm_token)`` tuples. Lines with no target column yield
        ``(raw, raw)`` under the default policy.
    """
    for line in iter_norm_lines(path, one_column=one_column):
        if line.norm is None:
            continue
        yield line.raw, line.norm


# ---------------------------------------------------------------------------
# Table building (offline, per language)
# ---------------------------------------------------------------------------

def build_mfr_table(
    train_norm_path: Union[str, list[str]],
    *,
    one_column: str = OneColumnPolicy.MISSING.value,
    allow_masked: bool = False,
) -> MfrTable:
    """
    Build an MFR table from one or more annotated ``.norm`` files.

    For each source token, collects the distribution over normalized forms
    and stores the argmax with its relative frequency.

    The table naturally encodes:
      - Substitutions: ``u → you``
      - Splits: ``gonna → "going to"``
      - Merges: head token → merged form; tail tokens → ``""``
      - Deletions: token → ``""``
      - Identity/copy: ``hello → hello``

    Every input file is scanned end to end first. A file with tokens but no
    usable gold label is rejected: counting it would map its entire vocabulary
    to ``""``, i.e. turn ordinary words into deletion rules. The option name
    ``--train`` is not taken as evidence about a file's contents.

    Args:
        train_norm_path: Path, or list of paths, to annotated ``.norm`` files.
        one_column: How to read lines with no target column. Default
            ``"missing"``: such lines carry no supervision and are skipped.
        allow_masked: Skip unlabelled files with a warning instead of raising.
            Never counts their tokens either way.

    Returns:
        A dict mapping raw tokens to ``(best_norm, count_best, count_total)``.

    Raises:
        MaskedDataError: If an input file has tokens but no usable gold label
            (and *allow_masked* is False), or if no input file had any.
    """
    paths = (
        [train_norm_path] if isinstance(train_norm_path, str)
        else list(train_norm_path)
    )

    counts: dict[str, Counter[str]] = defaultdict(Counter)
    n_accepted = 0
    n_tokens = 0

    for path in paths:
        try:
            report = require_gold_file(path, one_column=one_column)
        except MaskedDataError:
            if not allow_masked:
                raise
            logger.warning(
                "build_mfr_table: skipping '%s' — no usable gold label.", path,
            )
            continue

        if report.suspicious:
            logger.warning(
                "build_mfr_table: '%s' has gold labels but %.1f%% of its "
                "targets are empty and %d line(s) have no target column.",
                path, 100.0 * report.empty_target_ratio,
                report.n_missing_column,
            )

        n_accepted += 1
        for raw, norm in iter_gold_pairs(path, one_column=one_column):
            counts[raw][norm] += 1
            n_tokens += 1

    if n_accepted == 0 and paths:
        raise MaskedDataError(
            f"None of the {len(paths)} input file(s) contained usable gold "
            f"labels; refusing to build a table of deletion rules."
        )

    table: MfrTable = {}
    for raw, counter in counts.items():
        best, count_best = counter.most_common(1)[0]
        count_total = sum(counter.values())
        table[raw] = (best, count_best, count_total)

    logger.info(
        "build_mfr_table: %d entries from %d file(s), %d observations",
        len(table), n_accepted, n_tokens,
    )
    return table


def table_stats(table: MfrTable) -> dict[str, Union[int, float]]:
    """
    Summarize a table's mapping distribution.

    Reports the share of entries that map to the empty string, which is the
    signal that unlabelled data was counted as supervision.
    """
    n = len(table)
    n_empty = sum(1 for best, _, _ in table.values() if best == "")
    n_identity = sum(1 for raw, (best, _, _) in table.items() if best == raw)
    n_split = sum(1 for best, _, _ in table.values() if " " in best)
    return {
        "entries": n,
        "empty_target": n_empty,
        "empty_target_ratio": (n_empty / n) if n else 0.0,
        "identity": n_identity,
        "split": n_split,
    }


# ---------------------------------------------------------------------------
# Table I/O
# ---------------------------------------------------------------------------

#: Marker key identifying the wrapped layout, and its current version.
_FORMAT_KEY = "_format"
_FORMAT_ID = "mlnorm-mfr-table/2"
_META_KEY = "_meta"
_TABLE_KEY = "table"


def _is_wrapped(data: dict) -> bool:
    """True when *data* uses the wrapped layout (metadata beside the tokens)."""
    return isinstance(data.get(_FORMAT_KEY), str)


def save_mfr_table(
    table: MfrTable,
    path: str,
    *,
    provenance: Optional[dict] = None,
) -> None:
    """
    Save an MFR table as a JSON file.

    Without *provenance*, writes the flat legacy layout so existing consumers
    keep working. With *provenance*, writes the wrapped layout, which keeps
    metadata in its own section: writing metadata into the same map as the
    tokens would let a token named ``_meta`` silently overwrite it.

    Args:
        table: The table to write.
        path: Destination path.
        provenance: Build provenance to record alongside the table.
    """
    if provenance is None:
        payload: dict = {
            raw: [best, cb, ct] for raw, (best, cb, ct) in table.items()
        }
    else:
        payload = {
            _FORMAT_KEY: _FORMAT_ID,
            _META_KEY: provenance,
            _TABLE_KEY: {
                raw: [best, cb, ct] for raw, (best, cb, ct) in table.items()
            },
        }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    logger.info("MFR table saved to '%s' (%d entries)", path, len(table))


def _read(path: str) -> tuple[dict, Optional[dict]]:
    """Return ``(token_map, provenance)`` for either layout."""
    with open(path, "rb") as f:
        return _parse(f.read())


def _parse(raw: bytes) -> tuple[dict, Optional[dict]]:
    """``(token_map, provenance)`` from the bytes of a table file, either layout."""
    data = json.loads(raw.decode("utf-8"))

    if _is_wrapped(data):
        meta = data.get(_META_KEY)
        return (
            data.get(_TABLE_KEY) or {},
            meta if isinstance(meta, dict) else None,
        )

    # Flat layout. An interim build wrote provenance inline under "_meta";
    # such a key is an object, whereas every token maps to an array.
    meta = data.get(_META_KEY)
    if isinstance(meta, dict):
        return (
            {k: v for k, v in data.items() if k != _META_KEY},
            meta,
        )
    return data, None


def load_mfr_table(path: str) -> MfrTable:
    """
    Load an MFR table from a JSON file, in either layout.

    Returns:
        A dict mapping raw tokens to ``(best_norm, count_best, count_total)``.
    """
    tokens, _ = _read(path)
    table: MfrTable = {
        raw: (entry[0], entry[1], entry[2]) for raw, entry in tokens.items()
    }
    logger.info("MFR table loaded from '%s' (%d entries)", path, len(table))
    return table


def parse_mfr_table(raw: bytes, path: str) -> tuple[MfrTable, Optional[dict]]:
    """
    The table and its build provenance from the bytes of one read of a table
    file, so that a checksum of those bytes describes exactly what was loaded.
    *path* names the file in the log.
    """
    tokens, meta = _parse(raw)
    table: MfrTable = {
        raw_token: (entry[0], entry[1], entry[2]) for raw_token, entry in tokens.items()
    }
    logger.info("MFR table loaded from '%s' (%d entries)", path, len(table))
    return table, meta


def load_mfr_provenance(path: str) -> Optional[dict]:
    """Return the build provenance stored in a table file, if any."""
    _, meta = _read(path)
    return meta
