"""
MultiLexNorm source adapter — reads ``.norm`` files.

Yields ``(raw, norm)`` observations from annotated benchmark data, one
language at a time, across any number of split files.

Gold-label policy
-----------------
Parsing and validation are delegated to :mod:`mlnorm.norm_data`, which keeps
"no label" (``None``) distinct from "empty label" (``""``). That distinction
is the whole point: an empty label written by an annotator is a merge-tail or
deletion and must be learned, while a *withheld* label carries no information
and must not become a deletion rule.

Two independent guards apply:

1. **Split selection.** Auto-discovery defaults to ``train`` and ``dev``.
   ``test`` is held out so a dictionary can be used to evaluate on the same
   benchmark without leaking. Passing ``include_held_out=True`` opts into
   using held-out splits that have real gold labels — a deliberate trade of
   evaluation independence for coverage. The choice is recorded in the build
   provenance, so a consumer can always tell which kind of dictionary it has.
2. **Gold verification.** Every file — auto-discovered *or* explicitly listed
   — is scanned end to end. Files with no usable label are skipped (or raise,
   under ``on_masked="error"``). This is a fact about the file's contents, so
   no route into the builder can bypass it.

The two guards are deliberately separate: a *test* split with real gold labels
is still excluded from a dictionary meant for evaluating on that test set, and
a *train* split that turned out to be unlabelled is still rejected.

Tier: 2 (benchmark — annotated by human experts).
"""

from __future__ import annotations

import logging
import os
from typing import Iterator, Optional

from mlnorm.dict_sources.base import DictSource, RawEntry
from mlnorm.dict_sources.observation_policy import (
    EXCLUSION_REASONS,
    POLICY_CONTEXT_FREE,
    POLICY_INDEPENDENT,
    classify_sentence,
    validate_policy,
)
from mlnorm.dict_provenance import EVAL_HELD_OUT_SPLITS, SourceFileRecord
from mlnorm.norm_data import (
    GoldStatus,
    MaskedDataError,
    NormFileReport,
    OneColumnPolicy,
    iter_gold_pairs,
    iter_norm_sentences,
    scan_norm_file,
)

logger = logging.getLogger(__name__)

# Default splits when auto-discovering from data_dir. "test" is held out so
# that dictionaries stay usable for independent evaluation on the benchmark.
_DEFAULT_SPLITS = ["train", "dev"]


class MultiLexNormSource(DictSource):
    """
    Reads ``.norm`` files from the MultiLexNorm(++) benchmark.

    Can be pointed at individual files or an entire data directory that
    follows the ``{lang}/train.norm``, ``{lang}/dev.norm``,
    ``{lang}/test.norm`` convention.

    Args:
        paths: Explicit mapping from language code to list of ``.norm`` file
            paths, e.g. ``{"en": ["data/en/train.norm", "data/en/dev.norm"]}``.
            Explicit paths skip *split* filtering but are still gold-verified.
        data_dir: Root directory containing ``{lang}/`` subdirectories.
        splits: Which splits to include when auto-discovering from
            *data_dir*. Defaults to ``["train", "dev"]``. Held-out splits are
            appended to whatever is requested when *include_held_out* is set,
            so the two options compose rather than override each other.
        include_held_out: Declare that held-out splits (``test``) may
            contribute mapping statistics, and add them to *splits*. Off by
            default. Must be a real boolean. Setting it does
            **not** relax gold verification: a test file whose labels are
            withheld is still rejected on its contents, so this only picks up
            test splits that carry real annotations. The declaration is
            written to the build provenance, where it turns an accidental
            leak (an error) into a recorded, intentional trade-off.
        one_column: How to read lines with no target column. Default
            ``"missing"`` (unlabelled). Pass ``"identity"`` only for a file
            that is a declared one-column identity list.
        on_masked: What to do with a file that has no usable gold label —
            ``"skip"`` (default, with a warning) or ``"error"``.
        observation_policy: Which gold observations may become lookup
            statistics. ``"independent"`` (default) reads every labelled line
            on its own, as before. ``"context_free_v1"`` withholds observations
            whose meaning depends on a neighbouring slot — merge-like head/tail
            groups and unpaired empty targets — and records each one in the
            file's build record. See
            :mod:`mlnorm.dict_sources.observation_policy`. The gold file and
            the ``None``/``""`` label distinction are untouched either way.
    """

    name = "multilexnorm"
    tier = 2

    def __init__(
        self,
        *,
        paths: Optional[dict[str, list[str]]] = None,
        data_dir: Optional[str] = None,
        splits: Optional[list[str]] = None,
        one_column: str = OneColumnPolicy.MISSING.value,
        on_masked: str = "skip",
        include_held_out: bool = False,
        observation_policy: str = POLICY_INDEPENDENT,
    ):
        self._paths = paths or {}
        # Validated first: a misspelt policy must not silently build under the
        # historical rules.
        self._observation_policy = validate_policy(observation_policy)
        self._data_dir = data_dir
        # A truthy stand-in must not silently enable held-out data: the string
        # "false" from a YAML file would otherwise turn the guard off.
        if not isinstance(include_held_out, bool):
            raise TypeError(
                f"include_held_out must be a bool, got "
                f"{type(include_held_out).__name__} ({include_held_out!r}). "
                f"In YAML write 'include_held_out: true', unquoted."
            )
        self._include_held_out = include_held_out

        base_splits = list(splits) if splits is not None else list(_DEFAULT_SPLITS)
        if self._include_held_out:
            # Opting in widens whatever was asked for, so --splits and
            # --include-test compose instead of one silently cancelling the
            # other.
            base_splits += [
                sp for sp in sorted(EVAL_HELD_OUT_SPLITS) if sp not in base_splits
            ]
        self._splits = base_splits
        self._one_column = OneColumnPolicy(one_column)
        if on_masked not in ("skip", "error"):
            raise ValueError(
                f"on_masked must be 'skip' or 'error', got {on_masked!r}"
            )
        self._on_masked = on_masked
        # Per-language build records, populated as iter_entries() runs.
        self._file_records: dict[str, list[SourceFileRecord]] = {}

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def available_languages(self) -> list[str]:
        """Languages with at least one .norm file."""
        langs = set(self._paths.keys())
        if self._data_dir and os.path.isdir(self._data_dir):
            for name in os.listdir(self._data_dir):
                lang_dir = os.path.join(self._data_dir, name)
                if os.path.isdir(lang_dir):
                    norm_files = [
                        f for f in os.listdir(lang_dir)
                        if f.endswith(".norm")
                    ]
                    if norm_files:
                        langs.add(name)
        return sorted(langs)

    def _resolve_files(self, lang: str) -> list[str]:
        """Resolve all .norm file paths for a language."""
        files: list[str] = []

        # Explicit paths
        if lang in self._paths:
            files.extend(self._paths[lang])

        # Auto-discover from data_dir
        if self._data_dir:
            lang_dir = os.path.join(self._data_dir, lang)
            if os.path.isdir(lang_dir):
                for fname in sorted(os.listdir(lang_dir)):
                    if not fname.endswith(".norm"):
                        continue
                    # Filter by splits if specified
                    if self._splits is not None:
                        stem = fname.rsplit(".", 1)[0]  # "train" from "train.norm"
                        if stem not in self._splits:
                            continue
                    fpath = os.path.join(lang_dir, fname)
                    if fpath not in files:
                        files.append(fpath)

        return files

    # ------------------------------------------------------------------
    # Provenance
    # ------------------------------------------------------------------

    def file_records(self, lang: str) -> list[SourceFileRecord]:
        """
        Build records for *lang*, in read order.

        Populated by :meth:`iter_entries`; empty until it has been consumed.
        """
        return list(self._file_records.get(lang, []))

    def policy(self) -> dict:
        """The gold/split policy this source was configured with."""
        return {
            "splits": list(self._splits) if self._splits is not None else None,
            "explicit_paths": sorted(self._paths.keys()) or None,
            "one_column": self._one_column.value,
            "on_masked": self._on_masked,
            # The declaration a verifier reads to tell a deliberate
            # coverage build from an accidental leak.
            "include_held_out": self._include_held_out,
            # How observations became lookup statistics. Read by the MFR
            # backend when a run requires context-free rules.
            "observation_policy": self._observation_policy,
            **self._observation_totals(),
        }

    def _observation_totals(self) -> dict:
        """Observations read/kept/withheld across every file read so far."""
        if self._observation_policy == POLICY_INDEPENDENT:
            return {}
        records = [r for recs in self._file_records.values() for r in recs
                   if r.accepted and r.observation_policy is not None]
        by_reason = {reason: 0 for reason in EXCLUSION_REASONS}
        for r in records:
            for item in r.excluded:
                by_reason[item["reason"]] = by_reason.get(item["reason"], 0) + 1
        return {"observations": {
            "read": sum(r.n_observations for r in records),
            "accepted": sum(r.n_accepted for r in records),
            "excluded": sum(r.n_excluded for r in records),
            "excluded_by_reason": by_reason,
        }}

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def _check_file(self, fpath: str) -> tuple[Optional[NormFileReport], Optional[str]]:
        """Scan *fpath*; return (report, rejection_reason)."""
        if not os.path.isfile(fpath):
            return None, "file not found"
        report = scan_norm_file(fpath, one_column=self._one_column)
        if report.gold_status is GoldStatus.MASKED:
            return report, "no usable gold label"
        if report.gold_status is GoldStatus.EMPTY:
            return report, "no token lines"
        return report, None

    def iter_entries(self, lang: str) -> Iterator[RawEntry]:
        """
        Yield labelled ``(raw, norm)`` observations for *lang*.

        Files without usable gold labels are skipped with a warning (or raise,
        under ``on_masked="error"``). Individual unlabelled lines inside an
        otherwise-gold file are skipped too — they are not evidence of an
        identity mapping.
        """
        records: list[SourceFileRecord] = []
        self._file_records[lang] = records

        files = self._resolve_files(lang)
        if not files:
            logger.warning(
                "MultiLexNormSource: no .norm files found for '%s'", lang,
            )
            return

        for fpath in files:
            report, reason = self._check_file(fpath)

            if report is None:
                logger.warning(
                    "MultiLexNormSource: file not found: %s", fpath,
                )
                records.append(SourceFileRecord(
                    path=fpath, accepted=False, reason=reason,
                ))
                continue

            if reason is not None:
                if (
                    self._on_masked == "error"
                    and report.gold_status is GoldStatus.MASKED
                ):
                    raise MaskedDataError(
                        f"MultiLexNormSource: '{fpath}' has {report.n_tokens} "
                        f"tokens but no usable gold label "
                        f"({report.n_empty_target} empty targets, "
                        f"{report.n_missing_column} without a target column). "
                        f"Refusing to build mappings from unlabelled data."
                    )
                logger.warning(
                    "MultiLexNormSource: skipping %s — %s (%d tokens, "
                    "%d empty targets, %d without a target column). "
                    "Withheld gold labels carry no supervision; use the "
                    "train/dev splits instead.",
                    fpath, reason, report.n_tokens,
                    report.n_empty_target, report.n_missing_column,
                )
                records.append(
                    SourceFileRecord.from_report(report, accepted=False, reason=reason)
                )
                continue

            if report.suspicious:
                logger.warning(
                    "MultiLexNormSource: %s has gold labels but %.1f%% of its "
                    "targets are empty and %d line(s) have no target column. "
                    "Accepting it, but verify the file is fully annotated.",
                    fpath, 100.0 * report.empty_target_ratio,
                    report.n_missing_column,
                )

            logger.info(
                "MultiLexNormSource: reading %s (%d labelled observations)",
                fpath, report.n_labelled,
            )
            record = SourceFileRecord.from_report(report, accepted=True)
            records.append(record)
            if self._observation_policy == POLICY_INDEPENDENT:
                for raw, norm in iter_gold_pairs(fpath, one_column=self._one_column):
                    yield RawEntry(raw=raw, norm=norm, weight=1.0)
                continue
            yield from self._iter_context_free(fpath, record)

    def _iter_context_free(
        self, fpath: str, record: SourceFileRecord,
    ) -> Iterator[RawEntry]:
        """
        Yield the observations ``context_free_v1`` keeps, and record the rest.

        Works sentence by sentence, before anything is flattened into
        ``RawEntry``: a merge is only recognisable while the slots on either
        side of it are still together.
        """
        record.observation_policy = POLICY_CONTEXT_FREE
        for s_idx, sentence in enumerate(
            iter_norm_sentences(fpath, one_column=self._one_column)
        ):
            verdicts = classify_sentence(sentence, sentence_index=s_idx)
            for line, excluded in zip(sentence, verdicts):
                if line.norm is None:
                    continue            # unlabelled: not an observation
                record.n_observations += 1
                if excluded is not None:
                    record.n_excluded += 1
                    record.excluded.append(excluded.to_dict())
                    continue
                record.n_accepted += 1
                yield RawEntry(raw=line.raw, norm=line.norm, weight=1.0)
        if record.n_excluded:
            logger.info(
                "MultiLexNormSource: %s — %s withheld %d of %d observations "
                "whose meaning depends on a neighbouring slot.",
                fpath, POLICY_CONTEXT_FREE, record.n_excluded,
                record.n_observations,
            )

    def description(self) -> str:
        return (
            f"MultiLexNorm(++) benchmark .norm files (tier {self.tier}, "
            f"splits={self._splits}, on_masked={self._on_masked}"
            + (f", observation_policy={self._observation_policy})"
               if self._observation_policy != POLICY_INDEPENDENT else ")")
        )
