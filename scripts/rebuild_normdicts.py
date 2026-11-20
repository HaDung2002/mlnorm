#!/usr/bin/env python3
"""
Rebuild the normalization dictionaries (normdicts) from gold sources.

Earlier normdict artifacts were built by merging every split, including test
files whose gold labels are withheld. That turned ordinary words into deletion
rules and, separately, made evaluation on those benchmarks non-independent.
This tool rebuilds them from gold-labelled splits only, with provenance.

Inputs and outputs
------------------
Every location is chosen by the caller; nothing is assumed about where the
corpus or the resources live. Relative paths are resolved from the directory
the command runs in.

* ``--data-dir`` (required): MultiLexNorm++ root with ``{lang}/{split}.norm``.
* ``--wortschatz-dir`` / ``--hunspell-dir``: vocabulary sources, used only when
  given. Each language needs a valid word from at least one of them (a file
  without valid words does not count); name the languages that legitimately
  have none with ``--allow-missing-vocab``.
* ``--output``: staging directory, required unless ``--dry-run``. The tool
  never writes anywhere else.
* ``--compare-to``: artifacts to compare against; no comparison without it.

Usage
-----
Report only, write no artifact (``--report`` is still written if given)::

    python scripts/rebuild_normdicts.py --data-dir DATA \
        --wortschatz-dir WORTSCHATZ --hunspell-dir HUNSPELL --dry-run

Build a release candidate into a staging directory::

    python scripts/rebuild_normdicts.py --data-dir DATA \
        --wortschatz-dir WORTSCHATZ --hunspell-dir HUNSPELL \
        --allow-missing-vocab iden,trde --output build/normdict \
        --compare-to CURRENT_NORMDICTS --report build/normdict-report.json

Verify the staged artifacts::

    mlnorm dict-verify build/normdict --strict

Release builds use the defaults ``--splits train,dev`` and
``--observation-policy context_free_v1``.

Split policy
------------
``--splits train`` is the conservative choice when the dev split is used for
tuning or model selection. ``--splits train,dev`` is the default.

``--include-test`` additionally counts test splits that carry real gold
labels, trading evaluation independence for coverage. It is off by default,
and it never picks up a test split whose labels are withheld — for
MultiLexNorm++ that means ``id``, ``ja``, ``ko``, ``th`` and ``vi`` keep
their train/dev-only dictionaries either way. The choice is recorded in each
artifact's build provenance.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Allow running straight from a source checkout.
_SRC = str(PROJECT_ROOT / "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from mlnorm.dict_build import build_dict                       # noqa: E402
from mlnorm.norm_data import GoldStatus, scan_norm_file        # noqa: E402
from mlnorm.dict_sources.hunspell_vocab import HunspellVocabSource   # noqa: E402
from mlnorm.dict_sources.multilexnorm import MultiLexNormSource      # noqa: E402
from mlnorm.dict_sources.wortschatz import WortschatzFreqSource      # noqa: E402
from mlnorm.dictionary import NormDict                         # noqa: E402


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Rebuild normdict artifacts from gold-labelled splits.",
    )
    p.add_argument("--data-dir", required=True,
                   help="MultiLexNorm++ root with {lang}/ subdirectories.")
    p.add_argument("--wortschatz-dir", default=None,
                   help="Wortschatz root (vocabulary and frequencies). "
                        "Used only when given.")
    p.add_argument("--hunspell-dir", default=None,
                   help="Hunspell root with {lang}/{lang}.dic (standard-word "
                        "stems). Used only when given.")
    p.add_argument("--output", default=None,
                   help="Staging directory for the rebuilt dictionaries. "
                        "Required unless --dry-run.")
    p.add_argument("--compare-to", default=None,
                   help="Existing artifacts to compare against, for the report. "
                        "No comparison without it.")
    p.add_argument("--langs", default=None,
                   help="Comma-separated language codes (default: all found).")
    p.add_argument("--splits", default="train,dev",
                   help="Splits to include. Naming 'test' here is refused; use "
                        "--include-test, which records the choice in the build "
                        "provenance.")
    p.add_argument("--include-test", action="store_true",
                   help="Also count test splits that have real gold labels. "
                        "Trades evaluation independence on the benchmark for "
                        "coverage; masked test splits are still skipped.")
    p.add_argument("--observation-policy", default="context_free_v1",
                   choices=["independent", "context_free_v1"],
                   help="Which gold observations may become lookup rules. "
                        "'context_free_v1' (the default) withholds merge-like "
                        "head/tail groups and unpaired empty targets, and records "
                        "each in the provenance. 'independent' reads every pair "
                        "as a rule; choose it only deliberately.")
    p.add_argument("--dry-run", action="store_true",
                   help="Build in memory and report; write no artifact. A "
                        "--report is still written when given.")
    p.add_argument("--report", default=None,
                   help="Write the build report as JSON to this path.")
    p.add_argument("--allow-missing-vocab", default=None, metavar="LANGS",
                   help="Comma-separated languages of this build that may have "
                        "no vocabulary, e.g. 'iden,trde'. Any other language "
                        "fails unless a given Wortschatz or Hunspell source "
                        "yields a valid word for it; a file without valid words "
                        "does not count. A source that was given but cannot be "
                        "read still fails.")
    return p.parse_args(argv)


def _mapping_sources(data_dir: str, lang: str, splits: list[str]) -> dict:
    """
    Inspect the mapping inputs available for *lang*.

    Distinguishes the three situations the caller must treat differently: no
    data at all, data present but unusable, and a usable build that is merely
    missing an optional split.
    """
    lang_dir = os.path.join(data_dir, lang)
    found: list[str] = []
    gold: list[str] = []
    masked: list[str] = []
    missing_splits: list[str] = []

    for split in splits:
        path = os.path.join(lang_dir, f"{split}.norm")
        if not os.path.isfile(path):
            missing_splits.append(split)
            continue
        found.append(split)
        report = scan_norm_file(path, checksum=False)
        if report.gold_status is GoldStatus.GOLD:
            gold.append(split)
        elif report.gold_status is GoldStatus.MASKED:
            masked.append(split)

    return {
        "dir_exists": os.path.isdir(lang_dir),
        "found": found,
        "gold": gold,
        "masked": masked,
        "missing_splits": missing_splits,
    }


def _vocab_sources(args: argparse.Namespace) -> list:
    """
    Fresh vocabulary sources for the directories the caller gave, and only
    those: no source falls back to an installed default resource.
    """
    sources: list = []
    if args.wortschatz_dir:
        sources.append(WortschatzFreqSource(wortschatz_dir=args.wortschatz_dir))
    if args.hunspell_dir:
        sources.append(HunspellVocabSource(hunspell_dir=args.hunspell_dir))
    return sources


def _yields_a_word(source, lang: str) -> bool:
    """Whether *source* gives at least one valid word for *lang* (reads up to it)."""
    entries = source.iter_entries(lang)
    try:
        return next(iter(entries), None) is not None
    finally:
        close = getattr(entries, "close", None)
        if close is not None:
            close()


def _parse_langs(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def _load_existing(path: str) -> Optional[NormDict]:
    if not os.path.isfile(path):
        return None
    # verify=False: the whole point is that these artifacts fail verification.
    return NormDict.load(path, verify=False)


def _compare(old: Optional[NormDict], new: NormDict) -> dict:
    """Summarize what the rebuild changed for one language."""
    new_stats = new.audit()
    row: dict = {
        "lang": new.lang,
        "entries_new": int(new_stats["entries"]),
        "empty_target_new": int(new_stats["empty_target"]),
        "vocab_new": len(new.known_words),
    }
    if old is None:
        row["entries_old"] = None
        return row

    old_stats = old.audit()
    old_empty = set(old.empty_target_entries())
    new_empty = set(new.empty_target_entries())

    # Where did the old empty-target mappings go?
    gone_missing = sorted(r for r in old_empty if r not in new.entries)
    now_nonempty = sorted(
        r for r in old_empty
        if r in new.entries and new.entries[r].norm != ""
    )
    still_empty = sorted(old_empty & new_empty)

    changed = 0
    for raw, e in old.entries.items():
        n = new.entries.get(raw)
        if (
            n is None
            or n.norm != e.norm
            or n.count != e.count
            or n.total != e.total
            or n.alternatives != e.alternatives
        ):
            changed += 1

    row.update({
        "entries_old": int(old_stats["entries"]),
        "empty_target_old": int(old_stats["empty_target"]),
        "empty_gone_token_absent": len(gone_missing),
        "empty_now_nonempty": len(now_nonempty),
        "empty_still_empty": len(still_empty),
        "entries_changed_or_removed": changed,
    })
    return row


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if args.include_test and "test" not in splits:
        splits = splits + ["test"]
    if not args.include_test and "test" in splits:
        print("error: naming 'test' in --splits would leak held-out data "
              "without recording the choice. Use --include-test instead, which "
              "declares it in the build provenance.", file=sys.stderr)
        return 2

    if not os.path.isdir(args.data_dir):
        print(f"error: --data-dir '{args.data_dir}' does not exist. Mapping "
              f"sources are required; there is nothing to rebuild from.",
              file=sys.stderr)
        return 2
    if not args.dry_run and not args.output:
        print("error: --output is required to write artifacts "
              "(or pass --dry-run to build and report only).", file=sys.stderr)
        return 2
    for flag, path in (("--wortschatz-dir", args.wortschatz_dir),
                       ("--hunspell-dir", args.hunspell_dir),
                       ("--compare-to", args.compare_to)):
        if path is not None and not os.path.isdir(path):
            print(f"error: {flag} '{path}' is not a directory.", file=sys.stderr)
            return 2

    mln = MultiLexNormSource(
        data_dir=args.data_dir, splits=splits, on_masked="skip",
        include_held_out=args.include_test,
    )
    discovered = mln.available_languages()
    if args.langs:
        langs = [x.strip() for x in args.langs.split(",") if x.strip()]
        unknown = [l for l in langs if l not in discovered]
        if unknown:
            print(f"error: no .norm data found under {args.data_dir} for: "
                  f"{', '.join(unknown)}", file=sys.stderr)
            return 2
    else:
        langs = discovered
    if not langs:
        print(f"error: no languages found under {args.data_dir}", file=sys.stderr)
        return 2

    allowed_missing_vocab: set[str] = set()
    if args.allow_missing_vocab is not None:
        named = _parse_langs(args.allow_missing_vocab)
        if not named:
            print("error: --allow-missing-vocab needs at least one language "
                  "code, e.g. 'iden,trde'.", file=sys.stderr)
            return 2
        outside = sorted(set(named) - set(langs))
        if outside:
            print(f"error: --allow-missing-vocab names languages that are not "
                  f"in this build: {', '.join(outside)}", file=sys.stderr)
            return 2
        allowed_missing_vocab = set(named)

    # Which languages each given vocabulary source covers. A source that was
    # given but cannot be listed is an error, never "no vocabulary".
    vocab_langs: dict[str, set[str]] = {}
    for source in _vocab_sources(args):
        try:
            vocab_langs[source.name] = set(source.available_languages())
        except OSError as exc:
            print(f"error: cannot read the {source.name} source: {exc}",
                  file=sys.stderr)
            return 2

    if not args.dry_run:
        os.makedirs(args.output, exist_ok=True)

    print(f"Rebuilding {len(langs)} dictionaries from splits={splits}"
          f"{' + annotated test splits' if args.include_test else ''}")
    print(f"  data:        {args.data_dir}")
    print(f"  vocabulary:  {', '.join(sorted(vocab_langs)) or '(none given)'}")
    print(f"  policy:      {args.observation_policy}")
    print(f"  compare to:  {args.compare_to or '(no comparison)'}")
    print(f"  output:      {'(dry run — no artifact written)' if args.dry_run else args.output}")
    print()

    rows: list[dict] = []
    skipped_files: list[str] = []
    failures: list[str] = []
    notes: list[str] = []

    for lang in langs:
        try:
            avail = _mapping_sources(args.data_dir, lang, splits)
        except (OSError, UnicodeError) as exc:
            detail = f"could not read a .norm file: {exc}"
            print(f"  {lang:5s} FAILED — {detail}")
            failures.append(f"{lang}: {detail}")
            rows.append({"lang": lang, "ok": False, "reason": detail})
            continue

        # A language with no usable mapping source is a hard failure: an empty
        # dictionary is not a successful rebuild.
        if not avail["gold"]:
            detail = (
                f"no gold-labelled split among {splits}"
                if avail["found"]
                else f"no {'/'.join(splits)} .norm file"
            )
            if avail["masked"]:
                detail += f" (masked: {', '.join(avail['masked'])})"
            print(f"  {lang:5s} FAILED — {detail}")
            failures.append(f"{lang}: {detail}")
            rows.append({"lang": lang, "ok": False, "reason": detail})
            continue

        # A missing *optional* split is worth reporting, not failing on.
        for split in avail["missing_splits"]:
            notes.append(f"{lang}: no {split}.norm (optional)")

        # With --include-test, say which languages gained nothing because
        # their test labels are withheld — otherwise the flag looks inert.
        if args.include_test:
            for split in avail["masked"]:
                notes.append(
                    f"{lang}: {split}.norm has no usable gold label — "
                    f"not counted despite --include-test"
                )

        # Every language needs vocabulary — a given source that yields at least
        # one valid word for it — unless the caller named it as one that has
        # none. A file that exists but holds no valid word does not count.
        vocab: list[str] = []
        empty_vocab: list[str] = []
        try:
            for source in _vocab_sources(args):
                if lang not in vocab_langs[source.name]:
                    continue
                (vocab if _yields_a_word(source, lang) else empty_vocab).append(source.name)
        except (OSError, UnicodeError) as exc:
            detail = f"could not read a vocabulary source: {exc}"
            print(f"  {lang:5s} FAILED — {detail}")
            failures.append(f"{lang}: {detail}")
            rows.append({"lang": lang, "ok": False, "reason": detail})
            continue
        missing_vocab_allowed = not vocab and lang in allowed_missing_vocab
        if not vocab and not missing_vocab_allowed:
            empty = f" ({', '.join(empty_vocab)}: no valid word)" if empty_vocab else ""
            detail = (f"no vocabulary{empty} — pass --wortschatz-dir/--hunspell-dir "
                      f"with words for this language, or name it in "
                      f"--allow-missing-vocab if it legitimately has none")
            print(f"  {lang:5s} FAILED — {detail}")
            failures.append(f"{lang}: {detail}")
            rows.append({"lang": lang, "ok": False, "reason": detail,
                         "empty_vocab_sources": empty_vocab})
            continue
        if missing_vocab_allowed:
            notes.append(f"{lang}: no vocabulary — allowed by --allow-missing-vocab")
        if empty_vocab:
            notes.append(f"{lang}: {', '.join(empty_vocab)} gave no valid word")

        # Fresh source objects per language so file records stay per-build.
        sources = [
            MultiLexNormSource(
                data_dir=args.data_dir, splits=splits, on_masked="skip",
                include_held_out=args.include_test,
                observation_policy=args.observation_policy,
            ),
            *_vocab_sources(args),
        ]
        try:
            # base=None: a contaminated artifact is never used as a starting point.
            nd = build_dict(lang, sources, conflict="weighted", base=None)
        except (OSError, UnicodeError) as exc:
            detail = f"could not read a source: {exc}"
            print(f"  {lang:5s} FAILED — {detail}")
            failures.append(f"{lang}: {detail}")
            rows.append({"lang": lang, "ok": False, "reason": detail})
            continue

        for f in nd.provenance.files:
            if not f.accepted:
                skipped_files.append(f"{f.path} ({f.reason})")

        compare_path = (os.path.join(args.compare_to, f"{lang}.normdict.json")
                        if args.compare_to else None)
        old = _load_existing(compare_path) if compare_path else None
        row = _compare(old, nd)
        row["ok"] = True
        row["compared_to"] = compare_path if old is not None else None
        row["splits_used"] = nd.provenance.splits_used
        row["eval_independent"] = nd.eval_independent()
        row["observation_policy"] = args.observation_policy
        row["vocab_sources"] = vocab
        row["empty_vocab_sources"] = empty_vocab
        row["missing_vocab_allowed"] = missing_vocab_allowed
        rows.append(row)

        # The rebuilt artifact must satisfy the strict policy, not merely be
        # better than what it replaces.
        verdict = nd.verify(require_provenance=True)
        row["verified"] = verdict.ok
        problems: list[str] = [str(i) for i in verdict.errors]
        if not nd.entries:
            problems.append("[error] empty_dictionary: no mapping entries produced")
        if not nd.provenance.accepted_files:
            problems.append("[error] no_accepted_source: no source file contributed")
        # Checked on the artifact itself too, before anything is written.
        if not missing_vocab_allowed and not nd.known_words:
            problems.append("[error] no_vocabulary: the vocabulary sources added no word")

        if problems:
            row["ok"] = False
            row["problems"] = problems
            print(f"  {lang:5s} FAILED verification:")
            for p_ in problems:
                print(f"          {p_}")
            failures.append(f"{lang}: {'; '.join(problems)}")
            continue

        if not args.dry_run:
            nd.save(os.path.join(args.output, f"{lang}.normdict.json"))

        old_entries = row.get("entries_old")
        print(
            f"  {lang:5s} entries {old_entries if old_entries is not None else '-':>7} "
            f"-> {row['entries_new']:>7}   "
            f"empty {row.get('empty_target_old', '-'):>6} -> {row['empty_target_new']:>6}"
        )

    print()
    if skipped_files:
        print(f"Skipped {len(skipped_files)} source file(s) without usable gold labels:")
        for s_ in sorted(set(skipped_files)):
            print(f"  - {s_}")
        print()

    if notes:
        print("Notes:")
        for n in sorted(set(notes)):
            print(f"  - {n}")
        print()

    allowed_used = sorted(r["lang"] for r in rows if r.get("missing_vocab_allowed"))
    if allowed_used:
        print(f"Built without vocabulary (--allow-missing-vocab): {', '.join(allowed_used)}")
        print()

    not_independent = [r["lang"] for r in rows if r.get("eval_independent") is False]
    if not_independent:
        print(f"Includes held-out (test) data — do NOT evaluate on this "
              f"benchmark: {', '.join(not_independent)}")
        print()

    built = [r for r in rows if r.get("ok")]
    total_empty_old = sum(r.get("empty_target_old") or 0 for r in built)
    total_empty_new = sum(r.get("empty_target_new") or 0 for r in built)
    print(f"Empty-target mappings: {total_empty_old} -> {total_empty_new} "
          f"across {len(built)} dictionaries")

    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        print(f"Report written to {args.report}")

    if failures:
        print()
        print(f"FAILED for {len(failures)} language(s):", file=sys.stderr)
        for f_ in failures:
            print(f"  - {f_}", file=sys.stderr)
        return 1

    if not args.dry_run:
        print()
        print("Next steps (deliberate, not automatic):")
        print(f"  1. mlnorm dict-verify {args.output} --strict")
        if args.compare_to:
            print("  2. Review the entry/count deltas above.")
            print(f"  3. Promote: replace {args.compare_to} with {args.output}")
        else:
            print("  2. Review the counts above; pass --compare-to to see the "
                  "deltas against the artifacts in use.")
            print(f"  3. Promote: publish {args.output} as the normdict resource")
        print("  4. Bump the resource revision so cached copies are not reused,")
        print("     and reload or recreate any running backend "
              "(MfrBackend.reload(lang)).")

    return 0


if __name__ == "__main__":
    # Relative paths are resolved from the directory the command runs in.
    raise SystemExit(main())
