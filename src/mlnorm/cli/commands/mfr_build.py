"""mfr-build subcommand — build MFR lookup tables from .norm files."""

from __future__ import annotations

import argparse
import os
import sys


def _add_mfr_build_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lang", type=str, default=None,
                        help="Language code (used in output filename convention). "
                             "Required when using --train with a single path.")
    parser.add_argument("--train", type=str, nargs="+", default=None,
                        help="Annotated .norm file(s) to count. A single path "
                             "requires --lang. Multiple paths use LANG:PATH format "
                             "(e.g. en:data/en/train.norm vi:data/vi/train.norm). "
                             "The option name is not taken as evidence: every file "
                             "is checked for usable gold labels, so passing a "
                             "masked test split fails instead of producing a table "
                             "of deletion rules.")
    parser.add_argument("--train-dir", type=str, default=None,
                        help="Directory containing per-language subdirectories, each with "
                             "a train.norm file (e.g. data/en/train.norm, data/vi/train.norm). "
                             "Builds tables for all languages found.")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON file (default: mfr_{lang}.json). "
                             "For multi-language builds, this is treated as a directory.")
    parser.add_argument("--one-column", type=str, default="missing",
                        choices=["missing", "identity", "error"],
                        help="How to read .norm lines with no target column: treat "
                             "them as unlabelled (default), as identity pairs, or "
                             "as a format error.")


def _run_mfr_build(args: argparse.Namespace) -> None:
    from mlnorm.backends.mfr import build_mfr_table, save_mfr_table
    from mlnorm.backends.mfr_table import table_stats
    from mlnorm.dict_provenance import (
        BUILDER_VERSION,
        KIND_ENTRIES,
        BuildProvenance,
        SourceFileRecord,
    )
    from mlnorm.norm_data import MaskedDataError, scan_norm_file

    # Resolve language->path pairs from the various input modes
    pairs: list[tuple[str, str]] = []

    if args.train_dir:
        # Auto-discover: scan for {lang}/train.norm under train_dir
        for entry in sorted(os.listdir(args.train_dir)):
            subdir = os.path.join(args.train_dir, entry)
            if not os.path.isdir(subdir):
                continue
            norm_file = os.path.join(subdir, "train.norm")
            if os.path.isfile(norm_file):
                pairs.append((entry, norm_file))
        if not pairs:
            print(f"error: no */train.norm files found in {args.train_dir}",
                  file=sys.stderr)
            sys.exit(2)

    elif args.train:
        def _is_lang_path(spec: str) -> bool:
            """Return True if *spec* looks like ``LANG:PATH`` rather than
            a plain file path.  Windows drive letters (e.g. ``C:``) are NOT
            treated as LANG:PATH."""
            if ":" not in spec:
                return False
            # Windows drive letter: single letter before colon
            if len(spec) >= 2 and spec[1] == ":" and spec[0].isalpha():
                return False
            return True

        if len(args.train) == 1 and (args.lang or not _is_lang_path(args.train[0])):
            # Single path mode: requires --lang
            if not args.lang:
                print("error: --lang is required when --train is a single path",
                      file=sys.stderr)
                sys.exit(2)
            pairs.append((args.lang, args.train[0]))
        else:
            # Multi-language LANG:PATH mode
            for spec in args.train:
                if not _is_lang_path(spec):
                    print(f"error: multi-language --train requires LANG:PATH format, "
                          f"got '{spec}'", file=sys.stderr)
                    sys.exit(2)
                lang, path = spec.split(":", 1)
                pairs.append((lang, path))
    else:
        print("error: either --train or --train-dir is required", file=sys.stderr)
        sys.exit(2)

    # Build tables
    for lang, train_path in pairs:
        if args.output and len(pairs) == 1:
            output_path = args.output
        elif args.output:
            # Treat --output as a directory for multi-language builds
            os.makedirs(args.output, exist_ok=True)
            output_path = os.path.join(args.output, f"mfr_{lang}.json")
        else:
            output_path = f"mfr_{lang}.json"

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        try:
            report = scan_norm_file(train_path, one_column=args.one_column)
            table = build_mfr_table(train_path, one_column=args.one_column)
        except MaskedDataError as exc:
            print(f"error: {exc}", file=sys.stderr)
            sys.exit(1)
        except FileNotFoundError as exc:
            print(f"error: {exc}", file=sys.stderr)
            sys.exit(1)

        stats = table_stats(table)
        # A full BuildProvenance, not a hand-rolled dict: the same record the
        # verifier expects from any other artifact, so a legacy table can be
        # checked on equal terms.
        provenance = BuildProvenance(
            builder_version=BUILDER_VERSION,
            policy={
                "command": "mfr-build",
                "sources": {
                    "multilexnorm": {
                        "kind": KIND_ENTRIES,
                        "tier": 2,
                        "one_column": args.one_column,
                        "explicit_paths": [lang],
                    },
                },
            },
            files=[SourceFileRecord.from_report(report, accepted=True)],
            stats={"lang": lang, **stats},
        )
        save_mfr_table(table, output_path, provenance=provenance.to_dict())

        n_identity = int(stats["identity"])
        n_norm = len(table) - n_identity
        print(f"Built MFR table for '{lang}': "
              f"{len(table)} entries ({n_norm} normalizations, {n_identity} identity)")
        print(f"  source: {report.describe()}")
        print(f"  {int(stats['empty_target'])} entries map to the empty string "
              f"({stats['empty_target_ratio']:.1%} — merge-tail/deletion labels)")
        print(f"Saved to: {output_path}")

    if len(pairs) > 1:
        print(f"\nDone. Built {len(pairs)} table(s).")
