"""normalize-dataset subcommand — normalize all files in a dataset directory."""

from __future__ import annotations

import argparse
import sys

from mlnorm.cli.errors import run_failure_message
from mlnorm.cli.normalizer_config import (
    FeatureSet,
    add_normalizer_arguments,
    build_normalizer,
    load_normalizer_config,
    resource_error,
)


def _add_normalize_dataset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input-dir", type=str, required=True,
                        help="Input directory containing dataset files")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output directory (mirrors input structure)")
    parser.add_argument("--file-format", type=str, required=True,
                        choices=["conllu", "csv", "vlsp-txt", "text"],
                        help="Dataset file format: conllu, csv or text. "
                             "Experimental: vlsp-txt")
    parser.add_argument("--text-field", type=str, default="text",
                        help="Column/field containing text (for csv format, default: text)")
    parser.add_argument("--token-level", action="store_true",
                        help="Normalize individual tokens instead of full text "
                             "(for formats with pre-tokenized data, e.g. conllu)")
    parser.add_argument("--split-sentences", action="store_true",
                        help="Split long text into individual sentences before "
                             "normalization and merge back (recommended for "
                             "paragraph-length text like VNTC)")
    parser.add_argument("--save-alignment", action="store_true",
                        help="Save a token-level alignment JSONL file alongside "
                             "each output file (records per-token normalizer "
                             "decisions before text reconstruction)")
    add_normalizer_arguments(parser, FeatureSet.NORMALIZE_DATASET)


def _run_normalize_dataset(args: argparse.Namespace) -> None:
    """Normalize all files in a dataset directory, preserving structure."""
    from mlnorm.runners import normalize_dataset
    from mlnorm.dataset_io import get_dataset_io, collect_files

    # Preview files
    dataset_io = get_dataset_io(
        args.file_format, text_field=args.text_field,
        token_level=args.token_level,
    )
    files = collect_files(args.input_dir, dataset_io)
    if not files:
        print(f"No {args.file_format} files found in {args.input_dir}", file=sys.stderr)
        sys.exit(1)
    print(f"Found {len(files)} file(s) in {args.input_dir}")

    config = load_normalizer_config(args)
    # build_normalizer() preflights optional dependencies (tokenizer,
    # backend, language detection) and the backend configuration before any
    # file is processed. Token-level records are already tokenized (no
    # segmenter is run) and go through normalize_tokens(), i.e. the token-slot
    # protocol whatever the backend config's mode.
    token_level = dataset_io.granularity == "token"
    try:
        nz = build_normalizer(
            config, input_is_tokenized=token_level, force_token_mode=token_level,
        )
    except (ImportError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)

    try:
        total = normalize_dataset(
            nz,
            args.input_dir,
            args.output_dir,
            args.file_format,
            text_field=args.text_field,
            token_level=args.token_level,
            split_sentences=args.split_sentences,
            save_alignment=args.save_alignment,
        )
    except Exception as exc:                                  # noqa: BLE001
        # A dictionary or checkpoint the backend could not load when it
        # first needed it: one line naming it, not a traceback. A provider
        # SDK's error (an authentication error can quote the key it
        # rejected): one line by type and HTTP status, as normalize-tokens
        # reports it, never its text in a traceback.
        message = resource_error(exc)
        if message is None:
            message = run_failure_message(exc)
        if message is None:
            raise
        print(f"error: {message}", file=sys.stderr)
        sys.exit(1)
    print(f"\nDone. {total} record(s) across {len(files)} file(s) → {args.output_dir}")
