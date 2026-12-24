"""normalize subcommand — normalize text from a file."""

from __future__ import annotations

import argparse
import json
import os
import sys

from mlnorm.backend import exports_score_kind
from mlnorm.cli.errors import run_failure_message
from mlnorm.cli.normalizer_config import (
    FeatureSet,
    add_normalizer_arguments,
    build_normalizer,
    load_normalizer_config,
    resource_error,
)


def _add_normalize_args(parser: argparse.ArgumentParser, required: bool = True) -> None:
    parser.add_argument("--input", type=str, required=required, help="Input file (one string per line)")
    parser.add_argument("--output", type=str, default=None, help="Output file (default: stdout)")
    parser.add_argument("--format", type=str, choices=["text", "jsonl"], default="text",
                        help="Output format")
    parser.add_argument("--alignment", action="store_true", help="Include alignment in output")
    parser.add_argument("--batch-lines", type=int, default=64,
                        help="Number of input lines sent to the backend per "
                             "fused call (default: 64). Higher values batch "
                             "more work per GPU/API call at the cost of "
                             "memory; 1 disables batching.")
    parser.add_argument("--document", action="store_true",
                        help="Not supported in 0.1: treat the input lines as "
                             "one continuous document, so a backend with "
                             "document context (LLM string mode) can use "
                             "neighbouring sentences")
    parser.add_argument("--manifest", type=str, default=None,
                        help="Write a run manifest JSON file recording "
                             "resource versions used")
    add_normalizer_arguments(parser, FeatureSet.NORMALIZE, required=required)


def _run_normalize(args: argparse.Namespace) -> None:
    # Validate required args (may be missing when called from root parser
    # with required=False, i.e. ``mlnorm --input ...`` without a subcommand)
    missing = [flag for flag, dest in (("--lang", "lang"), ("--backend", "backend"),
                                       ("--input", "input"))
               if not getattr(args, dest, None)]
    if missing:
        print(f"error: the following arguments are required for normalize: "
              f"{', '.join(missing)}", file=sys.stderr)
        sys.exit(2)

    config = load_normalizer_config(args)

    # build_normalizer() preflights optional dependencies and the backend
    # configuration, so a missing extra or an unusable configuration is
    # reported before the input file is read.
    try:
        nz = build_normalizer(config)
    except (ImportError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)

    # Read input
    with open(args.input, "r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f]

    # Process
    resolved_langs: set[str] = set()
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    out_file = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout

    batch_lines = max(1, getattr(args, "batch_lines", 64) or 1)
    if getattr(args, "document", False):
        # A session carries the document history (and the alignment sentence
        # counter) across chunks, so --document does not silently restart the
        # document at every --batch-lines boundary.
        normalize_many = nz.document_session(lang=args.lang).normalize
    else:
        normalize_many = nz.normalize_batch

    with_score_kind = exports_score_kind(nz._ensure_backend())

    def _write(result) -> None:
        if args.format == "jsonl":
            record = {
                "text": result.text,
                "lang": result.lang,
                "text_source": result.text_source,
            }
            summary = result.provenance_summary()
            if summary:
                record["provenance"] = summary
            if args.alignment:
                record["alignment_fidelity"] = result.alignment_fidelity
                record["tokens"] = [
                    {
                        "raw": t.raw,
                        "output": t.output,
                        "op": t.op.value,
                        "score": t.score,
                        **({"score_kind": t.score_kind} if with_score_kind else {}),
                        "backend": t.backend,
                        "candidate_source": t.candidate_source,
                        "abstained": t.abstained,
                    }
                    for t in result.tokens
                ]
                record["alignment"] = [
                    {
                        "src_start": a.src_start,
                        "src_end": a.src_end,
                        "out_start": a.out_start,
                        "out_end": a.out_end,
                        "op": a.op.value,
                    }
                    for a in result.alignment
                ]
            out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        else:
            out_file.write(result.text + "\n")

    try:
        # Normalize in chunks so the backend batches across lines instead of
        # taking one predict()/API call per line, while keeping memory bounded.
        for start in range(0, len(lines), batch_lines):
            chunk = lines[start:start + batch_lines]
            # Blank lines never reach the backend; they are re-emitted as-is.
            payload = [line for line in chunk if line.strip()]
            results = normalize_many(
                payload, return_alignment=args.alignment,
            ) if payload else []

            it = iter(results)
            for line in chunk:
                if not line.strip():
                    out_file.write("\n")
                    continue
                result = next(it)
                if result.lang:
                    resolved_langs.add(result.lang)
                _write(result)
    except Exception as exc:                                  # noqa: BLE001
        # A dictionary or checkpoint the backend could not load when it first
        # needed it: one line naming it and what to do, not a traceback. A
        # provider SDK's error (an authentication error can quote the key it
        # rejected): one line by type and HTTP status, as normalize-tokens
        # reports it, never its text in a traceback.
        message = resource_error(exc)
        if message is None:
            message = run_failure_message(exc)
        if message is None:
            raise
        print(f"error: {message}", file=sys.stderr)
        sys.exit(1)
    finally:
        if out_file is not sys.stdout:
            out_file.close()

    # Write run manifest if requested (command-specific, not pipeline config)
    manifest_path = getattr(args, "manifest", None)
    if manifest_path:
        from pathlib import Path
        from mlnorm.resource_registry import get_current_manifest

        manifest = get_current_manifest()
        manifest.languages = sorted(resolved_langs) if resolved_langs else [args.lang]
        manifest.backend_config = {
            "backend": config.backend,
            "bias": config.bias,
            "casing": config.casing,
            "enhance": config.enhance,
            "merge_repair": config.merge_repair,
            "device": config.device,
        }
        manifest.populate_lockfile_digest()
        manifest.save(Path(manifest_path))
        print(f"Run manifest saved to: {manifest_path}", file=sys.stderr)
