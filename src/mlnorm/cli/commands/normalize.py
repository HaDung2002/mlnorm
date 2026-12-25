"""normalize subcommand — normalize text from a file."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import stat
import sys
import tempfile

from mlnorm.backend import exports_score_kind
from mlnorm.cli.errors import run_failure_message
from mlnorm.cli.normalizer_config import (
    FeatureSet,
    add_normalizer_arguments,
    build_normalizer,
    load_normalizer_config,
    resource_error,
)
from mlnorm.runners import _current_umask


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


def _names_descriptor(path: str) -> bool:
    """
    Whether *path* leads to an open file descriptor (``/dev/stdout``,
    ``/dev/fd/N``), directly or through symlinks. The symlinks must not form a
    loop: ``os.stat`` has refused such a path before this is called.
    """
    while True:
        parent = os.path.realpath(os.path.dirname(path))
        if re.fullmatch(r"/dev/fd|/proc/\d+(/task/\d+)?/fd", parent):
            return True
        if not os.path.islink(path):
            return False
        path = os.path.join(parent, os.readlink(path))


@contextlib.contextmanager
def _open_output(path: str | None):
    """
    The text stream ``normalize`` writes to, for the length of a ``with`` block.

    A regular file, existing or new, is written to a temporary file next to it
    and replaced only when the block has finished and the temporary file is
    closed. If anything fails before that, Ctrl-C included, the destination is
    left as it was and the temporary file is removed. A symlink is kept: the
    file it leads to is replaced. A destination that cannot be written is
    refused here, before the block starts.

    Standard output (no *path*), devices, pipes and open file descriptors are
    written directly: what was written before a failure stays written.
    """
    if not path:
        yield sys.stdout
        return

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    try:
        mode = os.stat(path).st_mode
    except FileNotFoundError:
        mode = None
    if _names_descriptor(path) or not (mode is None or stat.S_ISREG(mode)):
        with open(path, "w", encoding="utf-8") as out_file:    # a directory is refused here
            yield out_file
        return

    target = os.path.realpath(path)
    if mode is None:
        mode = 0o666 & ~_current_umask()
    else:
        # Renaming over a file needs no write permission on it, so a read-only
        # file is refused explicitly. Neither truncates nor asks to read.
        os.close(os.open(target, os.O_WRONLY))
        mode &= 0o777
    # The name is cut so that a long destination name still leaves room for the rest.
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(target)[:40]}.", suffix=".tmp", dir=os.path.dirname(target))
    out_file = None
    try:
        os.fchmod(fd, mode)
        out_file = open(fd, "w", encoding="utf-8")
        yield out_file
        out_file.close()              # a full disk may be reported only here
        os.replace(tmp_path, target)
    except BaseException:             # Ctrl-C and SystemExit too
        # An error while cleaning up must not hide the one that brought us here.
        with contextlib.suppress(OSError):
            if out_file is not None:
                out_file.close()
            else:
                os.close(fd)          # refused (EBADF) if a failed open() closed it already
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise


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
    batch_lines = max(1, getattr(args, "batch_lines", 64) or 1)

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

    with _open_output(args.output) as out_file:
        if getattr(args, "document", False):
            # A session carries the document history (and the alignment sentence
            # counter) across chunks, so --document does not silently restart the
            # document at every --batch-lines boundary.
            normalize_many = nz.document_session(lang=args.lang).normalize
        else:
            normalize_many = nz.normalize_batch

        with_score_kind = exports_score_kind(nz._ensure_backend())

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
