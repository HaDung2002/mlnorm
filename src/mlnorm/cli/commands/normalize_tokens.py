"""normalize-tokens subcommand — normalize pre-tokenized JSONL sentences."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from typing import Optional

from mlnorm.cli.errors import failure_text, raised_outside_mlnorm
from mlnorm.cli.normalizer_config import (
    FeatureSet,
    add_normalizer_arguments,
    build_normalizer,
    load_normalizer_config,
)


def _add_normalize_tokens_args(parser: argparse.ArgumentParser) -> None:
    # Single-file mode
    parser.add_argument("--input", type=str, default=None,
                        help="Input JSONL file (one sentence per line: "
                             '{"sentence_idx": N, "tokens": [...]})')
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSONL file (same format with normalized tokens)")
    # Directory mode
    parser.add_argument("--input-dir", type=str, default=None,
                        help="Input directory containing .tokens.jsonl files "
                             "(processes all files recursively)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (mirrors input structure)")
    parser.add_argument("--glob", type=str, default="**/*.tokens.jsonl",
                        help="Glob pattern for finding input files in directory "
                             "mode (default: **/*.tokens.jsonl)")
    parser.add_argument("--strip-punct", action="store_true",
                        help="Strip leading/trailing punctuation from each "
                             "token before normalization and reattach after "
                             "(e.g. 'Trung,' -> strip ',' -> normalize "
                             "'Trung' -> reattach ',')")
    parser.add_argument("--split-sentences", action="store_true",
                        help="Split long token lists into sub-sentences at "
                             "sentence-ending punctuation (.!?) before "
                             "normalization and merge back (recommended for "
                             "paragraph-length token lists like VNTC)")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="Cap on sentence length (or sub-sentence length "
                             "after --split-sentences). Under the default "
                             "strict execution an over-long sentence is "
                             "REFUSED before the backend loads; only with "
                             "strict execution disabled is it copied "
                             "unchanged, which CHANGES predictions. To bound "
                             "memory without either effect, use "
                             "--batch-tokens.")
    parser.add_argument("--protect-tokens", action="store_true",
                        help="Copy @mentions, #hashtags, URLs and e-mail "
                             "addresses verbatim — the whole slot, or wrapped "
                             "in punctuation such as '(@u)' — with any backend "
                             "and with or without --strip-punct (e.g. '@u' "
                             "stays '@u' instead of becoming '@you'). Words "
                             "that merely contain '@' or '.' (d@mn, t.i.) are "
                             "not identifiers. With --backend llm these slots "
                             "are never sent to the model; the LLM backend "
                             "already protects them, plus emoji and numbers, "
                             "unless its enforce_passthrough is false.")
    parser.add_argument("--order", type=str, default="input",
                        choices=["input", "sentence-idx"],
                        help="Record order. 'input' (default) streams in file "
                             "order and fails on a backwards sentence_idx; "
                             "'sentence-idx' buffers the whole file and sorts. "
                             "Sorting silently changes line order, so it must "
                             "be asked for.")
    parser.add_argument("--batch-sentences", type=int, default=None,
                        help="Runner batch size in records (default 2000). "
                             "Bounds runner memory; unrelated to --batch-size, "
                             "which is a model/backend knob.")
    parser.add_argument("--batch-tokens", type=int, default=None,
                        help="Runner batch size in tokens (default 200000). "
                             "Bounds runner memory on files with very long "
                             "records.")
    parser.add_argument("--on-no-match", type=str, default="error",
                        choices=["error", "warn"],
                        help="Directory mode: what to do when the glob matches "
                             "no file. Default 'error', so a wrong path is not "
                             "reported as a completed run.")
    parser.add_argument("--require-ids", action="store_true",
                        help="Require every input record to carry its own "
                             "sentence_idx, and refuse to reorder. Use for a "
                             "RAW->SYS workflow, where a prediction is "
                             "addressed by (file, sentence_idx, slot_index) "
                             "and an id invented here would not be the "
                             "source's.")
    parser.add_argument("--manifest", type=str, default=None,
                        help="Write a JSON run manifest here: resolved "
                             "dictionary artifact and provenance, options, "
                             "per-file record/token/change counts, and the "
                             "--backend-config content without credentials "
                             "(api_key, endpoint user info and query). The "
                             "file's checksum is recorded only when that "
                             "content accounts for the whole file: no "
                             "credential, no value replaced by a duplicate key "
                             "or merge, no comment.")
    parser.add_argument("--llm-trace-dir", type=str, default=None,
                        help="Trace every stage of an LLM run into this NEW "
                             "(or empty) directory: exact requests, raw "
                             "provider responses, parser results, backend "
                             "candidates, final tokens, what was written and "
                             "whether the output was published. Off by "
                             "default; changes no request or output. LLM "
                             "backend with provider openai/local only. The "
                             "trace holds corpus text and model output; it "
                             "never holds credentials. It holds trace.json "
                             "(header) and events.jsonl (one JSON event per "
                             "line): read them directly, or with "
                             "mlnorm.llm_trace.load_trace().")
    parser.add_argument("--ufal-trace", type=str, default=None,
                        help="UFAL backend, single-file mode: write every "
                             "decision on a model-generated slot to this NEW "
                             "JSONL file — the slot, the decoder budget, the "
                             "selected beam's IDs, its EOS position and UTF-8 "
                             "status, and the decision (accepted, retry, "
                             "invalid_utf8, incomplete_generation, ...), one "
                             "line per attempt. Off by default; changes no "
                             "output. The trace holds corpus text and model "
                             "output.")
    parser.add_argument("--ufal-trace-previous", action="append", default=None,
                        metavar="TRACE",
                        help="With --ufal-trace and --resume-checkpoint: an "
                             "earlier --ufal-trace of an attempt that committed "
                             "records to the checkpoint (repeat for several "
                             "attempts). Each restored slot is written to the "
                             "new trace as 'restored', linked to its final "
                             "attempt in the earlier trace and checked against "
                             "its restored status. A slot whose trace is not "
                             "given stays unlinked, and the trace summary "
                             "reports replay_complete=false.")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Single-file mode: append every finished batch's "
                             "final tokens to this NEW checkpoint file, bound "
                             "to the input, output, options and backend "
                             "settings, so a failed file can be resumed. The "
                             "output is still published only on success.")
    parser.add_argument("--resume-checkpoint", type=str, default=None,
                        help="Resume from an earlier attempt's checkpoint "
                             "(needs --checkpoint, a new path). It is verified "
                             "before any inference; its committed records are "
                             "restored without inference and processing "
                             "continues at the first uncommitted record. An "
                             "incompatible or damaged checkpoint fails the run.")
    # NORMALIZE_TOKENS: core + dict_validation + abstention (no merge_repair)
    add_normalizer_arguments(parser, FeatureSet.NORMALIZE_TOKENS)


def _same_file(a: str, b: str) -> bool:
    """
    Whether *a* and *b* are the same file on disk.

    Inode identity, not path comparison: a hard link gives one file two names
    whose ``realpath``s differ, so comparing resolved paths cannot see it.
    """
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _collides(manifest: str, target: str) -> bool:
    """Whether writing *manifest* would land on *target*."""
    if _same_file(manifest, target):
        return True
    # samefile needs both to exist; the manifest usually does not yet.
    return os.path.realpath(manifest) == os.path.realpath(target)


def _check_manifest_path(args) -> None:
    """
    Refuse a manifest path that would land on the input or the output.

    The manifest is written on both the success and the failure path, so a
    collision here destroys data even when the run itself was rejected. This is
    the cheap, up-front pass: explicit single-file paths and the two tree roots.
    :func:`_check_manifest_against` runs the exact-destination pass once the
    file list is known.
    """
    manifest = getattr(args, "manifest", None)
    if not manifest:
        return

    target = os.path.realpath(manifest)
    conflicts: list[str] = []

    for label, path in (("--input", args.input), ("--output", args.output)):
        if path and _collides(manifest, path):
            conflicts.append(f"{label} ({path})")

    for label, path in (("--input-dir", args.input_dir),
                        ("--output-dir", args.output_dir)):
        if not path:
            continue
        root = os.path.realpath(path)
        if target == root or target.startswith(root + os.sep):
            conflicts.append(f"{label} ({path})")

    _reject_manifest(manifest, conflicts)


def _check_manifest_against(args, paths: list[tuple[str, str]]) -> None:
    """
    Refuse a manifest that lands on any file the run will read or write.

    The root-prefix test in :func:`_check_manifest_path` cannot see a
    destination that leaves its tree through a symlinked parent, so the
    resolved file list is checked too — by inode where the file exists, which
    also catches a hard link.

    Args:
        args: Parsed arguments, for the manifest path.
        paths: ``(label, path)`` pairs for every input and destination.
    """
    manifest = getattr(args, "manifest", None)
    if not manifest:
        return
    conflicts = [
        f"{label} ({path})" for label, path in paths
        if _collides(manifest, path)
    ]
    _reject_manifest(manifest, conflicts)


def _reject_manifest(manifest: str, conflicts: list[str]) -> None:
    """Exit with a usable message when the manifest would overwrite data."""
    if not conflicts:
        return
    print(
        f"error: --manifest {manifest} resolves onto "
        f"{', '.join(sorted(set(conflicts)))}. Writing the manifest there "
        f"would overwrite data; choose a path outside the input and output.",
        file=sys.stderr,
    )
    sys.exit(2)


def _sum_counters(reports) -> dict:
    """Add up each file's backend policy counters."""
    total: dict = {}
    for r in reports:
        for key, value in getattr(r, "backend_counters", {}).items():
            total[key] = total.get(key, 0) + value
    return total


def _sum_requests(reports) -> dict:
    total: dict = {}
    for r in reports:
        for key, value in r.requests.items():
            total[key] = total.get(key, 0) + value
    return total


def _sum_slot_scores(reports) -> dict:
    from mlnorm.runners import add_slot_scores

    total: dict = {}
    for r in reports:
        add_slot_scores(total, r.slot_scores)
    return total


def _collect_artifact_info(nz, lang: str) -> dict:
    """Describe the artifact the backend actually loaded, for the manifest."""
    info: dict = {"requested_lang": lang}
    try:
        backend = nz._ensure_backend()
        info["backend"] = getattr(backend, "name", None)
        describe = getattr(backend, "describe_source", None)
        if not callable(describe):
            return info

        # "auto" is never an artifact name: under language detection the
        # backend may have loaded several dictionaries, and none of them is
        # called "auto". Ask the backend what it actually holds, and fall back
        # to the requested language for backends that cannot say.
        loaded = getattr(backend, "loaded_languages", None)
        langs = list(loaded()) if callable(loaded) else []
        if not langs and lang and lang != "auto":
            langs = [lang]

        artifacts = {}
        for resolved in langs:
            src = describe(resolved)
            if src is None:
                continue
            # Keep everything the backend reported. A fixed key list was
            # shaped around dictionaries, so a checkpoint's revision,
            # tokenizer source, sentinel convention and target format were
            # collected and then dropped — leaving two runs with different
            # models recorded identically.
            entry = dict(src)
            path = src.get("path")
            if src.get("sha256"):
                # The content the backend loaded (MFR), not the file as it is
                # now: it may have been replaced since.
                entry["checksum"] = f"sha256:{src['sha256']}"
            elif path and os.path.isfile(path):
                h = hashlib.sha256()
                with open(path, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                entry["checksum"] = f"sha256:{h.hexdigest()}"
            artifacts[resolved] = entry

        info["languages_loaded"] = sorted(artifacts)
        info["artifacts"] = artifacts
        # Single-language runs keep the flat key they have always had.
        if len(artifacts) == 1:
            info["artifact"] = next(iter(artifacts.values()))
        elif not artifacts:
            info["artifact"] = None
    except Exception as exc:                                  # noqa: BLE001
        # A manifest is a record, not a gate: never fail the run over it.
        info["artifact_error"] = str(exc)
    return info


# CLI options recorded in a trace header (paths and switches; nothing secret).
_TRACE_COMMAND_KEYS = (
    "input", "output", "input_dir", "output_dir", "glob", "lang", "backend",
    "backend_config", "strip_punct", "split_sentences", "max_tokens",
    "protect_tokens", "order", "require_ids", "batch_sentences",
    "batch_tokens", "abstain_below", "abstain_margin", "manifest",
)


def _check_trace_path(args) -> None:
    """The trace directory must not overlap the run's inputs and outputs."""
    from mlnorm.llm_trace import LlmTraceError
    trace = os.path.realpath(args.llm_trace_dir)
    for label in ("input", "output", "manifest"):
        path = getattr(args, label, None)
        if not path:
            continue
        real = os.path.realpath(path)
        if real == trace or real.startswith(trace + os.sep):
            raise LlmTraceError(
                f"--llm-trace-dir {args.llm_trace_dir} would hold --{label} "
                f"{path}; use a separate directory")
    for label in ("input_dir", "output_dir"):
        path = getattr(args, label, None)
        if not path:
            continue
        root = os.path.realpath(path)
        if trace == root or trace.startswith(root + os.sep) or root.startswith(trace + os.sep):
            raise LlmTraceError(
                f"--llm-trace-dir {args.llm_trace_dir} overlaps "
                f"--{label.replace('_', '-')} {path}; use a separate directory")


def _open_llm_trace(args, nz):
    """
    Validate and open the trace before inference, or exit 2.

    Refused: a backend other than ``llm``, an LLM provider whose adapter does
    not report the SDK response, a directory that is not new/empty or that
    overlaps the run's files, and one that cannot be written.
    """
    from mlnorm.backends.llm.parsing import TOKEN_SCHEMA_VERSION
    from mlnorm.backends.llm.prompts import TOKEN_PROMPT_VERSION, TOKEN_PROTOCOL
    from mlnorm.backends.llm.slot_scores import TOKEN_SLOT_SCORE_VERSION
    from mlnorm.llm_trace import (
        TRACE_FORMAT, LlmTraceError, TraceWriter, backend_settings,
    )
    from mlnorm.normalizer import _check_traceable

    try:
        backend = nz._ensure_backend()
        _check_traceable(backend)
        _check_trace_path(args)
        # The checksum follows the manifest's rule: recorded only when the
        # file is shown to hold no credential, withheld with the reason else.
        config_record = _manifest_backend_config(getattr(args, "backend_config", None)) or {}
        checksum = config_record.get("checksum")
        header = {
            "command": {k: getattr(args, k, None) for k in _TRACE_COMMAND_KEYS
                        if hasattr(args, k)},
            "backend": "llm",
            "backend_config_sha256": checksum.split(":", 1)[1] if checksum else None,
            "backend_settings": backend_settings(backend.cfg),
            "versions": {"trace_format": TRACE_FORMAT, "mlnorm": _version(),
                         "prompt": TOKEN_PROMPT_VERSION, "protocol": TOKEN_PROTOCOL,
                         "schema": TOKEN_SCHEMA_VERSION,
                         **({"slot_score": TOKEN_SLOT_SCORE_VERSION}
                            if backend.cfg.scoring == "slot_logprobs" else {})},
            "observability": {
                "text": "response.text is exactly what the provider adapter "
                        "handed to the pipeline; provider_metadata."
                        "message_content says whether the SDK's "
                        "message.content was identical and holds it if not.",
                "attempts": "response.attempts lists the provider.complete() "
                            "calls mlnorm made for one request (max_retries, "
                            "transient failures only), with error class and "
                            "wait. mlnorm builds its SDK clients with "
                            "max_retries=0, so each is one SDK call "
                            "(provider_metadata.sdk_client_max_retries shows "
                            "what the client had); HTTP-level detail below "
                            "the SDK is not observed.",
                "recovery": "a rejected response (incomplete or invalid) is "
                            "never cached or partly used; request.recovery "
                            "marks retries ('.retryN') and split parts "
                            "('.splitK') of the rejected request.",
                "cache": "source=cache marks a cache hit, never an API call; "
                         "a cached response's id, returned model and "
                         "fingerprint are unknown.",
            },
        }
        if "checksum_withheld" in config_record:
            header["backend_config_checksum_withheld"] = config_record["checksum_withheld"]
        writer = TraceWriter(args.llm_trace_dir, header=header)
    except LlmTraceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
    print(f"  llm trace → {writer.directory} (run {writer.run_id})")
    return writer


def _finish_llm_trace(trace, status: str, reason) -> Optional[dict]:
    """
    Close the trace; its reference and final state go into the manifest.

    *reason* is the run's exception (recorded by type — and message only for
    mlnorm's own errors, see ``describe_exception``) or a message of ours.
    """
    if trace is None:
        return None
    from mlnorm.llm_trace import TRACE_FORMAT, LlmTraceError, describe_exception
    info = {"dir": trace.directory, "format": TRACE_FORMAT,
            "run_id": trace.run_id, "status": status}
    if isinstance(reason, BaseException):
        reason = describe_exception(reason)
    try:
        trace.finish(status, reason)
    except LlmTraceError as exc:
        info.update(status="finalize_failed", error=str(exc))
        print(f"error: {exc}", file=sys.stderr)
    return info


def _run_normalize_tokens(args: argparse.Namespace) -> None:
    """Normalize pre-tokenized sentences from JSONL file(s)."""

    # Validate mutually exclusive modes
    has_file = args.input is not None
    has_dir = getattr(args, "input_dir", None) is not None
    if has_file == has_dir:
        print("error: specify either --input/--output (single file) "
              "or --input-dir/--output-dir (directory), not both",
              file=sys.stderr)
        sys.exit(2)

    if has_file and not args.output:
        print("error: --output is required with --input", file=sys.stderr)
        sys.exit(2)
    if has_dir and not args.output_dir:
        print("error: --output-dir is required with --input-dir",
              file=sys.stderr)
        sys.exit(2)

    checkpoint = getattr(args, "checkpoint", None)
    resume_checkpoint = getattr(args, "resume_checkpoint", None)
    if (checkpoint or resume_checkpoint) and not has_file:
        print("error: --checkpoint/--resume-checkpoint need --input/--output "
              "(single-file mode)", file=sys.stderr)
        sys.exit(2)
    if resume_checkpoint and not checkpoint:
        print("error: --resume-checkpoint needs --checkpoint (a new path for "
              "this attempt)", file=sys.stderr)
        sys.exit(2)
    if checkpoint:
        others = [args.input, args.output, getattr(args, "manifest", None), resume_checkpoint]
        if any(o and os.path.realpath(o) == os.path.realpath(checkpoint) for o in others):
            print(f"error: --checkpoint {checkpoint} resolves onto another file "
                  f"of this run", file=sys.stderr)
            sys.exit(2)

    ufal_trace_path = getattr(args, "ufal_trace", None)
    if ufal_trace_path:
        problem = None
        if not has_file:
            problem = "--ufal-trace needs --input/--output (single-file mode)"
        elif args.backend != "ufal":
            problem = "--ufal-trace is for --backend ufal"
        elif os.path.lexists(ufal_trace_path):
            problem = f"--ufal-trace {ufal_trace_path} already exists; use a new path"
        else:
            for other in (args.input, args.output, getattr(args, "manifest", None),
                          checkpoint, resume_checkpoint):
                if other and os.path.realpath(other) == os.path.realpath(ufal_trace_path):
                    problem = (f"--ufal-trace {ufal_trace_path} resolves onto another "
                               f"file of this run")
                    break
        if problem:
            print(f"error: {problem}", file=sys.stderr)
            sys.exit(2)
    previous_traces = getattr(args, "ufal_trace_previous", None) or []
    if previous_traces:
        problem = None
        if not (ufal_trace_path and resume_checkpoint):
            problem = "--ufal-trace-previous needs --ufal-trace and --resume-checkpoint"
        else:
            written = [args.output, getattr(args, "manifest", None), checkpoint,
                       ufal_trace_path]
            for previous in previous_traces:
                if not os.path.isfile(previous):
                    problem = f"--ufal-trace-previous {previous}: no such file"
                elif any(o and os.path.realpath(o) == os.path.realpath(previous)
                         for o in written):
                    problem = (f"--ufal-trace-previous {previous} resolves onto a file "
                               f"this run writes")
                if problem:
                    break
        if problem:
            print(f"error: {problem}", file=sys.stderr)
            sys.exit(2)

    # Before anything is built or written: the manifest must not land on data.
    _check_manifest_path(args)

    config = load_normalizer_config(args)
    # Pre-tokenized input never runs a segmenter, so the preflight must not
    # demand one (ja/th would otherwise be unrunnable here). This command
    # always uses the token-slot protocol, whatever the backend config's mode,
    # so the preflight checks what that protocol needs (LLM: token limits).
    # A configuration the run cannot use is reported here, before any input
    # is read or anything written.
    try:
        nz = build_normalizer(config, input_is_tokenized=True,
                              force_token_mode=True)
    except (ImportError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)

    from mlnorm.runners import (
        DEFAULT_BATCH_SENTENCES,
        DEFAULT_BATCH_TOKENS,
        FileReport,
        TokenJsonlError,
        normalize_tokens_dir,
        normalize_tokens_file,
        enumerate_token_paths,
        plan_token_jobs,
    )

    # Resolve the destinations before anything is written, so the manifest can
    # be checked against the files this run will actually touch — a root-prefix
    # test cannot see a destination that leaves its tree through a symlink.
    # Done after the normalizer exists so that a planning failure is still
    # recorded in the manifest rather than vanishing into the exit status.
    jobs = None
    plan_failure: Optional[str] = None
    if has_dir:
        try:
            jobs = plan_token_jobs(
                args.input_dir, args.output_dir,
                glob_pattern=args.glob, on_no_match=args.on_no_match,
            )
        except (FileNotFoundError, ValueError) as exc:
            plan_failure = _failure_text(exc, with_type=False)
        except Exception as exc:                              # noqa: BLE001
            plan_failure = _failure_text(exc)

    if plan_failure is not None:
        print(f"error: {plan_failure}", file=sys.stderr)
        # No authoritative destination list, but the files at stake can still
        # be enumerated — and must be, before the manifest is written. A run
        # rejected for its own reasons must not become the reason data is lost.
        touched, complete = enumerate_token_paths(
            args.input_dir, args.output_dir, glob_pattern=args.glob,
        )
        if complete:
            _check_manifest_against(args, touched)
        elif getattr(args, "manifest", None):
            # The tree could not be walked, so "nothing collides" is unproven.
            # An empty list is the absence of an answer, not a safe answer.
            print(
                f"error: could not enumerate {args.input_dir} to check "
                f"--manifest {args.manifest} for collisions; refusing to "
                f"write the manifest.",
                file=sys.stderr,
            )
            sys.exit(2)
        _safe_write_manifest(args, nz, [], ok=False, reason=plan_failure)
        sys.exit(1)

    if jobs is not None:
        touched = (
            [("input", j.src) for j in jobs]
            + [("output", j.dst) for j in jobs]
        )
    else:
        touched = [("--input", args.input), ("--output", args.output)]
    # Refuses and exits without writing: a colliding manifest is not recorded
    # by overwriting the very data it collides with.
    _check_manifest_against(args, touched)

    # Tracing is set up — and refused — before any inference: a run that was
    # asked for a trace must not run without one.
    trace = _open_llm_trace(args, nz) if getattr(args, "llm_trace_dir", None) else None
    ufal_trace = _open_ufal_trace(args, nz) if ufal_trace_path else None

    runner_kwargs = dict(
        lang=args.lang,
        strip_punct=args.strip_punct,
        split_sentences=args.split_sentences,
        max_tokens=args.max_tokens,
        protect_tokens=args.protect_tokens,
        order=args.order,
        batch_sentences=args.batch_sentences or DEFAULT_BATCH_SENTENCES,
        batch_tokens=args.batch_tokens or DEFAULT_BATCH_TOKENS,
        require_ids=args.require_ids,
    )
    if trace is not None:
        runner_kwargs["trace"] = trace
    if checkpoint:
        from mlnorm.checkpoint import backend_identity
        runner_kwargs.update(
            checkpoint=checkpoint, resume_checkpoint=resume_checkpoint,
            checkpoint_identity={
                "backend": backend_identity(
                    nz, _backend_config_snapshot(getattr(args, "backend_config", None)),
                    lang=args.lang),
                # Options that change predictions; device/paths do not.
                "normalizer": {name: getattr(args, name) for name in (
                    "backend", "bias", "casing", "abstain_below", "abstain_margin",
                    "batch_size", "dict_validation", "lambda_freq", "oov_penalty",
                    "enhance", "merge_repair", "model_path") if hasattr(args, name)},
                "token_abstention": _token_abstention(nz),
            })
    if ufal_trace is not None:
        writer, linker = ufal_trace
        if checkpoint:
            # Each commit names the trace that holds its attempts.
            runner_kwargs["checkpoint_trace_ref"] = {"ufal_trace": {
                "path": os.path.abspath(writer.path), "trace_id": writer.trace_id}}
        if resume_checkpoint:
            runner_kwargs["on_restored"] = _restored_to_trace(writer, linker, args.lang)

    reports: list[FileReport] = []
    total = 0
    failure: Optional[str] = None
    failure_exc: Optional[BaseException] = None
    try:
        if has_dir:
            total = normalize_tokens_dir(
                nz, args.input_dir, args.output_dir,
                glob_pattern=args.glob,
                on_no_match=args.on_no_match,
                reports=reports,
                **runner_kwargs,
            )
            destination = args.output_dir
        else:
            rep = FileReport(args.input, args.output)
            reports.append(rep)
            total = normalize_tokens_file(
                nz, args.input, args.output, report=rep, **runner_kwargs,
            )
            destination = args.output
    except (FileNotFoundError, ValueError, TokenJsonlError) as exc:
        failure = _failure_text(exc, with_type=False)
        failure_exc = exc
    except Exception as exc:                                  # noqa: BLE001
        # Anything else — a backend RuntimeError, an OSError mid-write, a
        # provider's authentication error — is still a failed run. Leaving
        # the previous manifest in place would let it claim ok=true for work
        # that never finished.
        failure = _failure_text(exc)
        failure_exc = exc
    except BaseException as exc:                              # Ctrl-C, SystemExit
        reason = f"{type(exc).__name__}: {exc}" or type(exc).__name__
        trace_info = _finish_llm_trace(trace, "interrupted", exc)
        _safe_write_manifest(
            args, nz, reports, ok=False, reason=reason, trace_info=trace_info,
            ufal_trace=_finish_ufal_trace(ufal_trace, nz),
        )
        raise

    # "Nothing was written" is a failure too: a wrong path or an empty input is
    # a result the caller has to see, not a completed run. Decide the outcome
    # *before* recording it, so the manifest cannot claim success while the
    # process exits non-zero.
    if failure is None and total == 0:
        failure = "no records were written"

    trace_info = _finish_llm_trace(
        trace, "completed" if failure is None else "failed",
        failure_exc if failure_exc is not None else failure,
    )
    if trace_info is not None and trace_info["status"] == "finalize_failed" and failure is None:
        failure = f"LlmTraceError: {trace_info['error']}"

    ufal_trace_info = _finish_ufal_trace(ufal_trace, nz)
    if ufal_trace_info is not None and "error" in ufal_trace_info and failure is None:
        # A run asked for a trace must not report success without one.
        failure = f"UfalTraceError: {ufal_trace_info['error']}"
    _safe_write_manifest(args, nz, reports, ok=failure is None, reason=failure,
                         trace_info=trace_info, ufal_trace=ufal_trace_info)
    if (failure is None and ufal_trace_info is not None
            and ufal_trace_info.get("replay_complete") is False):
        print(f"warning: --ufal-trace: {ufal_trace_info['restored_slots'] - ufal_trace_info['restored_slots_linked']} "
              f"restored slot(s) are not linked to an earlier trace "
              f"(replay_complete=false); see the trace summary", file=sys.stderr)

    if failure is not None:
        print(f"error: {failure}", file=sys.stderr)
        sys.exit(1)

    n_files = len(reports)
    n_empty = sum(1 for r in reports if r.status == "empty")
    changed = sum(r.changed_tokens for r in reports)
    tokens = sum(r.tokens for r in reports)

    if has_dir:
        print(f"\nDone. {total} record(s) in {n_files} file(s) → {destination}")
    else:
        print(f"Wrote {total} record(s) to {destination}")
    print(f"  {tokens} token(s), {changed} changed"
          + (f", {n_empty} file(s) had no records" if n_empty else ""))


# Shared with normalize and normalize-dataset (mlnorm.cli.errors).
_raised_outside_mlnorm = raised_outside_mlnorm
_failure_text = failure_text


def _open_ufal_trace(args, nz):
    """
    Open the --ufal-trace file, attach it to the UFAL backend, and link the
    earlier traces of a resumed run (``--ufal-trace-previous``).

    Returns ``(writer, linker)``; *linker* is None unless the run resumes.
    Anything wrong with an earlier trace — unreadable, another format, other
    settings, or a trace the checkpoint never names — stops here, before any
    inference (exit 2).
    """
    from mlnorm.backends.ufal.generation_policy import DECODE_VALIDATION_POLICY
    from mlnorm.backends.ufal.trace import (
        TraceLinker, UfalTraceError, UfalTraceWriter, read_trace,
    )
    from mlnorm.checkpoint import CheckpointError, file_sha256, read_checkpoint

    backend = nz._ensure_backend()
    config = _manifest_backend_config(getattr(args, "backend_config", None))
    settings = {
        "input_sha256": file_sha256(args.input),
        "lang": args.lang,
        # By content: a config with a comment has no file checksum.
        "backend_config_content_sha256": (
            None if not config or "content" not in config else hashlib.sha256(
                json.dumps(config["content"], sort_keys=True, ensure_ascii=False,
                           separators=(",", ":")).encode("utf-8")).hexdigest()),
        "decode_validation_policy": DECODE_VALIDATION_POLICY,
        "generation_failures": getattr(backend, "_generation_failures", None),
        "decoder_retry_max_length": getattr(backend, "_decoder_retry_max_length", None),
    }
    resume = getattr(args, "resume_checkpoint", None)
    linker = None
    if resume:
        try:
            previous = [read_trace(p, allow_partial_tail=True)
                        for p in (getattr(args, "ufal_trace_previous", None) or [])]
            linker = TraceLinker(previous, settings)
            # Every earlier trace given must be one the checkpoint names. The
            # runner verifies the checkpoint itself before restoring anything.
            named = set() if not previous else {
                ((c.get("trace") or {}).get("ufal_trace") or {}).get("trace_id")
                for c in read_checkpoint(resume, {}, partial=True).commits
                if isinstance(c.get("trace"), dict)
                and isinstance(c["trace"].get("ufal_trace"), dict)
            }
            for trace_id, trace in linker.traces.items():
                if trace_id not in named:
                    raise UfalTraceError(
                        f"{trace.path}: trace {trace_id} committed nothing to "
                        f"--resume-checkpoint {resume}")
        except (UfalTraceError, CheckpointError) as exc:
            print(f"error: --ufal-trace-previous: {exc}", file=sys.stderr)
            sys.exit(2)
    header = {
        "input": os.path.abspath(args.input),
        "output": os.path.abspath(args.output),
        **settings,
        "backend_config": config,
        "checkpoint": (os.path.abspath(args.checkpoint)
                       if getattr(args, "checkpoint", None) else None),
        "resume_checkpoint": os.path.abspath(resume) if resume else None,
        "previous_traces": linker.references() if linker is not None else [],
    }
    try:
        writer = UfalTraceWriter(args.ufal_trace, header)
    except UfalTraceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
    backend.set_trace(writer)
    return writer, linker


def _restored_to_trace(writer, linker, lang):
    """The runner's on_restored hook: one ``restored`` line per restored slot."""
    def on_restored(record, tokens, slot_status, commit):
        values = slot_status["values"] if slot_status is not None else None
        for slot, (raw, token) in enumerate(zip(record["tokens"], tokens)):
            status = values[slot] if values is not None else None
            writer.restored({
                "lang": lang, "sentence_idx": record["sentence_idx"], "slot": slot,
                "raw": raw, "token": token, "status": status,
                **linker.link(record["sentence_idx"], slot, status, commit),
            })
    return on_restored


def _finish_ufal_trace(ufal_trace, nz) -> Optional[dict]:
    """Close the --ufal-trace file; what the manifest records about it."""
    if ufal_trace is None:
        return None
    writer, linker = ufal_trace
    backend = getattr(nz, "_backend", None)
    if backend is not None and hasattr(backend, "set_trace"):
        backend.set_trace(None)
    info = {"path": os.path.abspath(writer.path), "trace_id": writer.trace_id}
    try:
        summary = writer.close(
            {"previous_traces": linker.references() if linker is not None else []})
        from mlnorm.checkpoint import file_sha256
        return {**info, **summary, "sha256": file_sha256(writer.path)}
    except OSError as exc:
        return {**info, "attempts": writer.attempts,
                "error": f"{type(exc).__name__}: {exc}"}


def _safe_write_manifest(
    args, nz, reports, *, ok: bool, reason: Optional[str] = None,
    trace_info: Optional[dict] = None, ufal_trace: Optional[dict] = None,
) -> None:
    """
    Write the manifest, never raising.

    On the failure path the manifest is a record of what went wrong; a second
    problem while writing it must not replace the first in the exit status.
    """
    try:
        _write_manifest(args, nz, reports, ok=ok, reason=reason,
                        trace_info=trace_info, ufal_trace=ufal_trace)
    except Exception as exc:                                  # noqa: BLE001
        print(f"warning: could not write manifest: "
              f"{type(exc).__name__}: {exc}", file=sys.stderr)


def _write_manifest(
    args, nz, reports, *, ok: bool, reason: Optional[str] = None,
    trace_info: Optional[dict] = None, ufal_trace: Optional[dict] = None,
) -> None:
    """
    Write the run manifest, if one was requested.

    Everything needed to repeat the run goes in, and the two kinds of value
    are kept apart: ``requested`` is what the caller typed, ``resolved`` is
    what the run actually used. A batch size of ``null`` in ``requested`` and
    ``2000`` in ``resolved`` is the difference between "unset" and "defaulted",
    which a single merged view cannot express.

    The backend config is snapshotted by content, not referenced by path. The
    wrapper script builds its config in a temp file and deletes it on exit, so
    a recorded path alone describes a file that no longer exists. Credentials
    are left out of that snapshot (see :func:`_manifest_backend_config`).
    """
    if not getattr(args, "manifest", None):
        return

    from mlnorm.runners import DEFAULT_BATCH_SENTENCES, DEFAULT_BATCH_TOKENS

    # Exactly as given on the command line: None means "not specified".
    requested = {
        name: getattr(args, name) for name in (
            "lang", "backend", "strip_punct", "protect_tokens",
            "split_sentences", "max_tokens", "order", "require_ids",
            "batch_sentences", "batch_tokens",
            "bias", "casing", "abstain_below", "abstain_margin",
            "batch_size", "device", "dict_validation", "lambda_freq",
            "oov_penalty", "enhance", "merge_repair", "model_path",
            "backend_config",
        ) if hasattr(args, name)
    }

    # What the run used, after defaults and profile resolution.
    auto_lang = (args.lang or getattr(nz, "default_lang", None)) == "auto"
    resolved: dict = {
        "lang": args.lang or getattr(nz, "default_lang", None),
        "batch_sentences": args.batch_sentences or DEFAULT_BATCH_SENTENCES,
        "batch_tokens": args.batch_tokens or DEFAULT_BATCH_TOKENS,
        # Language detection makes a record's prediction depend on its own
        # text, so the runner keeps each file on one call. Recorded because it
        # changes how the batch options behave, not whether they were set.
        "batching_disabled_for_auto_lang": auto_lang,
        # The execution contract this run enforced. A COPY standing in for a
        # failed call, or a synthesised id, would make a run look complete
        # when it was not; recording the policy says which guarantees hold.
        "require_ids": bool(getattr(args, "require_ids", False)),
        "strict_execution": True,
    }
    resolved.update(_resolved_profile(nz, args.lang))
    resolved["token_abstention"] = _token_abstention(nz)
    resolved["backend_config"] = _manifest_backend_config(
        getattr(args, "backend_config", None)
    )
    # Recorded generation failures (UFAL, generation_failures="record") are
    # written as a per-slot status in each output record; a scorer must read
    # it. None when the run writes no status.
    backend = getattr(nz, "_backend", None)
    if getattr(backend, "slot_status_enabled", False) is True:
        from mlnorm.models import SLOT_STATUS_FIELD, SLOT_STATUS_VERSION
        resolved["slot_status"] = {"field": SLOT_STATUS_FIELD,
                                   "version": SLOT_STATUS_VERSION}
    else:
        resolved["slot_status"] = None

    manifest = {
        "ok": ok,
        "created": datetime.now(timezone.utc).isoformat(),
        "mlnorm_version": _version(),
        "paths": {
            "input": args.input or args.input_dir,
            "output": args.output or args.output_dir,
            "glob": args.glob if args.input_dir else None,
            "on_no_match": args.on_no_match if args.input_dir else None,
        },
        "command": {"requested": requested, "resolved": resolved},
        # "resources" is the backend-neutral name: for MFR these are
        # dictionaries, for UFAL they are checkpoints and tokenizers. The
        # older "dictionary" key is kept so existing readers keep working.
        "resources": _collect_artifact_info(nz, args.lang),
        "files": [r.to_dict() for r in reports],
        "totals": {
            "files": len(reports),
            "records": sum(r.records for r in reports),
            "tokens": sum(r.tokens for r in reports),
            "changed_tokens": sum(r.changed_tokens for r in reports),
            "empty_outputs": sum(r.empty_outputs for r in reports),
            # Summed from per-file counts, each taken for its own file only.
            "backend_counters": _sum_counters(reports),
            # Resume provenance: records restored from a checkpoint without
            # inference, and responses by source (provider / cache replay).
            "restored_records": sum(r.restored_records for r in reports),
            "requests": _sum_requests(reports),
        },
    }
    slot_scores = _sum_slot_scores(reports)
    if slot_scores:
        # Only with the LLM backend's scoring: slot_logprobs.
        manifest["totals"]["slot_scores"] = slot_scores
    manifest["dictionary"] = manifest["resources"]
    if trace_info is not None:
        manifest["llm_trace"] = trace_info
    if ufal_trace is not None:
        manifest["ufal_trace"] = ufal_trace
    if reason:
        manifest["reason"] = reason

    path = args.manifest
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)

    # Write a fresh file and rename it into place. Opening the destination
    # directly would write *through* a symlink or a hard link, destroying
    # whatever shares the inode; replacing the name leaves the other name's
    # content intact. O_EXCL means the temp name is never an existing link
    # either, and the rename keeps a crash from leaving a half-written record.
    tmp_path = f"{path}.tmp-{os.getpid()}"
    try:
        fd = os.open(tmp_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)
        except BaseException:
            os.unlink(tmp_path)
            raise
        os.replace(tmp_path, path)
    except OSError as exc:
        print(f"warning: could not write manifest {path}: {exc}",
              file=sys.stderr)
        return
    print(f"  manifest → {path}")


def _token_abstention(nz) -> Optional[dict]:
    """The abstain_below token mode uses and its source (LLM precedence)."""
    try:
        backend = nz._ensure_backend()
        effective = getattr(backend, "effective_abstain_below", None)
        if callable(effective):
            value, source = effective(getattr(nz, "abstain_below", None))
        else:
            value = getattr(nz, "abstain_below", None)
            source = "normalizer" if value is not None else None
        return {"abstain_below": value, "source": source,
                "abstain_margin": getattr(nz, "abstain_margin", None)}
    except Exception as exc:                                  # noqa: BLE001
        return {"error": f"{type(exc).__name__}"}


def _resolved_profile(nz, lang: Optional[str]) -> dict:
    """
    The prediction-affecting settings as the Normalizer resolved them.

    ``bias`` and ``casing`` default to None on the command line but always have
    a concrete value at inference time, taken from the language profile. The
    null is what the caller omitted; this is what ran.
    """
    out: dict = {}
    try:
        effective = lang or getattr(nz, "default_lang", None)
        out["bias_requested"] = getattr(nz, "bias", None)
        out["casing_requested"] = getattr(nz, "casing", None)
        if effective and effective != "auto":
            from mlnorm.profiles import get_profile
            profile = get_profile(
                effective,
                bias=getattr(nz, "bias", None),
                casing=getattr(nz, "casing", None),
            )
            out["bias"] = getattr(profile, "bias", None)
            out["casing"] = getattr(profile, "casing", None)
        else:
            # Under detection there is no single resolved value to record. The
            # runner keeps each file on one backend call, so the language — and
            # with it the profile — is resolved once per file, not per record.
            out["bias"] = None
            out["casing"] = None
            out["profile_resolved_per_file"] = True
    except Exception as exc:                                  # noqa: BLE001
        out["profile_error"] = f"{type(exc).__name__}: {exc}"
    return out


#: Backend config fields that hold a credential value. Neither the value nor
#: the file's checksum is recorded, at any depth: a cascade stage carries its
#: own backend's settings, an LLM key among them.
_CREDENTIAL_KEYS = frozenset({"api_key"})

#: URL fields recorded without user info, query and fragment, which can carry
#: a credential — as the LLM trace records the endpoint.
_URL_KEYS = frozenset({"endpoint"})

_REDACTION_NOTE = ("credential values are not recorded: api_key is left out, "
                   "and an endpoint keeps only scheme, host and path")

# Why a parsed config's checksum is not recorded. A checksum fingerprints the
# whole file, so it is recorded only when the recorded content accounts for
# all of it: nothing redacted, no value hidden from the parse, no comment.
_WITHHELD_CREDENTIAL = "the file holds a credential"
_WITHHELD_HIDDEN = ("a value in the file is replaced by a duplicate key or a "
                    "merge, so the recorded content does not show it")
_WITHHELD_COMMENT = ("the file has a '#' (a comment), which is not recorded "
                     "and cannot be checked for credentials")


def _url_without_credentials(url: str) -> str:
    """*url* without user info, query and fragment; unchanged if it has none."""
    from urllib.parse import urlsplit, urlunsplit
    try:
        parts = urlsplit(url)
    except ValueError:
        return "<unparseable endpoint>"
    if "@" not in parts.netloc and not parts.query and not parts.fragment:
        return url
    host = parts.netloc.rsplit("@", 1)[-1]
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def _redact_credentials(value, where: str = ""):
    """
    A copy of *value* without its credential values, and the fields changed.

    Field names are dotted paths with list indexes (``stages[1].api_key``).
    A credential field set to null or an empty string holds no credential and
    is kept.
    """
    if isinstance(value, dict):
        out: dict = {}
        removed: list[str] = []
        for key, item in value.items():
            name = f"{where}.{key}" if where else str(key)
            if key in _CREDENTIAL_KEYS and item not in (None, ""):
                removed.append(name)
                continue
            if key in _URL_KEYS and isinstance(item, str):
                clean = _url_without_credentials(item)
                if clean != item:
                    out[key] = clean
                    removed.append(name)
                    continue
            out[key], inner = _redact_credentials(item, name)
            removed.extend(inner)
        return out, removed
    if isinstance(value, list):
        items, removed = [], []
        for i, item in enumerate(value):
            copy, inner = _redact_credentials(item, f"{where}[{i}]")
            items.append(copy)
            removed.extend(inner)
        return items, removed
    return value, []


def _load_yaml_accounting(text: str):
    """
    Parse *text* as ``yaml.safe_load`` does, and say whether the result
    leaves out a value written in the file.

    A later duplicate key, or an explicit key over a merged one (``<<``),
    replaces a value that the file still holds — ``api_key: <key>`` followed
    by ``api_key: null`` parses as null. Seen per mapping, after merges are
    flattened: fewer keys than written pairs means a value was replaced.
    """
    import yaml

    class _AccountingLoader(yaml.SafeLoader):
        replaced = False

        def construct_mapping(self, node, deep=False):
            mapping = super().construct_mapping(node, deep=deep)
            if len(mapping) < len(node.value):        # flattened pairs
                self.replaced = True
            return mapping

    loader = _AccountingLoader(text)
    try:
        return loader.get_single_data(), loader.replaced
    finally:
        loader.dispose()


def _manifest_backend_config(path: Optional[str]) -> Optional[dict]:
    """
    The backend config as a manifest or trace header records it.

    By content as well as by path: a wrapper script builds its config in a
    temp file and deletes it on exit. Credential values are left out of the
    content (``api_key``; an endpoint's user info, query and fragment) and the
    fields listed under ``redacted``.

    The file's ``checksum`` is recorded only when the recorded content
    accounts for the whole file — nothing redacted, no value replaced by a
    duplicate key or a merge, no comment — since a digest of a file holding
    a key, even an overridden or commented-out one, lets anyone confirm a
    guessed key. Otherwise ``checksum_withheld`` says why. A file that cannot
    be read or parsed is recorded by path and a short error only: never by
    its text, never with a checksum.

    Separate from :func:`_backend_config_snapshot`, the checkpoint identity's
    input, so nothing recorded here changes what a resume compares.
    """
    if not path:
        return None
    from mlnorm.cli.normalizer_config import yaml_error_position
    snapshot: dict = {"path": path}
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as exc:
        snapshot["error"] = f"cannot be read: {exc.strerror or type(exc).__name__}"
        return snapshot
    try:
        import yaml
    except ImportError:
        snapshot["error"] = "PyYAML is not installed; the content is not recorded"
        return snapshot
    try:
        text = raw.decode("utf-8")
        content, replaced = _load_yaml_accounting(text)
    except UnicodeDecodeError:
        snapshot["error"] = "not UTF-8 text"
        return snapshot
    except yaml.YAMLError as exc:
        snapshot["error"] = f"not valid YAML{yaml_error_position(exc)}"
        return snapshot
    if content is not None and not isinstance(content, dict):
        # The run only accepts a mapping; anything else may be a bare key.
        snapshot["error"] = "the YAML root is not a mapping; the content is not recorded"
        return snapshot
    content, removed = _redact_credentials(content)
    withheld = [reason for reason, applies in (
        (_WITHHELD_CREDENTIAL, bool(removed)),
        (_WITHHELD_HIDDEN, replaced),
        (_WITHHELD_COMMENT, "#" in text),
    ) if applies]
    if not withheld:
        snapshot["checksum"] = f"sha256:{hashlib.sha256(raw).hexdigest()}"
    snapshot["content"] = content
    if removed:
        snapshot["redacted"] = {"fields": removed, "note": _REDACTION_NOTE}
    if withheld:
        snapshot["checksum_withheld"] = "; ".join(withheld)
    return snapshot


def _backend_config_snapshot(path: Optional[str]) -> Optional[dict]:
    """
    The backend config file as the checkpoint identity reads it.

    Input to :func:`mlnorm.checkpoint.backend_identity` only, kept exactly as
    it was so existing checkpoints still match: for a backend without a
    resolved config object, the identity is the parsed content minus the
    operational keys (credentials among them). Never written to a manifest
    or a trace — :func:`_manifest_backend_config` is the record. The CLI
    builds the normalizer from this file first, which needs PyYAML, so the
    ``content_text`` fallback is not reached from ``normalize-tokens``.
    """
    if not path:
        return None
    snapshot: dict = {"path": path}
    try:
        with open(path, "rb") as f:
            raw = f.read()
        snapshot["checksum"] = f"sha256:{hashlib.sha256(raw).hexdigest()}"
        text = raw.decode("utf-8")
        try:
            import yaml
            snapshot["content"] = yaml.safe_load(text)
        except ImportError:
            snapshot["content_text"] = text
    except OSError as exc:
        snapshot["error"] = str(exc)
    return snapshot


def _version() -> Optional[str]:
    from mlnorm.resource_registry import installed_version
    return installed_version()
