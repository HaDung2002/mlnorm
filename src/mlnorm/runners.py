"""
Filesystem runners — normalize datasets, JSONL files, and directories.

These are thin orchestration wrappers around the core Normalizer API.
They handle file I/O, directory walking, and format conversion, but
delegate all normalization logic to Normalizer.normalize(),
Normalizer.normalize_tokens(), etc.

Usage:
    from mlnorm import Normalizer
    from mlnorm.runners import normalize_dataset, normalize_tokens_file

    nz = Normalizer(lang="vi", backend="ufal")
    normalize_dataset(nz, "data/raw", "data/norm", "conllu")
    normalize_tokens_file(nz, "in.jsonl", "out.jsonl")
"""

from __future__ import annotations

import itertools
import json
import logging
import os
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Optional

from mlnorm.models import (
    GENERATION_FAILURES,
    SLOT_STATUS_FIELD,
    SLOT_STATUS_OK,
    SLOT_STATUS_VERSION,
)

if TYPE_CHECKING:
    from mlnorm.normalizer import Normalizer

logger = logging.getLogger(__name__)

# Records normalized per fused backend call in the text-level path. Bounded so
# that a large file does not build one enormous batch.
_TEXT_BATCH_SIZE = 64


def normalize_dataset(
    nz: Normalizer,
    input_dir: str,
    output_dir: str,
    file_format: str,
    *,
    text_field: str = "text",
    token_level: bool = False,
    split_sentences: bool = False,
    save_alignment: bool = False,
    lang: Optional[str] = None,
) -> int:
    """
    Normalize all files in a dataset directory, preserving structure.

    Recursively finds files matching *file_format* under *input_dir*,
    extracts text records, normalizes them, and writes output files to
    *output_dir* with the same directory layout and file format.

    Args:
        nz: A configured Normalizer instance.
        input_dir: Root directory containing dataset files.
        output_dir: Destination directory (mirrors input structure).
        file_format: One of "conllu", "csv", "vlsp-txt", "text".
        text_field: Column name for CSV format (default: "text").
        token_level: If True and format supports it (conllu), normalize
            individual tokens instead of full sentences.
        split_sentences: If True, split long text into individual
            sentences before normalization and merge back. Useful for
            datasets with paragraph-length text (e.g. VNTC) to stay
            within model byte budgets.
        save_alignment: If True, write a token-level alignment JSONL
            file alongside each output file. Records per-token
            normalizer decisions before text reconstruction.
        lang: Override language code.

    Returns:
        Total number of text records normalized.

    Usage:
        nz = Normalizer(lang="vi", backend="ufal")
        n = normalize_dataset(nz, "data/raw", "data/norm", "conllu")
        print(f"Normalized {n} sentences")

        # Token-level for CoNLL-U
        n = normalize_dataset(
            nz, "data/raw", "data/norm", "conllu", token_level=True,
        )

        # Split long paragraphs into sentences first
        n = normalize_dataset(
            nz, "data/raw", "data/norm", "vlsp-txt", split_sentences=True,
        )

        # Save per-token alignment alongside output
        n = normalize_dataset(
            nz, "data/raw", "data/norm", "vlsp-txt", save_alignment=True,
        )
    """
    from mlnorm.dataset_io import get_dataset_io, collect_files

    dataset_io = get_dataset_io(
        file_format, text_field=text_field, token_level=token_level,
    )
    files = collect_files(input_dir, dataset_io)

    input_dir_abs = os.path.abspath(input_dir)
    output_dir_abs = os.path.abspath(output_dir)

    is_token = dataset_io.granularity == "token"

    # When split_sentences is enabled, override context_unit so the
    # tokenizer splits on sentence-ending punctuation (.!?) instead of
    # treating the whole paragraph as one unit.
    ctx_unit = "sentence" if split_sentences else None

    # Warn once if alignment fidelity is not native
    if save_alignment:
        backend = nz._ensure_backend()
        fidelity = backend.get_alignment_fidelity()
        if fidelity == "derived":
            logger.warning(
                "Alignment fidelity is '%s' — token-level alignment is "
                "heuristically derived (e.g. via DP bridge) and may not be "
                "exact. Review alignment results with caution.",
                fidelity,
            )
        elif fidelity == "unavailable":
            logger.warning(
                "Backend does not provide token-level alignment. "
                "Alignment sidecar will be empty or inaccurate.",
            )

    total = 0
    for fpath in files:
        records = dataset_io.read(fpath)
        if not records:
            continue

        alignment: list[dict] = [] if save_alignment else None

        if is_token:
            # Group token records by sentence so the backend sees
            # full sentence context (critical for UFAL sentinel
            # wrapping and LLM token-mode prompts).
            by_sentence: dict[int, list] = defaultdict(list)
            for rec in records:
                sent_idx = rec.sentence_index if rec.sentence_index is not None else 0
                by_sentence[sent_idx].append(rec)

            _normalize_token_batch(
                nz, by_sentence, lang=lang, collect_alignment=alignment,
            )
        else:
            # One fused backend call per chunk of records, rather than one
            # per record: GPU backends batch across records and the LLM
            # backend's per-call sentence batching actually engages.
            active = [rec for rec in records if rec.text.strip()]
            for start in range(0, len(active), _TEXT_BATCH_SIZE):
                chunk = active[start:start + _TEXT_BATCH_SIZE]
                results = nz.normalize_batch(
                    [rec.text for rec in chunk],
                    lang=lang, context_unit=ctx_unit,
                    collect_alignment=alignment,
                )
                for rec, result in zip(chunk, results):
                    rec.text = result.text

        rel = os.path.relpath(fpath, input_dir_abs)
        dst = os.path.join(output_dir_abs, rel)
        dataset_io.write(fpath, dst, records)
        total += len(records)

        # Write alignment file alongside the output
        if alignment:
            dst_base, _ = os.path.splitext(dst)
            alignment_path = dst_base + ".alignment.jsonl"
            os.makedirs(os.path.dirname(alignment_path), exist_ok=True)
            backend_obj = nz._ensure_backend()
            af_fidelity = backend_obj.get_alignment_fidelity()
            source_file = os.path.relpath(fpath, input_dir_abs)
            with open(alignment_path, "w", encoding="utf-8") as af:
                for record in alignment:
                    # Embed provenance metadata in each sentence record
                    record["source_file"] = source_file
                    record["backend"] = backend_obj.name
                    record["alignment_fidelity"] = af_fidelity
                    af.write(json.dumps(record, ensure_ascii=False) + "\n")
            logger.info("Alignment saved to %s (%d sentences)",
                        alignment_path, len(alignment))

        logger.info("Normalized %s: %d records", rel, len(records))

    return total


def _normalize_token_batch(
    nz: Normalizer,
    by_sentence: dict[int, list],
    *,
    lang: Optional[str] = None,
    collect_alignment: Optional[list] = None,
) -> None:
    """
    Normalize all token-level records across multiple sentences via
    ``nz.normalize_tokens()``.

    Mutates ``rec.text`` in place for each record.
    """
    sorted_keys = sorted(by_sentence)
    sentences: list[list[str]] = []
    sent_record_map: list[list] = []

    for sent_idx in sorted_keys:
        recs = by_sentence[sent_idx]
        sentences.append([r.text for r in recs])
        sent_record_map.append(recs)

    normalized, alignment_records = nz.normalize_tokens(
        sentences, lang=lang,
    )

    if collect_alignment is not None:
        # Enrich alignment records with sent_id from source TextRecords
        for si, record in enumerate(alignment_records):
            recs = sent_record_map[si]
            if recs and recs[0].sent_id is not None:
                record["sent_id"] = recs[0].sent_id
        collect_alignment.extend(alignment_records)

    for si, norm_tokens in enumerate(normalized):
        recs = sent_record_map[si]
        for ti, norm_text in enumerate(norm_tokens):
            if ti < len(recs):
                recs[ti].text = norm_text


# ---------------------------------------------------------------------------
# Pre-tokenized JSONL: validation, streaming, reporting
# ---------------------------------------------------------------------------

#: Default runner batch sizes. These bound *runner* memory and are unrelated
#: to ``--batch-size``, which is a model/backend knob: for a lookup backend
#: like MFR the backend has no batch of its own, yet the runner still has to
#: avoid holding a whole file's tokens, Token objects and predictions at once.
DEFAULT_BATCH_SENTENCES = 2_000
DEFAULT_BATCH_TOKENS = 200_000

#: Order policies for ``sentence_idx``.
ORDER_INPUT = "input"
ORDER_SENTENCE_IDX = "sentence-idx"


class TokenJsonlError(ValueError):
    """A ``.tokens.jsonl`` file violates the expected schema or id contract."""


@dataclass
class FileReport:
    """What the runner did with one input file."""

    input_path: str
    output_path: str
    status: str = "ok"            # "ok" | "empty" | "skipped" | "failed"
    records: int = 0
    tokens: int = 0
    changed_tokens: int = 0
    empty_outputs: int = 0
    reason: Optional[str] = None
    #: With --llm-trace-dir: the trace job id, and a problem writing its
    #: publication record (the output's own status is ``status``).
    trace_job: Optional[str] = None
    trace_error: Optional[str] = None
    #: Policy fallbacks the backend reported for *this* file only, e.g. MFR
    #: slots kept because ``empty_target_policy="copy"`` refused a deletion.
    #: Empty for backends that report none.
    backend_counters: dict = field(default_factory=dict)
    #: Records taken from a verified checkpoint, without inference.
    restored_records: int = 0
    #: LLM token-mode responses by source (provider / cache / no_response),
    #: failed batches included. Empty for backends that report none.
    requests: dict = field(default_factory=dict)
    #: LLM slots by the kind of their score, before abstention, with
    #: ``scoring: slot_logprobs`` only (``LlmBackend.take_slot_score_counts``):
    #: those the backend predicted for the records this run wrote. Restored
    #: records and sentences over ``max_tokens`` are not among them.
    slot_scores: dict = field(default_factory=dict)
    #: With a checkpoint: its path, the checkpoint resumed from and counts.
    checkpoint: Optional[dict] = None

    def to_dict(self) -> dict:
        d = {
            "input_path": self.input_path,
            "output_path": self.output_path,
            "status": self.status,
            "records": self.records,
            "tokens": self.tokens,
            "changed_tokens": self.changed_tokens,
            "empty_outputs": self.empty_outputs,
        }
        if self.reason:
            d["reason"] = self.reason
        if self.trace_job:
            d["trace_job"] = self.trace_job
        if self.trace_error:
            d["trace_error"] = self.trace_error
        if any(self.backend_counters.values()):
            d["backend_counters"] = dict(self.backend_counters)
        if self.checkpoint is not None:
            d["restored_records"] = self.restored_records
            d["checkpoint"] = dict(self.checkpoint)
        if self.requests:
            d["requests"] = dict(self.requests)
        if self.slot_scores:
            d["slot_scores"] = {k: dict(v) for k, v in self.slot_scores.items()}
        return d


def _take_backend_counters(nz: Normalizer) -> dict[str, int]:
    """Take-and-reset the backend's policy counters, if it keeps any."""
    backend = nz._ensure_backend()
    take = getattr(backend, "take_counters", None)
    if not callable(take):
        return {}
    return take()


def _take_request_counts(nz: Normalizer, rep: FileReport) -> None:
    """Add the backend's per-source response counts to *rep*, if it keeps any."""
    backend = nz._ensure_backend()
    # Class-level lookup: a mock backend must not look like it counts.
    if getattr(type(backend), "take_request_counts", None) is None:
        return
    for key, value in backend.take_request_counts().items():
        rep.requests[key] = rep.requests.get(key, 0) + value


def _take_slot_score_counts(nz: Normalizer) -> dict[str, dict[str, int]]:
    """Take-and-reset the backend's slots by kind of score, if it counts them."""
    backend = nz._ensure_backend()
    if getattr(type(backend), "take_slot_score_counts", None) is None:
        return {}
    return backend.take_slot_score_counts()


def add_slot_scores(total: dict, counts: dict) -> None:
    """Add one ``FileReport.slot_scores`` to *total*."""
    for group, values in counts.items():
        into = total.setdefault(group, {})
        for key, value in values.items():
            into[key] = into.get(key, 0) + value


def _validate_record(
    record: object, path: str, lineno: int, *, require_ids: bool = False,
) -> dict:
    """
    Check one decoded JSONL record, naming the file and line on failure.

    Without this a ``tokens`` string is accepted and iterated character by
    character, so ``"hi"`` silently becomes ``["h", "i"]``.

    With *require_ids*, ``sentence_idx`` must be present. A RAW→SYS workflow
    addresses a prediction by ``(file, sentence_idx, slot_index)``, so an id
    invented here would not be the one the source used.
    """
    if not isinstance(record, dict):
        raise TokenJsonlError(
            f"{path}:{lineno}: expected a JSON object, got "
            f"{type(record).__name__}"
        )
    if "tokens" not in record:
        raise TokenJsonlError(f"{path}:{lineno}: record has no 'tokens' field")
    tokens = record["tokens"]
    if isinstance(tokens, str) or not isinstance(tokens, list):
        raise TokenJsonlError(
            f"{path}:{lineno}: 'tokens' must be a list of strings, got "
            f"{type(tokens).__name__}"
        )
    for i, tok in enumerate(tokens):
        if not isinstance(tok, str):
            raise TokenJsonlError(
                f"{path}:{lineno}: tokens[{i}] must be a string, got "
                f"{type(tok).__name__}"
            )
    if "sentence_idx" in record:
        idx = record["sentence_idx"]
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise TokenJsonlError(
                f"{path}:{lineno}: 'sentence_idx' must be an integer, got "
                f"{type(idx).__name__} ({idx!r})"
            )
    elif require_ids:
        raise TokenJsonlError(
            f"{path}:{lineno}: record has no 'sentence_idx'. This workflow "
            f"addresses predictions by (file, sentence_idx, slot_index), so "
            f"ids must come from the input rather than being synthesised."
        )
    return record


def _iter_token_records(
    path: str, *, order: str = ORDER_INPUT, require_ids: bool = False,
) -> Iterator[dict]:
    """
    Yield validated records from a ``.tokens.jsonl`` file.

    Under :data:`ORDER_INPUT` this streams in file order and *rejects* ids that
    go backwards, rather than quietly reordering the file: a silent sort breaks
    any downstream link that depends on line order. Pass
    :data:`ORDER_SENTENCE_IDX` to opt into buffering and sorting.

    Duplicate ids are always an error — they make the id useless as a key.

    With *require_ids*, ``sentence_idx`` must come from the input and sorting
    is refused: identity and order are part of the RAW→SYS address, so neither
    may be invented here.
    """
    if order == ORDER_SENTENCE_IDX:
        if require_ids:
            raise TokenJsonlError(
                f"{path}: sorting by sentence_idx changes output order, which "
                f"this workflow preserves from the input. Use the default "
                f"input order, or drop the id requirement."
            )
        records = list(_iter_token_records(path, order=ORDER_INPUT + ":unchecked"))
        records.sort(key=lambda r: r["sentence_idx"])
        yield from records
        return

    check_order = not order.endswith(":unchecked")
    seen: set[int] = set()
    prev: Optional[int] = None
    auto_idx = 0

    with open(path, "r", encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TokenJsonlError(
                    f"{path}:{lineno}: invalid JSON ({exc.msg})"
                ) from exc
            record = _validate_record(
                record, path, lineno, require_ids=require_ids,
            )

            if "sentence_idx" not in record:
                # Synthesised ids must not collide with declared ones.
                while auto_idx in seen:
                    auto_idx += 1
                record["sentence_idx"] = auto_idx
            idx = record["sentence_idx"]
            if idx in seen:
                raise TokenJsonlError(
                    f"{path}:{lineno}: duplicate sentence_idx {idx}"
                )
            seen.add(idx)
            auto_idx = max(auto_idx, idx + 1)

            if check_order and prev is not None and idx < prev:
                raise TokenJsonlError(
                    f"{path}:{lineno}: sentence_idx {idx} goes backwards after "
                    f"{prev}. Output would not follow input order; pass "
                    f"order='{ORDER_SENTENCE_IDX}' to sort deliberately."
                )
            prev = idx
            yield record


def _batches(
    records: Iterator[dict], *, max_sentences: int, max_tokens: int,
) -> Iterator[list[dict]]:
    """Group records into batches bounded by record count and token count."""
    batch: list[dict] = []
    n_tokens = 0
    for record in records:
        size = len(record["tokens"])
        if batch and (
            len(batch) >= max_sentences or n_tokens + size > max_tokens
        ):
            yield batch
            batch, n_tokens = [], 0
        batch.append(record)
        n_tokens += size
    if batch:
        yield batch


def _file_id(path: str) -> Optional[tuple[int, int]]:
    """
    Identity of the *file* at *path*: ``(st_dev, st_ino)``, or None if absent.

    Path comparison cannot see a hard link — two names for one inode have
    different ``realpath``s — so identity checks go through the inode instead.
    """
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


def _slot_status_enabled(nz) -> bool:
    """Whether this run writes a per-slot status (UFAL, generation_failures=record).

    Only asks a backend that exists already, or the UFAL backend (whose
    construction loads nothing): no other backend is built earlier than it
    used to be.
    """
    backend = getattr(nz, "_backend", None)
    if backend is None and getattr(nz, "_backend_name", None) == "ufal":
        backend = nz._ensure_backend()
    return getattr(backend, "slot_status_enabled", False) is True


def _slot_status_value(values: list) -> dict:
    return {"version": SLOT_STATUS_VERSION, "values": list(values)}


def _set_slot_status(payload: dict, value: Optional[dict]) -> None:
    """Put this run's per-slot status on an output record, or none at all.

    An input record may carry a status from an earlier run; it never passes
    through, because it would describe predictions this run did not make.
    """
    if value is None:
        payload.pop(SLOT_STATUS_FIELD, None)
    else:
        payload[SLOT_STATUS_FIELD] = value


def _check_batch_status(batch: list[dict], statuses: list, path: str,
                        normalized: Optional[list] = None) -> None:
    """One status per slot of every record, each ``ok`` or a known failure;
    with *normalized*, every failed slot holds its RAW token (the marked
    fallback), so the status and the tokens describe the same result."""
    allowed = {SLOT_STATUS_OK, *GENERATION_FAILURES}
    if len(statuses) != len(batch):
        raise ValueError(
            f"{path}: {len(statuses)} slot-status list(s) for {len(batch)} record(s)")
    for i, (record, values) in enumerate(zip(batch, statuses)):
        if len(values) != len(record["tokens"]) or not set(values) <= allowed:
            raise ValueError(
                f"{path}: sentence_idx {record['sentence_idx']}: slot status "
                f"{values!r} does not match its {len(record['tokens'])} slot(s)")
        if normalized is None:
            continue
        for slot, (value, raw, out) in enumerate(
                zip(values, record["tokens"], normalized[i])):
            if value != SLOT_STATUS_OK and out != raw:
                raise ValueError(
                    f"{path}: sentence_idx {record['sentence_idx']} slot {slot}: "
                    f"status {value} but the output token is {out!r}, not the RAW "
                    f"token {raw!r}")


def _check_batch_output(
    batch: list[dict], normalized, path: str,
) -> None:
    """
    Verify a backend's output against the batch it was given, before writing.

    ``zip`` stops at the shorter side, so a backend that returned too few
    records — or too few slots in one record — would write a file that looks
    complete. Each record keeps its own id in the message: a count alone does
    not say which sentence went missing.

    Raises:
        TokenJsonlError: On a record-count, slot-count or type mismatch.
        InvalidOutputTokenError: A slot holds a NUL character (U+0000) — from
            any backend; it is never removed or replaced here.
    """
    from mlnorm.output_validity import check_output_tokens
    if len(normalized) != len(batch):
        raise TokenJsonlError(
            f"{path}: backend returned {len(normalized)} record(s) for a batch "
            f"of {len(batch)}. Slot addresses would shift."
        )
    for record, norm_tokens in zip(batch, normalized):
        idx = record.get("sentence_idx")
        if isinstance(norm_tokens, str) or not isinstance(norm_tokens, (list, tuple)):
            raise TokenJsonlError(
                f"{path}: sentence_idx={idx}: backend returned "
                f"{type(norm_tokens).__name__}, expected a list of strings."
            )
        raw_tokens = record["tokens"]
        if len(norm_tokens) != len(raw_tokens):
            raise TokenJsonlError(
                f"{path}: sentence_idx={idx}: backend returned "
                f"{len(norm_tokens)} slot(s) for {len(raw_tokens)} input "
                f"token(s). One slot per input token: a deletion is an empty "
                f"string and an expansion stays in its own slot."
            )
        for i, tok in enumerate(norm_tokens):
            if not isinstance(tok, str):
                raise TokenJsonlError(
                    f"{path}: sentence_idx={idx}: slot {i} is "
                    f"{type(tok).__name__}, expected a string."
                )
        check_output_tokens(norm_tokens, path=path, sentence_idx=idx)


def _current_umask() -> int:
    """The process umask, read without changing it where the OS allows."""
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("Umask:"):
                    return int(line.split()[1], 8)
    except (OSError, ValueError):
        pass
    mask = os.umask(0o022)
    os.umask(mask)
    return mask


def normalize_tokens_file(
    nz: Normalizer,
    input_path: str,
    output_path: str,
    *,
    lang: Optional[str] = None,
    strip_punct: bool = False,
    split_sentences: bool = False,
    max_tokens: Optional[int] = None,
    protect_tokens: bool = False,
    order: str = ORDER_INPUT,
    batch_sentences: int = DEFAULT_BATCH_SENTENCES,
    batch_tokens: int = DEFAULT_BATCH_TOKENS,
    report: Optional[FileReport] = None,
    require_ids: bool = False,
    trace=None,
    checkpoint: Optional[str] = None,
    resume_checkpoint: Optional[str] = None,
    checkpoint_identity: Optional[dict] = None,
    on_restored=None,
    checkpoint_trace_ref: Optional[dict] = None,
) -> int:
    """
    Normalize a single JSONL file of pre-tokenized sentences.

    Reads ``{"sentence_idx": N, "tokens": [...]}`` lines and writes the same
    JSONL format with normalized tokens, preserving every other field.

    Processing is **streamed in batches**: a 25-million-token file cannot be
    held in memory as records, token lists, Token objects, predictions and
    output lists simultaneously. Alignment records are not built here, since
    the output format has nowhere to put them.

    The output is written to a temporary file and renamed on success, so a
    failure part-way through cannot leave a truncated file that looks complete.

    Args:
        nz: A configured Normalizer instance.
        input_path: Path to input JSONL file.
        output_path: Path to output JSONL file. Must differ from *input_path*.
        lang: Language code.
        strip_punct: Strip leading/trailing punctuation before normalization
            and reattach after.
        split_sentences: Split long token lists into sub-sentences at
            sentence-ending punctuation before normalization.
        max_tokens: Copy sentences exceeding this token count unchanged. This
            *changes predictions*; prefer the batch limits below for memory.
        protect_tokens: Keep identity punctuation on handles, hashtags and
            URLs when *strip_punct* is set.
        order: ``"input"`` (stream in file order, reject backwards ids) or
            ``"sentence-idx"`` (buffer and sort).
        batch_sentences: Maximum records per backend call.
        batch_tokens: Maximum tokens per backend call.
        report: Optional :class:`FileReport` filled in with per-file counts.
        trace: A ``mlnorm.llm_trace.TraceWriter`` (``--llm-trace-dir``). The
            file becomes one trace job: each batch is traced through the
            Normalizer and the LLM backend, each record written to the
            temporary file is recorded, and the job ends with a publication
            record — published, or failed before publication. It never
            changes what is written.
        checkpoint: Path of a NEW result checkpoint (``mlnorm.checkpoint``):
            each batch that finishes is appended and committed there, so a
            failed file can be resumed. The output is still published only
            when the whole file succeeds.
        resume_checkpoint: A checkpoint of an earlier attempt of this same
            file. It is verified against the input, output path, options and
            *checkpoint_identity* before any inference; its committed records
            are restored without inference and copied into *checkpoint*, and
            processing continues at the first uncommitted input record.
        checkpoint_identity: Backend/normalizer settings that must match on
            resume (default: :func:`mlnorm.checkpoint.api_identity`).
        on_restored: Called as ``on_restored(record, tokens, slot_status,
            commit)`` for each record restored from *resume_checkpoint*, in
            order, after it was checked and before it is written: the input
            record, the restored output tokens, the restored per-slot status
            (``{"version", "values"}``, or ``None`` when the run writes none),
            and the checkpoint commit that holds it (its ``session`` and
            ``trace`` reference: the attempt that inferred the record). The
            CLI uses it to link restored slots in ``--ufal-trace``. An
            exception stops the run before anything is published.
        checkpoint_trace_ref: A reference stored with each commit of
            *checkpoint* (``--ufal-trace``: the trace file and its id), so a
            later resume can tell which trace holds the attempts behind each
            committed record. The LLM trace job, when there is one, takes its
            place.

    Returns:
        Number of records written.

    Raises:
        FileNotFoundError: If *input_path* does not exist.
        ValueError: If input and output resolve to the same file.
        TokenJsonlError: If a record violates the schema or id contract.
    """
    rep = report if report is not None else FileReport(input_path, output_path)

    if not os.path.isfile(input_path):
        rep.status = "failed"
        rep.reason = "input file not found"
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # realpath, not abspath: a symlink gives the same file two names, and
    # comparing names alone lets the run write its output over its own input.
    # Inode identity as well, because a hard link gives one file two names that
    # resolve differently — the same blind spot the manifest check had.
    in_id = _file_id(input_path)
    if (
        os.path.realpath(input_path) == os.path.realpath(output_path)
        or (in_id is not None and in_id == _file_id(output_path))
    ):
        rep.status = "failed"
        rep.reason = "input and output are the same file"
        raise ValueError(
            f"Refusing to write output over its own input: "
            f"{input_path} and {output_path} are the same file"
        )

    # Language detection pools text across a call, so batching would make the
    # result depend on batch boundaries. Keep "auto" on a single call.
    effective_lang = lang or nz.default_lang
    if effective_lang == "auto":
        logger.warning(
            "normalize_tokens_file: lang='auto' disables batching for %s "
            "(detection pools text per call); pass an explicit language for "
            "bounded memory.", input_path,
        )
        batch_sentences = sys.maxsize
        batch_tokens = sys.maxsize

    # Recorded generation failures are written next to the tokens, one status
    # per slot, so a scorer can tell a marked fallback from a prediction.
    status_on = _slot_status_enabled(nz)

    prefix = None
    binding = None
    if resume_checkpoint is not None and checkpoint is None:
        rep.status = "failed"
        rep.reason = "resuming needs a new checkpoint path"
        raise ValueError("resume_checkpoint requires checkpoint (a new path)")
    if checkpoint is not None:
        from mlnorm.checkpoint import (
            CheckpointError, api_identity, file_sha256, read_checkpoint,
        )
        binding = {
            "input_sha256": file_sha256(input_path),
            "output": os.path.realpath(output_path),
            "options": {
                "lang": lang, "strip_punct": strip_punct,
                "split_sentences": split_sentences, "max_tokens": max_tokens,
                "protect_tokens": protect_tokens, "order": order,
                "require_ids": require_ids, "batch_sentences": batch_sentences,
                "batch_tokens": batch_tokens,
            },
            "identity": (checkpoint_identity if checkpoint_identity is not None
                         else api_identity(nz, lang=effective_lang)),
        }
        if resume_checkpoint is not None:
            # Verified before anything is written or inferred.
            try:
                prefix = read_checkpoint(resume_checkpoint, binding)
            except CheckpointError as exc:
                rep.status = "failed"
                rep.reason = f"checkpoint: {exc}"
                raise
        rep.checkpoint = {
            "path": checkpoint, "resumed_from": resume_checkpoint,
            "restored_records": len(prefix.records) if prefix else 0,
            "ignored_uncommitted_lines": prefix.ignored_tail_lines if prefix else 0,
            "committed_records": 0, "commits": 0,
        }

    out_dir = os.path.dirname(os.path.abspath(output_path)) or "."
    os.makedirs(out_dir, exist_ok=True)
    # The temporary output is created exclusively (O_CREAT|O_EXCL, random
    # name) in the destination's directory, so it can never be — or write
    # through — a symlink or hard link that already exists, and the final
    # rename stays on one filesystem. A predictable "<output>.tmp-<pid>"
    # opened with "w" would follow such a link and truncate its target.
    try:
        fd, tmp_path = tempfile.mkstemp(
            prefix=f".{os.path.basename(output_path)}.", suffix=".tmp", dir=out_dir)
    except OSError:
        rep.status = "failed"
        rep.reason = "cannot create the temporary output file"
        raise

    written = 0
    job = None
    writer = None
    try:
        # mkstemp creates 0600; give the output the mode a newly created file
        # would get, as before.
        os.fchmod(fd, 0o666 & ~_current_umask())
        if trace is not None:
            job = trace.start_job(input_path, output_path, {
                "lang": lang, "strip_punct": strip_punct,
                "split_sentences": split_sentences, "max_tokens": max_tokens,
                "protect_tokens": protect_tokens, "order": order,
                "batch_sentences": batch_sentences, "batch_tokens": batch_tokens,
                "require_ids": require_ids, "temp_path": tmp_path,
            })
            rep.trace_job = job.job_id
        if checkpoint is not None:
            from mlnorm.checkpoint import CheckpointWriter, record_sha256
            writer = CheckpointWriter(
                checkpoint, binding, prefix=prefix,
                trace_ref=checkpoint_trace_ref if job is None else {
                    "dir": os.path.abspath(trace.directory), "run_id": trace.run_id,
                    "job_id": job.job_id})
            rep.checkpoint.update(committed_records=writer.records, commits=writer.commits,
                                  session=writer.session,
                                  version_transitions=writer.version_transitions)
            if job is not None:
                # Restored records get no request/response events: they were
                # not inferred here. This points at the attempts that were.
                job.emit("checkpoint", path=checkpoint, session=writer.session,
                         resumed_from=resume_checkpoint,
                         restored_records=len(prefix.records) if prefix else 0,
                         restored_sid_range=([prefix.records[0]["sid"], prefix.records[-1]["sid"]]
                                             if prefix and prefix.records else None),
                         source_sessions=prefix.sessions() if prefix else [],
                         version_transitions=writer.version_transitions,
                         ignored_uncommitted_lines=prefix.ignored_tail_lines if prefix else 0)
        out = os.fdopen(fd, "w", encoding="utf-8")
        fd = None                          # owned by *out* from here on
        with out:
            # Anything left over belongs to an earlier file or a batch that
            # raised; it must not be charged to this one.
            _take_backend_counters(nz)
            _take_request_counts(nz, FileReport(input_path, output_path))
            _take_slot_score_counts(nz)
            records = _iter_token_records(
                input_path, order=order, require_ids=require_ids,
            )
            if prefix is not None and prefix.records:
                # Bound to the exact input position and record, not to the
                # largest sentence_idx: IDs may be non-contiguous.
                restored = 0
                # Generation failures carried over by restored records: the
                # backend counters only see this run's inference.
                restored_failures: dict[str, int] = {}
                # The commit that holds each restored record (commits count
                # records cumulatively and are copied verbatim on resume).
                commit_ends = [(c.get("records"), c) for c in prefix.commits]
                for saved, record in zip(prefix.records, itertools.islice(records, len(prefix.records))):
                    if (saved["sid"] != record["sentence_idx"]
                            or saved["record_sha256"] != record_sha256(record)
                            or len(saved["tokens"]) != len(record["tokens"])):
                        raise CheckpointError(
                            f"checkpoint {resume_checkpoint}: record {saved['n']} "
                            f"(sentence_idx {saved['sid']}) does not match input record "
                            f"{restored} (sentence_idx {record['sentence_idx']}).")
                    raw_tokens, norm_tokens = record["tokens"], saved["tokens"]
                    saved_status = saved.get(SLOT_STATUS_FIELD)
                    if status_on != (saved_status is not None):
                        raise CheckpointError(
                            f"checkpoint {resume_checkpoint}: record {saved['n']} "
                            f"(sentence_idx {saved['sid']}) "
                            f"{'has no' if status_on else 'carries a'} per-slot "
                            f"status, but this run {'writes' if status_on else 'does not write'} "
                            f"one (generation_failures). Resume with the same settings.")
                    if saved_status is not None:
                        # A failed slot holds its RAW token as the marked
                        # fallback; anything else means status and tokens
                        # describe different results.
                        for slot, (value, raw_t, norm_t) in enumerate(
                                zip(saved_status["values"], raw_tokens, norm_tokens)):
                            if value != SLOT_STATUS_OK and norm_t != raw_t:
                                raise CheckpointError(
                                    f"checkpoint {resume_checkpoint}: record {saved['n']} "
                                    f"(sentence_idx {saved['sid']}) slot {slot}: status "
                                    f"{value} but the token is {norm_t!r}, not the RAW "
                                    f"token {raw_t!r}.")
                            if value != SLOT_STATUS_OK:
                                restored_failures[value] = restored_failures.get(value, 0) + 1
                    if on_restored is not None:
                        holder = next((c for end, c in commit_ends
                                       if isinstance(end, int) and end > saved["n"]), None)
                        on_restored(record, list(norm_tokens), saved_status,
                                    None if holder is None else {
                                        "session": holder.get("session"),
                                        "trace": holder.get("trace")})
                    rep.tokens += len(raw_tokens)
                    rep.changed_tokens += sum(1 for a, b in zip(raw_tokens, norm_tokens) if a != b)
                    rep.empty_outputs += sum(1 for t in norm_tokens if t == "")
                    payload = dict(record)
                    payload["tokens"] = norm_tokens
                    _set_slot_status(payload, saved_status)
                    out.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    restored += 1
                if restored != len(prefix.records):
                    raise CheckpointError(
                        f"checkpoint {resume_checkpoint} holds {len(prefix.records)} "
                        f"record(s), but the input has only {restored}.")
                written = rep.restored_records = restored
                if status_on:
                    rep.checkpoint["restored_generation_failures"] = restored_failures
            for batch in _batches(
                records, max_sentences=batch_sentences, max_tokens=batch_tokens,
            ):
                sentences = [r["tokens"] for r in batch]
                ids = [r["sentence_idx"] for r in batch]
                digests = ([record_sha256(r) for r in batch]
                           if writer is not None else None)
                scope = job.batch(ids) if job is not None else None
                # The corpus ids travel with the batch: a backend that
                # addresses slots (LLM token mode) names them by
                # (sentence_idx, slot), not by position in this batch.
                extra = {} if scope is None else {"trace": scope}
                statuses: Optional[list] = [] if status_on else None
                if statuses is not None:
                    extra["slot_status"] = statuses
                normalized, _ = nz.normalize_tokens(
                    sentences, lang=lang,
                    strip_punct=strip_punct,
                    split_sentences=split_sentences,
                    max_tokens=max_tokens,
                    protect_tokens=protect_tokens,
                    build_alignment=False,
                    sentence_ids=ids,
                    **extra,
                )
                # Check before writing: once a line is out, a short or
                # mistyped result is already in the output file.
                _check_batch_output(batch, normalized, input_path)
                if statuses is not None:
                    _check_batch_status(batch, statuses, input_path, normalized)
                _take_request_counts(nz, rep)
                if writer is not None:
                    # Committed only once the batch passed the contract check.
                    marker = writer.commit(
                        [(written + i, r["sentence_idx"], digests[i], list(t),
                          _slot_status_value(statuses[i]) if statuses is not None else None)
                         for i, (r, t) in enumerate(zip(batch, normalized))],
                        trace_batch=None if scope is None else scope.batch_id)
                    rep.checkpoint.update(committed_records=writer.records,
                                          commits=writer.commits)
                    if scope is not None:
                        scope.emit("checkpoint_commit", commit=marker["commit"],
                                   records=marker["records"])
                # Only a batch that passed the contract check is counted.
                for key, value in _take_backend_counters(nz).items():
                    rep.backend_counters[key] = (
                        rep.backend_counters.get(key, 0) + value)
                add_slot_scores(rep.slot_scores, _take_slot_score_counts(nz))
                for i, (record, norm_tokens) in enumerate(zip(batch, normalized)):
                    raw_tokens = record["tokens"]
                    rep.tokens += len(raw_tokens)
                    rep.changed_tokens += sum(
                        1 for a, b in zip(raw_tokens, norm_tokens) if a != b
                    )
                    rep.empty_outputs += sum(1 for t in norm_tokens if t == "")
                    payload = dict(record)
                    payload["tokens"] = norm_tokens
                    _set_slot_status(
                        payload,
                        _slot_status_value(statuses[i]) if statuses is not None else None)
                    out.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    written += 1
                    if scope is not None:
                        scope.emit("written", sid=record["sentence_idx"],
                                   temp_line=written, tokens=norm_tokens)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp_path, output_path)
    except BaseException as exc:
        # Never leave a partial file that a later run could mistake for
        # output; an existing output file is left exactly as it was.
        if fd is not None:
            os.close(fd)
        try:
            _take_request_counts(nz, rep)      # the failed batch's calls count too
        except Exception:                                      # noqa: BLE001
            pass
        if writer is not None:
            writer.close()
        removed = False
        try:
            os.unlink(tmp_path)
            removed = True
        except FileNotFoundError:
            pass
        if rep.status == "ok":
            rep.status = "failed"
            rep.reason = rep.reason or "inference or write failed"
        if job is not None:
            # The trace keeps every earlier record; this one says the file was
            # not published. A second failure here must not hide the first.
            try:
                job.failed_before_publication(exc, removed)
            except Exception as trace_exc:                     # noqa: BLE001
                rep.trace_error = f"publication record not written: {trace_exc}"
        raise

    if writer is not None:
        writer.close()
    rep.records = written
    # An empty input still produces an empty output, so a stale file from an
    # earlier run cannot be read as this run's result.
    rep.status = "ok" if written else "empty"
    if job is not None:
        # The output is published. A trace that cannot say so is a failed
        # trace — not an unpublished file.
        from mlnorm.llm_trace import LlmTraceError
        try:
            job.published(output_path, written)
        except LlmTraceError as exc:
            rep.trace_error = f"publication record not written: {exc}"
            raise LlmTraceError(
                f"{output_path} was published ({written} record(s)), but its "
                f"trace publication record could not be written: {exc}"
            ) from exc
    logger.info("Normalized %s: %d record(s)", input_path, written)
    return written


@dataclass(frozen=True)
class TokenJob:
    """One planned (input, output) pair, with the output's resolved path."""

    src: str
    dst: str
    dst_real: str


class GlobPatternError(ValueError):
    """Raised when a glob pattern cannot be used to walk the input tree."""


def validate_glob_pattern(glob_pattern: str) -> None:
    """
    Reject a glob that ``Path.glob`` cannot evaluate, once and up front.

    ``Path.glob`` raises ``ValueError`` for a malformed or empty pattern and
    ``NotImplementedError`` for an absolute one — neither is an ``OSError``, so
    a helper that only guards against ``OSError`` still propagates them.

    Raises:
        GlobPatternError: With the reason, so the caller can report it rather
            than failing twice on the same pattern.
    """
    try:
        # Path.glob is a generator function: calling it runs no code, so the
        # pattern has to actually be iterated for it to be parsed. A path that
        # does not exist makes that iteration terminate immediately, while
        # still parsing the pattern first.
        next(iter(Path("/nonexistent-mlnorm-glob-check").glob(glob_pattern)), None)
    except (ValueError, NotImplementedError) as exc:
        raise GlobPatternError(
            f"invalid glob pattern {glob_pattern!r}: {exc}"
        ) from exc


def enumerate_token_paths(
    input_dir: str,
    output_dir: str,
    *,
    glob_pattern: str = "**/*.tokens.jsonl",
) -> tuple[list[tuple[str, str]], bool]:
    """
    Best-effort list of the files a directory run would read and write.

    Unlike :func:`plan_token_jobs` this validates nothing about the *jobs* and
    never raises, so it can answer "which files are at stake?" for a run that
    is about to be rejected. That matters because a *rejected* run still writes
    a manifest, and the manifest must not be the thing that destroys data.

    Returns:
        ``(paths, complete)``. *paths* holds ``(label, path)`` pairs —
        ``"input"`` for each source, ``"output"`` for each destination.
        *complete* says whether the tree was fully walked. An empty list with
        ``complete=False`` means "could not look", which is **not** evidence
        that nothing is at stake: a caller must not read it as permission to
        write somewhere it could not check.
    """
    if not input_dir or not output_dir:
        return [], False
    try:
        validate_glob_pattern(glob_pattern)
    except GlobPatternError:
        return [], False

    input_root = Path(input_dir)
    output_root = Path(output_dir)
    try:
        files = sorted(input_root.glob(glob_pattern))
    except (OSError, ValueError, NotImplementedError):
        return [], False

    paths: list[tuple[str, str]] = []
    for fpath in files:
        paths.append(("input", str(fpath)))
        try:
            rel = fpath.relative_to(input_root)
        except ValueError:                      # pragma: no cover - defensive
            return paths, False
        paths.append(("output", str(output_root / rel)))
    return paths, True


def plan_token_jobs(
    input_dir: str,
    output_dir: str,
    *,
    glob_pattern: str = "**/*.tokens.jsonl",
    on_no_match: str = "error",
) -> list[TokenJob]:
    """
    Resolve and validate every (input, output) pair before anything is written.

    The checks here all guard one failure mode: writing a prediction on top of
    a *source* file. Comparing each destination only against its own input is
    not enough, because a destination can reach a different input — most easily
    when one of its parent directories is a symlink into the input tree, since
    the final rename then lands inside the corpus. A bulk run that silently
    rewrites its own inputs is unrecoverable, so every destination is checked
    against the whole input set and the whole input tree.

    Args:
        input_dir: Root directory to read from.
        output_dir: Root directory to write to.
        glob_pattern: Glob for finding input files under *input_dir*.
        on_no_match: ``"error"`` (default) or ``"warn"`` when nothing matches.

    Returns:
        One :class:`TokenJob` per input file, in sorted input order.

    Raises:
        FileNotFoundError: If *input_dir* is missing, or nothing matched and
            *on_no_match* is ``"error"``.
        ValueError: If the trees overlap, or any destination resolves onto an
            input file, into the input tree, or onto another destination.
    """
    input_root = Path(input_dir)
    output_root = Path(output_dir)

    if not input_root.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    # An output tree inside the input tree is collected by the recursive glob
    # on the next run, so predictions would be normalized again.
    in_abs = os.path.realpath(str(input_root))
    out_abs = os.path.realpath(str(output_root))
    if (
        in_abs == out_abs
        or Path(in_abs) in Path(out_abs).parents
        or Path(out_abs) in Path(in_abs).parents
    ):
        raise ValueError(
            f"Input and output trees overlap (input={in_abs}, output={out_abs}). "
            f"A nested output is re-read by the next run's glob."
        )

    validate_glob_pattern(glob_pattern)
    files = sorted(input_root.glob(glob_pattern))
    if not files:
        message = f"No files matching '{glob_pattern}' found in {input_dir}"
        if on_no_match == "error":
            raise FileNotFoundError(message)
        logger.warning("%s", message)
        return []

    # Every input, by resolved path and by inode, so a destination can be
    # checked against all of them rather than only against its own source.
    by_real: dict[str, str] = {}
    by_id: dict[tuple[int, int], str] = {}
    for fpath in files:
        src = str(fpath)
        by_real[os.path.realpath(src)] = src
        fid = _file_id(src)
        if fid is not None:
            by_id[fid] = src

    jobs: list[TokenJob] = []
    planned: dict[str, str] = {}
    for fpath in files:
        src = str(fpath)
        dst = str(output_root / fpath.relative_to(input_root))
        # realpath resolves symlinked parents too, which is how a destination
        # reaches into the input tree while both roots look unrelated.
        dst_real = os.path.realpath(dst)

        victim = by_real.get(dst_real)
        if victim is None:
            dst_id = _file_id(dst)
            if dst_id is not None:
                victim = by_id.get(dst_id)
        if victim is not None:
            detail = (
                "its own input" if os.path.realpath(victim) == os.path.realpath(src)
                else f"the input {victim}"
            )
            raise ValueError(
                f"Refusing to write output over {detail}: {dst} resolves to "
                f"{dst_real}"
            )

        if dst_real == in_abs or dst_real.startswith(in_abs + os.sep):
            raise ValueError(
                f"Refusing to write inside the input tree: {dst} resolves to "
                f"{dst_real}, which is under {in_abs}"
            )

        clash = planned.get(dst_real)
        if clash is not None:
            raise ValueError(
                f"Two inputs map to one output: {clash} and {src} both "
                f"resolve to {dst_real}"
            )
        planned[dst_real] = src
        jobs.append(TokenJob(src=src, dst=dst, dst_real=dst_real))

    return jobs


def normalize_tokens_dir(
    nz: Normalizer,
    input_dir: str,
    output_dir: str,
    *,
    lang: Optional[str] = None,
    strip_punct: bool = False,
    split_sentences: bool = False,
    max_tokens: Optional[int] = None,
    protect_tokens: bool = False,
    order: str = ORDER_INPUT,
    batch_sentences: int = DEFAULT_BATCH_SENTENCES,
    batch_tokens: int = DEFAULT_BATCH_TOKENS,
    glob_pattern: str = "**/*.tokens.jsonl",
    on_no_match: str = "error",
    reports: Optional[list[FileReport]] = None,
    require_ids: bool = False,
    trace=None,
) -> int:
    """
    Normalize all pre-tokenized JSONL files in a directory tree.

    Recursively finds files matching *glob_pattern* under *input_dir* and
    mirrors the layout under *output_dir*. The backend is loaded once.

    A missing *input_dir* and a directory that matches nothing are distinct
    outcomes and neither is silently reported as success: the first raises, and
    the second is governed by *on_no_match*. Treating "nothing to do" as a
    completed run is how a job with the wrong path passes unnoticed.

    Args:
        nz: A configured Normalizer instance.
        input_dir: Root directory containing ``.tokens.jsonl`` files.
        output_dir: Destination directory (mirrors input structure).
        lang: Language code.
        strip_punct: See :func:`normalize_tokens_file`.
        split_sentences: See :func:`normalize_tokens_file`.
        max_tokens: See :func:`normalize_tokens_file`.
        protect_tokens: See :func:`normalize_tokens_file`.
        order: See :func:`normalize_tokens_file`.
        batch_sentences: Maximum records per backend call.
        batch_tokens: Maximum tokens per backend call.
        glob_pattern: Glob for finding input files.
        on_no_match: ``"error"`` (default) or ``"warn"`` when the glob matches
            nothing.
        reports: Optional list to append a :class:`FileReport` per file.
        trace: See :func:`normalize_tokens_file`; each file is its own job.

    Returns:
        Total number of records written across all files.

    Raises:
        FileNotFoundError: If *input_dir* does not exist, or the glob matches
            nothing and *on_no_match* is ``"error"``.
        ValueError: If input and output trees overlap, or any destination
            resolves onto an input file or into the input tree. See
            :func:`plan_token_jobs`.
    """
    # One planner for both this runner and the CLI's manifest check, so the
    # destinations validated here are exactly the ones that get written.
    jobs = plan_token_jobs(
        input_dir, output_dir,
        glob_pattern=glob_pattern, on_no_match=on_no_match,
    )
    if not jobs:
        return 0

    # Ensure backend + language resources are loaded before processing. An
    # "auto" language is not a resource name, so there is nothing to preload.
    if (lang or nz.default_lang) == "auto":
        logger.info("normalize_tokens_dir: lang='auto', deferring resource "
                    "load until the language is resolved per call")
        nz.warmup()
    else:
        nz.warmup(lang=lang)

    total = 0
    for job in jobs:
        rep = FileReport(job.src, job.dst)
        if reports is not None:
            reports.append(rep)
        count = normalize_tokens_file(
            nz, job.src, job.dst,
            lang=lang,
            strip_punct=strip_punct,
            split_sentences=split_sentences,
            max_tokens=max_tokens,
            protect_tokens=protect_tokens,
            order=order,
            batch_sentences=batch_sentences,
            batch_tokens=batch_tokens,
            report=rep,
            require_ids=require_ids,
            **({} if trace is None else {"trace": trace}),
        )
        total += count

    return total
