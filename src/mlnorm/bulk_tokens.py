"""Bulk UFAL token normalization with shards, resume and verification.

The unit of work is a **shard**: a contiguous run of records from one input
file. Shards exist so that stopping a multi-day run costs one shard, not one
file — IMDB alone is 11.5M slots in three files, and losing a file's worth of
GPU time to a single interruption is the failure this module is built to avoid.

Normalization itself is not reimplemented here. A shard is materialized as a
temporary JSONL and handed to :func:`mlnorm.runners.normalize_tokens_file`, so
the streaming, batching, slot-contract validation and atomic write are the same
code the single-file CLI uses.

Nothing here decides linguistic quality. A shard that completes has preserved
its records and slots and used the declared checkpoint; whether the predictions
are right is a separate question this module never answers.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterator, Optional

SCHEMA_VERSION = 1

#: Files smaller than this are still scanned in full; the constant only bounds
#: how much is read at once.
_CHUNK = 1 << 20


class ProvenanceError(RuntimeError):
    """The loaded checkpoint is not the one the plan declared.

    Distinct from :class:`BulkError` because it is never a per-shard problem:
    every shard for that language would fail the same way, so the run stops
    rather than spending a shard of inference per failure to learn it again.
    """


class BulkError(RuntimeError):
    """A bulk run cannot proceed.

    Raised, never asserted: ``python -O`` strips ``assert``, and a bulk runner
    whose checks can be switched off would publish unverified output.
    """


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_id(rel_path: str) -> str:
    """Stable id for an input file.

    Derived from the full relative path, not the basename: a corpus has many
    ``train.csv.tokens.jsonl`` and a basename would collide across datasets.
    """
    return hashlib.sha256(rel_path.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------

@dataclass
class ShardSpec:
    shard_id: str
    file_id: str
    start_record: int          # inclusive, 0-based position within the file
    end_record: int            # exclusive
    n_records: int
    n_slots: int
    blocked: Optional[str] = None


@dataclass
class FileEntry:
    file_id: str
    rel_path: str
    abs_path: str
    lang: str
    dataset: str
    task: str
    sha256: str = ""
    n_records: int = 0
    n_slots: int = 0
    max_record_bytes: int = 0
    max_token_bytes: int = 0
    blocked: Optional[str] = None
    shards: list[ShardSpec] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["shards"] = [asdict(s) for s in self.shards]
        return data


def _read_meta_lang(token_path: Path, input_root: Path) -> tuple[Optional[str], Optional[str]]:
    """Find the declared language for a token file.

    Looks for ``meta.json`` at the task directory and then the dataset
    directory. The language is never guessed from a dataset name: a wrong
    routing silently normalizes a corpus with another language's checkpoint.
    """
    for parent in list(token_path.parents):
        if parent == input_root.parent:
            break
        meta = parent / "meta.json"
        if meta.is_file():
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
            except Exception as exc:
                return None, f"unreadable meta.json at {meta}: {exc}"
            lang = data.get("lang")
            if not lang:
                return None, f"meta.json at {meta} declares no 'lang'"
            return str(lang), None
        if parent == input_root:
            break
    return None, f"no meta.json found above {token_path}"


def scan_file(path: Path) -> dict:
    """Stream one file for identity, counts and record boundaries.

    Byte offsets are recorded at record boundaries so a shard can be read back
    without re-parsing the whole file. Ids are validated here rather than at
    dispatch: a duplicate or backwards id makes the RAW→SYS address ambiguous,
    and that has to fail before any GPU time is spent.
    """
    offsets: list[int] = []
    n_slots = 0
    max_record_bytes = 0
    max_token_bytes = 0
    ids: list[int] = []
    oversized: list[dict] = []
    digest = hashlib.sha256()
    position = 0
    with path.open("rb") as handle:
        for raw in handle:
            digest.update(raw)
            offsets.append(position)
            position += len(raw)
            line = raw.decode("utf-8")
            if not line.strip():
                raise BulkError(f"{path}: blank line inside a JSONL corpus")
            record = json.loads(line)
            if "sentence_idx" not in record:
                raise BulkError(f"{path}: a record has no sentence_idx")
            tokens = record.get("tokens")
            if not isinstance(tokens, list):
                raise BulkError(
                    f"{path}: record {record['sentence_idx']} has "
                    f"{type(tokens).__name__} tokens, expected a list")
            if not all(isinstance(t, str) for t in tokens):
                raise BulkError(
                    f"{path}: record {record['sentence_idx']} has a non-string slot")
            ids.append(record["sentence_idx"])
            n_slots += len(tokens)
            joined = len(" ".join(tokens).encode("utf-8"))
            max_record_bytes = max(max_record_bytes, joined)
            for slot, token in enumerate(tokens):
                nb = len(token.encode("utf-8"))
                if nb > max_token_bytes:
                    max_token_bytes = nb
                if nb > 509:
                    oversized.append({
                        "sentence_idx": record["sentence_idx"],
                        "slot": slot, "bytes": nb,
                    })
    offsets.append(position)

    if len(set(ids)) != len(ids):
        raise BulkError(f"{path}: duplicate sentence_idx makes slot addresses ambiguous")
    if ids != sorted(ids):
        raise BulkError(f"{path}: sentence_idx goes backwards; input order is the address")

    return {
        "sha256": digest.hexdigest(),
        "n_records": len(ids),
        "n_slots": n_slots,
        "offsets": offsets,
        "max_record_bytes": max_record_bytes,
        "max_token_bytes": max_token_bytes,
        "oversized_targets": oversized,
        "sentence_ids": ids,
    }


def plan_shards(
    entry: FileEntry, scan: dict, *, max_records: int, max_slots: int,
) -> list[ShardSpec]:
    """Cut a file into contiguous record ranges.

    A record whose own targets exceed the budget is isolated into a shard of
    its own and marked blocked, so one oversized token costs one record rather
    than an 11-million-slot file.
    """
    blocked_positions = set()
    if scan["oversized_targets"]:
        by_id = {sid: i for i, sid in enumerate(scan["sentence_ids"])}
        for item in scan["oversized_targets"]:
            position = by_id.get(item["sentence_idx"])
            if position is not None:
                blocked_positions.add(position)

    shards: list[ShardSpec] = []
    start = 0
    records = 0
    slots = 0

    def flush(end: int) -> None:
        nonlocal start, records, slots
        if end > start:
            shards.append(ShardSpec(
                shard_id=f"{start:08d}-{end:08d}",
                file_id=entry.file_id,
                start_record=start, end_record=end,
                n_records=end - start, n_slots=slots,
            ))
        start = end
        records = 0
        slots = 0

    path = Path(entry.abs_path)
    offsets = scan["offsets"]
    for position in range(scan["n_records"]):
        line = next(_iter_range(path, offsets, position, position + 1))
        n = len(json.loads(line)["tokens"])

        if position in blocked_positions:
            flush(position)
            shards.append(ShardSpec(
                shard_id=f"{position:08d}-{position + 1:08d}",
                file_id=entry.file_id,
                start_record=position, end_record=position + 1,
                n_records=1, n_slots=n,
                blocked="oversized target exceeds the encoded budget",
            ))
            start = position + 1
            continue

        if records and (records + 1 > max_records or slots + n > max_slots):
            flush(position)
        records += 1
        slots += n
    flush(scan["n_records"])
    return shards


def _iter_range(
    path: Path, offsets: list[int], start: int, end: int,
) -> Iterator[str]:
    """Yield raw JSONL lines for records ``[start, end)`` using byte offsets."""
    with path.open("rb") as handle:
        handle.seek(offsets[start])
        remaining = offsets[end] - offsets[start]
        data = handle.read(remaining)
    for line in data.decode("utf-8").splitlines():
        if line.strip():
            yield line


def _normalize_splits(splits: Optional[list[str]]) -> Optional[list[str]]:
    """None selects every token file; an explicit list must name known splits."""
    if splits is None:
        return None
    if not isinstance(splits, list) or not splits:
        raise BulkError("--splits requires a non-empty list: train,dev,test")
    selected = []
    for split in splits:
        if not isinstance(split, str) or split.strip().lower() not in {
            "train", "dev", "test",
        }:
            raise BulkError(f"unknown split {split!r}; expected train,dev,test")
        name = split.strip().lower()
        if name not in selected:
            selected.append(name)
    return selected


def _token_file_split(path: Path) -> Optional[str]:
    """Recognize dev[.csv|.conllu].tokens.jsonl and 2-dev equivalents.

    Match the entire basename, never a dataset directory or a substring such
    as 'developer'. An unrecognized name is included only without a filter.
    """
    match = re.fullmatch(
        r"(?:[0-9]+-)?(train|dev|test)(?:\.[^.]+)?\.tokens\.jsonl",
        path.name.lower(),
    )
    return match.group(1) if match else None


def discover(
    input_root: Path, config: dict, *, splits: Optional[list[str]] = None,
) -> list[FileEntry]:
    """Find selected token files and route them to declared models.

    A file whose language has no declaration is kept in the inventory with a
    reason rather than dropped: the run's expected total must not shrink to
    match what happens to be runnable. Split selection defines the run scope
    before routing or reading any records; None retains every token file.
    """
    selected = _normalize_splits(splits)
    models = config.get("models") or {}
    blocked_models = config.get("blocked_models") or {}
    entries: list[FileEntry] = []
    for path in sorted(input_root.rglob("*.tokens.jsonl")):
        if selected is not None and _token_file_split(path) not in selected:
            continue
        rel = path.relative_to(input_root).as_posix()
        lang, problem = _read_meta_lang(path, input_root)
        parts = rel.split("/")
        dataset = parts[0] if parts else ""
        task = parts[1] if len(parts) > 2 else ""
        entry = FileEntry(
            file_id=file_id(rel), rel_path=rel, abs_path=str(path.resolve()),
            lang=lang or "", dataset=dataset, task=task,
        )
        if problem:
            entry.blocked = problem
        elif lang in blocked_models:
            entry.blocked = (
                f"model for lang '{lang}' is blocked: "
                f"{blocked_models[lang].get('reason', 'no declaration')}")
        elif lang not in models:
            entry.blocked = f"no model declared for lang '{lang}'"
        entries.append(entry)
    return entries


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

def source_hashes() -> dict:
    """Hash the modules whose behaviour defines a shard's output.

    Hashing only the thin entry point would let a change to windowing or
    inference pass as the same code identity.
    """
    import mlnorm
    root = Path(mlnorm.__file__).parent
    names = [
        "bulk_tokens.py", "runners.py", "normalizer.py", "postprocessor.py",
        "backends/ufal/backend.py", "backends/ufal/inference.py",
        "backends/ufal/input_construction.py", "backends/ufal/conventions.py",
    ]
    out = {}
    for name in names:
        path = root / name
        if path.is_file():
            out[name] = sha256_file(path)
    return out


def build_plan(
    input_root: Path, run_dir: Path, config: dict,
    *, splits: Optional[list[str]] = None,
) -> dict:
    """Scan selected inputs, cut shards and pin the result.

    Everything a shard's output depends on is fixed here — input hashes,
    language routing, checkpoint revisions, context policy, shard boundaries and
    code identity — so a later resume can tell "already done" from "done under
    different rules".
    """
    from mlnorm.backends.ufal.input_construction import CONTEXT_POLICY_VERSION

    if run_dir.exists():
        raise BulkError(
            f"--run-dir already exists: {run_dir}. A plan pins identities; "
            f"reusing a directory would mix two plans. Use --resume to "
            f"continue an existing run.")

    selected = _normalize_splits(splits)
    retry_ceiling = (config.get("execution") or {}).get("decoder_retry_max_length")
    if retry_ceiling is not None and (
        type(retry_ceiling) is not int or retry_ceiling < 2
    ):
        raise BulkError("execution.decoder_retry_max_length must be an integer >= 2 or null")
    entries = discover(input_root, config, splits=selected)
    if not entries:
        scope = f" for splits={','.join(selected)}" if selected else ""
        raise BulkError(f"no *.tokens.jsonl found under {input_root}{scope}")

    if retry_ceiling is not None:
        from mlnorm.profiles import get_profile

        for entry in entries:
            if not entry.blocked and retry_ceiling < get_profile(entry.lang).decoder_max_length:
                raise BulkError(
                    f"decoder_retry_max_length={retry_ceiling} is below the initial "
                    f"decoder_max_length for {entry.lang}"
                )

    shard_conf = config.get("shard") or {}
    max_records = int(shard_conf.get("max_records", 1000))
    max_slots = int(shard_conf.get("max_slots", 20000))

    total_records = total_slots = 0
    for entry in entries:
        path = Path(entry.abs_path)
        scan = scan_file(path)
        entry.sha256 = scan["sha256"]
        entry.n_records = scan["n_records"]
        entry.n_slots = scan["n_slots"]
        entry.max_record_bytes = scan["max_record_bytes"]
        entry.max_token_bytes = scan["max_token_bytes"]
        total_records += entry.n_records
        total_slots += entry.n_slots
        if entry.blocked:
            # Still sharded, so blocked work stays visible and counted.
            entry.shards = [ShardSpec(
                shard_id=f"00000000-{entry.n_records:08d}",
                file_id=entry.file_id, start_record=0,
                end_record=entry.n_records, n_records=entry.n_records,
                n_slots=entry.n_slots, blocked=entry.blocked,
            )]
        else:
            entry.shards = plan_shards(
                entry, scan, max_records=max_records, max_slots=max_slots)

    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "logs").mkdir()
    (run_dir / "shards").mkdir()
    (run_dir / "outputs").mkdir()
    (run_dir / "manifests").mkdir()

    with (run_dir / "inventory.jsonl").open("w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")

    runnable = [e for e in entries if not e.blocked]
    plan = {
        "schema_version": SCHEMA_VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "input_root": str(input_root.resolve()),
        "run_dir": str(run_dir.resolve()),
        "selection": {"splits": selected},
        "policy_id": config.get("policy_id"),
        "context_policy": CONTEXT_POLICY_VERSION,
        "max_encoded_length": (config.get("context_policy") or {}).get(
            "max_encoded_length"),
        "shard": {"max_records": max_records, "max_slots": max_slots},
        "execution": config.get("execution") or {},
        "evidence": config.get("evidence") or {},
        "models": config.get("models") or {},
        "blocked_models": config.get("blocked_models") or {},
        # Persisted so the runtime uses the declaration rather than a default.
        # Without this the YAML's compatibility block is decorative: the
        # loader falls back to hardcoded values and the run silently disagrees
        # with its own configuration.
        "default_compatibility": config.get("default_compatibility") or {},
        "expected": {
            "files": len(entries),
            "records": total_records,
            "slots": total_slots,
            "shards": sum(len(e.shards) for e in entries),
        },
        "runnable": {
            "files": len(runnable),
            # A runnable file can still contain a blocked shard — the oversized
            # DBRD target is one record inside an otherwise runnable file — so
            # counting whole files here would overstate what can actually run.
            "records": sum(
                sum(s.n_records for s in e.shards if not s.blocked)
                for e in runnable),
            "slots": sum(
                sum(s.n_slots for s in e.shards if not s.blocked)
                for e in runnable),
            "shards": sum(
                len([s for s in e.shards if not s.blocked]) for e in runnable),
        },
        "blocked": {
            "files": len(entries) - len(runnable),
            "shards": sum(
                len([s for s in e.shards if s.blocked]) for e in entries),
            "reasons": sorted({e.blocked for e in entries if e.blocked}),
        },
        "source_hashes": source_hashes(),
    }
    (run_dir / "plan.json").write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (run_dir / "config.snapshot.yaml").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return plan


def load_inventory(run_dir: Path) -> list[FileEntry]:
    entries = []
    for line in (run_dir / "inventory.jsonl").read_text(encoding="utf-8").splitlines():
        data = json.loads(line)
        shards = [ShardSpec(**s) for s in data.pop("shards", [])]
        entries.append(FileEntry(**data, shards=shards))
    return entries


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

def check_write_destination(
    destination: Path, *, input_root: Path, inputs: Optional[list[Path]] = None,
) -> Path:
    """Refuse to write anywhere the corpus lives, and return the real target.

    Resolving the *parent* is what matters: a symlinked output directory
    (``outputs/DS -> raw/DS``) makes an innocuous-looking relative path land on
    the source corpus, and an atomic rename onto it destroys the input with no
    warning. Comparing the unresolved path would miss that entirely.

    Args:
        destination: Where a write is about to happen.
        input_root: The corpus root; nothing may be written inside it.
        inputs: Source files to compare by inode, catching a hard link or an
            individually symlinked file that the tree check would not.

    Returns:
        The resolved destination, for the caller to write through.

    Raises:
        BulkError: If the write would touch the corpus.
    """
    parent = destination.parent
    try:
        resolved_parent = parent.resolve(strict=False)
    except OSError as exc:
        raise BulkError(f"cannot resolve {parent}: {exc}") from None
    resolved = resolved_parent / destination.name
    root = input_root.resolve(strict=False)

    if resolved == root or root in resolved.parents:
        raise BulkError(
            f"refusing to write {destination} — it resolves to {resolved}, "
            f"inside the corpus at {root}. The run must never modify RAW; a "
            f"symlinked output directory is the usual cause."
        )
    for source in inputs or []:
        try:
            if source.exists() and resolved.exists() and os.path.samefile(source, resolved):
                raise BulkError(
                    f"refusing to write {destination} — it is the same file as "
                    f"the input {source} (same inode)."
                )
        except OSError:
            continue
    return resolved


def shard_dir(run_dir: Path, spec: ShardSpec) -> Path:
    return run_dir / "shards" / spec.file_id / spec.shard_id


def shard_state(run_dir: Path, spec: ShardSpec) -> str:
    """Whether a shard may be skipped on resume.

    ``done`` requires the manifest, because the manifest is written *after* the
    output: a process killed between the two leaves an output file that looks
    complete and is not yet verified. A leftover file is never taken as success.
    """
    if spec.blocked:
        return "blocked"
    d = shard_dir(run_dir, spec)
    manifest = d / "manifest.json"
    if not manifest.is_file():
        return "pending"
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except Exception:
        return "pending"
    if data.get("state") != "done":
        return data.get("state", "pending")
    output = d / "output.tokens.jsonl"
    if not output.is_file():
        return "pending"
    if data.get("output_sha256") != sha256_file(output):
        return "corrupt"
    return "done"


def run_shard(
    nz, run_dir: Path, entry: FileEntry, spec: ShardSpec, plan: dict,
    offsets: list[int], device: str = "cpu",
) -> dict:
    """Normalize one shard and commit it.

    The shard is materialized as a temporary JSONL and passed to
    ``normalize_tokens_file``, so the slot contract, batching and atomic write
    are the code the single-file path already uses rather than a second
    implementation.
    """
    from mlnorm.runners import FileReport, normalize_tokens_file

    d = shard_dir(run_dir, spec)
    input_root = Path(plan["input_root"])
    source = Path(entry.abs_path)
    d.mkdir(parents=True, exist_ok=True)
    for name in ("input.tokens.jsonl", "output.tokens.jsonl", "manifest.json"):
        check_write_destination(d / name, input_root=input_root, inputs=[source])

    shard_input = d / "input.tokens.jsonl"
    with shard_input.open("w", encoding="utf-8") as handle:
        for line in _iter_range(source, offsets, spec.start_record, spec.end_record):
            handle.write(line + "\n")

    execution = plan.get("execution") or {}
    output = d / "output.tokens.jsonl"
    report = FileReport(input_path=str(shard_input), output_path=str(output))
    # Counters belong to this shard, including failed/interrupted shards.
    # A failed DBRD shard must not leak targets into the next Dutch file.
    backend = nz._ensure_backend()
    take = getattr(backend, "take_context_stats", None)
    if take is not None:
        take()
    started = time.perf_counter()
    try:
        normalize_tokens_file(
            nz, str(shard_input), str(output),
            lang=entry.lang,
            strip_punct=bool(execution.get("strip_punct", False)),
            order=execution.get("order", "input"),
            batch_sentences=int(execution.get("batch_sentences", 1)),
            batch_tokens=int(execution.get("batch_tokens", 200000)),
            require_ids=bool(execution.get("require_ids", True)),
            report=report,
        )
    finally:
        context_stats = take() if take is not None else None
    elapsed = time.perf_counter() - started

    # Re-read what was written and check it against the shard's own input.
    expected = [json.loads(l) for l in
                _iter_range(source, offsets, spec.start_record, spec.end_record)]
    produced = [json.loads(l) for l in
                output.read_text(encoding="utf-8").splitlines()]
    if len(produced) != len(expected):
        raise BulkError(
            f"{spec.shard_id}: produced {len(produced)} records, shard has "
            f"{len(expected)}")
    changed = empty = slots = 0
    for src, dst in zip(expected, produced):
        if dst.get("sentence_idx") != src.get("sentence_idx"):
            raise BulkError(f"{spec.shard_id}: sentence_idx reordered or altered")
        out_tokens = dst.get("tokens")
        if not isinstance(out_tokens, list) or len(out_tokens) != len(src["tokens"]):
            raise BulkError(
                f"{spec.shard_id}: record {src['sentence_idx']} slot count changed")
        if not all(isinstance(t, str) for t in out_tokens):
            raise BulkError(
                f"{spec.shard_id}: record {src['sentence_idx']} has a non-string slot")
        slots += len(out_tokens)
        for a, b in zip(src["tokens"], out_tokens):
            if a != b:
                changed += 1
            if b == "":
                empty += 1

    shard_input.unlink(missing_ok=True)

    # Now that weights are loaded, confirm the bundle is the planned one. This
    # runs before the manifest is written, so a mismatch fails the shard with
    # nothing committed — the output file is still unpublished at this point.
    runtime_artifact = verify_loaded_bundle(nz, entry.lang, plan)

    if context_stats is not None:
        counted = (context_stats.get("full_context_targets", 0)
                   + context_stats.get("windowed_targets", 0))
        if counted != slots:
            raise BulkError(
                f"{spec.shard_id}: context telemetry counted {counted} targets "
                f"for {slots} committed slots"
            )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "state": "done",
        "file_id": spec.file_id,
        "shard_id": spec.shard_id,
        "rel_path": entry.rel_path,
        "lang": entry.lang,
        "start_record": spec.start_record,
        "end_record": spec.end_record,
        "n_records": len(produced),
        "n_slots": slots,
        "changed_slots": changed,
        "empty_slots": empty,
        "source_sha256": entry.sha256,
        "output_sha256": sha256_file(output),
        "seconds": elapsed,
        "slots_per_second": slots / elapsed if elapsed else None,
        "context_policy": plan.get("context_policy"),
        "max_encoded_length": plan.get("max_encoded_length"),
        "context_stats": context_stats,
        "declared_model": (plan.get("models") or {}).get(entry.lang),
        # What actually loaded, read back from the backend — not the request.
        "runtime_artifact": runtime_artifact,
        # Execution identity: a shard run on CPU and one run on CUDA are the
        # same semantic configuration but not the same execution, and a
        # throughput number means nothing without it.
        "device": device,
        "model_batch_size": (plan.get("execution") or {}).get("model_batch_size"),
        "decoder_retry_max_length": execution.get("decoder_retry_max_length"),
        "plan_source_hashes": plan.get("source_hashes"),
        # Structural only. This says the shard kept its records and slots and
        # ran the declared checkpoint; it says nothing about whether the
        # normalizations are linguistically right.
        "linguistic_quality": "not_assessed",
    }
    tmp = d / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    os.replace(tmp, d / "manifest.json")
    return manifest


def merge_file(run_dir: Path, entry: FileEntry, plan: dict) -> Optional[Path]:
    """Join a file's shards in planned record order once all are done.

    Order comes from the plan's shard boundaries, not from sorting shard names
    or ids, and the result is checked against the source before it is published.
    """
    states = [shard_state(run_dir, s) for s in entry.shards]
    if any(state != "done" for state in states):
        return None

    destination = run_dir / "outputs" / entry.rel_path
    input_root = Path(plan["input_root"])
    # Checked before mkdir: creating directories through a symlinked path is
    # already a write into wherever that symlink points.
    check_write_destination(
        destination, input_root=input_root, inputs=[Path(entry.abs_path)])
    destination.parent.mkdir(parents=True, exist_ok=True)
    check_write_destination(
        destination, input_root=input_root, inputs=[Path(entry.abs_path)])
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    n_records = 0
    with tmp.open("w", encoding="utf-8") as out:
        for spec in sorted(entry.shards, key=lambda s: s.start_record):
            part = shard_dir(run_dir, spec) / "output.tokens.jsonl"
            for line in part.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    out.write(line + "\n")
                    n_records += 1
    if n_records != entry.n_records:
        tmp.unlink(missing_ok=True)
        raise BulkError(
            f"{entry.rel_path}: merged {n_records} records, source has "
            f"{entry.n_records}")
    os.replace(tmp, destination)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "rel_path": entry.rel_path,
        "lang": entry.lang,
        "n_records": n_records,
        "n_slots": entry.n_slots,
        "source_sha256": entry.sha256,
        "output_sha256": sha256_file(destination),
        "shards": [s.shard_id for s in entry.shards],
        "context_policy": plan.get("context_policy"),
        "linguistic_quality": "not_assessed",
    }
    path = run_dir / "manifests" / f"{entry.file_id}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)
    return destination


class RunLock:
    """Exclusive lock for one run directory.

    Acquired with ``O_CREAT | O_EXCL``, which either creates the file or fails —
    ``exists()`` followed by a write is not a lock, since two processes can both
    pass the check before either writes.

    The owner's pid is stored so a lock left by a killed process can be
    identified and reclaimed; a lock that outlives its owner would make the run
    permanently unresumable.
    """

    def __init__(self, run_dir: Path):
        self.path = run_dir / "run.lock"
        self._held = False

    def _payload(self) -> bytes:
        return json.dumps({
            "pid": os.getpid(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }).encode("utf-8") + b"\n"

    def _owner_alive(self) -> tuple[bool, int]:
        try:
            owner = json.loads(self.path.read_text(encoding="utf-8"))
            pid = int(owner.get("pid", -1))
        except FileNotFoundError:
            return False, -1
        except Exception:
            # Present but unreadable: assume a live owner rather than delete
            # someone else's lock on the strength of a parse error.
            return True, -1
        if pid <= 0:
            return False, pid
        try:
            os.kill(pid, 0)
            return True, pid
        except ProcessLookupError:
            return False, pid          # owner is gone; the lock is stale
        except PermissionError:
            return True, pid           # exists, owned by another user

    def __enter__(self) -> "RunLock":
        for attempt in range(2):
            # The payload is written to a temporary file first and linked into
            # place, so the lock is never visible in a half-written state.
            # Creating it empty and filling it afterwards leaves a window in
            # which a competitor reads an unparseable lock, concludes it is
            # stale, and deletes a live one — which is exactly how two
            # coordinators end up sharing a run.
            tmp = self.path.with_name(f".run.lock.{os.getpid()}")
            tmp.write_bytes(self._payload())
            try:
                os.link(tmp, self.path)
                self._held = True
                return self
            except FileExistsError:
                alive, pid = self._owner_alive()
                if alive:
                    raise BulkError(
                        f"run is already locked by pid {pid}. Two coordinators "
                        f"writing one run would interleave shard commits."
                    ) from None
                if attempt == 0:
                    # Stale lock from a killed process; reclaim it once. If
                    # someone else wins the retry, that lock is not ours to break.
                    self.path.unlink(missing_ok=True)
                    continue
                raise BulkError(
                    f"could not acquire {self.path}: another process claimed "
                    f"it while a stale lock was being cleared."
                ) from None
            finally:
                tmp.unlink(missing_ok=True)
        raise BulkError(f"could not acquire {self.path}")

    def __exit__(self, *exc) -> None:
        if self._held:
            self.path.unlink(missing_ok=True)
            self._held = False


def build_normalizer(plan: dict, lang: str, device: str):
    """One Normalizer per language, configured from the pinned plan."""
    from mlnorm.backends.ufal.input_construction import CONTEXT_POLICY_VERSION
    from mlnorm.normalizer import Normalizer

    execution = plan.get("execution") or {}
    models = plan.get("models") or {}
    declared = models.get(lang)
    if not declared:
        raise BulkError(f"no model declared for lang '{lang}'")

    default = dict(declared.get("compatibility")
                   or plan.get("default_compatibility") or {})
    missing = [k for k in ("whitespace", "target_format", "sentinel_id_0_model")
               if k not in default]
    if missing:
        raise BulkError(
            f"the plan declares no {', '.join(missing)} for '{lang}'. A "
            f"checkpoint's convention decides how its input is encoded and how "
            f"its output is read; it is refused rather than defaulted."
        )
    declaration = dict(default)
    if declared.get("revision"):
        # Bound to the planned revision: the runtime refuses the declaration
        # if the checkpoint now resolves to other weights.
        declaration["revision"] = declared["revision"]
    backend_config = {
        # The plan names the checkpoint for each language, so the run selects
        # it explicitly rather than through the language profile.
        "model_map": {lang: declared["model"]},
        "compatibility_map": {declared["model"]: declaration},
        "max_encoded_length": plan.get("max_encoded_length"),
        "context_policy": CONTEXT_POLICY_VERSION,
        "enhance": bool(execution.get("enhance", False)),
        "dict_validation": bool(execution.get("dict_validation", False)),
        "device": device,
        "batch_size": int(execution.get("model_batch_size", 8)),
        "decoder_retry_max_length": execution.get("decoder_retry_max_length"),
    }
    kwargs = {"lang": lang, "backend": "ufal", "backend_config": backend_config}
    if execution.get("bias") is not None:
        kwargs["bias"] = execution["bias"]
    if execution.get("casing") is not None:
        kwargs["casing"] = execution["casing"]
    return Normalizer(**kwargs)


def reusable_shard(run_dir: Path, spec: ShardSpec, plan: dict) -> Optional[str]:
    """Why a ``done`` shard may not be reused, or None if it may.

    ``done`` means the shard finished under *some* conditions. Resume needs a
    stronger claim: that it finished under the conditions this run is still
    using. Code identity and context policy are part of that, because a change
    to windowing or inference makes the earlier output a different computation
    wearing the same label.
    """
    manifest_path = shard_dir(run_dir, spec) / "manifest.json"
    if not manifest_path.is_file():
        return "its manifest is missing"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return f"its manifest is unreadable ({exc})"

    recorded = manifest.get("plan_source_hashes") or {}
    current = source_hashes()
    changed = sorted(k for k in set(recorded) | set(current)
                     if recorded.get(k) != current.get(k))
    if recorded and changed:
        return (f"it was produced by different code ({', '.join(changed)} "
                f"changed since)")
    if manifest.get("context_policy") != plan.get("context_policy"):
        return (f"it used context policy "
                f"{manifest.get('context_policy')!r}, the plan now declares "
                f"{plan.get('context_policy')!r}")
    if manifest.get("max_encoded_length") != plan.get("max_encoded_length"):
        return (f"it used max_encoded_length "
                f"{manifest.get('max_encoded_length')!r}, the plan declares "
                f"{plan.get('max_encoded_length')!r}")
    retry_ceiling = (plan.get("execution") or {}).get("decoder_retry_max_length")
    if manifest.get("decoder_retry_max_length") != retry_ceiling:
        return (f"it used decoder_retry_max_length "
                f"{manifest.get('decoder_retry_max_length')!r}, the plan declares "
                f"{retry_ceiling!r}")
    return None


def verify_loaded_bundle(nz, lang: str, plan: dict) -> dict:
    """Compare the loaded checkpoint against the plan, and return what ran.

    The plan records intent. This reads the bundle the backend actually holds —
    path, revision and the compatibility it resolved — so the manifest carries
    the run's identity rather than a copy of its request, and a registry that
    has been re-pinned since planning stops the shard instead of quietly
    producing output from a different checkpoint.
    """
    backend = nz._ensure_backend()
    describe = getattr(backend, "describe_source", None)
    runtime = describe(lang) if describe else None
    if not runtime:
        raise ProvenanceError(
            f"the backend reports no loaded checkpoint for '{lang}'; the run "
            f"cannot record what it actually used.")

    declared = (plan.get("models") or {}).get(lang) or {}
    expected_compat = dict(declared.get("compatibility")
                           or plan.get("default_compatibility") or {})
    mismatches = []
    if declared.get("model") and runtime.get("path") != declared["model"]:
        mismatches.append(
            f"model {runtime.get('path')!r} != declared {declared['model']!r}")
    if declared.get("revision") and runtime.get("revision") != declared["revision"]:
        mismatches.append(
            f"revision {runtime.get('revision')!r} != pinned "
            f"{declared['revision']!r}")
    for key in ("whitespace", "target_format", "sentinel_id_0_model"):
        if key in expected_compat and runtime.get(key) != expected_compat[key]:
            mismatches.append(
                f"{key} {runtime.get(key)!r} != declared {expected_compat[key]!r}")
    retry_ceiling = (plan.get("execution") or {}).get("decoder_retry_max_length")
    if runtime.get("decoder_retry_max_length") != retry_ceiling:
        mismatches.append(
            f"decoder_retry_max_length {runtime.get('decoder_retry_max_length')!r} "
            f"!= declared {retry_ceiling!r}")
    if mismatches:
        raise ProvenanceError(
            f"the checkpoint loaded for '{lang}' does not match the plan: "
            + "; ".join(mismatches)
            + ". Output from a different checkpoint or convention is not the "
              "run that was planned."
        )
    return runtime


def run(
    run_dir: Path, *, device: str = "cpu", datasets: Optional[list[str]] = None,
    langs: Optional[list[str]] = None, max_shards: Optional[int] = None,
    resume: bool = False, log=print,
) -> dict:
    """Execute pending shards on one device, committing each as it finishes."""
    plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
    current = source_hashes()
    pinned = plan.get("source_hashes") or {}
    drift = {k: (pinned.get(k), current.get(k))
             for k in set(pinned) | set(current) if pinned.get(k) != current.get(k)}
    if drift and not resume:
        raise BulkError(
            f"code has changed since the plan was pinned: {sorted(drift)}. "
            f"Shards produced before and after would not be the same "
            f"computation. Start a new run, or pass --resume deliberately.")
    if drift:
        log(f"WARNING: code differs from the pinned plan: {sorted(drift)}")

    entries = load_inventory(run_dir)
    # Source identity is checked once per file, before any of its shards are
    # skipped: a `done` shard is only reusable if the input it was produced
    # from is still the input the plan pinned.
    validated_sources: set[str] = set()
    verified_langs: set[str] = set()
    by_lang: dict[str, object] = {}
    done = failed = skipped = attempted = 0
    completed_slots = 0
    results: list[dict] = []

    with RunLock(run_dir):
        for entry in entries:
            if entry.blocked:
                continue
            if datasets and entry.dataset not in datasets:
                continue
            if langs and entry.lang not in langs:
                continue

            offsets: Optional[list[int]] = None
            if entry.file_id not in validated_sources:
                current_sha = sha256_file(Path(entry.abs_path))
                if current_sha != entry.sha256:
                    raise BulkError(
                        f"{entry.rel_path} changed since the plan was pinned "
                        f"({current_sha[:16]} != {entry.sha256[:16]}). Shards "
                        f"already marked done describe the previous contents, "
                        f"so they may not be reused. Re-plan into a new run.")
                validated_sources.add(entry.file_id)
            for spec in entry.shards:
                if max_shards is not None and attempted >= max_shards:
                    break
                state = shard_state(run_dir, spec)
                if state == "done":
                    reused = reusable_shard(run_dir, spec, plan)
                    if reused is not None:
                        raise BulkError(
                            f"{entry.rel_path} {spec.shard_id} is marked done "
                            f"but {reused}. It cannot be skipped as completed "
                            f"work.")
                    skipped += 1
                    continue
                if state == "blocked":
                    continue
                if offsets is None:
                    # Re-derive boundaries and confirm the source is unchanged;
                    # stale byte offsets would slice the wrong records.
                    scan = scan_file(Path(entry.abs_path))
                    if scan["sha256"] != entry.sha256:
                        raise BulkError(
                            f"{entry.rel_path} changed since the plan was "
                            f"pinned; its byte offsets no longer apply.")
                    offsets = scan["offsets"]
                if entry.lang not in by_lang:
                    log(f"loading {entry.lang} on {device}")
                    by_lang[entry.lang] = build_normalizer(plan, entry.lang, device)
                attempted += 1
                try:
                    manifest = run_shard(
                        by_lang[entry.lang], run_dir, entry, spec, plan,
                        offsets, device=device)
                except ProvenanceError:
                    # Systemic, not per-shard: stop instead of failing every
                    # shard of this language one expensive batch at a time.
                    raise
                except Exception as exc:
                    failed += 1
                    d = shard_dir(run_dir, spec)
                    d.mkdir(parents=True, exist_ok=True)
                    (d / "manifest.json").write_text(json.dumps({
                        "state": "failed", "shard_id": spec.shard_id,
                        "file_id": spec.file_id, "rel_path": entry.rel_path,
                        "error": f"{type(exc).__name__}: {exc}",
                    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    log(f"FAILED {entry.rel_path} {spec.shard_id}: "
                        f"{type(exc).__name__}: {exc}")
                    continue
                done += 1
                completed_slots += manifest["n_slots"]
                results.append(manifest)
                rate = manifest.get("slots_per_second")
                artifact = manifest.get("runtime_artifact") or {}
                if artifact and entry.lang not in verified_langs:
                    verified_langs.add(entry.lang)
                    log(f"  {entry.lang} verified: {artifact.get('path')}@"
                        f"{str(artifact.get('revision'))[:12]} "
                        f"{artifact.get('whitespace')}/"
                        f"{artifact.get('target_format')}/"
                        f"{artifact.get('sentinel_id_0_model')}")
                log(f"done {entry.rel_path} {spec.shard_id}: "
                    f"{manifest['n_slots']} slots, "
                    f"{manifest['changed_slots']} changed, "
                    f"{manifest['empty_slots']} empty"
                    + (f", {rate:.1f} slots/s" if rate else ""))
            merged = merge_file(run_dir, entry, plan)
            if merged:
                log(f"merged {entry.rel_path}")
            if max_shards is not None and attempted >= max_shards:
                break

    summary = {
        "shards_attempted": attempted,
        "shards_done": done, "shards_failed": failed,
        "shards_skipped": skipped, "slots_completed": completed_slots,
        "device": device,
    }
    write_status(run_dir)
    return summary


def collect_status(run_dir: Path) -> dict:
    plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
    entries = load_inventory(run_dir)
    counts = {"done": 0, "pending": 0, "blocked": 0, "failed": 0, "corrupt": 0}
    completed_slots = 0
    expected_slots = 0
    files_final = 0
    per_lang: dict[str, dict] = {}
    changed = empty = 0
    full_context = windowed = 0
    for entry in entries:
        expected_slots += entry.n_slots
        lang = per_lang.setdefault(
            entry.lang or "?", {"done": 0, "pending": 0, "blocked": 0,
                                "failed": 0, "corrupt": 0, "slots": 0})
        for spec in entry.shards:
            state = shard_state(run_dir, spec)
            if state not in counts:
                state = "failed"
            counts[state] += 1
            lang[state] = lang.get(state, 0) + 1
            if state == "done":
                data = json.loads(
                    (shard_dir(run_dir, spec) / "manifest.json").read_text())
                completed_slots += data.get("n_slots", 0)
                lang["slots"] += data.get("n_slots", 0)
                changed += data.get("changed_slots", 0)
                empty += data.get("empty_slots", 0)
                stats = data.get("context_stats") or {}
                full_context += stats.get("full_context_targets", 0)
                windowed += stats.get("windowed_targets", 0)
        manifest_path = run_dir / "manifests" / f"{entry.file_id}.json"
        final = run_dir / "outputs" / entry.rel_path
        # A manifest alone is not a published file: the output can be deleted
        # or replaced afterwards, and completion must notice.
        if manifest_path.is_file() and final.is_file():
            recorded = json.loads(manifest_path.read_text()).get("output_sha256")
            if recorded == sha256_file(final):
                files_final += 1

    incomplete = (counts["pending"] or counts["failed"] or counts["blocked"]
                  or counts["corrupt"] or files_final != len(entries))
    return {
        "schema_version": SCHEMA_VERSION,
        "selection": plan.get("selection", {"splits": None}),
        "shards": counts,
        "files_expected": len(entries),
        "files_final": files_final,
        "slots_expected": expected_slots,
        "slots_completed": completed_slots,
        "coverage": completed_slots / expected_slots if expected_slots else 0.0,
        "changed_slots": changed,
        "empty_slots": empty,
        "changed_ratio": changed / completed_slots if completed_slots else None,
        "empty_ratio": empty / completed_slots if completed_slots else None,
        # Ratios over *completed* targets, with coverage reported beside them so
        # the unrun remainder is not hidden behind a percentage of the part
        # that finished.
        "full_context_targets": full_context,
        "windowed_targets": windowed,
        "full_context_ratio": (full_context / (full_context + windowed)
                               if (full_context + windowed) else None),
        "windowed_ratio": (windowed / (full_context + windowed)
                           if (full_context + windowed) else None),
        "per_lang": per_lang,
        "blocked_reasons": (plan.get("blocked") or {}).get("reasons", []),
        # A limited invocation finishing cleanly does not make the run complete.
        "run_complete": not incomplete,
        "linguistic_quality": "not_assessed",
    }


def write_status(run_dir: Path) -> dict:
    status = collect_status(run_dir)
    tmp = run_dir / "status.json.tmp"
    tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    os.replace(tmp, run_dir / "status.json")
    return status


def verify(run_dir: Path) -> dict:
    """Re-check every finalized output. Generates nothing.

    Structure alone is not evidence: a copy of RAW has exactly the right shape,
    and so does a tampered file whose slot counts were preserved. So this walks
    the whole commit chain — every shard done and checksum-matched, a file
    manifest present, the final output matching the checksum recorded when it
    was published, and the source still the one that was normalized — before it
    compares records and slots.
    """
    plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
    entries = load_inventory(run_dir)
    problems: list[dict] = []
    verified = 0

    for entry in entries:
        def fail(problem: str) -> None:
            problems.append({"rel_path": entry.rel_path, "problem": problem})

        if entry.blocked:
            fail(f"blocked: {entry.blocked}")
            continue

        bad_shards = [
            (spec.shard_id, shard_state(run_dir, spec))
            for spec in entry.shards
            if shard_state(run_dir, spec) != "done"
        ]
        if bad_shards:
            fail(f"{len(bad_shards)} shard(s) not done, e.g. "
                 f"{bad_shards[0][0]}={bad_shards[0][1]}")
            continue

        manifest_path = run_dir / "manifests" / f"{entry.file_id}.json"
        if not manifest_path.is_file():
            fail("no file manifest — the output was never published by a merge")
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        final = run_dir / "outputs" / entry.rel_path
        if not final.is_file():
            fail("no final output")
            continue
        actual = sha256_file(final)
        if manifest.get("output_sha256") != actual:
            fail(f"final output does not match the checksum recorded at merge "
                 f"({actual[:16]} != {str(manifest.get('output_sha256'))[:16]})")
            continue

        source = Path(entry.abs_path)
        if not source.is_file():
            fail("source file is gone")
            continue
        source_now = sha256_file(source)
        if source_now != entry.sha256:
            fail("source changed since the plan was pinned")
            continue
        if manifest.get("source_sha256") not in (None, entry.sha256):
            fail("the merge recorded a different source than the plan pinned")
            continue

        source_records = [json.loads(l) for l in
                          source.read_text(encoding="utf-8").splitlines() if l.strip()]
        produced = [json.loads(l) for l in
                    final.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(produced) != len(source_records):
            fail(f"{len(produced)} records vs {len(source_records)}")
            continue
        bad = None
        for src, dst in zip(source_records, produced):
            if src["sentence_idx"] != dst.get("sentence_idx"):
                bad = "sentence_idx mismatch"; break
            out = dst.get("tokens")
            if not isinstance(out, list) or len(out) != len(src["tokens"]):
                bad = f"slot count changed at {src['sentence_idx']}"; break
            if not all(isinstance(t, str) for t in out):
                bad = f"non-string slot at {src['sentence_idx']}"; break
        if bad:
            fail(bad)
            continue
        verified += 1

    status = collect_status(run_dir)
    result = {
        "schema_version": SCHEMA_VERSION,
        "selection": plan.get("selection", {"splits": None}),
        "files_verified": verified,
        "files_expected": len(entries),
        "problems": problems,
        "status": status,
        "verified": verified == len(entries) and not problems,
        "linguistic_quality": "not_assessed",
    }
    (run_dir / "verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result
