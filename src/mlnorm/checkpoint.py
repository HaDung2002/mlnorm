"""
Result checkpoints for ``normalize_tokens_file`` (resume after a failure).

A checkpoint is an append-only JSONL file, separate from the output, that
holds the *final* normalized tokens of every record in each runner batch that
finished, bound to the exact input position and record:

    {"format": "mlnorm-token-checkpoint/1", "binding": {...}, ...}   header
    {"n": 0, "sid": 17, "record_sha256": "...", "tokens": [...]}      record
    {"n": 1, ...}
    {"commit": 1, "records": 2, "digest": "...", "session": "...", ...}

The resume unit is the runner batch (``--batch-sentences``/``--batch-tokens``
records). A batch's records are appended and fsynced first; only then is its
commit line appended and fsynced. Only records covered by a commit line whose
count and running SHA-256 (over every record line so far, in order) verify
are *committed*. Records after the last commit — a batch cut off by a crash,
or a torn last line — were never committed and are ignored; their valid
responses may still be in the job's LLM cache. A complete commit line that
does not verify, or a damaged line before the last valid commit, means the
checkpoint cannot be trusted: reading fails and nothing is guessed.

Each record carries its 0-based input position ``n`` and the SHA-256 of the
input record (canonical JSON), and the header binds the checkpoint to the
input file's SHA-256, the output path, the runner options and the backend's
output-affecting settings. A resume is refused when any of them differ.

Resuming copies the committed prefix verbatim into a *new* checkpoint (one
pass, once), so the source checkpoint is never modified and every attempt
has its own file; the new checkpoint then grows by appending.
"""

from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import inspect
import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from mlnorm.models import (
    GENERATION_FAILURES,
    SLOT_STATUS_FIELD,
    SLOT_STATUS_OK,
    SLOT_STATUS_VERSION,
)
from mlnorm.output_validity import check_output_tokens, nul_slot

CHECKPOINT_FORMAT = "mlnorm-token-checkpoint/1"

#: Keys of a committed record. A run that records generation failures adds
#: ``slot_status`` (see :func:`_valid_slot_status`).
_RECORD_KEYS = frozenset({"n", "sid", "record_sha256", "tokens"})


def _valid_slot_status(value, n_slots: int) -> bool:
    """``{"version": SLOT_STATUS_VERSION, "values": [...]}``, one known value per slot."""
    allowed = {SLOT_STATUS_OK, *GENERATION_FAILURES}
    return (isinstance(value, dict) and set(value) == {"version", "values"}
            and type(value["version"]) is int and value["version"] == SLOT_STATUS_VERSION
            and isinstance(value["values"], list) and len(value["values"]) == n_slots
            and all(isinstance(v, str) and v in allowed for v in value["values"]))

#: Backend settings that do not change what a response means: credentials,
#: where the cache lives, and transport/parallelism knobs. Everything else in
#: the backend config is part of the compatibility binding.
OPERATIONAL_KEYS = frozenset({
    "api_key", "api_key_file", "cache", "cache_path", "concurrency",
    "timeout_s", "max_retries",
})


#: Keys that hold a credential. Removed wherever they appear in a recorded
#: backend config, not only at the top level as :data:`OPERATIONAL_KEYS` are: a
#: cascade nests whole backend configs in its stages, and a stage's key used to
#: reach the checkpoint header. Changing a key does not change what a response
#: means, so a resume across a key change stays compatible.
CREDENTIAL_KEYS = frozenset({"api_key"})

#: Constructor arguments that do not change a backend's output, left out of
#: what a Python API run records (the command line leaves the device and model
#: cache out of its binding for the same reason).
_API_OPERATIONAL_KEYS = OPERATIONAL_KEYS | {"device", "cache_dir"}


def _without_credentials(value: Any) -> Any:
    """
    *value* with every :data:`CREDENTIAL_KEYS` entry removed, at any depth.

    Callers pass the JSON form (:func:`_jsonable`), so a tuple — a cascade
    stage written ``("llm", {...})`` — has already become a list; tuples are
    walked too, so nothing depends on that.
    """
    if isinstance(value, dict):
        return {k: _without_credentials(v) for k, v in value.items()
                if k not in CREDENTIAL_KEYS}
    if isinstance(value, (list, tuple)):
        return [_without_credentials(v) for v in value]
    return value


def _has_credentials(value: Any, *, keys: bool = True) -> bool:
    """
    Whether *value* holds a credential: a non-empty key under
    :data:`CREDENTIAL_KEYS` (when *keys*), or an ``endpoint`` carrying
    credentials — at any depth.
    """
    from mlnorm.backends.llm.config import endpoint_credential_problem

    if isinstance(value, dict):
        for k, v in value.items():
            if keys and k in CREDENTIAL_KEYS and v:
                return True
            if k == "endpoint" and endpoint_credential_problem(v) is not None:
                return True
            if _has_credentials(v, keys=keys):
                return True
        return False
    if isinstance(value, (list, tuple)):
        return any(_has_credentials(v, keys=keys) for v in value)
    return False


def _safe_binding(binding: Any) -> Any:
    """
    *binding* as it may be compared with a checkpoint or written into one.

    Whoever built it: :func:`backend_identity` already leaves credentials out,
    but a caller can pass its own ``checkpoint_identity``. Credential keys are
    removed at any depth, as :func:`backend_identity` removes them. An
    endpoint carrying credentials cannot be cleaned without changing what
    identifies the route, so it is refused.

    The binding is first put in the form it is written in (:func:`_jsonable`),
    so what is checked is exactly what would reach the file: a tuple, or any
    other value JSON serializes differently, is checked after conversion.

    Raises:
        CheckpointError: An endpoint in *binding* carries credentials.
    """
    binding = _jsonable(binding)
    if _has_credentials(binding, keys=False):
        raise CheckpointError(
            "the checkpoint binding holds an endpoint that carries credentials "
            "(user info or a key-like query parameter); it is neither written "
            "to a checkpoint nor compared with one. Remove the credentials "
            "from the endpoint and supply the key through api_key_file or the "
            "provider's environment variable.")
    return _without_credentials(binding)


class CheckpointError(ValueError):
    """A checkpoint that cannot be used: incompatible, damaged or busy."""


def version_transitions() -> dict:
    """
    The only version changes a resume accepts: ``{field: (old, new)}`` under
    ``identity.backend.versions``. ``src_recovery`` did not exist before
    ``token-slots-src-recovery/1`` (recovery changed only the schema), and
    ``src_b64_recovery`` not before ``token-slots-src-b64-recovery/1`` (a
    quote-holding src was recovered with the plain note), so an old binding
    without either may continue under exactly that version. Both decide only
    how a rejected reply is retried; every accepted reply still passed the
    same validator. ``recovery_schedule`` (``token-slots-recovery-schedule/1``)
    likewise only adds one recovery attempt in a narrow case, and
    ``blank_out_recovery`` (``token-slots-blank-out-recovery/1``) only adds a
    note to the recovery attempt after a blank "out" (before it, that attempt
    resent the request unchanged). Nothing else is relaxed.
    """
    from mlnorm.backends.llm.prompts import (
        TOKEN_BLANK_OUT_RECOVERY_VERSION, TOKEN_RECOVERY_SCHEDULE_VERSION,
        TOKEN_SRC_B64_RECOVERY_VERSION, TOKEN_SRC_RECOVERY_VERSION,
    )
    return {"src_recovery": (None, TOKEN_SRC_RECOVERY_VERSION),
            "src_b64_recovery": (None, TOKEN_SRC_B64_RECOVERY_VERSION),
            "recovery_schedule": (None, TOKEN_RECOVERY_SCHEDULE_VERSION),
            "blank_out_recovery": (None, TOKEN_BLANK_OUT_RECOVERY_VERSION)}


def _versions(binding: Any) -> Optional[dict]:
    """The backend versions in a binding: identity.backend.versions (CLI) or identity.versions."""
    identity = binding.get("identity") if isinstance(binding, dict) else None
    if isinstance(identity, dict) and isinstance(identity.get("backend"), dict):
        identity = identity["backend"]
    versions = identity.get("versions") if isinstance(identity, dict) else None
    return versions if isinstance(versions, dict) else None


def _backend_identity_of(binding: Any) -> Optional[dict]:
    """The backend identity in a binding: identity.backend (CLI) or identity."""
    identity = binding.get("identity") if isinstance(binding, dict) else None
    if isinstance(identity, dict) and isinstance(identity.get("backend"), dict):
        identity = identity["backend"]
    return identity if isinstance(identity, dict) else None


def _predates_effective_identity(stored: Any, current: Any) -> bool:
    """
    True when the run records what its backend will actually use
    (``effective``) and the checkpoint, written before that was recorded, does
    not: the saved slots' checkpoint and convention cannot be confirmed.
    """
    stored_id, current_id = _backend_identity_of(stored), _backend_identity_of(current)
    return (current_id is not None and "effective" in current_id
            and stored_id is not None and "effective" not in stored_id)


def _predates_api_configuration(stored: Any, current: Any) -> Optional[str]:
    """
    The backend's name when *current* is a Python API binding that records the
    run's configuration (:func:`api_identity`) and *stored*, written before
    that was recorded, has ``config: null`` — its slots cannot be matched to a
    dictionary, stage or option. Command-line bindings never match.
    """
    def plain(binding: Any) -> Optional[dict]:
        identity = binding.get("identity") if isinstance(binding, dict) else None
        if not isinstance(identity, dict) or isinstance(identity.get("backend"), dict):
            return None                       # absent, or a command-line identity
        return identity

    stored_id, current_id = plain(stored), plain(current)
    if (stored_id is not None and current_id is not None
            and "config" in stored_id and stored_id["config"] is None
            and isinstance(current_id.get("config"), dict)
            and "normalizer" in current_id["config"]):
        return str(stored_id.get("backend"))
    return None


def _apply_transitions(stored: Any, current: dict) -> tuple[dict, list[dict]]:
    """*current* with each allowed transition from *stored* undone, and the list applied."""
    stored_v, current_v = _versions(stored), _versions(current)
    if stored_v is None or current_v is None:
        return current, []
    applied = []
    for name, (old, new) in version_transitions().items():
        if name not in stored_v and old is None and current_v.get(name) == new:
            applied.append({"field": name, "from": old, "to": new})
    if not applied:
        return current, []
    adjusted = json.loads(json.dumps(current))
    for t in applied:
        del _versions(adjusted)[t["field"]]
    return adjusted, applied


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jsonable(value: Any) -> Any:
    """What *value* reads back as from JSON, so stored and fresh compare equal."""
    return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str))


def record_sha256(record: dict) -> str:
    """SHA-256 of an input record: canonical JSON, IDs and metadata included."""
    text = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def backend_identity(nz, config_snapshot: Optional[dict] = None, *,
                     lang: Optional[str] = None) -> dict:
    """
    The backend's output-affecting settings, for the binding.

    Uses the resolved config object when the backend has one (LLM: every
    ``LlmConfig`` field but :data:`OPERATIONAL_KEYS`), else the backend config
    file's content. For the LLM backend the prompt, protocol and schema
    versions are included: a new prompt makes old and new answers
    incompatible. Source code is deliberately not hashed — resuming after a
    bug fix is the point.

    With *lang*, a backend that can say what it will actually use for that
    language (``binding_identity(lang)``; UFAL: checkpoint, revision and
    declared convention) adds it as ``effective``. The configuration a user
    passes cannot say this: with no configuration at all, the checkpoint
    convention still comes from mlnorm's declarations, which can change
    between versions.
    """
    backend = nz._ensure_backend()
    cfg = getattr(backend, "cfg", None)
    if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        config = {k: v for k, v in dataclasses.asdict(cfg).items()
                  if k not in OPERATIONAL_KEYS}
    elif isinstance(config_snapshot, dict):
        content = config_snapshot.get("content", config_snapshot)
        config = ({k: v for k, v in content.items() if k not in OPERATIONAL_KEYS}
                  if isinstance(content, dict) else content)
    else:
        config = None
    # Credentials nested below the top level (a cascade stage's api_key) are
    # kept out of the binding too; nothing else is removed, so the identity of
    # a configuration without credentials is unchanged.
    config = _without_credentials(_jsonable(config))
    identity: dict = {"backend": getattr(backend, "name", type(backend).__name__),
                      "config": config}
    effective = getattr(backend, "binding_identity", None)
    if lang is not None and callable(effective):
        identity["effective"] = effective(lang)
    if identity["backend"] == "llm":
        identity["versions"] = _llm_versions(cfg)
    return _jsonable(identity)


def _llm_versions(cfg: Any) -> dict:
    """
    The LLM prompt, protocol and schema versions: a new prompt changes answers.

    With ``scoring: slot_logprobs`` also ``slot_score``, the rule that makes a
    score: it decides which answers ``abstain_below`` keeps. Other settings are
    recorded without it, so that their checkpoints stay resumable.
    """
    from mlnorm.backends.llm.parsing import (
        TOKEN_SCHEMA_VERSION, TOKEN_TARGET_SCHEMA_VERSION,
    )
    from mlnorm.backends.llm.prompts import TOKEN_PROMPT_VERSION, TOKEN_PROTOCOL
    from mlnorm.backends.llm.prompts import (
        TOKEN_BLANK_OUT_RECOVERY_VERSION, TOKEN_RECOVERY_SCHEDULE_VERSION,
        TOKEN_SRC_B64_RECOVERY_VERSION, TOKEN_SRC_RECOVERY_VERSION,
    )
    from mlnorm.backends.llm.slot_scores import TOKEN_SLOT_SCORE_VERSION
    return {
        "prompt": TOKEN_PROMPT_VERSION, "protocol": TOKEN_PROTOCOL,
        "schema": TOKEN_SCHEMA_VERSION, "recovery_schema": TOKEN_TARGET_SCHEMA_VERSION,
        "src_recovery": TOKEN_SRC_RECOVERY_VERSION,
        "src_b64_recovery": TOKEN_SRC_B64_RECOVERY_VERSION,
        "recovery_schedule": TOKEN_RECOVERY_SCHEDULE_VERSION,
        "blank_out_recovery": TOKEN_BLANK_OUT_RECOVERY_VERSION,
        **({"slot_score": TOKEN_SLOT_SCORE_VERSION}
           if getattr(cfg, "scoring", None) == "slot_logprobs" else {}),
    }


#: Normalizer options that change the tokens a run writes.
_NORMALIZER_OPTIONS = ("bias", "casing", "merge_repair", "enhance",
                       "abstain_below", "abstain_margin", "validate_backend_output")


def _settings(value: Any) -> Any:
    """Recorded settings: operational keys (top level) and credentials (any depth) left out."""
    value = _jsonable(value)
    if isinstance(value, dict):
        value = {k: v for k, v in value.items() if k not in _API_OPERATIONAL_KEYS}
    return _without_credentials(value)


def _arguments(backend: Any, kwargs: Optional[dict]) -> dict:
    """
    *kwargs* as the backend's constructor takes them: with the defaults of the
    arguments not given, which are as much a part of what runs.
    """
    kwargs = dict(kwargs or {})
    try:
        signature = inspect.signature(type(backend).__init__)
        bound = signature.bind_partial(backend, **kwargs)
    except (TypeError, ValueError):
        return kwargs
    bound.apply_defaults()
    arguments: dict = {}
    for name, value in list(bound.arguments.items())[1:]:          # not self
        kind = signature.parameters[name].kind
        if kind is inspect.Parameter.VAR_KEYWORD:
            arguments.update(value)
        elif kind is not inspect.Parameter.VAR_POSITIONAL:
            arguments[name] = value
    return arguments


def _resolved_identity(backend: Any, kwargs: Optional[dict], lang: Optional[str]) -> dict:
    """
    What *backend*, built from *kwargs*, uses for *lang*, as it takes effect.

    ``config`` is the resolved config object when there is one (LLM), else
    the backend's own record of what it holds and will use when it has one
    (MFR: its options and the SHA-256 of each dictionary; UFAL: its
    settings), else the constructor arguments with defaults. A cascade adds its ``stages`` in the order they
    run, each with its ``min_confidence`` and this same record. A backend
    that can say which checkpoint it will use (UFAL) adds ``effective``; an
    LLM adds its prompt and schema ``versions``.
    """
    name = getattr(backend, "name", type(backend).__name__)
    out: dict = {"backend": name}
    cfg = getattr(backend, "cfg", None)
    stages = getattr(backend, "binding_stages", None)
    recorded = getattr(backend, "configuration_identity", None)
    if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        out["config"] = _settings(dataclasses.asdict(cfg))
    elif callable(stages):
        arguments = _arguments(backend, kwargs)
        arguments.pop("stages", None)
        out["config"] = _settings(arguments)
        out["stages"] = [
            {"order": i, "min_confidence": threshold,
             **_resolved_identity(stage, stage_kwargs, lang)}
            for i, (_, stage_kwargs, threshold, stage) in enumerate(stages())
        ]
    elif callable(recorded) and lang is not None:
        out["config"] = _settings(recorded(lang))
    else:
        out["config"] = _settings(_arguments(backend, kwargs))
    effective = getattr(backend, "binding_identity", None)
    if lang is not None and callable(effective):
        out["effective"] = effective(lang)
    if name == "llm":
        out["versions"] = _llm_versions(cfg)
    return out


def api_identity(nz, *, lang: Optional[str] = None) -> dict:
    """
    The binding identity of a run started from the Python API, which has no
    configuration file to record.

    :func:`backend_identity`, and — for a backend without a resolved config
    object (MFR, UFAL, cascade) — what the run configured, under ``config``:
    the Normalizer options that change its tokens, the backend's settings as
    they take effect (for MFR, the SHA-256 of the dictionary each language
    uses; for a cascade, every stage in order with its threshold and own
    settings; see :func:`_resolved_identity`). The LLM backend's identity
    already holds its resolved ``LlmConfig`` and is returned unchanged, so
    its existing checkpoints stay resumable.
    """
    identity = backend_identity(nz, lang=lang)
    if identity.get("config") is not None:
        return identity
    backend = nz._ensure_backend()
    # What the backend was built with: the caller's backend_config may have
    # changed since, which the built backend never sees. A backend that
    # reports its own settings (MFR, UFAL) is read directly instead.
    kwargs = getattr(nz, "_built_backend_kwargs", None)
    if kwargs is None and callable(getattr(nz, "_backend_kwargs", None)):
        kwargs = nz._backend_kwargs()           # a backend injected, not built here
    resolved = _resolved_identity(backend, kwargs, lang)
    config = {"normalizer": {name: getattr(nz, name, None) for name in _NORMALIZER_OPTIONS},
              "backend": resolved["config"]}
    if "stages" in resolved:
        config["stages"] = resolved["stages"]
    identity["config"] = config
    return _jsonable(identity)


def _differences(stored: Any, current: Any, prefix: str = "", partial: bool = False) -> list[str]:
    """Dotted names of the fields that differ; *partial* checks only *current*'s keys."""
    if isinstance(stored, dict) and isinstance(current, dict):
        out: list[str] = []
        for key in sorted(set(current) if partial else set(stored) | set(current)):
            name = f"{prefix}.{key}" if prefix else str(key)
            if key not in stored or key not in current:
                out.append(name)
            else:
                out.extend(_differences(stored[key], current[key], name, partial))
        return out
    if (isinstance(stored, list) and isinstance(current, list)
            and len(stored) == len(current) and stored != current):
        # Same length: name the item that differs (a cascade's stage 0
        # threshold), not just the list.
        out = []
        for i, (old, new) in enumerate(zip(stored, current)):
            out.extend(_differences(old, new, f"{prefix}.{i}" if prefix else str(i), partial))
        return out
    return [] if stored == current else [prefix or "(value)"]


@dataclasses.dataclass
class CommittedPrefix:
    """The verified, committed part of a checkpoint."""

    path: str
    header: dict
    records: list[dict]              # {"n", "sid", "record_sha256", "tokens"}
    commits: list[dict]
    lines: list[bytes]               # verbatim committed record + commit lines
    hasher: Any                      # running SHA-256 after the last commit
    ignored_tail_lines: int = 0      # uncommitted lines after the last commit
    #: Allowed version transitions applied when this checkpoint was read
    #: (its records were produced under the "from" version).
    transitions: list = dataclasses.field(default_factory=list)

    def sessions(self) -> list[dict]:
        """Which attempt committed what: session, records and trace reference."""
        out: dict[str, dict] = {}
        for c in self.commits:
            s = out.setdefault(c.get("session"), {
                "session": c.get("session"), "checkpoint": c.get("checkpoint"),
                "commits": 0, "records": 0, "trace": [],
            })
            s["commits"] += 1
            s["records"] = c["records"]
            if c.get("trace") and c["trace"] not in s["trace"]:
                s["trace"].append(c["trace"])
        for s in out.values():
            if not s["trace"]:
                s["trace"] = None
        return list(out.values())


def read_checkpoint(path: str, binding: dict, *, partial: bool = False) -> CommittedPrefix:
    """
    Read and verify *path* against *binding*; return its committed prefix.

    With *partial*, only the fields present in *binding* are compared (the
    RAW runner's preflight, which knows the input, output and versions but
    not the CLI's full settings; the CLI then checks everything).

    Takes a shared lock for the read: a checkpoint another process holds for
    writing is refused rather than read half-way.

    Raises:
        CheckpointError: Missing, busy, incompatible or damaged checkpoint.
    """
    try:
        f = open(path, "rb")
    except OSError as exc:
        raise CheckpointError(f"checkpoint {path} cannot be opened ({exc.strerror})") from None
    with f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise CheckpointError(
                f"checkpoint {path} is being written by another process") from None
        raw = f.read()
    lines = raw.split(b"\n")
    tail = lines.pop()                    # b"" if the file ends with a newline
    if not lines:
        raise CheckpointError(f"checkpoint {path} has no complete header line")
    try:
        header = json.loads(lines[0])
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise CheckpointError(f"checkpoint {path}: header is not valid JSON") from None
    if not isinstance(header, dict) or header.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(
            f"checkpoint {path}: format {header.get('format') if isinstance(header, dict) else None!r}, "
            f"expected {CHECKPOINT_FORMAT!r}")
    current, transitions = _apply_transitions(header.get("binding"),
                                              _jsonable(_safe_binding(binding)))
    changed = _differences(header.get("binding"), current, partial=partial)
    if changed and _has_credentials(header.get("binding")):
        raise CheckpointError(
            f"checkpoint {path} recorded a credential in its configuration (an "
            f"api_key, or credentials in an endpoint), as earlier mlnorm versions "
            f"could; current runs keep credentials out of checkpoints, so it "
            f"cannot be resumed. Start a fresh run with a new checkpoint and "
            f"output path, and delete this checkpoint or restrict access to it: "
            f"it holds the credential.")
    if changed and _predates_effective_identity(header.get("binding"), current):
        raise CheckpointError(
            f"checkpoint {path} does not record which checkpoint, revision and "
            f"convention produced its slots (it was written by an earlier "
            f"mlnorm), so this run cannot confirm that resuming it would be "
            f"consistent. Start a fresh run with a new checkpoint and output "
            f"path; this checkpoint and its output are left as they are.")
    unrecorded = changed and _predates_api_configuration(header.get("binding"), current)
    if unrecorded:
        raise CheckpointError(
            f"checkpoint {path} was written through the Python API by an "
            f"earlier mlnorm, which recorded no configuration for the "
            f"{unrecorded!r} backend ('config' is null): it does not say which "
            f"settings produced its slots (the normalizer options and the "
            f"backend's arguments; for MFR, the content of each dictionary; for "
            f"a cascade, its stages in order with their thresholds), so this "
            f"run cannot confirm that resuming it would be consistent. Start a "
            f"fresh run with a new checkpoint and output path; this checkpoint "
            f"and its output are left as they are.")
    if changed:
        raise CheckpointError(
            f"checkpoint {path} is incompatible with this run: "
            f"{', '.join(changed[:8])}{' ...' if len(changed) > 8 else ''} differ(s). "
            f"Start a fresh run.")

    hasher = hashlib.sha256()
    committed: list[dict] = []
    committed_lines: list[bytes] = []
    commits: list[dict] = []
    pending: list[tuple[dict, bytes]] = []
    pending_hasher = hasher.copy()
    bad_at: Optional[int] = None
    body = lines[1:]
    for i, line in enumerate(body):
        try:
            item = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            item = None
        is_record = (isinstance(item, dict)
                     and set(item) in (_RECORD_KEYS, _RECORD_KEYS | {SLOT_STATUS_FIELD})
                     and isinstance(item["n"], int) and isinstance(item["tokens"], list)
                     and all(isinstance(t, str) for t in item["tokens"])
                     and (SLOT_STATUS_FIELD not in item
                          or _valid_slot_status(item[SLOT_STATUS_FIELD], len(item["tokens"]))))
        is_commit = isinstance(item, dict) and "commit" in item
        if is_record:
            if item["n"] != len(committed) + len(pending):
                bad_at = i
                break
            pending.append((item, line))
            pending_hasher.update(line + b"\n")
        elif is_commit:
            ok = (isinstance(item.get("commit"), int) and item["commit"] == len(commits) + 1
                  and item.get("records") == len(committed) + len(pending)
                  and item.get("digest") == pending_hasher.hexdigest() and pending)
            if not ok:
                raise CheckpointError(
                    f"checkpoint {path}: commit line {i + 2} does not match the records "
                    f"before it; the checkpoint cannot be verified. Start a fresh run.")
            committed.extend(rec for rec, _ in pending)
            committed_lines.extend(ln for _, ln in pending)
            committed_lines.append(line)
            commits.append(item)
            pending = []
            hasher = pending_hasher.copy()
        else:
            bad_at = i
            break
    if bad_at is not None:
        # Anything after a damaged line is unverifiable. It is harmless only if
        # no commit follows: then the damage is in data that was never
        # committed (a torn write), which is simply redone.
        for later in body[bad_at + 1:]:
            try:
                item = json.loads(later)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if isinstance(item, dict) and "commit" in item:
                raise CheckpointError(
                    f"checkpoint {path}: line {bad_at + 2} is damaged but committed "
                    f"data follows; the checkpoint cannot be verified. Start a fresh run.")
    # Committed results are reused without going through a backend's parser
    # again, so an invalid token (checkpoints written before the NUL guard)
    # is refused here: never dropped, replaced or cut off before the record.
    for rec in committed:
        slot = nul_slot(rec["tokens"])
        if slot is not None:
            raise CheckpointError(
                f"checkpoint {path}: committed record {rec['n']} (sentence_idx "
                f"{rec['sid']}) slot {slot} holds a NUL character (U+0000). It is "
                f"not valid output, so this checkpoint cannot be reused; nothing "
                f"is removed or replaced automatically. Start a fresh run.")
    ignored = len(pending) + (len(body) - bad_at if bad_at is not None else 0) + (1 if tail else 0)
    return CommittedPrefix(path=path, header=header, records=committed, commits=commits,
                           lines=committed_lines, hasher=hasher, ignored_tail_lines=ignored,
                           transitions=transitions)


class CheckpointWriter:
    """
    Append-only writer for a new checkpoint file, holding an exclusive lock.

    The file is created exclusively: an existing path (another attempt's
    checkpoint) is never reopened or truncated.
    """

    def __init__(self, path: str, binding: dict, *, prefix: Optional[CommittedPrefix] = None,
                 trace_ref: Optional[dict] = None):
        # Checked before the file exists: a refused binding leaves nothing behind.
        binding = _safe_binding(binding)
        self.path = path
        self._output = (binding or {}).get("output") or path   # named in validity errors
        self.session = uuid.uuid4().hex
        self.trace_ref = trace_ref
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_APPEND, 0o600)
        except FileExistsError:
            raise CheckpointError(
                f"checkpoint {path} already exists; each attempt writes a new checkpoint") from None
        self._f = os.fdopen(fd, "ab")
        try:
            fcntl.flock(self._f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:                              # pragma: no cover
            self._f.close()
            raise CheckpointError(f"checkpoint {path} is locked by another process") from None
        header = {
            "format": CHECKPOINT_FORMAT, "created_utc": _now(), "session": self.session,
            "binding": _jsonable(binding),
            "resumed_from": None if prefix is None else {
                "checkpoint": prefix.path, "session": prefix.header.get("session"),
                "records": len(prefix.records), "commits": len(prefix.commits),
                "sessions": prefix.sessions(),
            },
            # Which versions the inherited records were produced under: every
            # transition so far, with the records committed before it.
            "version_transitions": [] if prefix is None else (
                list(prefix.header.get("version_transitions") or [])
                + [dict(t, records_before=len(prefix.records), source=prefix.path)
                   for t in prefix.transitions]),
        }
        self._write([json.dumps(header, ensure_ascii=False).encode("utf-8")])
        self.version_transitions = header["version_transitions"]
        self.records = 0
        self.commits = 0
        self._hasher = hashlib.sha256()
        if prefix is not None:
            # Verified committed lines, copied verbatim once: the running digest
            # and positions continue exactly where the source left off.
            self._write(prefix.lines)
            self.records = len(prefix.records)
            self.commits = len(prefix.commits)
            self._hasher = prefix.hasher.copy()

    def _write(self, lines: list[bytes]) -> None:
        self._f.write(b"".join(line + b"\n" for line in lines))
        self._f.flush()
        os.fsync(self._f.fileno())

    def commit(self, rows: list[tuple[int, int, str, list]], trace_batch: Optional[str] = None) -> dict:
        """
        Persist one batch: its records first (fsynced), then its commit line.

        *rows* are ``(position, sentence_idx, record_sha256, tokens)`` in input
        order, continuing from the last committed position, optionally with a
        fifth item: the record's per-slot status (``{"version", "values"}``)
        when the run writes one, else ``None``.
        """
        # Checked for the whole batch before any of it is written: an invalid
        # token is never committed (and the caller then publishes nothing).
        for row in rows:
            sid, tokens = row[1], row[3]
            check_output_tokens(tokens, path=self._output, sentence_idx=sid)
            status = row[4] if len(row) > 4 else None
            if status is not None and not _valid_slot_status(status, len(tokens)):
                raise CheckpointError(
                    f"checkpoint {self.path}: sentence_idx {sid}: invalid slot status")
        lines = []
        for row in rows:
            n, sid, digest, tokens = row[:4]
            status = row[4] if len(row) > 4 else None
            if n != self.records + len(lines):
                raise CheckpointError(f"checkpoint {self.path}: position {n} out of order")
            record = {"n": n, "sid": sid, "record_sha256": digest, "tokens": list(tokens)}
            if status is not None:
                record[SLOT_STATUS_FIELD] = status
            lines.append(json.dumps(record, ensure_ascii=False).encode("utf-8"))
        if not lines:
            return {}
        self._write(lines)
        for line in lines:
            self._hasher.update(line + b"\n")
        self.records += len(lines)
        self.commits += 1
        marker = {"commit": self.commits, "records": self.records,
                  "digest": self._hasher.hexdigest(), "session": self.session,
                  "checkpoint": self.path, "time_utc": _now(),
                  "trace": (dict(self.trace_ref, batch_id=trace_batch)
                            if self.trace_ref is not None else None)}
        self._write([json.dumps(marker, ensure_ascii=False).encode("utf-8")])
        return marker

    def close(self) -> None:
        if not self._f.closed:
            self._f.close()
