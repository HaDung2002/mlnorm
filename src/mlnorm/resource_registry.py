"""
Resource registry — pinned revisions, network policy, and lockfile support (§11).

Central source of truth for all HuggingFace artifacts used by mlnorm:
model checkpoints, tokenizers, and data resources.  Every ``from_pretrained``
and ``snapshot_download`` call should resolve its ``revision`` through this
module so that a given toolkit release always uses the same artifacts.

Network policy
--------------
Three modes control whether runtime code may access the network:

- ``auto`` (legacy default): missing resources are downloaded transparently.
- ``explicit``: runtime uses local files only; the ``mlnorm download`` CLI
  is the only entry-point allowed to fetch from the Hub.
- ``offline``: no network access at all, even from the CLI.

The active policy is read from the ``MLNORM_NETWORK_POLICY`` environment
variable.  Invalid values raise ``ValueError`` (fail-closed).

Whatever the policy, the managed data resources are downloaded only by a
release that provides them (``MANAGED_DATA_RESOURCES_PROVIDED``).
"""

from __future__ import annotations

import enum
import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

#: The name of the distribution that installs mlnorm. The import package and
#: the command are both ``mlnorm``.
DISTRIBUTION_NAME = "mlnorm-kit"


def installed_version() -> Optional[str]:
    """
    The version recorded by the installed distribution, or None when mlnorm
    runs from source that is not installed under :data:`DISTRIBUTION_NAME`.

    Earlier builds were installed as ``mlnorm``. That name is not looked up:
    such an install may sit next to this one and describe other code.
    """
    try:
        from importlib.metadata import version
        return version(DISTRIBUTION_NAME)
    except Exception:                                        # noqa: BLE001
        return None


# Pattern for a full hex commit hash (40 hex chars)
_COMMIT_HASH_RE = re.compile(r"^[0-9a-f]{40}$")


def is_immutable_revision(revision: str) -> bool:
    """Return True if *revision* is a full commit hash (immutable ref)."""
    return bool(_COMMIT_HASH_RE.match(revision))


# ---------------------------------------------------------------------------
# Network policy
# ---------------------------------------------------------------------------

class NetworkPolicy(enum.Enum):
    """Controls whether runtime code may access the network."""
    AUTO = "auto"
    EXPLICIT = "explicit"
    OFFLINE = "offline"


def get_network_policy() -> NetworkPolicy:
    """Return the active network policy (from env or default).

    Raises ``ValueError`` on unrecognised values (fail-closed).
    """
    raw = os.environ.get("MLNORM_NETWORK_POLICY", "auto").lower().strip()
    try:
        return NetworkPolicy(raw)
    except ValueError:
        raise ValueError(
            f"Invalid MLNORM_NETWORK_POLICY={raw!r}. "
            f"Valid values: auto, explicit, offline."
        )


def requires_local_only(policy: Optional[NetworkPolicy] = None) -> bool:
    """Return True when from_pretrained should use local_files_only=True."""
    if policy is None:
        policy = get_network_policy()
    return policy in (NetworkPolicy.EXPLICIT, NetworkPolicy.OFFLINE)


def check_download_allowed(policy: Optional[NetworkPolicy] = None) -> None:
    """Raise if the current policy forbids downloading.

    Called by download commands before fetching from the Hub.
    """
    if policy is None:
        policy = get_network_policy()
    if policy == NetworkPolicy.OFFLINE:
        raise RuntimeError(
            "Network access is disabled (MLNORM_NETWORK_POLICY=offline). "
            "Cannot download resources. Unset the variable or set it to "
            "'explicit' or 'auto' to allow downloads."
        )


def check_remote_api_allowed(provider_name: str = "remote API") -> None:
    """Raise if the current policy forbids remote API calls.

    Called by LLM providers (OpenAI, Anthropic, etc.) before making
    requests to external services.  In ``offline`` or ``explicit`` mode,
    sending user text to an external API is blocked.

    Args:
        provider_name: Human-readable provider name for the error message.
    """
    policy = get_network_policy()
    if policy in (NetworkPolicy.EXPLICIT, NetworkPolicy.OFFLINE):
        raise RuntimeError(
            f"Network access is restricted (MLNORM_NETWORK_POLICY="
            f"{policy.value}). The {provider_name} provider requires "
            f"network access to call its API. Set MLNORM_NETWORK_POLICY="
            f"auto to allow remote API calls."
        )


# ---------------------------------------------------------------------------
# Pinned revisions for all HuggingFace artifacts
# ---------------------------------------------------------------------------

# Data resources repo — pinned to exact commit hash
RESOURCE_REPO_ID = "hadung1802/mlnorm-resources"
RESOURCE_REPO_TYPE = "dataset"
RESOURCE_REPO_REVISION = "a2a055bbeba481599d9014528109d018490a0de7"

# Whether this release provides the managed data resources
# (KNOWN_DATA_RESOURCES) from RESOURCE_REPO_ID. While False, mlnorm downloads
# none of them: not on an explicit request (``mlnorm download --resource`` or
# ``--all``, download_resource(), download_all()) and not when a lookup finds
# no local copy. A copy already in MLNORM_RESOURCES_DIR or in the Hugging Face
# cache is still read. The revision above stays pinned so that the records of
# earlier runs keep naming what they used; it has not been accepted for
# distribution. UFAL checkpoints and tokenizers are not data resources and are
# not affected. Set this to True only together with a new, accepted
# RESOURCE_REPO_REVISION.
MANAGED_DATA_RESOURCES_PROVIDED = False


class ManagedResourcesUnavailableError(RuntimeError):
    """A managed data resource was requested from a release that provides none."""


# What to use instead of each managed data resource.
_OWN_FILES_HINT: dict[str, str] = {
    "normdict": (
        "build a dictionary with 'mlnorm dict-build' and select it with "
        "normdict_paths or normdict_dir in the mfr backend configuration"
    ),
    "wortschatz": "pass your own word-frequency files to dict-build with --wortschatz-dir",
    "hunspell": "pass your own .dic word lists to dict-build with --hunspell-dir",
    "dict": "pass your own JSONL files to dict-build with --llm-dict-dir or --llm-dict",
    "multilexnorm++": "pass your own .norm files to dict-build with --data-dir or --train",
}


def managed_resources_provided() -> bool:
    """True when this release provides the managed data resources for download."""
    return MANAGED_DATA_RESOURCES_PROVIDED


def managed_resources_unavailable_message(name: Optional[str] = None) -> str:
    """Why nothing was downloaded, and what to use instead."""
    if name is not None:
        what = f"the managed data resource {name!r}"
        instead = _OWN_FILES_HINT.get(name, "use your own files")
    else:
        what = "the managed data resources"
        instead = (
            "for the mfr backend, " + _OWN_FILES_HINT["normdict"] + "; for "
            "dict-build vocabulary, pass --wortschatz-dir, --hunspell-dir or "
            "--llm-dict-dir"
        )
    return (
        f"This mlnorm release does not provide {what} of {RESOURCE_REPO_ID}, "
        f"and nothing was downloaded; managed resources are planned for a "
        f"later release. "
        f"Instead, {instead}. A copy already in MLNORM_RESOURCES_DIR or the "
        f"Hugging Face cache is still used."
    )


def check_managed_resources_provided(name: Optional[str] = None) -> None:
    """Raise :class:`ManagedResourcesUnavailableError` unless the release provides them."""
    if not managed_resources_provided():
        raise ManagedResourcesUnavailableError(managed_resources_unavailable_message(name))


# Base tokenizer — pinned to exact commit hash
TOKENIZER_REPO_ID = "google/byt5-small"
TOKENIZER_REVISION = "68377bdc18a2ffec8a0533fef03b1c513a4dd49d"

# UFAL model revisions — keyed by HF repo_id, pinned to exact commit hashes.
UFAL_MODEL_REVISIONS: dict[str, str] = {
    # ORIG 12 languages (UFAL MultiLexNorm 2021)
    "ufal/byt5-small-multilexnorm2021-en": "b8f5714c7ba4e3aae248d7e8e7bdfabcd42b1742",
    "ufal/byt5-small-multilexnorm2021-es": "a1895685bb3eae96bce577687e8a51ad0bb04f28",
    "ufal/byt5-small-multilexnorm2021-hr": "131dc5a6c0e56bde520ca94c7d2f53793e6ae27a",
    "ufal/byt5-small-multilexnorm2021-da": "5801d4c68aa0b0479b93e5585f1e44d0f55c67bf",
    "ufal/byt5-small-multilexnorm2021-de": "d2703323a9d30a21ed0b9b96aa794e23399064f5",
    "ufal/byt5-small-multilexnorm2021-it": "4892d9e77ff7c2b47692bbff0e3234bb4edb141b",
    "ufal/byt5-small-multilexnorm2021-nl": "c9a9d364dc95b1bff5856992c2b311ff1c93c455",
    "ufal/byt5-small-multilexnorm2021-sl": "4d17b4e780a0470172c60beccec15dd08c2f832a",
    "ufal/byt5-small-multilexnorm2021-sr": "69fa2dbecbd5a561e8cecd2bcc1a1d4ccb5f37e3",
    "ufal/byt5-small-multilexnorm2021-tr": "2ba20643a0875b07f0681d2d8ef5eedd8c6e5eb8",
    "ufal/byt5-small-multilexnorm2021-iden": "1c193cc1720deb17c99597efd841d3d630b0780a",
    "ufal/byt5-small-multilexnorm2021-trde": "63680a172c5e560df398b522a49a22828c4f3fd6",
    # MLN++ 5 languages
    "hadung1802/ufal-id": "f3442497060fd0c5b05bcb7d310e00302d4069bc",
    "hadung1802/ufal-vi": "8ad1cd5cdbf861780512dda06926c0e5f0a8b305",
    "hadung1802/ufal-ja": "187d13482f876be31cff1e75c8d34de0a0749e3e",
    "hadung1802/ufal-ko": "522e5dc46a8d82fd93498a39af67bccd2a259991",
    "hadung1802/ufal-th": "3bd67b5e7456c5aa95172aae8eac3b008fe7f513",
}


def get_model_revision(repo_id: str) -> Optional[str]:
    """Return the pinned revision for a model repo, or None if unknown."""
    return UFAL_MODEL_REVISIONS.get(repo_id)


# ---------------------------------------------------------------------------
# Resource artifact registry (for lockfile / verify)
# ---------------------------------------------------------------------------

@dataclass
class ResourceArtifact:
    """Describes a single downloadable artifact."""
    resource_id: str
    repo_id: str
    repo_type: str
    revision: str
    path: Optional[str] = None  # sub-path within the repo
    sha256: Optional[str] = None
    size: Optional[int] = None
    license: str = "NOASSERTION"
    source_url: Optional[str] = None


# Known data resources within the mlnorm-resources repo
KNOWN_DATA_RESOURCES: dict[str, ResourceArtifact] = {
    "normdict": ResourceArtifact(
        resource_id="normdict",
        repo_id=RESOURCE_REPO_ID,
        repo_type=RESOURCE_REPO_TYPE,
        revision=RESOURCE_REPO_REVISION,
        path="normdict",
        license="NOASSERTION",
        source_url=f"https://huggingface.co/datasets/{RESOURCE_REPO_ID}",
    ),
    "dict": ResourceArtifact(
        resource_id="dict",
        repo_id=RESOURCE_REPO_ID,
        repo_type=RESOURCE_REPO_TYPE,
        revision=RESOURCE_REPO_REVISION,
        path="dict",
        license="NOASSERTION",
        source_url=f"https://huggingface.co/datasets/{RESOURCE_REPO_ID}",
    ),
    "hunspell": ResourceArtifact(
        resource_id="hunspell",
        repo_id=RESOURCE_REPO_ID,
        repo_type=RESOURCE_REPO_TYPE,
        revision=RESOURCE_REPO_REVISION,
        path="hunspell",
        license="NOASSERTION",
        source_url=f"https://huggingface.co/datasets/{RESOURCE_REPO_ID}",
    ),
    "wortschatz": ResourceArtifact(
        resource_id="wortschatz",
        repo_id=RESOURCE_REPO_ID,
        repo_type=RESOURCE_REPO_TYPE,
        revision=RESOURCE_REPO_REVISION,
        path="wortschatz",
        license="NOASSERTION",
        source_url=f"https://huggingface.co/datasets/{RESOURCE_REPO_ID}",
    ),
    "multilexnorm++": ResourceArtifact(
        resource_id="multilexnorm++",
        repo_id=RESOURCE_REPO_ID,
        repo_type=RESOURCE_REPO_TYPE,
        revision=RESOURCE_REPO_REVISION,
        path="multilexnorm++",
        license="NOASSERTION",
        source_url=f"https://huggingface.co/datasets/{RESOURCE_REPO_ID}",
    ),
}


def get_all_model_artifacts() -> dict[str, ResourceArtifact]:
    """Build artifact descriptors for all known UFAL models + tokenizer."""
    artifacts: dict[str, ResourceArtifact] = {}

    # Base tokenizer
    artifacts["tokenizer.byt5-small"] = ResourceArtifact(
        resource_id="tokenizer.byt5-small",
        repo_id=TOKENIZER_REPO_ID,
        repo_type="model",
        revision=TOKENIZER_REVISION,
        license="Apache-2.0",
        source_url=f"https://huggingface.co/{TOKENIZER_REPO_ID}",
    )

    # UFAL models. The model cards of the twelve ufal/ checkpoints declare
    # ``license: apache-2.0`` at the pinned revisions (checked 10/12/2026).
    # The fine-tuned checkpoints have no model card or license yet.
    for repo_id, revision in UFAL_MODEL_REVISIONS.items():
        lang = repo_id.rsplit("-", 1)[-1]
        artifact_id = f"ufal.model.{lang}"
        artifacts[artifact_id] = ResourceArtifact(
            resource_id=artifact_id,
            repo_id=repo_id,
            repo_type="model",
            revision=revision,
            license="Apache-2.0" if repo_id.startswith("ufal/") else "NOASSERTION",
            source_url=f"https://huggingface.co/{repo_id}",
        )

    return artifacts


# ---------------------------------------------------------------------------
# Lockfile support
# ---------------------------------------------------------------------------

LOCKFILE_SCHEMA_VERSION = 1
DEFAULT_LOCKFILE_NAME = "mlnorm-lock.json"


def _find_lockfile(search_dir: Optional[str] = None) -> Optional[Path]:
    """Locate the lockfile, searching up from search_dir or cwd."""
    start = Path(search_dir) if search_dir else Path.cwd()
    for d in [start] + list(start.parents):
        candidate = d / DEFAULT_LOCKFILE_NAME
        if candidate.is_file():
            return candidate
    return None


@dataclass
class LockfileEntry:
    """A single resource entry in the lockfile."""
    resource_id: str
    repo_id: str
    repo_type: str
    revision: str
    path: Optional[str] = None
    sha256: Optional[str] = None
    size: Optional[int] = None
    license: str = "NOASSERTION"
    source_url: Optional[str] = None
    files: dict[str, dict] = field(default_factory=dict)


@dataclass
class Lockfile:
    """Parsed lockfile."""
    schema_version: int
    resources: dict[str, LockfileEntry] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        """Write the lockfile to disk."""
        data = {
            "schema_version": self.schema_version,
            "resources": {},
        }
        for rid, entry in self.resources.items():
            d: dict = {
                "repo_id": entry.repo_id,
                "repo_type": entry.repo_type,
                "revision": entry.revision,
                "license": entry.license,
            }
            if entry.path:
                d["path"] = entry.path
            if entry.sha256:
                d["sha256"] = entry.sha256
            if entry.size is not None:
                d["size"] = entry.size
            if entry.source_url:
                d["source_url"] = entry.source_url
            if entry.files:
                d["files"] = entry.files
            data["resources"][rid] = d

        os.makedirs(path.parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")

    def digest(self) -> str:
        """Return a SHA-256 digest of the lockfile content (for manifest)."""
        # Deterministic JSON serialization
        data = {
            "schema_version": self.schema_version,
            "resources": {},
        }
        for rid in sorted(self.resources):
            entry = self.resources[rid]
            data["resources"][rid] = {
                "repo_id": entry.repo_id,
                "revision": entry.revision,
            }
        raw = json.dumps(data, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    @classmethod
    def load(cls, path: Path) -> "Lockfile":
        """Load a lockfile from disk.

        Raises ``ValueError`` if the schema version is unsupported.
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        version = data.get("schema_version")
        if version is None:
            raise ValueError("Lockfile missing 'schema_version' field.")
        if version != LOCKFILE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported lockfile schema_version={version}. "
                f"Expected {LOCKFILE_SCHEMA_VERSION}."
            )

        resources = {}
        for rid, entry_data in data.get("resources", {}).items():
            resources[rid] = LockfileEntry(
                resource_id=rid,
                repo_id=entry_data["repo_id"],
                repo_type=entry_data.get("repo_type", "model"),
                revision=entry_data["revision"],
                path=entry_data.get("path"),
                sha256=entry_data.get("sha256"),
                size=entry_data.get("size"),
                license=entry_data.get("license", "NOASSERTION"),
                source_url=entry_data.get("source_url"),
                files=entry_data.get("files", {}),
            )
        return cls(schema_version=version, resources=resources)

    @classmethod
    def generate(cls) -> "Lockfile":
        """Generate a lockfile from the current registry."""
        lf = cls(schema_version=LOCKFILE_SCHEMA_VERSION)
        # Data resources
        for rid, artifact in KNOWN_DATA_RESOURCES.items():
            lf.resources[rid] = LockfileEntry(
                resource_id=rid,
                repo_id=artifact.repo_id,
                repo_type=artifact.repo_type,
                revision=artifact.revision,
                path=artifact.path,
                sha256=artifact.sha256,
                size=artifact.size,
                license=artifact.license,
                source_url=artifact.source_url,
            )
        # Model artifacts
        for rid, artifact in get_all_model_artifacts().items():
            lf.resources[rid] = LockfileEntry(
                resource_id=rid,
                repo_id=artifact.repo_id,
                repo_type=artifact.repo_type,
                revision=artifact.revision,
                license=artifact.license,
                source_url=artifact.source_url,
            )
        return lf

    def get_revision(self, resource_id: str) -> Optional[str]:
        """Look up the pinned revision for a resource ID in this lockfile."""
        entry = self.resources.get(resource_id)
        if entry is not None:
            return entry.revision
        return None


# ---------------------------------------------------------------------------
# Lockfile-aware resolver
# ---------------------------------------------------------------------------

_active_lockfile: Optional[Lockfile] = None


def load_active_lockfile() -> Optional[Lockfile]:
    """Load and cache the active lockfile for this process.

    Searches for ``mlnorm-lock.json`` from cwd upward.
    Returns None if no lockfile is found.
    """
    global _active_lockfile
    if _active_lockfile is not None:
        return _active_lockfile

    path = _find_lockfile()
    if path is not None:
        try:
            _active_lockfile = Lockfile.load(path)
            logger.info("Loaded lockfile: %s", path)
        except Exception as e:
            logger.warning("Could not load lockfile %s: %s", path, e)
    return _active_lockfile


def reset_active_lockfile() -> None:
    """Reset the cached lockfile (for testing)."""
    global _active_lockfile
    _active_lockfile = None


def resolve_revision(
    repo_id: str,
    *,
    resource_id: Optional[str] = None,
) -> Optional[str]:
    """Resolve the revision to use for a given repo.

    Resolution order:
      1. Active lockfile, if it has an entry for this resource **that pins
         this repository**. Entries are keyed by resource ID, so when a
         caller loads another repository under the same resource (e.g. a
         ``model_map`` override), the entry pins weights the caller does not
         load and is not applied.
      2. Registry constants (UFAL_MODEL_REVISIONS, TOKENIZER_REVISION, etc).
      3. None (unknown repo — caller decides what to do).

    Args:
        repo_id: HuggingFace repo ID.
        resource_id: Logical resource ID to look up in the lockfile.
    """
    # 1. Check lockfile
    lockfile = load_active_lockfile()
    if lockfile is not None and resource_id is not None:
        entry = lockfile.resources.get(resource_id)
        if entry is not None and entry.repo_id == repo_id:
            return entry.revision

    # 2. Check registry constants
    if repo_id == RESOURCE_REPO_ID:
        return RESOURCE_REPO_REVISION
    if repo_id == TOKENIZER_REPO_ID:
        return TOKENIZER_REVISION
    rev = UFAL_MODEL_REVISIONS.get(repo_id)
    if rev is not None:
        return rev

    return None


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

# Verification statuses
VERIFY_MISSING = "missing"
VERIFY_PARTIAL = "partial"
VERIFY_UNVERIFIED = "unverified"
VERIFY_VERIFIED = "verified"
VERIFY_HASH_MISMATCH = "hash_mismatch"
VERIFY_REVISION_MISMATCH = "revision_mismatch"


@dataclass
class VerifyResult:
    """Result of verifying a single resource."""
    resource_id: str
    status: str
    path: Optional[str] = None
    expected_sha256: Optional[str] = None
    actual_sha256: Optional[str] = None
    expected_size: Optional[int] = None
    actual_size: Optional[int] = None
    message: str = ""


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_resource(
    entry: LockfileEntry,
    resource_path: Optional[Path],
    *,
    quick: bool = False,
) -> VerifyResult:
    """Verify a single resource against its lockfile entry.

    Args:
        entry: Lockfile entry with expected metadata.
        resource_path: Local path to the resource (None if not found).
        quick: If True, skip SHA-256 hash check (only check existence/size).
    """
    if resource_path is None or not resource_path.exists():
        return VerifyResult(
            resource_id=entry.resource_id,
            status=VERIFY_MISSING,
            message="Resource not found locally.",
        )

    # For directory resources, check that the dir is non-empty
    if resource_path.is_dir() and not any(resource_path.iterdir()):
        return VerifyResult(
            resource_id=entry.resource_id,
            status=VERIFY_PARTIAL,
            path=str(resource_path),
            message="Resource directory exists but is empty.",
        )

    # If we have per-file metadata in the lockfile, verify files
    if entry.files:
        all_files_checked = True
        for filename, file_meta in entry.files.items():
            file_path = resource_path / filename if resource_path.is_dir() else resource_path
            if not file_path.exists():
                return VerifyResult(
                    resource_id=entry.resource_id,
                    status=VERIFY_PARTIAL,
                    path=str(resource_path),
                    message=f"Expected file {filename!r} not found.",
                )
            expected_size = file_meta.get("size")
            if expected_size is not None:
                actual_size = file_path.stat().st_size
                if actual_size != expected_size:
                    return VerifyResult(
                        resource_id=entry.resource_id,
                        status=VERIFY_PARTIAL,
                        path=str(resource_path),
                        expected_size=expected_size,
                        actual_size=actual_size,
                        message=f"File {filename!r} size mismatch: "
                                f"expected {expected_size}, got {actual_size}.",
                    )
            expected_hash = file_meta.get("sha256")
            if not quick and expected_hash:
                actual_hash = sha256_file(file_path)
                if actual_hash != expected_hash:
                    return VerifyResult(
                        resource_id=entry.resource_id,
                        status=VERIFY_HASH_MISMATCH,
                        path=str(resource_path),
                        expected_sha256=expected_hash,
                        actual_sha256=actual_hash,
                        message=f"File {filename!r} hash mismatch.",
                    )
            elif not expected_hash and not expected_size:
                all_files_checked = False
        # If we had file entries but none had verifiable metadata
        if not all_files_checked and not any(
            fm.get("sha256") or fm.get("size") for fm in entry.files.values()
        ):
            return VerifyResult(
                resource_id=entry.resource_id,
                status=VERIFY_UNVERIFIED,
                path=str(resource_path),
                message="Files exist but no hash/size available for verification.",
            )

    # Single-file sha256 check
    if entry.sha256 and resource_path.is_file():
        if entry.size is not None:
            actual_size = resource_path.stat().st_size
            if actual_size != entry.size:
                return VerifyResult(
                    resource_id=entry.resource_id,
                    status=VERIFY_PARTIAL,
                    path=str(resource_path),
                    expected_size=entry.size,
                    actual_size=actual_size,
                    message="Size mismatch.",
                )
        if not quick:
            actual_hash = sha256_file(resource_path)
            if actual_hash != entry.sha256:
                return VerifyResult(
                    resource_id=entry.resource_id,
                    status=VERIFY_HASH_MISMATCH,
                    path=str(resource_path),
                    expected_sha256=entry.sha256,
                    actual_sha256=actual_hash,
                    message="Hash mismatch.",
                )

    # If no sha256 to check, it's "unverified" (exists but can't confirm integrity)
    if not entry.sha256 and not entry.files:
        return VerifyResult(
            resource_id=entry.resource_id,
            status=VERIFY_UNVERIFIED,
            path=str(resource_path),
            message="Resource exists but no hash available for verification.",
        )

    return VerifyResult(
        resource_id=entry.resource_id,
        status=VERIFY_VERIFIED,
        path=str(resource_path),
        message="OK",
    )


# ---------------------------------------------------------------------------
# Run manifest
# ---------------------------------------------------------------------------

@dataclass
class RunManifest:
    """Records which resources were actually used in a single run."""
    toolkit_version: str = ""
    lockfile_digest: str = ""
    resources_used: dict[str, dict] = field(default_factory=dict)
    python_packages: dict[str, str] = field(default_factory=dict)
    backend_config: dict = field(default_factory=dict)
    languages: list[str] = field(default_factory=list)

    def record_resource(
        self,
        resource_id: str,
        repo_id: str,
        revision: str,
        local_path: Optional[str] = None,
    ) -> None:
        """Record that a resource was used in this run."""
        self.resources_used[resource_id] = {
            "repo_id": repo_id,
            "revision": revision,
            "local_path": local_path or "",
        }

    def populate_packages(self) -> None:
        """Capture versions of key packages."""
        # Recorded under "mlnorm", the key manifests have always used.
        own_version = installed_version()
        if own_version is not None:
            self.python_packages["mlnorm"] = own_version
        for pkg in ("transformers", "torch", "huggingface_hub",
                     "sacrebleu", "accelerate"):
            try:
                from importlib.metadata import version
                self.python_packages[pkg] = version(pkg)
            except Exception:
                pass

    def populate_lockfile_digest(self) -> None:
        """Compute and store the lockfile digest if a lockfile is active."""
        lockfile = load_active_lockfile()
        if lockfile is not None:
            self.lockfile_digest = lockfile.digest()

    def save(self, path: Path) -> None:
        """Write the manifest to a JSON file."""
        from dataclasses import asdict
        os.makedirs(path.parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)
            f.write("\n")

    @classmethod
    def load(cls, path: Path) -> "RunManifest":
        """Load a manifest from disk."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        m = cls()
        m.toolkit_version = data.get("toolkit_version", "")
        m.lockfile_digest = data.get("lockfile_digest", "")
        m.resources_used = data.get("resources_used", {})
        m.python_packages = data.get("python_packages", {})
        m.backend_config = data.get("backend_config", {})
        m.languages = data.get("languages", [])
        return m


# Singleton manifest for the current process
_current_manifest: Optional[RunManifest] = None


def get_current_manifest() -> RunManifest:
    """Return the process-wide run manifest (created on first call)."""
    global _current_manifest
    if _current_manifest is None:
        _current_manifest = RunManifest()
        _current_manifest.populate_packages()
        _current_manifest.populate_lockfile_digest()
        _current_manifest.toolkit_version = installed_version() or "unknown"
    return _current_manifest


def reset_manifest() -> None:
    """Reset the process-wide manifest (for testing)."""
    global _current_manifest
    _current_manifest = None
