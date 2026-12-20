"""
Resource manager — download and locate mlnorm resources on demand.

Resources are hosted on HuggingFace Hub as a dataset repository and
downloaded lazily when first needed. The local cache location is
configurable via the ``MLNORM_RESOURCES_DIR`` environment variable;
when unset, resources are stored in the ``huggingface_hub`` default
cache (typically ``~/.cache/huggingface/hub/``).

Network policy is controlled by ``MLNORM_NETWORK_POLICY``:
  - ``auto`` (default): missing resources are downloaded transparently.
  - ``explicit``: runtime uses local files only; ``mlnorm download``
    is the only entry-point that may fetch from the Hub.
  - ``offline``: no network access at all.

Availability: a release that does not provide the managed data resources
(``MANAGED_DATA_RESOURCES_PROVIDED`` in :mod:`mlnorm.resource_registry` is
False, as in this one) downloads none of them under any policy.
:func:`download_resource` and :func:`download_all` raise
:class:`~mlnorm.resource_registry.ManagedResourcesUnavailableError` before
any network access, and :func:`get_resource_dir` raises ``FileNotFoundError``
when no local copy exists. A copy already in ``MLNORM_RESOURCES_DIR`` or the
Hugging Face cache is still found and used.

Python API::

    from mlnorm.resource_manager import get_resource_dir, download_resource

    normdict_dir = get_resource_dir("normdict")      # local copy, or download
    download_resource("normdict", force=True)         # force re-download
    download_all()                                    # fetch everything

CLI::

    mlnorm download --resource normdict
    mlnorm download --all
    mlnorm resources                                  # list & status
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from mlnorm.resource_registry import (
    RESOURCE_REPO_ID,
    RESOURCE_REPO_REVISION,
    RESOURCE_REPO_TYPE,
    NetworkPolicy,
    check_download_allowed,
    check_managed_resources_provided,
    get_current_manifest,
    get_network_policy,
    managed_resources_provided,
    managed_resources_unavailable_message,
    requires_local_only,
)

logger = logging.getLogger(__name__)

REPO_ID = RESOURCE_REPO_ID
REPO_TYPE = RESOURCE_REPO_TYPE

# Known resource subdirectories in the HuggingFace repo.
KNOWN_RESOURCES: dict[str, str] = {
    "normdict": "Unified normalization dictionaries (per-language JSON)",
    "dict": "LLM-generated word-definition JSONL files",
    "hunspell": "Hunspell .dic/.aff word lists",
    "wortschatz": "Leipzig Corpora Collection frequency lists",
    "multilexnorm++": "MultiLexNorm++ training/evaluation data",
}


# ---------------------------------------------------------------------------
# Cache directory helpers
# ---------------------------------------------------------------------------

def get_cache_dir() -> Optional[Path]:
    """Return the user-configured resource directory, or ``None``.

    When ``MLNORM_RESOURCES_DIR`` is set, all resource look-ups and
    downloads target that directory.  Otherwise we delegate to
    ``huggingface_hub``'s built-in cache.
    """
    env = os.environ.get("MLNORM_RESOURCES_DIR")
    if env:
        return Path(env)
    return None


def _validate_resource_name(name: str) -> None:
    if name not in KNOWN_RESOURCES:
        raise ValueError(
            f"Unknown resource {name!r}. "
            f"Known resources: {', '.join(sorted(KNOWN_RESOURCES))}"
        )


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------

def _ensure_huggingface_hub():
    """Import and return ``huggingface_hub``, raising a helpful error."""
    try:
        import huggingface_hub
        return huggingface_hub
    except ImportError:
        raise ImportError(
            "Downloading resources requires huggingface_hub. "
            "Install it with: pip install huggingface_hub"
        )


def download_resource(
    name: str,
    *,
    force: bool = False,
    cache_dir: Optional[str] = None,
) -> Path:
    """Download a single resource from HuggingFace Hub.

    Args:
        name: Resource name (e.g. ``"normdict"``).
        force: Re-download even if already cached.
        cache_dir: Override cache directory for this call.

    Returns:
        Path to the downloaded resource subdirectory.

    Raises:
        ManagedResourcesUnavailableError: If this release does not provide
            the managed data resources; nothing is downloaded.
        RuntimeError: If network policy is ``offline``.
    """
    _validate_resource_name(name)
    check_managed_resources_provided(name)
    check_download_allowed()
    hf = _ensure_huggingface_hub()

    custom_dir = Path(cache_dir) if cache_dir else get_cache_dir()
    revision = RESOURCE_REPO_REVISION

    if custom_dir is not None:
        # Download into the user-specified directory.
        local_dir = custom_dir
        local_dir.mkdir(parents=True, exist_ok=True)
        hf.snapshot_download(
            REPO_ID,
            repo_type=REPO_TYPE,
            revision=revision,
            allow_patterns=[f"{name}/**", f"{name}/*"],
            local_dir=str(local_dir),
            force_download=force,
        )
        result = local_dir / name
    else:
        # Use HuggingFace's default cache.
        snapshot_dir = hf.snapshot_download(
            REPO_ID,
            repo_type=REPO_TYPE,
            revision=revision,
            allow_patterns=[f"{name}/**", f"{name}/*"],
            force_download=force,
        )
        result = Path(snapshot_dir) / name

    # Record in run manifest
    manifest = get_current_manifest()
    manifest.record_resource(
        resource_id=name,
        repo_id=REPO_ID,
        revision=revision,
        local_path=str(result),
    )

    logger.info("Resource '%s' available at %s", name, result)
    return result


def download_all(
    *,
    force: bool = False,
    cache_dir: Optional[str] = None,
) -> dict[str, Path]:
    """Download all known resources.

    Returns:
        Mapping of resource name → local path.

    Raises:
        ManagedResourcesUnavailableError: If this release does not provide
            the managed data resources; nothing is downloaded.
    """
    check_managed_resources_provided()
    check_download_allowed()
    hf = _ensure_huggingface_hub()

    custom_dir = Path(cache_dir) if cache_dir else get_cache_dir()
    revision = RESOURCE_REPO_REVISION

    if custom_dir is not None:
        local_dir = custom_dir
        local_dir.mkdir(parents=True, exist_ok=True)
        hf.snapshot_download(
            REPO_ID,
            repo_type=REPO_TYPE,
            revision=revision,
            local_dir=str(local_dir),
            force_download=force,
        )
        return {name: local_dir / name for name in KNOWN_RESOURCES}
    else:
        snapshot_dir = hf.snapshot_download(
            REPO_ID,
            repo_type=REPO_TYPE,
            revision=revision,
            force_download=force,
        )
        return {name: Path(snapshot_dir) / name for name in KNOWN_RESOURCES}


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------

def is_installed(name: str) -> bool:
    """Check whether a resource is already available locally."""
    _validate_resource_name(name)
    try:
        path = _locate_resource(name)
        return path is not None and path.is_dir() and any(path.iterdir())
    except Exception:
        return False


def _locate_resource(name: str) -> Optional[Path]:
    """Find a resource locally without downloading.

    Checks:
      1. ``MLNORM_RESOURCES_DIR/{name}``
      2. HuggingFace cache (via ``try_to_load_from_cache``)
    """
    custom_dir = get_cache_dir()
    if custom_dir is not None:
        candidate = custom_dir / name
        if candidate.is_dir():
            return candidate

    # Check HuggingFace cache without downloading.
    try:
        hf = _ensure_huggingface_hub()
        cache_info = hf.try_to_load_from_cache(
            REPO_ID,
            filename=name,
            repo_type=REPO_TYPE,
            revision=RESOURCE_REPO_REVISION,
        )
        # A path is a str; the "does not exist" sentinel and None are not.
        # (huggingface_hub.constants has no _CACHED_NO_EXIST in the releases
        # checked, 0.36 to 2.8: comparing with it raised AttributeError, which
        # the except below swallowed.)
        if isinstance(cache_info, str):
            return Path(cache_info).parent
    except Exception:
        pass

    # Try scanning the HuggingFace cache directory directly.
    # Only match snapshots whose directory name matches the expected revision
    # (HF cache uses commit hashes as snapshot directory names).
    try:
        hf = _ensure_huggingface_hub()
        cache_dir = hf.constants.HF_HUB_CACHE
        repo_dir = Path(cache_dir) / f"datasets--{REPO_ID.replace('/', '--')}"
        if repo_dir.is_dir():
            snapshots = repo_dir / "snapshots"
            if snapshots.is_dir():
                # Prefer the pinned revision if it exists as a snapshot
                pinned_snap = snapshots / RESOURCE_REPO_REVISION
                if pinned_snap.is_dir():
                    candidate = pinned_snap / name
                    if candidate.is_dir() and any(candidate.iterdir()):
                        return candidate
                # Fall back to scanning all snapshots only if revision
                # is not an immutable commit hash (should not happen in
                # production, but handles dev/testing)
                from mlnorm.resource_registry import is_immutable_revision
                if not is_immutable_revision(RESOURCE_REPO_REVISION):
                    for snap in sorted(snapshots.iterdir(), reverse=True):
                        candidate = snap / name
                        if candidate.is_dir() and any(candidate.iterdir()):
                            return candidate
    except Exception:
        pass

    return None


def get_resource_dir(
    name: str,
    *,
    auto_download: bool = True,
) -> Path:
    """Return the local path to a resource, downloading if needed.

    This is the main entry-point for other mlnorm modules that need
    resource files.  Respects the active network policy: in ``explicit``
    or ``offline`` mode, auto-download is disabled regardless of the
    *auto_download* parameter. A release that does not provide the managed
    data resources never downloads one either: only a local copy is
    returned.

    Args:
        name: Resource name (e.g. ``"normdict"``).
        auto_download: If ``True`` (default), download the resource
            automatically when it is not found locally.

    Returns:
        Path to the resource subdirectory.

    Raises:
        FileNotFoundError: If the resource is not installed and
            downloading is not allowed.
    """
    _validate_resource_name(name)

    path = _locate_resource(name)
    if path is not None and path.is_dir() and any(path.iterdir()):
        # Record in manifest
        manifest = get_current_manifest()
        manifest.record_resource(
            resource_id=name,
            repo_id=REPO_ID,
            revision=RESOURCE_REPO_REVISION,
            local_path=str(path),
        )
        return path

    # In explicit/offline mode, never auto-download at runtime
    policy = get_network_policy()
    provided = managed_resources_provided()
    if requires_local_only(policy):
        hint = (f"Download it first with: mlnorm download --resource {name}"
                if provided else managed_resources_unavailable_message(name))
        raise FileNotFoundError(
            f"Resource {name!r} is not installed and network policy is "
            f"{policy.value!r}. {hint}"
        )

    if not auto_download or not provided:
        hint = (f"Download it with: mlnorm download --resource {name}"
                if provided else managed_resources_unavailable_message(name))
        raise FileNotFoundError(f"Resource {name!r} is not installed. {hint}")

    return download_resource(name)


def list_resources() -> list[dict[str, str]]:
    """List all known resources with their installation status.

    Returns:
        List of dicts with keys ``name``, ``description``, ``status``,
        and ``path`` (empty string if not installed).
    """
    result = []
    for name, description in KNOWN_RESOURCES.items():
        installed = is_installed(name)
        path = ""
        if installed:
            loc = _locate_resource(name)
            path = str(loc) if loc else ""
        result.append({
            "name": name,
            "description": description,
            "status": "installed" if installed else "not installed",
            "path": path,
        })
    return result
