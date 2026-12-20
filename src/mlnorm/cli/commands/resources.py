"""resources subcommand — list, verify, and manage resources."""

from __future__ import annotations

import argparse
import json
import sys


def _add_resources_args(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="resources_action")

    # Default action (list) when no subcommand is given
    list_parser = sub.add_parser("list", help="List resources and their status")
    list_parser.add_argument("--json", action="store_true", dest="json_output",
                             help="Output as JSON")

    verify_parser = sub.add_parser("verify", help="Verify resource integrity")
    verify_parser.add_argument("--all", action="store_true", dest="verify_all",
                               help="Verify all resources (data + models)")
    verify_parser.add_argument("--resource", type=str, default=None,
                               help="Verify a specific data resource")
    verify_parser.add_argument("--backend", type=str, default=None,
                               help="Verify models for a backend (e.g. 'ufal')")
    verify_parser.add_argument("--lang", type=str, nargs="+", default=None,
                               help="Language(s) to verify (used with --backend)")
    verify_parser.add_argument("--quick", action="store_true",
                               help="Skip SHA-256 hash check (size-only)")
    verify_parser.add_argument("--json", action="store_true", dest="json_output",
                               help="Output as JSON")

    lock_parser = sub.add_parser("lock", help="Generate a lockfile")
    lock_parser.add_argument("--output", type=str, default=None,
                             help="Output path (default: mlnorm-lock.json)")


def _run_resources(args: argparse.Namespace) -> None:
    action = getattr(args, "resources_action", None)
    if action is None or action == "list":
        _run_list(args)
    elif action == "verify":
        _run_verify(args)
    elif action == "lock":
        _run_lock(args)


def _run_list(args: argparse.Namespace) -> None:
    from mlnorm.resource_manager import list_resources
    from mlnorm.resource_registry import managed_resources_provided

    entries = list_resources()
    if not managed_resources_provided():
        # On stderr, so that --json output stays parseable.
        print("note: this release does not provide the managed data resources; "
              "'mlnorm download' does not fetch them. A copy already installed "
              "is listed below and used.", file=sys.stderr)

    if getattr(args, "json_output", False):
        print(json.dumps(entries, indent=2))
        return

    print(f"{'Resource':<18} {'Status':<16} {'Path'}")
    print("-" * 70)
    for entry in entries:
        status = entry["status"]
        path = entry["path"] or "-"
        print(f"{entry['name']:<18} {status:<16} {path}")


def _run_verify(args: argparse.Namespace) -> None:
    from pathlib import Path

    from mlnorm.resource_manager import _locate_resource, KNOWN_RESOURCES
    from mlnorm.resource_registry import (
        KNOWN_DATA_RESOURCES,
        Lockfile,
        LockfileEntry,
        verify_resource,
        _find_lockfile,
        get_all_model_artifacts,
        VERIFY_VERIFIED,
    )

    # Try loading lockfile for richer metadata
    lockfile_path = _find_lockfile()
    lockfile = None
    if lockfile_path:
        try:
            lockfile = Lockfile.load(lockfile_path)
            print(f"Using lockfile: {lockfile_path}", file=sys.stderr)
        except Exception as e:
            print(f"Warning: could not load lockfile {lockfile_path}: {e}",
                  file=sys.stderr)

    results = []

    # Determine what to verify
    verify_data = False
    verify_models = False
    specific_resource = getattr(args, "resource", None)
    backend = getattr(args, "backend", None)

    if specific_resource:
        verify_data = True
    elif getattr(args, "verify_all", False):
        verify_data = True
        verify_models = True
    elif backend:
        verify_models = True
    else:
        print("Error: specify --all, --resource <name>, or --backend <name>",
              file=sys.stderr)
        sys.exit(1)

    # Verify data resources
    if verify_data:
        data_resources = [specific_resource] if specific_resource else list(KNOWN_RESOURCES.keys())
        for name in data_resources:
            if name not in KNOWN_RESOURCES:
                print(f"Error: unknown resource {name!r}", file=sys.stderr)
                sys.exit(1)

            # Get lockfile entry or fall back to registry
            if lockfile and name in lockfile.resources:
                entry = lockfile.resources[name]
            elif name in KNOWN_DATA_RESOURCES:
                artifact = KNOWN_DATA_RESOURCES[name]
                entry = LockfileEntry(
                    resource_id=name,
                    repo_id=artifact.repo_id,
                    repo_type=artifact.repo_type,
                    revision=artifact.revision,
                    path=artifact.path,
                    sha256=artifact.sha256,
                    size=artifact.size,
                    license=artifact.license,
                    source_url=artifact.source_url,
                )
            else:
                continue

            resource_path = _locate_resource(name)
            result = verify_resource(entry, resource_path, quick=args.quick)
            results.append(result)

    # Verify model artifacts
    if verify_models:
        model_artifacts = get_all_model_artifacts()

        # Filter by backend/lang if specified
        if backend and backend.lower() == "ufal":
            langs = getattr(args, "lang", None)
            if langs:
                model_artifacts = {
                    k: v for k, v in model_artifacts.items()
                    if any(k.endswith(f".{lang}") for lang in langs)
                    or k == "tokenizer.byt5-small"
                }
        elif backend:
            print(f"Error: unknown backend {backend!r}. Supported: ufal",
                  file=sys.stderr)
            sys.exit(1)

        for artifact_id, artifact in model_artifacts.items():
            # Check lockfile first
            if lockfile and artifact_id in lockfile.resources:
                entry = lockfile.resources[artifact_id]
            else:
                entry = LockfileEntry(
                    resource_id=artifact_id,
                    repo_id=artifact.repo_id,
                    repo_type=artifact.repo_type,
                    revision=artifact.revision,
                    sha256=artifact.sha256,
                    size=artifact.size,
                    license=artifact.license,
                    source_url=artifact.source_url,
                )

            # Try to locate model in HF cache
            model_path = _locate_model_in_cache(artifact.repo_id, artifact.revision)
            result = verify_resource(entry, model_path, quick=args.quick)
            results.append(result)

    if getattr(args, "json_output", False):
        from dataclasses import asdict
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        print(f"\n{'Resource':<30} {'Status':<20} {'Message'}")
        print("-" * 80)
        for r in results:
            print(f"{r.resource_id:<30} {r.status:<20} {r.message}")

    # Summary
    by_status: dict[str, int] = {}
    for r in results:
        by_status[r.status] = by_status.get(r.status, 0) + 1
    print(f"\nSummary: {dict(by_status)}")

    # Exit code for CI: only VERIFY_VERIFIED is truly OK
    all_verified = all(r.status == VERIFY_VERIFIED for r in results)
    sys.exit(0 if all_verified else 1)


def _locate_model_in_cache(repo_id: str, expected_revision: str):
    """
    The cached snapshot of *repo_id* at *expected_revision*, or ``None``.

    ``config.json`` stands for the checkpoint. ``try_to_load_from_cache``
    returns the cached file's path as a ``str``, a sentinel object when the
    cache records that the file does not exist at that revision, or ``None``
    when nothing is cached. Only a path is a location. The sentinel is told
    apart by type rather than by comparing it with huggingface_hub's private
    ``_CACHED_NO_EXIST``. Release 0.1.0 imported that name from
    ``huggingface_hub.constants``, where releases 0.36 to 2.8 do not define
    it; the old blanket ``except`` swallowed the ImportError, so every cached
    checkpoint was reported as missing.

    A failed lookup is reported as not found (``missing``), never as present.
    """
    from pathlib import Path

    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    try:
        cache_info = try_to_load_from_cache(
            repo_id,
            filename="config.json",
            revision=expected_revision,
        )
    except Exception:                                         # noqa: BLE001
        return None
    if isinstance(cache_info, str):
        return Path(cache_info).parent
    return None


def _run_lock(args: argparse.Namespace) -> None:
    from pathlib import Path

    from mlnorm.resource_registry import (
        DEFAULT_LOCKFILE_NAME, KNOWN_DATA_RESOURCES, RESOURCE_REPO_REVISION,
        Lockfile, managed_resources_provided,
    )

    lockfile = Lockfile.generate()
    output_path = Path(args.output) if args.output else Path(DEFAULT_LOCKFILE_NAME)
    lockfile.save(output_path)
    if not managed_resources_provided():
        # The entries stay (the lockfile format is unchanged); say what they are.
        print(f"note: this release does not provide the managed data resources "
              f"({', '.join(KNOWN_DATA_RESOURCES)}); their entries only record "
              f"the pinned revision {RESOURCE_REPO_REVISION[:7]}, and "
              f"'mlnorm download' does not fetch them.", file=sys.stderr)
    print(f"Lockfile written to: {output_path}")
    print(f"  {len(lockfile.resources)} resource entries")
    print(f"  Digest: {lockfile.digest()}")
