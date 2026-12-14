"""download subcommand — download UFAL checkpoints (and managed data resources, when a release provides them) from the Hugging Face Hub."""

from __future__ import annotations

import argparse
import sys
from typing import Optional


def _add_download_args(parser: argparse.ArgumentParser) -> None:
    from mlnorm.resource_registry import managed_resources_provided

    # The help states whether this release provides them.
    unavailable = ("" if managed_resources_provided() else
                   " Not provided by this release: the command says so, "
                   "downloads nothing and exits with status 1; use your own "
                   "files instead.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--resource", type=str, default=None,
        help="Name of the managed data resource to download "
             "(normdict, dict, hunspell, wortschatz, multilexnorm++)." + unavailable,
    )
    group.add_argument(
        "--all", action="store_true", dest="all_resources",
        help="Download all managed data resources." + unavailable,
    )
    group.add_argument(
        "--backend", type=str, default=None,
        help="Download the checkpoints and tokenizer of a backend. "
             "Supported: ufal",
    )
    parser.add_argument(
        "--lang", type=str, nargs="+", default=None,
        help="Language(s) whose default UFAL checkpoints to download "
             "(with --backend; default: all). The id, vi, ja, ko and th "
             "checkpoints are not downloaded by this command: they are "
             "fetched on first use",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Force re-download even if already cached",
    )
    parser.add_argument(
        "--cache-dir", type=str, default=None,
        help="Override cache directory for downloaded resources "
             "(default: MLNORM_RESOURCES_DIR env var or HuggingFace cache)",
    )


def _run_download(args: argparse.Namespace) -> None:
    from mlnorm.resource_registry import check_download_allowed

    try:
        check_download_allowed()
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if args.all_resources:
        _download_all_data(args)
    elif args.resource:
        _download_data_resource(args)
    elif args.backend:
        _download_backend(args)


def _require_provided(name: Optional[str] = None) -> None:
    """Stop, before any download, when this release provides no managed data."""
    from mlnorm.resource_registry import (
        ManagedResourcesUnavailableError, check_managed_resources_provided,
    )
    try:
        check_managed_resources_provided(name)
    except ManagedResourcesUnavailableError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


def _download_all_data(args: argparse.Namespace) -> None:
    from mlnorm.resource_manager import download_all

    _require_provided()
    print("Downloading all data resources...")
    paths = download_all(force=args.force, cache_dir=args.cache_dir)
    for name, path in paths.items():
        print(f"  {name}: {path}")
    print("Done.")


def _download_data_resource(args: argparse.Namespace) -> None:
    from mlnorm.resource_manager import download_resource, KNOWN_RESOURCES

    name = args.resource
    if name not in KNOWN_RESOURCES:
        print(
            f"Error: unknown resource {name!r}. "
            f"Available: {', '.join(sorted(KNOWN_RESOURCES))}",
            file=sys.stderr,
        )
        sys.exit(1)
    _require_provided(name)
    print(f"Downloading '{name}'...")
    path = download_resource(name, force=args.force, cache_dir=args.cache_dir)
    print(f"  {name}: {path}")
    print("Done.")


def _download_backend(args: argparse.Namespace) -> None:
    backend = args.backend.lower()
    if backend == "ufal":
        _download_ufal(args)
    elif backend in ("llm-huggingface", "llm-hf"):
        print(
            "Error: the huggingface LLM provider is not supported in mlnorm "
            "0.1, and mlnorm downloads no LLM models. The supported providers, "
            "openai and local, use the model served by their endpoint. "
            "Nothing was downloaded.",
            file=sys.stderr,
        )
        sys.exit(1)
    else:
        print(f"Error: unknown backend {backend!r}. Supported: ufal", file=sys.stderr)
        sys.exit(1)


def _download_ufal(args: argparse.Namespace) -> None:
    """
    Fetch the UFAL checkpoints the runtime would use, at the revisions it
    would load.

    Each language's checkpoint is resolved exactly as a run resolves it
    (:func:`mlnorm.backends.ufal.conventions.resolve_checkpoint`). One the
    runtime would refuse — no declared convention for its revision, not
    enabled through the language profile in this release, or no pinned
    revision — is not downloaded: named with ``--lang``, the command stops
    with the reason before downloading anything; in the default
    all-languages download it is skipped with the reason.
    """
    from mlnorm.backends.ufal.conventions import (
        UfalConventionError, resolve_checkpoint, resolve_tokenizer_fallback,
    )
    from mlnorm.profiles import SUPPORTED_LANGUAGES, get_profile

    named = bool(args.lang)
    langs = args.lang or SUPPORTED_LANGUAGES

    # Validate languages
    for lang in langs:
        if lang not in SUPPORTED_LANGUAGES:
            print(
                f"Error: unsupported language {lang!r}. "
                f"Supported: {', '.join(SUPPORTED_LANGUAGES)}",
                file=sys.stderr,
            )
            sys.exit(1)

    # The base tokenizer every checkpoint may fall back to, at the commit a
    # run would load. A pin that is not a commit stops the command: it would
    # otherwise make every language look refused.
    try:
        tokenizer_repo, tokenizer_revision, _ = resolve_tokenizer_fallback()
    except UfalConventionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    # Collect models to download: only what a run would accept, at the
    # revision it would load.
    models_to_download: list[tuple[str, str, str]] = []  # (lang, repo_id, revision)
    refused: list[tuple[str, Optional[str], str]] = []    # (lang, repo_id, reason)
    for lang in langs:
        profile = get_profile(lang)
        try:
            resolved = resolve_checkpoint(lang, profile.model)
        except UfalConventionError as exc:
            refused.append((lang, profile.model, exc.reason))
            continue
        models_to_download.append((lang, resolved.model, resolved.revision))

    if refused and named:
        print("Error: not downloading UFAL checkpoints that mlnorm would refuse "
              "to run:", file=sys.stderr)
        for lang, repo_id, reason in refused:
            print(f"  {lang}: {repo_id or '(none)'}: {reason}", file=sys.stderr)
        sys.exit(1)
    for lang, repo_id, reason in refused:
        print(f"  Skipping {lang} ({repo_id or 'no checkpoint'}): {reason}.")

    if not models_to_download:
        print("No models to download.")
        return

    failures: list[str] = []

    # Download tokenizer first, at the revision a run resolves it to.
    print(f"Downloading base tokenizer ({tokenizer_repo})...")
    try:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(
            tokenizer_repo,
            revision=tokenizer_revision,
            use_fast=False,
            cache_dir=args.cache_dir,
            force_download=args.force,
        )
        print(f"  tokenizer: {tokenizer_repo} (revision={tokenizer_revision})")
    except ImportError:
        print(
            "Error: transformers is required to download UFAL models. "
            "Install with: pip install mlnorm-kit[ufal]",
            file=sys.stderr,
        )
        sys.exit(1)
    except Exception as e:
        failures.append(f"tokenizer: {e}")
        print(f"  FAILED: {e}", file=sys.stderr)

    # Download each model
    print(f"\nDownloading {len(models_to_download)} UFAL model(s)...")

    from huggingface_hub import snapshot_download

    for lang, repo_id, revision in models_to_download:
        print(f"  [{lang}] {repo_id} (revision={revision})...")
        try:
            snapshot_download(
                repo_id,
                revision=revision,
                cache_dir=args.cache_dir,
                force_download=args.force,
            )
            print(f"  [{lang}] OK")
        except Exception as e:
            failures.append(f"{lang}: {e}")
            print(f"  [{lang}] FAILED: {e}", file=sys.stderr)

    if failures:
        print(f"\n{len(failures)} download(s) failed:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        sys.exit(1)
    else:
        print("Done.")
