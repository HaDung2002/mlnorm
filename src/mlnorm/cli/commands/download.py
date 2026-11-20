"""download subcommand — download resources from HuggingFace Hub."""

from __future__ import annotations

import argparse
import sys


def _add_download_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--resource", type=str, default=None,
        help="Name of the data resource to download "
             "(normdict, dict, hunspell, wortschatz, multilexnorm++)",
    )
    group.add_argument(
        "--all", action="store_true", dest="all_resources",
        help="Download all data resources",
    )
    group.add_argument(
        "--backend", type=str, default=None,
        help="Download model/tokenizer for a backend (e.g. 'ufal')",
    )
    parser.add_argument(
        "--lang", type=str, nargs="+", default=None,
        help="Language(s) to download models for (used with --backend)",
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


def _download_all_data(args: argparse.Namespace) -> None:
    from mlnorm.resource_manager import download_all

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
            "LLM HuggingFace models are user-specified (no fixed registry). "
            "Use: transformers-cli download <model_name>",
            file=sys.stderr,
        )
        sys.exit(1)
    else:
        print(f"Error: unknown backend {backend!r}. Supported: ufal", file=sys.stderr)
        sys.exit(1)


def _download_ufal(args: argparse.Namespace) -> None:
    from mlnorm.profiles import SUPPORTED_LANGUAGES, get_profile
    from mlnorm.resource_registry import (
        TOKENIZER_REPO_ID,
        TOKENIZER_REVISION,
        get_model_revision,
    )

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

    # Collect models to download
    models_to_download: list[tuple[str, str, str]] = []  # (lang, repo_id, revision)
    for lang in langs:
        profile = get_profile(lang)
        if profile.model is None:
            print(f"  Warning: no model checkpoint for {lang}, skipping.")
            continue
        revision = get_model_revision(profile.model) or "main"
        models_to_download.append((lang, profile.model, revision))

    if not models_to_download:
        print("No models to download.")
        return

    failures: list[str] = []

    # Download tokenizer first
    print(f"Downloading base tokenizer ({TOKENIZER_REPO_ID})...")
    try:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(
            TOKENIZER_REPO_ID,
            revision=TOKENIZER_REVISION,
            use_fast=False,
            cache_dir=args.cache_dir,
            force_download=args.force,
        )
        print(f"  tokenizer: {TOKENIZER_REPO_ID} (revision={TOKENIZER_REVISION})")
    except ImportError:
        print(
            "Error: transformers is required to download UFAL models. "
            "Install with: pip install mlnorm[ufal]",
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
