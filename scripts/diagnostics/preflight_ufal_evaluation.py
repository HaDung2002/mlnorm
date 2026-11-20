#!/usr/bin/env python3
"""
Check a whole corpus before committing a GPU to it.

Resolves the configuration that will actually be used, confirms the pinned
checkpoint is genuinely in the local cache, loads the tokenizer, and encodes
every context to compare the **padded batch length** against the declared
ceiling. No weights are loaded and ``generate`` is never called.

The checks themselves live in ``mlnorm.diagnostics.ufal_preflight`` so the
German smoke test and this workflow cannot drift apart.

Usage:
    python scripts/diagnostics/preflight_ufal_evaluation.py \
        --input RUN/prepared/input.tokens.jsonl --lang de \
        --backend-config RUN/backend.yaml --device cpu \
        --batch-size 2 --output-dir RUN/preflight-keep
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]


def fail(message: str, code: int = 2) -> "NoReturn":  # noqa: F821
    raise SystemExit(f"error: {message}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="preflight_ufal_evaluation.py")
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--lang", required=True)
    p.add_argument("--backend-config", required=True, type=Path)
    p.add_argument("--bias", type=float, default=None)
    p.add_argument("--casing", default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--batch-sentences", type=int, default=1)
    p.add_argument("--batch-tokens", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--strip-punct", action="store_true")
    p.add_argument("--expect-revision", default=None,
                   help="Protocol revision; mismatch with the registry is a stop.")
    p.add_argument("--output-dir", required=True, type=Path)
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if not args.input.is_file():
        fail(f"--input is not a file: {args.input}")
    if not args.backend_config.is_file():
        fail(f"--backend-config is not a file: {args.backend_config}")
    if args.output_dir.exists():
        fail(f"--output-dir already exists: {args.output_dir}")
    if args.batch_sentences != 1:
        fail(f"--batch-sentences={args.batch_sentences}: this preflight models "
             f"one sentence per runner batch. Extend it before relying on it "
             f"for multi-sentence batching.")

    sys.path.insert(0, str(SCRIPT_PATH.parents[2] / "src"))
    import yaml
    from mlnorm.diagnostics.ufal_preflight import (
        PreflightError, check_cache, iter_encoded_batches, load_tokenizer,
        reject_unsupported, resolve_and_check_revision, resolve_effective_config,
    )
    from mlnorm.runners import _iter_token_records

    backend_config = yaml.safe_load(args.backend_config.read_text()) or {}

    try:
        config = resolve_effective_config(
            lang=args.lang, backend_config=backend_config,
            strip_punct=args.strip_punct, batch_size=args.batch_size,
            device=args.device, bias=args.bias, casing=args.casing,
        )
        reject_unsupported(config)
        revision = resolve_and_check_revision(config, args.expect_revision)
        cache = check_cache(config)
        tokenizer, tok_info = load_tokenizer(config)
    except PreflightError as exc:
        fail(str(exc), 1)

    # Read through the runner's own contract so the preflight sees exactly the
    # records inference will see.
    records = [
        {"sentence_idx": r["sentence_idx"], "tokens": list(r["tokens"])}
        for r in _iter_token_records(str(args.input), order="input", require_ids=True)
    ]
    n_slots = sum(len(r["tokens"]) for r in records)

    ceiling = config.max_encoded_length
    oversized: list[dict] = []
    max_padded = 0
    max_unpadded = 0
    n_batches = 0
    histogram: dict[int, int] = {}
    for report in iter_encoded_batches(records, config, tokenizer):
        n_batches += 1
        max_padded = max(max_padded, report["padded_length"])
        max_unpadded = max(max_unpadded, report["max_unpadded"])
        bucket = 64 * (report["padded_length"] // 64)
        histogram[bucket] = histogram.get(bucket, 0) + len(report["slots"])
        if ceiling is not None and report["padded_length"] > ceiling:
            oversized.append({**report, "limit": ceiling,
                              "strip_punct": config.strip_punct})

    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "oversized.jsonl").write_text(
        "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in oversized),
        encoding="utf-8")

    ok = not oversized
    preflight = {
        "schema_version": 1,
        "ok": ok,
        "lang": args.lang,
        "input_path": str(args.input.resolve()),
        "input_sha256": sha256_file(args.input),
        "backend_config_path": str(args.backend_config.resolve()),
        "backend_config_sha256": sha256_file(args.backend_config),
        "backend_config_content": backend_config,
        "effective_config": config.to_dict(),
        "requested": {
            "bias": args.bias, "casing": args.casing,
            "batch_size": args.batch_size, "batch_sentences": args.batch_sentences,
            "batch_tokens": args.batch_tokens, "device": args.device,
            "strip_punct": args.strip_punct,
        },
        "revision": revision,
        "cache": cache,
        "tokenizer": tok_info,
        "n_records": len(records),
        "n_slots": n_slots,
        "n_model_batches": n_batches,
        "max_unpadded_length": max_unpadded,
        "max_padded_length": max_padded,
        "max_encoded_length": ceiling,
        "padded_length_histogram": {str(k): v for k, v in sorted(histogram.items())},
        "n_oversized_batches": len(oversized),
        "script_sha256": hashlib.sha256(SCRIPT_PATH.read_bytes()).hexdigest(),
    }
    (args.output_dir / "preflight.json").write_text(
        json.dumps(preflight, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    import torch
    import transformers
    (args.output_dir / "environment.json").write_text(json.dumps({
        "python": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        # Whitelisted only: never dump os.environ or a .env file.
        "env": {k: os.environ.get(k) for k in
                ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                 "MLNORM_NETWORK_POLICY", "CUDA_VISIBLE_DEVICES")},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({k: preflight[k] for k in (
        "ok", "n_records", "n_slots", "n_model_batches", "max_unpadded_length",
        "max_padded_length", "max_encoded_length", "n_oversized_batches")},
        indent=2))
    print("tokenizer:", json.dumps(tok_info, ensure_ascii=False))
    print("revision:", revision)
    print(f"artifacts: {args.output_dir}")
    if not ok:
        print(f"PREFLIGHT FAIL — {len(oversized)} batch(es) over "
              f"max_encoded_length={ceiling}; see oversized.jsonl", file=sys.stderr)
        return 1
    print("PREFLIGHT PASS")
    return 0


if __name__ == "__main__":
    # Script arguments and configuration paths are relative to mlnorm/.
    os.chdir(PROJECT_ROOT)
    sys.exit(main(sys.argv[1:]))
