#!/usr/bin/env python3
"""
Measure UFAL throughput on a stratified sample before committing to a full run.

Extrapolating from sentence count alone is wrong: cost is driven by the encoded
context length, which grows with sentence length, and every slot in a sentence
is its own generation. So the sample is stratified by encoded length rather
than taken from the head of the file, model load is timed separately from
inference, and the estimate is reported per length bucket with a range.

Usage:
    python scripts/diagnostics/benchmark_ufal_run.py \
        --input prepared/input.tokens.jsonl --lang de \
        --backend-config backend.yaml --device cpu --batch-size 2 \
        --per-bucket 4 --output-dir RUN/benchmark-cpu
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import os
import sys
import time
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[2]
BUCKET_EDGES = (0, 8, 16, 1 << 30)          # slots per sentence: short/mid/long


def fail(message: str, code: int = 2) -> "NoReturn":  # noqa: F821
    raise SystemExit(f"error: {message}")


def bucket_of(n_slots: int) -> str:
    for lo, hi in zip(BUCKET_EDGES, BUCKET_EDGES[1:]):
        if lo <= n_slots < hi:
            return f"{lo}-{hi - 1}" if hi < (1 << 30) else f"{lo}+"
    return "?"


def peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="benchmark_ufal_run.py")
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--lang", required=True)
    p.add_argument("--backend-config", required=True, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--per-bucket", type=int, default=4,
                   help="Sentences sampled from each length bucket.")
    p.add_argument("--strip-punct", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", required=True, type=Path)
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if args.output_dir.exists():
        fail(f"--output-dir already exists: {args.output_dir}")
    sys.path.insert(0, str(SCRIPT_PATH.parents[2] / "src"))

    import random
    import yaml
    from mlnorm.diagnostics.ufal_preflight import resolve_effective_config

    backend_config = yaml.safe_load(args.backend_config.read_text()) or {}
    config = resolve_effective_config(
        lang=args.lang, backend_config=backend_config,
        strip_punct=args.strip_punct, batch_size=args.batch_size,
        device=args.device)

    rows = [json.loads(line) for line in args.input.read_text().splitlines()]
    by_bucket: dict[str, list[dict]] = {}
    for row in rows:
        by_bucket.setdefault(bucket_of(len(row["tokens"])), []).append(row)

    rng = random.Random(args.seed)
    sample: list[dict] = []
    for name in sorted(by_bucket):
        pool = by_bucket[name]
        sample.extend(rng.sample(pool, min(args.per_bucket, len(pool))))

    # Model load is a one-off; folding it into throughput would overstate the
    # cost of a long run and understate the cost of many short shards.
    from mlnorm.backends.ufal.inference import InferenceEngine, ModelRegistry
    from mlnorm.backends.ufal.input_construction import (
        batch_inputs, construct_inputs, sort_by_length,
    )
    from mlnorm.models import Token, TokenKind
    from mlnorm.normalizer import _split_punct
    from mlnorm.profiles import get_profile

    registry = ModelRegistry(
        device=config.device,
        compatibility_map=config.backend_config.get("compatibility_map"))
    engine = InferenceEngine(registry, batch_size=config.batch_size,
                             max_encoded_length=config.max_encoded_length)
    profile = get_profile(args.lang, bias=config.bias, casing=config.casing)

    t0 = time.perf_counter()
    registry.get_model(profile.model, profile.lang)
    load_seconds = time.perf_counter() - t0
    rss_after_load = peak_rss_mib()

    results = []
    for row in sample:
        cores = [_split_punct(t)[1] if config.strip_punct else t
                 for t in row["tokens"]]
        tokens = [Token(text=c, kind=TokenKind.WORD, start=0, end=len(c),
                        space_after=True) for c in cores]
        model_inputs = construct_inputs([tokens], profile,
                                        whitespace=config.whitespace)
        t0 = time.perf_counter()
        engine.run(model_inputs, profile, enhance=False, strict=True)
        elapsed = time.perf_counter() - t0
        results.append({
            "sentence_idx": row["sentence_idx"],
            "bucket": bucket_of(len(row["tokens"])),
            "slots": len(row["tokens"]),
            "seconds": elapsed,
            "slots_per_second": len(row["tokens"]) / elapsed if elapsed else None,
        })

    corpus_slots = sum(len(r["tokens"]) for r in rows)
    per_bucket: dict[str, dict] = {}
    for name in sorted({r["bucket"] for r in results}):
        rates = [r["slots_per_second"] for r in results if r["bucket"] == name]
        bucket_slots = sum(len(r["tokens"]) for r in rows
                           if bucket_of(len(r["tokens"])) == name)
        per_bucket[name] = {
            "sampled": len(rates),
            "corpus_slots": bucket_slots,
            "slots_per_second_mean": statistics.mean(rates),
            "slots_per_second_min": min(rates),
            "slots_per_second_max": max(rates),
            "projected_seconds_mean": bucket_slots / statistics.mean(rates),
            "projected_seconds_slow": bucket_slots / min(rates),
            "projected_seconds_fast": bucket_slots / max(rates),
        }

    projection = {
        "corpus_slots": corpus_slots,
        "seconds_mean": sum(b["projected_seconds_mean"] for b in per_bucket.values()),
        "seconds_slow": sum(b["projected_seconds_slow"] for b in per_bucket.values()),
        "seconds_fast": sum(b["projected_seconds_fast"] for b in per_bucket.values()),
    }

    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1,
        "device": config.device,
        "batch_size": config.batch_size,
        "beams": profile.beams,
        "strip_punct": config.strip_punct,
        "seed": args.seed,
        "model_load_seconds": load_seconds,
        "peak_rss_mib_after_load": rss_after_load,
        "peak_rss_mib_final": peak_rss_mib(),
        "n_sampled_sentences": len(sample),
        "n_sampled_slots": sum(r["slots"] for r in results),
        "per_bucket": per_bucket,
        "projection_this_corpus": projection,
        "samples": results,
    }
    (args.output_dir / "benchmark.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"device={config.device} batch_size={config.batch_size} "
          f"beams={profile.beams} strip_punct={config.strip_punct}")
    print(f"model load: {load_seconds:.1f}s   peak RSS: {peak_rss_mib():.0f} MiB")
    print(f"{'bucket':>10}{'sampled':>9}{'slots/s':>10}{'corpus slots':>14}{'projected':>12}")
    for name, b in per_bucket.items():
        print(f"{name:>10}{b['sampled']:>9}{b['slots_per_second_mean']:>10.2f}"
              f"{b['corpus_slots']:>14}{b['projected_seconds_mean'] / 60:>11.1f}m")
    print(f"\n  corpus: {corpus_slots} slots -> "
          f"{projection['seconds_mean'] / 60:.1f} min "
          f"(range {projection['seconds_fast'] / 60:.1f}-"
          f"{projection['seconds_slow'] / 60:.1f})")
    print(f"artifacts: {args.output_dir}")
    return 0


if __name__ == "__main__":
    # Script arguments and configuration paths are relative to mlnorm/.
    os.chdir(PROJECT_ROOT)
    sys.exit(main(sys.argv[1:]))
