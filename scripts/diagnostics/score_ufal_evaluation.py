#!/usr/bin/env python3
"""
Score a finished UFAL run against gold, after proving the run is what it claims.

The metrics themselves are not reimplemented here: ``compute_token_metrics``
and ``compare_predictions`` are called directly on the parsed token lists, so
there is one definition of accuracy, ERR and the five error buckets. The work
this script does is everything that must be true *before* a number means
anything — that the gold carries supervision, that the prediction came from the
declared checkpoint under the declared configuration, and that RAW, GOLD and
SYS address the same slots.

Predictions are never gold-validated: a system that deletes every token must
stay scorable, because that failure is the measurement.

No model is imported or loaded.

Usage:
    python scripts/diagnostics/score_ufal_evaluation.py \
        --gold GOLD.norm --input prepared/input.tokens.jsonl \
        --pred RUN/gold-keep.tokens.jsonl --inventory prepared/inventory.json \
        --run-manifest RUN/gold-keep.manifest.json \
        --preflight-dir RUN/preflight-gold-keep \
        --output-dir RUN/score-gold-keep
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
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
    p = argparse.ArgumentParser(prog="score_ufal_evaluation.py")
    p.add_argument("--gold", required=True, type=Path)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--pred", required=True, type=Path)
    p.add_argument("--inventory", required=True, type=Path)
    p.add_argument("--run-manifest", required=True, type=Path)
    p.add_argument("--preflight-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--label", default="ufal")
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    for path in (args.gold, args.input, args.pred, args.inventory, args.run_manifest):
        if not path.is_file():
            fail(f"not a file: {path}")
    if not args.preflight_dir.is_dir():
        fail(f"--preflight-dir is not a directory: {args.preflight_dir}")
    if args.output_dir.exists():
        fail(f"--output-dir already exists: {args.output_dir}")

    sys.path.insert(0, str(SCRIPT_PATH.parents[2] / "src"))
    from mlnorm.evaluation import (
        GoldValidationError, compare_predictions, compute_token_metrics,
        load_norm_file, require_gold_for_scoring,
    )

    # --- 1. gold must carry supervision -----------------------------------
    try:
        gold_report = require_gold_for_scoring(str(args.gold))
    except GoldValidationError as exc:
        fail(str(exc))

    # --- 2. inputs must be the ones the run was prepared from -------------
    inventory = json.loads(args.inventory.read_text())
    gold_sha, input_sha = sha256_file(args.gold), sha256_file(args.input)
    if inventory.get("source_sha256") != gold_sha:
        fail(f"gold no longer matches the inventory ({gold_sha} != "
             f"{inventory.get('source_sha256')})")
    if inventory.get("input_sha256") != input_sha:
        fail(f"input no longer matches the inventory ({input_sha} != "
             f"{inventory.get('input_sha256')})")

    # --- 3. preflight must have passed, for this input and config ---------
    preflight_path = args.preflight_dir / "preflight.json"
    if not preflight_path.is_file():
        fail(f"no preflight.json in {args.preflight_dir}")
    preflight = json.loads(preflight_path.read_text())
    if preflight.get("ok") is not True:
        fail(f"preflight did not pass ({preflight.get('n_oversized_batches')} "
             f"oversized batch(es)); inference should not have run")
    if preflight.get("input_sha256") != input_sha:
        fail("preflight ran on a different input than the one being scored")

    # --- 4. the run must be what it claims --------------------------------
    manifest = json.loads(args.run_manifest.read_text())
    if manifest.get("ok") is not True:
        fail(f"run manifest reports ok={manifest.get('ok')!r} "
             f"({manifest.get('reason')!r})")
    resources = manifest.get("resources", {})
    if resources.get("backend") != "ufal":
        fail(f"run used backend={resources.get('backend')!r}")
    resolved = manifest.get("command", {}).get("resolved", {})
    if resolved.get("strict_execution") is not True:
        fail("run did not use strict execution")
    if resolved.get("require_ids") is not True:
        fail("run did not use require_ids")

    lang = inventory.get("lang")
    artifact = resources.get("artifacts", {}).get(lang, {})
    effective = preflight.get("effective_config", {})
    for field, want in (("revision", preflight.get("revision")),
                        ("whitespace", effective.get("whitespace")),
                        ("target_format", effective.get("target_format"))):
        if want is not None and artifact.get(field) != want:
            fail(f"run {field}={artifact.get(field)!r} differs from the "
                 f"preflighted {want!r}; this is not the configuration that "
                 f"was checked")

    # --- 5. RAW, GOLD and SYS must address the same slots -----------------
    raw_norm, gold_cols = load_norm_file(str(args.gold), load_outputs=True, strict=True)
    input_rows = [json.loads(line) for line in args.input.read_text().splitlines()]
    pred_rows = [json.loads(line) for line in args.pred.read_text().splitlines()]

    raw_jsonl = [r["tokens"] for r in input_rows]
    if raw_jsonl != raw_norm:
        fail("the RAW column of the gold file and the inference input differ")
    if len(pred_rows) != len(input_rows):
        fail(f"prediction has {len(pred_rows)} records, input has {len(input_rows)}")
    if [r["sentence_idx"] for r in pred_rows] != [r["sentence_idx"] for r in input_rows]:
        fail("prediction sentence ids differ from the input, or are reordered")
    pred = []
    for src, out in zip(input_rows, pred_rows):
        tokens = out["tokens"]
        if not isinstance(tokens, list):
            fail(f"record {out['sentence_idx']}: tokens is not a list")
        if len(tokens) != len(src["tokens"]):
            fail(f"record {out['sentence_idx']}: {len(tokens)} slots, "
                 f"input has {len(src['tokens'])}")
        if not all(isinstance(t, str) for t in tokens):
            fail(f"record {out['sentence_idx']}: a slot is not a string")
        pred.append(tokens)

    totals = manifest.get("totals", {})
    n_slots = sum(len(s) for s in pred)
    if totals.get("records") not in (None, len(pred)):
        fail(f"manifest records={totals['records']} != {len(pred)} on disk")
    if totals.get("tokens") not in (None, n_slots):
        fail(f"manifest tokens={totals['tokens']} != {n_slots} on disk")

    pred_sha = sha256_file(args.pred)

    # --- 6. only now, metrics --------------------------------------------
    ufal = compute_token_metrics(raw_norm, gold_cols, pred, return_outcomes=True)
    copy = compute_token_metrics(raw_norm, gold_cols, raw_norm, return_outcomes=True)

    flat = [(si, ti, r, g, p)
            for si, (rs, gs, ps) in enumerate(zip(raw_norm, gold_cols, pred))
            for ti, (r, g, p) in enumerate(zip(rs, gs, ps))]

    deletions = [
        {"sentence_idx": input_rows[si]["sentence_idx"], "slot": ti,
         "raw": r, "gold": g, "pred": p,
         "verdict": "correct_deletion" if g == "" else "wrong_deletion",
         "context_raw": raw_norm[si][max(0, ti - 3):ti + 4],
         "context_pred": pred[si][max(0, ti - 3):ti + 4]}
        for si, ti, r, g, p in flat if p == ""
    ]
    missed_deletions = [
        {"sentence_idx": input_rows[si]["sentence_idx"], "slot": ti,
         "raw": r, "gold": g, "pred": p}
        for si, ti, r, g, p in flat if g == "" and p != ""
    ]
    # Heuristic only: a deleted tail whose head was copied. Never a confirmed
    # merge — the gold having an empty target does not by itself distinguish a
    # merge from a standalone deletion.
    merge_candidates = [
        {"sentence_idx": input_rows[si]["sentence_idx"], "tail_slot": ti,
         "head_raw": raw_norm[si][ti - 1], "head_pred": pred[si][ti - 1],
         "tail_raw": r, "tail_gold": g, "tail_pred": p,
         "head_gold": gold_cols[si][ti - 1],
         "label": "possible_incomplete_merge"}
        for si, ti, r, g, p in flat
        if p == "" and ti > 0 and pred[si][ti - 1] == raw_norm[si][ti - 1]
    ]

    args.output_dir.mkdir(parents=True, exist_ok=False)

    def dump(name: str, rows: list) -> None:
        (args.output_dir / name).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8")

    dump("deletions.jsonl", deletions)
    dump("missed_deletions.jsonl", missed_deletions)
    dump("merge_candidates.jsonl", merge_candidates)
    dump("comparison.jsonl", [
        {"sentence_idx": input_rows[si]["sentence_idx"], "slot": ti,
         "raw": r, "gold": g, "copy": r, "ufal": p}
        for si, ti, r, g, p in flat if r != p or r != g
    ])

    def summarise(m, label: str) -> dict:
        return {
            "label": label,
            "total": m.total, "correct": m.correct,
            "accuracy": m.accuracy, "lai": m.lai, "err": m.err,
            "precision": m.precision, "recall": m.recall, "f1": m.f1,
            "gold_requires_change": m.changed,
            "buckets": m.bucket_summary(),
        }

    metrics = {
        "schema_version": 1,
        "lang": lang,
        "label": args.label,
        "copy": summarise(copy, "COPY"),
        "ufal": summarise(ufal, args.label),
        "counts": {
            "n_records": len(pred), "n_slots": n_slots,
            # Distinct from `gold_requires_change`: how many slots the system
            # actually altered, which TokenMetrics.changed does not report.
            "prediction_changed": sum(1 for _, _, r, _, p in flat if p != r),
            "pred_empty": sum(1 for _, _, _, _, p in flat if p == ""),
            "gold_empty": sum(1 for _, _, _, g, _ in flat if g == ""),
            "correct_deletions": sum(1 for _, _, _, g, p in flat if p == "" and g == ""),
            "wrong_deletions": sum(1 for _, _, _, g, p in flat if p == "" and g != ""),
            "missed_deletions": len(missed_deletions),
            "pred_whitespace_only": sum(
                1 for _, _, _, _, p in flat if p != "" and not p.strip()),
            "merge_candidates": len(merge_candidates),
        },
        "provenance": {
            "gold_path": str(args.gold.resolve()), "gold_sha256": gold_sha,
            "gold_report": gold_report.to_dict(),
            "input_sha256": input_sha,
            "pred_path": str(args.pred.resolve()),
            # Sealed at scoring time, not evidence carried from generation.
            "pred_sha256_sealed_at_scoring": pred_sha,
            "run_manifest_sha256": sha256_file(args.run_manifest),
            "preflight_sha256": sha256_file(preflight_path),
            "revision": artifact.get("revision"),
            "whitespace": artifact.get("whitespace"),
            "target_format": artifact.get("target_format"),
            "script_sha256": hashlib.sha256(SCRIPT_PATH.read_bytes()).hexdigest(),
        },
        "linguistic_quality": "measured_against_gold",
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")

    c, u = metrics["copy"], metrics["ufal"]
    print(f"{'':<22}{'COPY':>12}{args.label:>12}")
    for key in ("accuracy", "err", "precision", "recall", "f1"):
        cv, uv = c[key], u[key]
        fmt = lambda v: "   null" if v is None else f"{v:>12.4f}"  # noqa: E731
        print(f"  {key:<20}{fmt(cv)}{fmt(uv)}")
    print(f"\n  slots={n_slots}  gold_requires_change={u['gold_requires_change']}"
          f"  prediction_changed={metrics['counts']['prediction_changed']}")
    print(f"  deletions: {metrics['counts']['pred_empty']} predicted "
          f"({metrics['counts']['correct_deletions']} correct, "
          f"{metrics['counts']['wrong_deletions']} wrong), "
          f"{metrics['counts']['missed_deletions']} missed")
    print(f"  buckets (UFAL): {json.dumps(u['buckets'])}")
    print(f"\nartifacts: {args.output_dir}")
    return 0


if __name__ == "__main__":
    # Script arguments and configuration paths are relative to mlnorm/.
    os.chdir(PROJECT_ROOT)
    sys.exit(main(sys.argv[1:]))
