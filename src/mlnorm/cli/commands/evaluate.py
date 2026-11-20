"""evaluate and compare subcommands."""

from __future__ import annotations

import argparse
import os
import sys


def _add_evaluate_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gold", type=str, required=True, help="Gold .norm file")
    parser.add_argument("--pred", type=str, required=True, help="Prediction .norm file")
    parser.add_argument("--mode", type=str, choices=["oracle", "string"], default="oracle",
                        help="Evaluation mode")
    parser.add_argument("--backend", type=str, default=None,
                        help="Backend label for the prediction (used in output header)")
    parser.add_argument("--output", type=str, default=None, help="Output file for detailed results")
    parser.add_argument("--buckets", action="store_true", default=False,
                        help="Print error bucket summary (oracle mode only)")
    parser.add_argument("--manifest", type=str, default=None,
                        help="Write a run manifest JSON file")


def _add_compare_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gold", type=str, required=True, help="Gold .norm file")
    parser.add_argument("--pred", type=str, nargs="+", required=True,
                        help="Prediction .norm files, optionally labeled as LABEL:PATH "
                             "(e.g. ufal:pred_ufal.norm mfr:pred_mfr.norm)")
    parser.add_argument("--mode", type=str, choices=["oracle", "string"], default="oracle",
                        help="Evaluation mode")
    parser.add_argument("--output", type=str, default=None,
                        help="Output file for the comparison table")
    parser.add_argument("--regressions-out", type=str, default=None,
                        help="Output JSONL file for per-token regression records "
                             "(oracle mode, requires exactly 2 --pred files: baseline and candidate)")


def _require_gold(path: str) -> None:
    """Stop before scoring against a file that carries no supervision.

    Reported as a usage error (exit 2) rather than a traceback: the input is
    wrong, not the run.
    """
    from mlnorm.evaluation import GoldValidationError, require_gold_for_scoring

    try:
        require_gold_for_scoring(path)
    except GoldValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print(
            "Scoring against a file with no gold labels would report a "
            "perfect result for a system that deletes every token. Use a "
            "split that carries annotations.",
            file=sys.stderr,
        )
        raise SystemExit(2) from None
    except FileNotFoundError:
        print(f"error: gold file not found: {path}", file=sys.stderr)
        raise SystemExit(2) from None


def _run_evaluate(args: argparse.Namespace) -> None:
    from mlnorm.evaluation import (
        load_norm_file,
        evaluate_oracle,
        compute_string_metrics,
        format_metrics,
        validate_raw_identity,
    )

    label = args.backend or "pred"

    # Ground truth must carry supervision. Predictions are deliberately not
    # checked: an all-empty prediction is a result to measure, not bad input.
    _require_gold(args.gold)

    if args.mode == "oracle":
        raw, gold = load_norm_file(args.gold, load_outputs=True, strict=True)
        pred_raw, pred = load_norm_file(args.pred, load_outputs=True, strict=True)

        # Verify raw columns match (catches dataset misalignment)
        validate_raw_identity(raw, pred_raw)

        metrics = evaluate_oracle(raw, gold, pred)
        print(format_metrics(metrics, title=f"Oracle-Mode Token Metrics ({label})"))

        if args.buckets:
            bs = metrics.bucket_summary()
            print(f"\n=== Error Buckets ({label}) ===")
            for bucket, count in bs.items():
                print(f"  {bucket:>25s}: {count}")

        if args.output:
            os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
            _write_aligned(args.output, raw, gold, pred, metrics)

    elif args.mode == "string":
        raw, gold = load_norm_file(args.gold, load_outputs=True, strict=True)
        pred_raw, pred = load_norm_file(args.pred, load_outputs=True, strict=True)

        # Verify raw columns match
        validate_raw_identity(raw, pred_raw)

        # Reconstruct strings by joining tokens
        gold_strings = [" ".join(sent) for sent in gold]
        pred_strings = [" ".join(sent) for sent in pred]

        metrics = compute_string_metrics(gold_strings, pred_strings)
        print(format_metrics(metrics, title=f"End-to-End String Metrics ({label})"))

    # Write run manifest if requested
    manifest_path = getattr(args, "manifest", None)
    if manifest_path:
        from pathlib import Path
        from mlnorm.resource_registry import get_current_manifest

        manifest = get_current_manifest()
        manifest.backend_config = {
            "mode": args.mode,
            "gold": args.gold,
            "pred": args.pred,
        }
        manifest.save(Path(manifest_path))
        print(f"Run manifest saved to: {manifest_path}", file=sys.stderr)


def _run_compare(args: argparse.Namespace) -> None:
    """Compare multiple backend predictions against a single gold file."""
    from mlnorm.evaluation import (
        load_norm_file,
        evaluate_oracle,
        compute_string_metrics,
        format_comparison_table,
        validate_raw_identity,
    )

    # Same guard as evaluate: one gold file, scored against many predictions.
    _require_gold(args.gold)

    # Parse pred arguments: each can be "label:path" or just "path"
    pred_entries: list[tuple[str, str]] = []
    for i, spec in enumerate(args.pred):
        if ":" in spec and not spec.startswith("/") and not spec[1:2] == ":":
            # "label:path" form — but skip Windows drive letters like C:\...
            label, path = spec.split(":", 1)
            pred_entries.append((label, path))
        else:
            label = os.path.splitext(os.path.basename(spec))[0]
            pred_entries.append((label, spec))

    table = ""

    # Keep loaded predictions for regression export
    all_preds: dict[str, list[list[str]]] = {}

    if args.mode == "oracle":
        raw, gold = load_norm_file(args.gold, load_outputs=True, strict=True)
        results = {}
        for label, path in pred_entries:
            pred_raw, pred = load_norm_file(path, load_outputs=True, strict=True)
            validate_raw_identity(raw, pred_raw)
            results[label] = evaluate_oracle(raw, gold, pred)
            all_preds[label] = pred

        table = format_comparison_table(results, title="Backend Comparison (Oracle ERR)")
        print(table)

    elif args.mode == "string":
        raw, gold = load_norm_file(args.gold, load_outputs=True, strict=True)
        gold_strings = [" ".join(sent) for sent in gold]
        results = {}
        for label, path in pred_entries:
            pred_raw, pred = load_norm_file(path, load_outputs=True, strict=True)
            validate_raw_identity(raw, pred_raw)
            pred_strings = [" ".join(sent) for sent in pred]
            results[label] = compute_string_metrics(gold_strings, pred_strings)

        table = format_comparison_table(results, title="Backend Comparison (String Metrics)")
        print(table)

    if args.output and table:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(table + "\n")
        print(f"\nSaved to: {args.output}")

    # Regression export (oracle mode, exactly 2 predictions)
    regressions_out = getattr(args, "regressions_out", None)
    if regressions_out and args.mode == "oracle":
        if len(pred_entries) != 2:
            print("Error: --regressions-out requires exactly 2 --pred files "
                  "(baseline and candidate).", file=sys.stderr)
            sys.exit(1)

        from mlnorm.evaluation import (
            compare_predictions,
            comparison_summary,
            export_comparison_jsonl,
        )

        labels = list(all_preds.keys())
        baseline_pred = all_preds[labels[0]]
        candidate_pred = all_preds[labels[1]]

        records = compare_predictions(raw, gold, baseline_pred, candidate_pred)
        export_comparison_jsonl(records, regressions_out)

        summary = comparison_summary(records)
        print(f"\nRegression analysis ({labels[0]} vs {labels[1]}):")
        for status, count in summary.items():
            print(f"  {status:>15s}: {count}")
        print(f"Saved {len(records)} records to: {regressions_out}")


def _write_aligned(
    path: str,
    raw: list[list[str]],
    gold: list[list[str]],
    pred: list[list[str]],
    metrics,
) -> None:
    """Write aligned output for inspection (adapted from UFAL's error.py).

    Assumes all three lists have the same sentence count and per-sentence
    token counts (validated upstream by compute_token_metrics).
    """
    with open(path, "w", encoding="utf-8") as f:
        for sent_raw, sent_gold, sent_pred in zip(raw, gold, pred):
            n = len(sent_raw)
            lens = [
                max(len(sent_raw[j]), len(sent_gold[j]), len(sent_pred[j]))
                for j in range(n)
            ]
            fmt = " ".join(f"{{:>{l}}}" for l in lens)
            f.write(f"INPT: {fmt.format(*sent_raw)}\n")
            f.write(f"GOLD: {fmt.format(*sent_gold)}\n")
            f.write(f"PRED: {fmt.format(*sent_pred)}\n\n")
