"""evaluate and compare subcommands."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

_JSON_HELP = (
    "Print one JSON document on stdout instead of the text output: "
    '{"mode": ..., "results": [{"label": ..., "metrics": {...}}]}, with the '
    "metrics of the mode as computed, not rounded; an undefined value "
    "(e.g. ERR when no token needs normalization) is null. Other messages "
    "go to stderr."
)


def _json_value(value):
    """A metric as JSON: a value that is undefined or not finite becomes null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _metrics_report(mode: str, results, *, buckets: bool = False) -> dict:
    """
    The ``--json`` report of ``evaluate`` and ``compare``.

    *results* is a sequence of ``(label, metrics)`` in output order. Each
    entry carries ``metrics.summary()`` as computed (the metrics and names of
    *mode*), and with *buckets* the oracle error buckets.
    """
    entries = []
    for label, metrics in results:
        entry = {
            "label": label,
            "metrics": {name: _json_value(value)
                        for name, value in metrics.summary().items()},
        }
        if buckets:
            entry["buckets"] = metrics.bucket_summary()
        entries.append(entry)
    return {"mode": mode, "results": entries}


def _json_text(report: dict) -> str:
    """One JSON document and a newline; NaN or Infinity is refused, never written."""
    return json.dumps(report, allow_nan=False) + "\n"


def _add_evaluate_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gold", type=str, required=True, help="Gold .norm file")
    parser.add_argument("--pred", type=str, required=True, help="Prediction .norm file")
    parser.add_argument("--mode", type=str, choices=["oracle", "string"], default="oracle",
                        help="Evaluation mode")
    parser.add_argument("--backend", type=str, default=None,
                        help="Backend label for the prediction (used in output header)")
    parser.add_argument("--output", type=str, default=None, help="Output file for detailed results")
    parser.add_argument("--buckets", action="store_true", default=False,
                        help="Print error bucket summary (oracle mode only); "
                             "with --json, added to the result as \"buckets\"")
    parser.add_argument("--manifest", type=str, default=None,
                        help="Write a run manifest JSON file")
    parser.add_argument("--json", action="store_true", default=False,
                        help=_JSON_HELP)


def _add_compare_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gold", type=str, required=True, help="Gold .norm file")
    parser.add_argument("--pred", type=str, nargs="+", required=True,
                        help="Prediction .norm files, optionally labeled as LABEL:PATH "
                             "(e.g. ufal:pred_ufal.norm mfr:pred_mfr.norm)")
    parser.add_argument("--mode", type=str, choices=["oracle", "string"], default="oracle",
                        help="Evaluation mode")
    parser.add_argument("--output", type=str, default=None,
                        help="Output file for the comparison table (with --json: "
                             "the same JSON report as stdout)")
    parser.add_argument("--regressions-out", type=str, default=None,
                        help="Output JSONL file for per-token regression records "
                             "(oracle mode, requires exactly 2 --pred files: baseline and candidate)")
    parser.add_argument("--json", action="store_true", default=False,
                        help=_JSON_HELP)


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
    as_json = getattr(args, "json", False)

    # The files this run writes in its mode: none may be another of its files.
    written = []
    if args.mode == "oracle" and args.output:      # the aligned file: oracle only
        written.append(("--output", args.output))
    if getattr(args, "manifest", None):
        written.append(("--manifest", args.manifest))
    _refuse_overlapping_paths(written, [("--gold", args.gold), ("--pred", args.pred)])

    # Ground truth must carry supervision. Predictions are deliberately not
    # checked: an all-empty prediction is a result to measure, not bad input.
    _require_gold(args.gold)

    if args.mode == "oracle":
        raw, gold = load_norm_file(args.gold, load_outputs=True, strict=True)
        pred_raw, pred = load_norm_file(args.pred, load_outputs=True, strict=True)

        # Verify raw columns match (catches dataset misalignment)
        validate_raw_identity(raw, pred_raw)

        metrics = evaluate_oracle(raw, gold, pred)
        if not as_json:
            print(format_metrics(metrics, title=f"Oracle-Mode Token Metrics ({label})"))

        if args.buckets and not as_json:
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
        if not as_json:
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

    # Last, once every file is written: stdout holds the report only if the
    # run succeeded.
    if as_json:
        sys.stdout.write(_json_text(_metrics_report(
            args.mode, [(label, metrics)],
            buckets=bool(args.buckets) and args.mode == "oracle")))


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

    as_json = getattr(args, "json", False)
    regressions_out = getattr(args, "regressions_out", None)
    # The files this run writes in its mode: none may be another of its files.
    written = []
    if args.output:
        written.append(("--output", args.output))
    if regressions_out and args.mode == "oracle" and len(pred_entries) == 2:
        written.append(("--regressions-out", regressions_out))
    _refuse_overlapping_paths(
        written,
        [("--gold", args.gold)]
        + [(f"--pred {spec}", path) for spec, (_, path) in zip(args.pred, pred_entries)])
    if (as_json and regressions_out and args.mode == "oracle"
            and len(pred_entries) != 2):
        # Checked before anything is printed: stdout must not carry a report
        # for a run that then fails.
        print("Error: --regressions-out requires exactly 2 --pred files "
              "(baseline and candidate).", file=sys.stderr)
        sys.exit(1)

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
        if not as_json:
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
        if not as_json:
            print(table)

    if as_json:
        report = _metrics_report(args.mode, list(results.items()))
        if regressions_out and args.mode == "oracle":
            _export_regressions(raw, gold, all_preds, regressions_out, out=sys.stderr)
        if args.output:
            os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(_json_text(report))
            print(f"Saved to: {args.output}", file=sys.stderr)
        sys.stdout.write(_json_text(report))
        return

    if args.output and table:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(table + "\n")
        print(f"\nSaved to: {args.output}")

    # Regression export (oracle mode, exactly 2 predictions)
    if regressions_out and args.mode == "oracle":
        if len(pred_entries) != 2:
            print("Error: --regressions-out requires exactly 2 --pred files "
                  "(baseline and candidate).", file=sys.stderr)
            sys.exit(1)
        _export_regressions(raw, gold, all_preds, regressions_out, out=sys.stdout)


def _refuse_overlapping_paths(written, read) -> None:
    """
    Stop with exit status 2 when a file the command is about to write is
    another file of the same run: one of the other files it writes, or one of
    its inputs. *written* and *read* are ``(option, path)`` pairs.

    Called before anything is scored or written: the second write would
    replace the first (or an input) while the run still reported success.
    Nothing is created, replaced or printed on stdout.
    """
    for i, (option, path) in enumerate(written):
        for other_option, other in list(written[i + 1:]) + list(read):
            if _same_destination(path, other):
                print(f"error: {option} and {other_option} name the same file "
                      f"({path}); give each its own path.", file=sys.stderr)
                raise SystemExit(2)


def _same_destination(a: str, b: str) -> bool:
    """
    Whether writing *a* and writing *b* would land on the same file: one
    inode (a hard link), or one resolved path (a symlink, ``./x`` and ``x``,
    or a file that does not exist yet).
    """
    try:
        if os.path.samefile(a, b):
            return True
    except OSError:                      # samefile needs both to exist
        pass
    return os.path.realpath(a) == os.path.realpath(b)


def _export_regressions(raw, gold, all_preds, path: str, *, out) -> None:
    """Write the per-token regression JSONL (first prediction is the baseline) and summarize it to *out*."""
    from mlnorm.evaluation import (
        compare_predictions,
        comparison_summary,
        export_comparison_jsonl,
    )

    labels = list(all_preds.keys())
    baseline_pred = all_preds[labels[0]]
    candidate_pred = all_preds[labels[1]]

    records = compare_predictions(raw, gold, baseline_pred, candidate_pred)
    export_comparison_jsonl(records, path)

    summary = comparison_summary(records)
    print(f"\nRegression analysis ({labels[0]} vs {labels[1]}):", file=out)
    for status, count in summary.items():
        print(f"  {status:>15s}: {count}", file=out)
    print(f"Saved {len(records)} records to: {path}", file=out)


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
