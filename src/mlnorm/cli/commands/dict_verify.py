"""dict-verify subcommand — audit packaged dictionary artifacts.

Checks the build provenance and mapping distribution of ``.normdict.json``
files. Intended for CI and release gates: a small fixture test proves the
*builder* is safe, this proves the *shipped artifact* is.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys


def _add_dict_verify_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("paths", type=str, nargs="+",
                        help="One or more .normdict.json files, or directories "
                             "containing them.")
    parser.add_argument("--strict", action="store_true",
                        help="Treat a missing build provenance as a failure. "
                             "Recommended for release gates: an artifact that "
                             "cannot say how it was built cannot be shown to be "
                             "free of held-out or unlabelled data.")
    parser.add_argument("--max-empty-ratio", type=float, default=None,
                        help="Fail if more than this share of entries map to the "
                             "empty string (e.g. 0.05). Empty targets are legitimate "
                             "merge-tail and deletion labels, so there is no "
                             "universally correct value — set it from a known-good "
                             "build for your data.")
    parser.add_argument("--require-eval-independent", action="store_true",
                        help="Fail any artifact that counted a held-out split, "
                             "including one that deliberately declared it. Use "
                             "this when the dictionary will be used to score the "
                             "benchmark it was built from.")
    parser.add_argument("--json", action="store_true",
                        help="Emit a machine-readable JSON report on stdout.")


def _expand(paths: list[str]) -> list[str]:
    """Expand directories into the .normdict.json files they contain."""
    out: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            out.extend(sorted(glob.glob(os.path.join(p, "*.normdict.json"))))
        else:
            out.append(p)
    return out


def _run_dict_verify(args: argparse.Namespace) -> None:
    from mlnorm.dictionary import NormDict

    files = _expand(args.paths)
    if not files:
        print("error: no .normdict.json files found", file=sys.stderr)
        sys.exit(2)

    report: list[dict] = []
    n_failed = 0

    for path in files:
        # verify=False here: this command reports the verdict itself rather
        # than emitting it through the logger during load.
        nd = NormDict.load(path, verify=False)
        verdict = nd.verify(
            require_provenance=args.strict,
            require_eval_independence=args.require_eval_independent,
        )
        stats = nd.audit()

        failures = [str(i) for i in verdict.errors]
        if (
            args.max_empty_ratio is not None
            and stats["empty_target_ratio"] > args.max_empty_ratio
        ):
            failures.append(
                f"[error] empty_target_ratio: {stats['empty_target_ratio']:.1%} "
                f"of entries map to the empty string, above the "
                f"{args.max_empty_ratio:.1%} limit"
            )

        ok = not failures
        n_failed += 0 if ok else 1
        report.append({
            "path": path,
            "lang": nd.lang,
            "ok": ok,
            "has_provenance": nd.provenance is not None,
            "builder_version": (
                nd.provenance.builder_version if nd.provenance else None
            ),
            "splits_used": nd.provenance.splits_used if nd.provenance else None,
            "eval_independent": nd.eval_independent(),
            "mapping_stats": stats,
            "failures": failures,
            "warnings": [str(i) for i in verdict.warnings],
        })

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for r in report:
            mark = "PASS" if r["ok"] else "FAIL"
            s = r["mapping_stats"]
            print(f"[{mark}] {r['path']}")
            print(f"       lang={r['lang']} entries={int(s['entries'])} "
                  f"empty_target={int(s['empty_target'])} "
                  f"({s['empty_target_ratio']:.1%}) "
                  f"empty_alternatives={int(s['empty_alternatives'])}")
            if r["splits_used"] is not None:
                print(f"       splits used: {', '.join(r['splits_used']) or '(none)'}"
                      f" — evaluation-independent: "
                      f"{'yes' if r['eval_independent'] else 'NO'}")
            else:
                print("       splits used: unknown (no build provenance)")
            for f in r["failures"]:
                print(f"       {f}")
            for w in r["warnings"]:
                print(f"       {w}")
        print(f"\n{len(report) - n_failed}/{len(report)} artifact(s) passed.")

    if n_failed:
        sys.exit(1)
