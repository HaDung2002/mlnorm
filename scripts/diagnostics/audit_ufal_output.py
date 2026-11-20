#!/usr/bin/env python3
"""
Audit a UFAL run on a corpus that has no lexical normalization gold.

German-GSD carries POS annotation, not normalization targets, so accuracy and
ERR are not computable here and are not reported. What can be checked is
structure — that every record and slot survived, that the run used the declared
checkpoint — and what changed relative to a previous artifact.

`structure_pass` and `linguistic_quality` are kept apart on purpose:
a run can preserve every slot and still be wrong in every one of them, and
"fewer empty slots" is not "more accurate". Copying every token would take the
historical 4,758 deletions to zero while fixing nothing.

Usage:
    python scripts/diagnostics/audit_ufal_output.py \
        --input RAW.tokens.jsonl --pred SYS.tokens.jsonl \
        --run-manifest RUN/gsd-keep.manifest.json \
        --preflight-dir RUN/preflight-gsd-keep \
        --previous OLD_SYS.tokens.jsonl --output-dir RUN/audit-gsd-keep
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


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_against_raw(raw: list[dict], other: list[dict], label: str) -> list[list[str]]:
    """Require *other* to address exactly the slots of *raw*."""
    if len(other) != len(raw):
        fail(f"{label} has {len(other)} records, RAW has {len(raw)}")
    if [r["sentence_idx"] for r in other] != [r["sentence_idx"] for r in raw]:
        fail(f"{label} sentence ids differ from RAW, or are reordered")
    out = []
    for src, dst in zip(raw, other):
        tokens = dst["tokens"]
        if not isinstance(tokens, list):
            fail(f"{label} record {dst['sentence_idx']}: tokens is not a list")
        if len(tokens) != len(src["tokens"]):
            fail(f"{label} record {dst['sentence_idx']}: {len(tokens)} slots, "
                 f"RAW has {len(src['tokens'])}")
        if not all(isinstance(t, str) for t in tokens):
            fail(f"{label} record {dst['sentence_idx']}: a slot is not a string")
        out.append(tokens)
    return out


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="audit_ufal_output.py")
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--pred", required=True, type=Path)
    p.add_argument("--run-manifest", required=True, type=Path)
    p.add_argument("--preflight-dir", required=True, type=Path)
    p.add_argument("--previous", type=Path, default=None)
    p.add_argument("--output-dir", required=True, type=Path)
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    for path in (args.input, args.pred, args.run_manifest):
        if not path.is_file():
            fail(f"not a file: {path}")
    if args.previous is not None and not args.previous.is_file():
        fail(f"--previous is not a file: {args.previous}")
    if args.output_dir.exists():
        fail(f"--output-dir already exists: {args.output_dir}")

    preflight_path = args.preflight_dir / "preflight.json"
    if not preflight_path.is_file():
        fail(f"no preflight.json in {args.preflight_dir}")
    preflight = json.loads(preflight_path.read_text())
    if preflight.get("ok") is not True:
        fail("preflight did not pass; inference should not have run")
    input_sha = sha256_file(args.input)
    if preflight.get("input_sha256") != input_sha:
        fail("preflight ran on a different input than the one being audited")

    manifest = json.loads(args.run_manifest.read_text())
    if manifest.get("ok") is not True:
        fail(f"run manifest reports ok={manifest.get('ok')!r}")
    resources = manifest.get("resources", {})
    if resources.get("backend") != "ufal":
        fail(f"run used backend={resources.get('backend')!r}")
    resolved = manifest.get("command", {}).get("resolved", {})
    if resolved.get("strict_execution") is not True:
        fail("run did not use strict execution")
    if resolved.get("require_ids") is not True:
        fail("run did not use require_ids")

    raw_rows = read_jsonl(args.input)
    raw = [r["tokens"] for r in raw_rows]
    pred = check_against_raw(raw_rows, read_jsonl(args.pred), "prediction")

    flat = [(raw_rows[si]["sentence_idx"], ti, r, p)
            for si, (rs, ps) in enumerate(zip(raw, pred))
            for ti, (r, p) in enumerate(zip(rs, ps))]

    changed = [
        {"sentence_idx": s, "slot": t, "raw": r, "pred": p}
        for s, t, r, p in flat if r != p
    ]
    deletions = [{"sentence_idx": s, "slot": t, "raw": r}
                 for s, t, r, p in flat if p == ""]

    args.output_dir.mkdir(parents=True, exist_ok=False)

    def dump(name: str, rows: list) -> None:
        (args.output_dir / name).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8")

    dump("changed_slots.jsonl", changed)
    dump("deletions.jsonl", deletions)

    comparison = None
    if args.previous is not None:
        # Validate the old artifact against RAW too: comparing to a file that
        # does not address the same slots would produce a meaningless diff.
        previous = check_against_raw(raw_rows, read_jsonl(args.previous), "previous")
        transitions = {"old_empty_new_filled": [], "old_filled_new_empty": [],
                       "both_empty": [], "both_filled_but_different": []}
        for si, (rs, os_, ns) in enumerate(zip(raw, previous, pred)):
            sid = raw_rows[si]["sentence_idx"]
            for ti, (r, o, n) in enumerate(zip(rs, os_, ns)):
                record = {"sentence_idx": sid, "slot": ti,
                          "raw": r, "old": o, "new": n}
                if o == "" and n != "":
                    transitions["old_empty_new_filled"].append(record)
                elif o != "" and n == "":
                    transitions["old_filled_new_empty"].append(record)
                elif o == "" and n == "":
                    transitions["both_empty"].append(record)
                elif o != n:
                    transitions["both_filled_but_different"].append(record)
        dump("old_new_empty_transitions.jsonl",
             [{**r, "transition": k} for k, v in transitions.items() for r in v])
        comparison = {
            "previous_path": str(args.previous.resolve()),
            "previous_sha256": sha256_file(args.previous),
            "previous_empty": sum(1 for s in previous for t in s if t == ""),
            "new_empty": len(deletions),
            "counts": {k: len(v) for k, v in transitions.items()},
            "note": (
                "A drop in empty slots is not evidence of higher accuracy: "
                "this corpus has no lexical normalization gold, and copying "
                "every token would take the count to zero."
            ),
        }

    audit = {
        "schema_version": 1,
        "structure_pass": True,
        "linguistic_quality": "not_assessed",
        "quality_note": (
            "German-GSD carries POS annotation, not normalization targets. "
            "Accuracy and ERR are not computable here and are not reported."
        ),
        "n_records": len(raw_rows),
        "n_slots": len(flat),
        "copy_slots": sum(1 for _, _, r, p in flat if r == p),
        "changed_slots": len(changed),
        "empty_slots": len(deletions),
        "whitespace_only_slots": sum(
            1 for _, _, _, p in flat if p != "" and not p.strip()),
        "expansion_slots": sum(1 for _, _, _, p in flat if " " in p.strip()),
        "comparison_to_previous": comparison,
        "provenance": {
            "input_path": str(args.input.resolve()), "input_sha256": input_sha,
            "pred_path": str(args.pred.resolve()),
            "pred_sha256_sealed_at_audit": sha256_file(args.pred),
            "run_manifest_sha256": sha256_file(args.run_manifest),
            "preflight_sha256": sha256_file(preflight_path),
            "artifacts": resources.get("artifacts", {}),
            "script_sha256": hashlib.sha256(SCRIPT_PATH.read_bytes()).hexdigest(),
        },
    }
    (args.output_dir / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")

    print(json.dumps({k: audit[k] for k in (
        "structure_pass", "linguistic_quality", "n_records", "n_slots",
        "copy_slots", "changed_slots", "empty_slots",
        "whitespace_only_slots", "expansion_slots")}, indent=2))
    if comparison:
        print("\nvs previous artifact:")
        print(f"  empty slots: {comparison['previous_empty']} -> "
              f"{comparison['new_empty']}")
        for key, count in comparison["counts"].items():
            print(f"  {key:>26}: {count}")
        print(f"\n  {comparison['note']}")
    print(f"\nartifacts: {args.output_dir}")
    return 0


if __name__ == "__main__":
    # Script arguments and configuration paths are relative to mlnorm/.
    os.chdir(PROJECT_ROOT)
    sys.exit(main(sys.argv[1:]))
