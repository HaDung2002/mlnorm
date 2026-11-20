#!/usr/bin/env python3
"""
Build an inference-only JSONL from an annotated ``.norm`` file.

The normalization process must never see the targets it is being scored on, so
this writes RAW tokens and nothing else: no ``gold`` field, no merge hint, no
mapping. Preparation and scoring may read GOLD; inference receives only
``input.tokens.jsonl`` and a backend config.

The gold column is still *validated* here — a file with no usable label is
refused before anything is written, because a run prepared from a withheld
split cannot be scored later no matter how well it executes.

Usage:
    python scripts/diagnostics/prepare_ufal_evaluation.py \
        --gold ../resources/multilexnorm++/de/test.norm --lang de \
        --output-dir RUN/prepared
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
SCHEMA_VERSION = 1
SENTENCE_ID_POLICY = "zero_based_nonempty_sentence_order"


def fail(message: str, code: int = 2) -> "NoReturn":  # noqa: F821
    """Stop with a diagnostic.

    Not ``assert``: ``python -O`` strips those, and a preparation step whose
    checks can be switched off would silently produce an unscorable run.
    """
    raise SystemExit(f"error: {message}")


def sha256_file(path: Path) -> str:
    """Hash the bytes on disk, not the text-mode reading of them.

    Python's universal newlines turn CRLF into LF while reading, so a text-mode
    hash would call two byte-different files identical.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="prepare_ufal_evaluation.py",
        description="Write an inference-only JSONL from an annotated .norm file.",
    )
    p.add_argument("--gold", required=True, type=Path,
                   help="Annotated .norm file; read-only.")
    p.add_argument("--lang", required=True,
                   help="Explicit language code; never inferred from the path.")
    p.add_argument("--output-dir", required=True, type=Path,
                   help="Output directory; must not already exist.")
    return p.parse_args(argv)


def guard_paths(gold: Path, out_dir: Path) -> None:
    if not gold.is_file():
        fail(f"--gold is not a file: {gold}")
    if out_dir.exists():
        fail(f"--output-dir already exists: {out_dir}. Choose a new directory; "
             f"this script never overwrites or resumes a run.")
    gold_r, out_r = gold.resolve(), out_dir.resolve()
    if out_r == gold_r.parent:
        fail(f"--output-dir would write beside the source corpus: {out_r}")
    if gold_r == out_r or out_r in gold_r.parents:
        fail(f"--output-dir must not contain the source file: {out_r}")


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    gold: Path = args.gold
    out_dir: Path = args.output_dir
    guard_paths(gold, out_dir)

    sys.path.insert(0, str(SCRIPT_PATH.parents[2] / "src"))
    from mlnorm.evaluation import (
        GoldValidationError, load_norm_file, require_gold_for_scoring,
    )

    source_sha = sha256_file(gold)

    # Refuse a withheld split up front: a run prepared from one cannot be
    # scored later, however cleanly it executes.
    try:
        report = require_gold_for_scoring(str(gold))
    except GoldValidationError as exc:
        fail(f"{exc}\nA run prepared from this file could not be scored.")

    raw, gold_cols = load_norm_file(str(gold), load_outputs=True, strict=True)

    # Cross-check the two readers. `load_norm_file` splits sentences on blank
    # lines and skips whitespace-only lines; `scan_norm_file` counts tokens
    # independently. A disagreement means one of them is dropping data, and
    # guessing which would corrupt the slot addressing everything else relies on.
    n_slots = sum(len(s) for s in raw)
    if n_slots != report.n_tokens:
        fail(f"readers disagree on {gold}: load_norm_file sees {n_slots} slots, "
             f"scan_norm_file counts {report.n_tokens} tokens. Resolve the "
             f"discrepancy rather than trusting either count.")
    if any(len(r) != len(g) for r, g in zip(raw, gold_cols)):
        fail(f"{gold}: a sentence has a different number of RAW and GOLD slots")
    if len(raw) != len(gold_cols):
        fail(f"{gold}: {len(raw)} RAW sentences vs {len(gold_cols)} GOLD sentences")

    out_dir.mkdir(parents=True, exist_ok=False)
    input_path = out_dir / "input.tokens.jsonl"

    # RAW only. Written to a temporary file and renamed, so a reader never sees
    # a half-written corpus under the final name.
    tmp = input_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for idx, tokens in enumerate(raw):
            handle.write(json.dumps(
                {"sentence_idx": idx, "tokens": tokens}, ensure_ascii=False) + "\n")
    os.replace(tmp, input_path)

    if sha256_file(gold) != source_sha:
        input_path.unlink(missing_ok=True)
        fail("the source corpus changed while it was being read", 1)

    inventory = {
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "lang": args.lang,
        "source_path": str(gold.resolve()),
        "source_sha256": source_sha,
        "source_gold_report": report.to_dict(),
        "input_path": str(input_path.resolve()),
        "input_sha256": sha256_file(input_path),
        "n_records": len(raw),
        "n_slots": n_slots,
        "per_record_slot_counts": [len(s) for s in raw],
        "sentence_id_policy": SENTENCE_ID_POLICY,
        "output_newline": "LF",
        "script_sha256": hashlib.sha256(SCRIPT_PATH.read_bytes()).hexdigest(),
    }
    inv_path = out_dir / "inventory.json"
    tmp = inv_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    os.replace(tmp, inv_path)

    summary = {k: inventory[k] for k in
               ("lang", "n_records", "n_slots", "source_sha256", "input_sha256")}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"gold: {report.describe()}")
    print(f"prepared: {out_dir}")
    return 0


if __name__ == "__main__":
    # Script arguments and configuration paths are relative to mlnorm/.
    os.chdir(PROJECT_ROOT)
    sys.exit(main(sys.argv[1:]))
