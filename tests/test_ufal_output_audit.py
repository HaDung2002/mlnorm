"""Auditing a run on a corpus with no lexical normalization gold.

The risk this guards against is a structural PASS being read as a quality
result. German-GSD has POS annotation, not normalization targets, so the audit
must report what changed and refuse to imply whether the changes were right —
and in particular must not let "fewer empty slots" stand in for "more accurate",
since copying every token drives the empty count to zero while fixing nothing.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
AUDIT = REPO / "scripts" / "diagnostics" / "audit_ufal_output.py"

INTERPRETERS = [pytest.param([], id="python"), pytest.param(["-O"], id="python-O")]


def _jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


@pytest.fixture
def run_dir(tmp_path: Path):
    # Shaped so every one of the four old/new transitions occurs exactly once.
    raw = [{"sentence_idx": 0, "tokens": ["in", "dem", "selben", "Jahr"]},
           {"sentence_idx": 1, "tokens": ["Das", "ist", "ok"]}]
    new = [{"sentence_idx": 0, "tokens": ["in", "dem", "", "Jahr"]},
           {"sentence_idx": 1, "tokens": ["Das", "", "okay"]}]
    old = [{"sentence_idx": 0, "tokens": ["", "dem", "selben", "Jahr"]},
           {"sentence_idx": 1, "tokens": ["Das", "", "ok"]}]
    (tmp_path / "raw.jsonl").write_text(_jsonl(raw))
    (tmp_path / "new.jsonl").write_text(_jsonl(new))
    (tmp_path / "old.jsonl").write_text(_jsonl(old))

    import hashlib
    pre = tmp_path / "preflight"
    pre.mkdir()
    (pre / "preflight.json").write_text(json.dumps({
        "ok": True,
        "input_sha256": hashlib.sha256(
            (tmp_path / "raw.jsonl").read_bytes()).hexdigest(),
    }))
    (tmp_path / "run.manifest.json").write_text(json.dumps({
        "ok": True,
        "resources": {"backend": "ufal", "artifacts": {"de": {"revision": "d" * 40}}},
        "command": {"resolved": {"strict_execution": True, "require_ids": True}},
    }))
    return tmp_path


def _run(run_dir: Path, *extra: str, out="audit", flags=None):
    return subprocess.run(
        [sys.executable, *(flags or []), str(AUDIT),
         "--input", str(run_dir / "raw.jsonl"),
         "--pred", str(run_dir / "new.jsonl"),
         "--run-manifest", str(run_dir / "run.manifest.json"),
         "--preflight-dir", str(run_dir / "preflight"),
         "--output-dir", str(run_dir / out), *extra],
        capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(REPO / "src")})


@pytest.mark.parametrize("flags", INTERPRETERS)
def test_audit_counts_without_claiming_quality(run_dir: Path, flags) -> None:
    run = _run(run_dir, flags=flags)
    assert run.returncode == 0, run.stdout + run.stderr
    audit = json.loads((run_dir / "audit" / "audit.json").read_text())
    assert audit["structure_pass"] is True
    # The whole point: structure passing must not imply anything about quality.
    assert audit["linguistic_quality"] == "not_assessed"
    # No accuracy/ERR *value* anywhere — the words appear only in the caveats
    # explaining why they are not computable on this corpus.
    def numeric_keys(obj, path=""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                yield from numeric_keys(v, f"{path}.{k}")
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            yield path
    scored = [k for k in numeric_keys(audit)
              if any(w in k.lower() for w in ("accuracy", "err", "f1",
                                              "precision", "recall"))]
    assert scored == [], f"audit reports quality metrics: {scored}"
    assert audit["n_records"] == 2 and audit["n_slots"] == 7
    assert audit["empty_slots"] == 2            # "selben" and "ist" deleted
    assert audit["changed_slots"] == 3          # those two, plus "ok"->"okay"
    assert audit["copy_slots"] == 4


@pytest.mark.parametrize("flags", INTERPRETERS)
def test_previous_comparison_splits_all_four_transitions(run_dir: Path, flags) -> None:
    run = _run(run_dir, "--previous", str(run_dir / "old.jsonl"), flags=flags)
    assert run.returncode == 0, run.stdout + run.stderr
    audit = json.loads((run_dir / "audit" / "audit.json").read_text())
    counts = audit["comparison_to_previous"]["counts"]
    assert counts["old_empty_new_filled"] == 1       # "in" recovered
    assert counts["old_filled_new_empty"] == 1       # "selben" newly deleted
    assert counts["both_empty"] == 1                 # "ist" empty in both
    assert counts["both_filled_but_different"] == 1  # "ok" -> "okay"
    # Equal empty counts on both sides, with three slots having changed: the
    # headline number can hold still while the content moves underneath it.
    assert audit["comparison_to_previous"]["previous_empty"] == 2
    assert audit["comparison_to_previous"]["new_empty"] == 2
    # A drop in empties must be accompanied by the caveat, not presented alone.
    assert "not evidence of higher accuracy" in \
        audit["comparison_to_previous"]["note"]


@pytest.mark.parametrize("flags", INTERPRETERS)
def test_previous_artifact_is_validated_against_raw(run_dir: Path, flags) -> None:
    """A previous file that does not address the same slots makes the diff a lie."""
    (run_dir / "old.jsonl").write_text(_jsonl(
        [{"sentence_idx": 0, "tokens": ["in", "dem"]},
         {"sentence_idx": 1, "tokens": ["Das", "ist", "ok"]}]))
    run = _run(run_dir, "--previous", str(run_dir / "old.jsonl"), flags=flags)
    assert run.returncode != 0
    assert "previous" in (run.stdout + run.stderr)


AUDIT_REJECTIONS = {
    "manifest_not_ok": ("ok=", lambda d: (d / "run.manifest.json").write_text(
        json.dumps({**json.loads((d / "run.manifest.json").read_text()), "ok": False}))),
    "wrong_backend": ("backend=", lambda d: (d / "run.manifest.json").write_text(
        json.dumps({**(m := json.loads((d / "run.manifest.json").read_text())),
                    "resources": {**m["resources"], "backend": "llm"}}))),
    "strict_off": ("strict execution", lambda d: (d / "run.manifest.json").write_text(
        json.dumps({**json.loads((d / "run.manifest.json").read_text()),
                    "command": {"resolved": {"strict_execution": False,
                                             "require_ids": True}}}))),
    "preflight_failed": ("preflight did not pass", lambda d: (
        d / "preflight" / "preflight.json").write_text(json.dumps(
            {**json.loads((d / "preflight" / "preflight.json").read_text()),
             "ok": False}))),
    "input_changed": ("different input", lambda d: (d / "raw.jsonl").write_text(
        (d / "raw.jsonl").read_text().replace("Jahr", "JAHR"))),
    "slot_count_differs": ("slots", lambda d: (d / "new.jsonl").write_text(_jsonl(
        [{"sentence_idx": 0, "tokens": ["in", "dem", ""]},
         {"sentence_idx": 1, "tokens": ["Das", "ist", "okay"]}]))),
    "ids_reordered": ("sentence ids", lambda d: (d / "new.jsonl").write_text(_jsonl(
        [{"sentence_idx": 1, "tokens": ["Das", "ist", "okay"]},
         {"sentence_idx": 0, "tokens": ["in", "dem", "", "Jahr"]}]))),
    "slot_not_a_string": ("not a string", lambda d: (d / "new.jsonl").write_text(_jsonl(
        [{"sentence_idx": 0, "tokens": ["in", "dem", None, "Jahr"]},
         {"sentence_idx": 1, "tokens": ["Das", "ist", "okay"]}]))),
}


@pytest.mark.parametrize("flags", INTERPRETERS)
@pytest.mark.parametrize("case", sorted(AUDIT_REJECTIONS))
def test_audit_rejects(run_dir: Path, case: str, flags) -> None:
    reason, mutate = AUDIT_REJECTIONS[case]
    mutate(run_dir)
    run = _run(run_dir, flags=flags)
    assert run.returncode != 0, f"{case} was accepted: {run.stdout}"
    assert reason in run.stdout + run.stderr, (
        f"{case} rejected for the wrong reason:\n{run.stdout + run.stderr}")
    assert not (run_dir / "audit").exists()
