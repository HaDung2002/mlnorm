"""Prepare, config resolution and scoring for the UFAL validation workflow.

The workflow's job is to make a number trustworthy, so these tests concentrate
on the ways a number could be produced that looks fine and is not: gold with no
supervision, an input that is not what was prepared, a run that did not use the
configuration it was preflighted under, and predictions that do not address the
same slots as the gold.

Torch is not needed here — prepare, config resolution and scoring never load a
model, which is itself part of the design.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DIAG = REPO / "scripts" / "diagnostics"
PREPARE = DIAG / "prepare_ufal_evaluation.py"
SCORE = DIAG / "score_ufal_evaluation.py"

INTERPRETERS = [pytest.param([], id="python"), pytest.param(["-O"], id="python-O")]


def _run(script: Path, *args: str, flags: list[str] | None = None):
    return subprocess.run(
        [sys.executable, *(flags or []), str(script), *args],
        capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# prepare_ufal_evaluation.py
# ---------------------------------------------------------------------------

GOLD_TEXT = "Hallo\thallo\nWelt\t\n\nDas\tdas\nist\tist\n"   # 1 legit empty target


@pytest.fixture
def gold(tmp_path: Path) -> Path:
    p = tmp_path / "gold.norm"
    p.write_text(GOLD_TEXT, encoding="utf-8")
    return p


@pytest.mark.parametrize("flags", INTERPRETERS)
def test_prepare_writes_raw_only(gold: Path, tmp_path: Path, flags) -> None:
    """The inference input must carry no targets.

    A `gold` field here would let the process being measured see the answers.
    """
    run = _run(PREPARE, "--gold", str(gold), "--lang", "de",
               "--output-dir", str(tmp_path / "prep"), flags=flags)
    assert run.returncode == 0, run.stdout + run.stderr
    rows = [json.loads(line) for line in
            (tmp_path / "prep" / "input.tokens.jsonl").read_text().splitlines()]
    assert {k for r in rows for k in r} == {"sentence_idx", "tokens"}
    assert [r["tokens"] for r in rows] == [["Hallo", "Welt"], ["Das", "ist"]]
    # "hallo" is the gold for "Hallo" and must not appear anywhere.
    assert "hallo" not in (tmp_path / "prep" / "input.tokens.jsonl").read_text()


@pytest.mark.parametrize("flags", INTERPRETERS)
def test_prepare_rejects_masked_gold(tmp_path: Path, flags) -> None:
    """A run prepared from a withheld split could never be scored."""
    masked = tmp_path / "masked.norm"
    masked.write_text("Hallo\t\nWelt\t\n\nDas\t\n", encoding="utf-8")
    run = _run(PREPARE, "--gold", str(masked), "--lang", "de",
               "--output-dir", str(tmp_path / "prep"), flags=flags)
    assert run.returncode != 0
    assert "no usable gold label" in run.stdout + run.stderr
    assert not (tmp_path / "prep").exists()


@pytest.mark.parametrize("flags", INTERPRETERS)
def test_prepare_keeps_legitimate_empty_target(gold: Path, tmp_path: Path, flags) -> None:
    run = _run(PREPARE, "--gold", str(gold), "--lang", "de",
               "--output-dir", str(tmp_path / "prep"), flags=flags)
    assert run.returncode == 0
    inv = json.loads((tmp_path / "prep" / "inventory.json").read_text())
    assert inv["source_gold_report"]["n_empty_target"] == 1
    assert inv["n_records"] == 2 and inv["n_slots"] == 4


@pytest.mark.parametrize("flags", INTERPRETERS)
def test_prepare_refuses_existing_output_dir(gold: Path, tmp_path: Path, flags) -> None:
    (tmp_path / "prep").mkdir()
    run = _run(PREPARE, "--gold", str(gold), "--lang", "de",
               "--output-dir", str(tmp_path / "prep"), flags=flags)
    assert run.returncode != 0
    assert "already exists" in run.stdout + run.stderr


def test_prepare_hashes_source_bytes_not_text(tmp_path: Path) -> None:
    """CRLF and LF files differ on disk and must hash differently.

    Text-mode reading collapses CRLF to LF, so a text-mode hash would call two
    byte-different corpora identical.
    """
    lf = tmp_path / "lf.norm"
    lf.write_bytes(GOLD_TEXT.encode())
    crlf = tmp_path / "crlf.norm"
    crlf.write_bytes(GOLD_TEXT.replace("\n", "\r\n").encode())
    for name, src in (("a", lf), ("b", crlf)):
        assert _run(PREPARE, "--gold", str(src), "--lang", "de",
                    "--output-dir", str(tmp_path / name)).returncode == 0
    inv_a = json.loads((tmp_path / "a" / "inventory.json").read_text())
    inv_b = json.loads((tmp_path / "b" / "inventory.json").read_text())
    assert inv_a["source_sha256"] != inv_b["source_sha256"]
    # ...while the parsed content is the same corpus.
    assert inv_a["n_slots"] == inv_b["n_slots"]


# ---------------------------------------------------------------------------
# Effective configuration
# ---------------------------------------------------------------------------

class TestEffectiveConfig:
    """`Normalizer._ensure_backend` does `dict(cfg)` then `setdefault`, so a key
    in the YAML beats the CLI flag. Reading the CLI value alone would describe a
    different run than the one that executes."""

    @staticmethod
    def _resolve(**kw):
        sys.path.insert(0, str(REPO / "src"))
        from mlnorm.diagnostics.ufal_preflight import resolve_effective_config

        kw.setdefault("lang", "de")
        return resolve_effective_config(**kw)

    def test_yaml_batch_size_beats_cli(self):
        cfg = self._resolve(backend_config={"batch_size": 1}, batch_size=2)
        assert cfg.batch_size == 1

    def test_cli_batch_size_used_when_yaml_silent(self):
        assert self._resolve(backend_config={}, batch_size=2).batch_size == 2

    def test_yaml_enhance_beats_cli(self):
        assert self._resolve(backend_config={"enhance": True}, enhance=False).enhance

    def test_dict_validation_implies_enhance(self):
        assert self._resolve(backend_config={}, dict_validation="en.json").enhance

    def test_compatibility_map_is_read(self):
        cfg = self._resolve(backend_config={"compatibility_map": {
            "ufal/byt5-small-multilexnorm2021-de": {
                "whitespace": "legacy", "target_format": "plain",
                "sentinel_id_0_model": 383}}})
        assert (cfg.whitespace, cfg.target_format, cfg.sentinel_id_0_model) == (
            "legacy", "plain", 383)

    def test_bad_batch_size_is_refused(self):
        from mlnorm.diagnostics.ufal_preflight import PreflightError

        with pytest.raises(PreflightError, match="batch_size"):
            self._resolve(backend_config={"batch_size": 0})

    def test_enhance_is_refused_by_reject_unsupported(self):
        from mlnorm.diagnostics.ufal_preflight import (
            PreflightError, reject_unsupported,
        )

        with pytest.raises(PreflightError, match="enhance"):
            reject_unsupported(self._resolve(backend_config={"enhance": True}))

    def test_supported_config_passes(self):
        from mlnorm.diagnostics.ufal_preflight import reject_unsupported

        reject_unsupported(self._resolve(backend_config={"enhance": False}))


# ---------------------------------------------------------------------------
# score_ufal_evaluation.py
# ---------------------------------------------------------------------------

@pytest.fixture
def scored(tmp_path: Path, gold: Path):
    """A complete, internally consistent run ready to be broken."""
    prep = tmp_path / "prep"
    assert _run(PREPARE, "--gold", str(gold), "--lang", "de",
                "--output-dir", str(prep)).returncode == 0
    inp = prep / "input.tokens.jsonl"
    rows = [json.loads(line) for line in inp.read_text().splitlines()]

    pred_rows = [
        {"sentence_idx": 0, "tokens": ["hallo", ""]},     # both correct
        {"sentence_idx": 1, "tokens": ["das", "IST"]},    # one wrong
    ]
    pred = tmp_path / "pred.tokens.jsonl"
    pred.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                            for r in pred_rows))

    preflight_dir = tmp_path / "preflight"
    preflight_dir.mkdir()
    (preflight_dir / "preflight.json").write_text(json.dumps({
        "ok": True, "input_sha256": _sha(inp), "revision": "d" * 40,
        "effective_config": {"whitespace": "legacy", "target_format": "plain"},
    }))
    manifest = tmp_path / "run.manifest.json"
    manifest.write_text(json.dumps({
        "ok": True,
        "resources": {"backend": "ufal", "artifacts": {"de": {
            "revision": "d" * 40, "whitespace": "legacy",
            "target_format": "plain"}}},
        "command": {"resolved": {"strict_execution": True, "require_ids": True}},
        "totals": {"records": 2, "tokens": 4},
    }))
    return {"gold": gold, "input": inp, "pred": pred, "prep": prep,
            "preflight": preflight_dir, "manifest": manifest, "tmp": tmp_path,
            "rows": rows}


def _score(s, out="score", flags=None):
    return _run(SCORE, "--gold", str(s["gold"]), "--input", str(s["input"]),
                "--pred", str(s["pred"]), "--inventory", str(s["prep"] / "inventory.json"),
                "--run-manifest", str(s["manifest"]),
                "--preflight-dir", str(s["preflight"]),
                "--output-dir", str(s["tmp"] / out), flags=flags)


@pytest.mark.parametrize("flags", INTERPRETERS)
def test_scoring_a_consistent_run(scored, flags) -> None:
    run = _score(scored, flags=flags)
    assert run.returncode == 0, run.stdout + run.stderr
    metrics = json.loads((scored["tmp"] / "score" / "metrics.json").read_text())
    assert metrics["ufal"]["total"] == 4
    assert metrics["ufal"]["correct"] == 3            # IST != ist
    # COPY is right only on "ist": Hallo->hallo, Welt->"" and Das->das all differ.
    assert metrics["copy"]["accuracy"] == pytest.approx(1 / 4)
    # gold_requires_change counts GOLD need; prediction_changed counts what the
    # system actually altered. They are different questions and differ here.
    assert metrics["ufal"]["gold_requires_change"] == 3
    assert metrics["counts"]["prediction_changed"] == 4
    assert metrics["counts"]["correct_deletions"] == 1
    assert metrics["counts"]["wrong_deletions"] == 0


def test_all_empty_prediction_is_still_scored(scored) -> None:
    """The deleting system must be measurable; that output is the finding."""
    scored["pred"].write_text(
        json.dumps({"sentence_idx": 0, "tokens": ["", ""]}) + "\n"
        + json.dumps({"sentence_idx": 1, "tokens": ["", ""]}) + "\n")
    run = _score(scored)
    assert run.returncode == 0, run.stdout + run.stderr
    metrics = json.loads((scored["tmp"] / "score" / "metrics.json").read_text())
    assert metrics["counts"]["pred_empty"] == 4
    assert metrics["counts"]["wrong_deletions"] == 3
    assert metrics["ufal"]["accuracy"] == pytest.approx(1 / 4)


SCORE_REJECTIONS = {
    "manifest_not_ok": ("ok=False", lambda s: s["manifest"].write_text(json.dumps(
        {**json.loads(s["manifest"].read_text()), "ok": False}))),
    "wrong_backend": ("backend=", lambda s: s["manifest"].write_text(json.dumps(
        {**(m := json.loads(s["manifest"].read_text())),
         "resources": {**m["resources"], "backend": "llm"}}))),
    "strict_off": ("strict execution", lambda s: s["manifest"].write_text(json.dumps(
        {**(m := json.loads(s["manifest"].read_text())),
         "command": {"resolved": {"strict_execution": False, "require_ids": True}}}))),
    "require_ids_off": ("require_ids", lambda s: s["manifest"].write_text(json.dumps(
        {**(m := json.loads(s["manifest"].read_text())),
         "command": {"resolved": {"strict_execution": True, "require_ids": False}}}))),
    "preflight_failed": ("preflight did not pass", lambda s: (
        s["preflight"] / "preflight.json").write_text(json.dumps(
            {**json.loads((s["preflight"] / "preflight.json").read_text()),
             "ok": False, "n_oversized_batches": 3}))),
    "preflight_other_input": ("different input", lambda s: (
        s["preflight"] / "preflight.json").write_text(json.dumps(
            {**json.loads((s["preflight"] / "preflight.json").read_text()),
             "input_sha256": "0" * 64}))),
    "revision_differs": ("revision", lambda s: s["manifest"].write_text(json.dumps(
        {**(m := json.loads(s["manifest"].read_text())),
         "resources": {**m["resources"], "artifacts": {"de": {
             **m["resources"]["artifacts"]["de"], "revision": "f" * 40}}}}))),
    "input_changed": ("inventory", lambda s: s["input"].write_text(
        s["input"].read_text().replace("Hallo", "HALLO"))),
    "gold_changed": ("inventory", lambda s: s["gold"].write_text(
        GOLD_TEXT.replace("hallo", "HALLO"), encoding="utf-8")),
    "slot_count_differs": ("slots", lambda s: s["pred"].write_text(
        json.dumps({"sentence_idx": 0, "tokens": ["hallo"]}) + "\n"
        + json.dumps({"sentence_idx": 1, "tokens": ["das", "ist"]}) + "\n")),
    "ids_reordered": ("sentence ids", lambda s: s["pred"].write_text(
        json.dumps({"sentence_idx": 1, "tokens": ["das", "ist"]}) + "\n"
        + json.dumps({"sentence_idx": 0, "tokens": ["hallo", ""]}) + "\n")),
    "slot_not_a_string": ("not a string", lambda s: s["pred"].write_text(
        json.dumps({"sentence_idx": 0, "tokens": ["hallo", None]}) + "\n"
        + json.dumps({"sentence_idx": 1, "tokens": ["das", "ist"]}) + "\n")),
}


@pytest.mark.parametrize("flags", INTERPRETERS)
@pytest.mark.parametrize("case", sorted(SCORE_REJECTIONS))
def test_scorer_rejects(scored, case: str, flags) -> None:
    reason, mutate = SCORE_REJECTIONS[case]
    mutate(scored)
    run = _score(scored, flags=flags)
    assert run.returncode != 0, f"{case} was scored: {run.stdout}"
    assert reason in run.stdout + run.stderr, (
        f"{case} rejected for the wrong reason:\n{run.stdout + run.stderr}")
    assert not (scored["tmp"] / "score").exists(), (
        f"{case}: a refused scoring left a report behind")


def test_scorer_refuses_existing_output_dir(scored) -> None:
    (scored["tmp"] / "score").mkdir()
    run = _score(scored)
    assert run.returncode != 0
    assert "already exists" in run.stdout + run.stderr


def test_merge_candidates_are_labelled_as_hypotheses(scored) -> None:
    """A copied head with a deleted tail is a hypothesis, never a found merge."""
    run = _score(scored)
    assert run.returncode == 0, run.stdout + run.stderr
    lines = (scored["tmp"] / "score" / "merge_candidates.jsonl").read_text().splitlines()
    for line in lines:
        assert json.loads(line)["label"] == "possible_incomplete_merge"
