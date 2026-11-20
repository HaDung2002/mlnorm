"""Check script paths from an unrelated cwd without running any models."""

import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT / "scripts"


def relative(path):
    return os.path.relpath(path, PROJECT)


def run_python(script, tmp_path, *args, **env):
    return subprocess.run(
        [sys.executable, str(script), *args], cwd=tmp_path,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **env},
        capture_output=True, text=True, timeout=30,
    )


def test_diagnostic_resolves_relative_gold_and_output_from_mlnorm(tmp_path):
    source = tmp_path / "gold" / "test.norm"
    source.parent.mkdir()
    source.write_text("u\tyou\ngo\tgo\n\n")
    output = tmp_path / "prepared"
    result = run_python(
        SCRIPTS / "diagnostics/prepare_ufal_evaluation.py", tmp_path,
        "--gold", relative(source), "--lang", "en", "--output-dir", relative(output),
    )
    assert result.returncode == 0, result.stderr
    assert json.loads((output / "input.tokens.jsonl").read_text())["tokens"] == ["u", "go"]
    assert source.read_text() == "u\tyou\ngo\tgo\n\n"
