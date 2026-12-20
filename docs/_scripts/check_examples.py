"""Run the documentation examples and compare their output with the docs.

Every example under ``docs/examples`` is shown in the documentation through
``literalinclude``, and so is its expected standard output under
``docs/examples/expected``. This script runs the examples in file-name order,
in one new temporary directory, and fails if any standard output differs from
the expected file, so the pages cannot drift from what the package does.

The examples use only the MFR backend and data they create themselves. The
run is offline: no model, no network, no API request.

Before any example runs, ``release_check.py`` checks that ``import mlnorm``
loads the installed mlnorm-kit release, as ``docs/conf.py`` does for the
build, so the examples cannot run a checkout or an editable install instead.

Usage::

    python docs/_scripts/check_examples.py            # check
    python docs/_scripts/check_examples.py --update   # rewrite expected output

``mlnorm`` must be installed in the running interpreter's environment, with the
``yaml`` extra (``pip install -r docs/requirements.txt``).
"""

from __future__ import annotations

import argparse
import difflib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
EXPECTED = EXAMPLES / "expected"
RELEASE_CHECK = Path(__file__).resolve().parent / "release_check.py"

OFFLINE_ENV = {
    "MLNORM_NETWORK_POLICY": "offline",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "PYTHONIOENCODING": "utf-8",
    "PYTHONUTF8": "1",
}


def run(example: Path, workdir: Path, env: dict[str, str]) -> subprocess.CompletedProcess:
    if example.suffix == ".sh":
        cmd = ["bash", "-euo", "pipefail", str(example)]
    else:
        cmd = [sys.executable, "-I", str(example)]
    return subprocess.run(cmd, cwd=workdir, env=env, capture_output=True,
                          text=True, encoding="utf-8", timeout=300)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update", action="store_true",
                        help="write the current output as the expected output")
    args = parser.parse_args()

    examples = sorted(p for p in EXAMPLES.iterdir()
                      if p.is_file() and p.suffix in (".sh", ".py"))
    if not examples:
        print(f"no examples found in {EXAMPLES}", file=sys.stderr)
        return 1

    env = dict(os.environ, **OFFLINE_ENV)
    # The examples call "mlnorm" and "python": take both from this interpreter.
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", "")])

    failures = 0
    with tempfile.TemporaryDirectory(prefix="mlnorm-docs-") as tmp:
        workdir = Path(tmp)
        # The Hugging Face cache is pointed at an empty directory, so no
        # example can depend on what happens to be cached on this machine.
        env["HF_HOME"] = str(workdir / ".hf-home")
        # The shell examples import mlnorm the ordinary way, the Python
        # examples in isolated mode (-I): check that both load the release.
        for flags in ([], ["-I"]):
            check = subprocess.run([sys.executable, *flags, str(RELEASE_CHECK)],
                                   cwd=workdir, env=env, capture_output=True,
                                   text=True, encoding="utf-8", timeout=120)
            if check.returncode != 0:
                print(check.stdout + check.stderr, end="", file=sys.stderr)
                print("\nno example was run", file=sys.stderr)
                return 1
        for example in examples:
            proc = run(example, workdir, env)
            expected_path = EXPECTED / f"{example.stem}.out"
            if proc.returncode != 0:
                failures += 1
                print(f"FAIL {example.name}: exit status {proc.returncode}")
                print(proc.stderr[-4000:])
                continue
            if args.update:
                EXPECTED.mkdir(exist_ok=True)
                expected_path.write_text(proc.stdout, encoding="utf-8")
                print(f"wrote {expected_path.relative_to(EXAMPLES.parent)}")
                continue
            if not expected_path.is_file():
                failures += 1
                print(f"FAIL {example.name}: no expected output {expected_path.name}")
                continue
            expected = expected_path.read_text(encoding="utf-8")
            if proc.stdout != expected:
                failures += 1
                print(f"FAIL {example.name}: output differs from {expected_path.name}")
                sys.stdout.writelines(difflib.unified_diff(
                    expected.splitlines(keepends=True),
                    proc.stdout.splitlines(keepends=True),
                    "expected", "actual"))
            else:
                print(f"ok   {example.name}")

    if failures:
        print(f"\n{failures} example(s) failed", file=sys.stderr)
        return 1
    print(f"\nall {len(examples)} examples match")
    return 0


if __name__ == "__main__":
    sys.exit(main())
