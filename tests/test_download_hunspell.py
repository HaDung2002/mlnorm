"""scripts/download_hunspell.sh with a fake ``git``: no network, no real clone.

The fake answers ``clone``, ``sparse-checkout`` and ``rev-parse`` from a JSON
spec of upstream files, so the tests check the script's own contract: the
caller's destination, per-set provenance, per-set failures and exit status,
and that a complete .dic/.aff pair is never replaced by a partial one.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_hunspell.sh"
WOOORM = "https://github.com/wooorm/dictionaries.git"
LIBREOFFICE = "https://github.com/LibreOffice/dictionaries.git"
JA = "https://github.com/Ajatt-Tools/hunspell-ja.git"
WOOORM_LANGS = ["en", "es", "hr", "da", "de", "it", "nl", "sl", "sr", "tr"]
LIBREOFFICE_STEMS = {"id": "id/id_ID", "vi": "vi/vi_VN", "ko": "ko_KR/ko_KR", "th": "th_TH/th_TH"}
ALL_DEFAULT = sorted(WOOORM_LANGS + list(LIBREOFFICE_STEMS))

FAKE_GIT = r'''#!{python}
import json, os, sys
from pathlib import Path

spec = json.loads(Path(os.environ["FAKE_GIT_SPEC"]).read_text())
args = sys.argv[1:]
with open(os.environ["FAKE_GIT_LOG"], "a") as log:
    log.write(json.dumps(args) + "\n")
if args[:1] == ["clone"]:
    url, dest = args[-2], args[-1]
    repo = spec.get(url)
    if repo is None or repo.get("fail_clone"):
        print("fatal: unable to access " + url, file=sys.stderr)
        sys.exit(128)
    root = Path(dest)
    (root / ".git").mkdir(parents=True)
    (root / ".git" / "FAKE_URL").write_text(url)
    for rel, content in repo["files"].items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    sys.exit(0)
if args[:1] == ["-C"]:
    root, rest = Path(args[1]), args[2:]
    url = (root / ".git" / "FAKE_URL").read_text()
    if rest[:1] == ["sparse-checkout"]:
        sys.exit(0)
    if rest == ["rev-parse", "HEAD"]:
        print(spec[url]["sha"])
        sys.exit(0)
print("fake git: unsupported " + " ".join(args), file=sys.stderr)
sys.exit(2)
'''


def upstream(missing=()):
    """Upstream files of the three repositories; *missing* names files like 'de.aff'."""
    wooorm = {}
    for lang in WOOORM_LANGS:
        for ext in ("dic", "aff"):
            if f"{lang}.{ext}" not in missing:
                wooorm[f"dictionaries/{lang}/index.{ext}"] = f"new {lang} {ext}\n"
        wooorm[f"dictionaries/{lang}/license"] = f"license of {lang}\n"
    libreoffice = {}
    for lang, stem in LIBREOFFICE_STEMS.items():
        folder, name = stem.split("/")
        for ext in ("dic", "aff"):
            libreoffice[f"{stem}.{ext}"] = f"new {lang} {ext}\n"
        libreoffice[f"{folder}/README_{name}.txt"] = f"readme of {lang}\n"
    ja = {"ja_JP.dic": "new ja dic\n", "ja_JP.aff": "new ja aff\n", "README.md": "ja readme\n"}
    return {WOOORM: {"sha": "a" * 40, "files": wooorm},
            LIBREOFFICE: {"sha": "b" * 40, "files": libreoffice},
            JA: {"sha": "c" * 40, "files": ja}}


def run(tmp_path, spec, *args):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    git = bin_dir / "git"
    git.write_text(FAKE_GIT.replace("{python}", sys.executable))
    git.chmod(0o755)
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    (tmp_path / "tmp").mkdir(exist_ok=True)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
           "FAKE_GIT_SPEC": str(tmp_path / "spec.json"),
           "FAKE_GIT_LOG": str(tmp_path / "git.log"), "TMPDIR": str(tmp_path / "tmp")}
    return subprocess.run(["bash", str(SCRIPT), *args], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=60)


def source(dest, lang):
    return json.loads((dest / lang / "SOURCE.json").read_text())


@pytest.mark.parametrize("args", [[], ["--dest"], ["--dest", "--include-ja"], ["--bogus"]],
                         ids=["no-dest", "dest-without-value", "dest-is-a-flag", "unknown"])
def test_usage_errors(tmp_path, args):
    result = run(tmp_path, upstream(), *args)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "usage:" in result.stderr
    assert not (tmp_path / "git.log").exists()               # nothing was cloned


def test_installs_each_set_with_its_source(tmp_path):
    dest = tmp_path / "dest with spaces"
    (dest / "en").mkdir(parents=True)
    (dest / "en" / "en.dic").write_text("old en dic\n")
    result = run(tmp_path, upstream(), "--dest", str(dest))
    assert result.returncode == 0, result.stdout + result.stderr
    assert sorted(p.name for p in dest.iterdir()) == ALL_DEFAULT  # no staging leftovers
    for lang in ALL_DEFAULT:
        assert (dest / lang / f"{lang}.dic").read_text() == f"new {lang} dic\n"
        assert (dest / lang / f"{lang}.aff").read_text() == f"new {lang} aff\n"
    assert source(dest, "de") | {"retrieved_utc": None} == {
        "source": "hunspell", "lang": "de", "repository": WOOORM, "commit": "a" * 40,
        "dic": "dictionaries/de/index.dic", "aff": "dictionaries/de/index.aff",
        "license_files": ["license"], "license_reviewed": False, "retrieved_utc": None}
    assert (dest / "de" / "license").read_text() == "license of de\n"
    vi = source(dest, "vi")
    assert (vi["repository"], vi["commit"], vi["license_files"]) == (
        LIBREOFFICE, "b" * 40, ["README_vi_VN.txt"])
    assert f"Installed ({len(ALL_DEFAULT)})" in result.stdout and "Failed (0)" in result.stdout
    assert "ja not requested" in result.stdout and not (dest / "ja").exists()
    assert list((tmp_path / "tmp").iterdir()) == []           # checkouts removed


def test_failed_clone_fails_its_sets_and_the_run(tmp_path):
    spec = upstream()
    spec[LIBREOFFICE]["fail_clone"] = True
    dest = tmp_path / "dest"
    result = run(tmp_path, spec, "--dest", str(dest))
    assert result.returncode == 1
    assert sorted(p.name for p in dest.iterdir()) == sorted(WOOORM_LANGS)
    assert "Failed (4): id vi ko th" in result.stdout
    assert f"could not clone {LIBREOFFICE}" in result.stdout


def test_incomplete_pair_keeps_the_existing_set(tmp_path):
    dest = tmp_path / "dest"
    (dest / "de").mkdir(parents=True)
    old = {"de.dic": "old de dic\n", "de.aff": "old de aff\n", "SOURCE.json": "{}\n"}
    for name, content in old.items():
        (dest / "de" / name).write_text(content)
    result = run(tmp_path, upstream(missing={"de.aff"}), "--dest", str(dest))
    assert result.returncode == 1
    assert "[FAIL] de" in result.stdout and "Failed (1): de" in result.stdout
    assert {p.name: p.read_text() for p in (dest / "de").iterdir()} == old
    assert (dest / "en" / "en.aff").read_text() == "new en aff\n"   # other sets still installed
    assert not [p for p in dest.iterdir() if p.name.startswith(".")]


def test_japanese_is_opt_in(tmp_path):
    dest = tmp_path / "dest"
    result = run(tmp_path, upstream(), "--dest", str(dest), "--include-ja")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "redistribution rights unverified" in result.stdout
    assert (dest / "ja" / "ja.dic").read_text() == "new ja dic\n"
    ja = source(dest, "ja")
    assert (ja["repository"], ja["commit"], ja["license_files"], ja["license_reviewed"]) == (
        JA, "c" * 40, ["README.md"], False)
