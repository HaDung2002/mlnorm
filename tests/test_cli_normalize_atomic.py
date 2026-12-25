"""
``mlnorm normalize --output FILE`` replaces a regular file only after the whole
run has been written; until then a failure leaves the file as it was.

Before 0.1.2 the command opened the destination with ``open(..., "w")`` before
the first backend call: a failed run left it empty or cut short, also when it
was the input file. The backend here is MFR with a two-word table; failures are
injected into its ``predict``. No model, no network, only pytest's tmp_path.
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import resource
import stat
import sys

import pytest

import mlnorm.cli.commands.normalize as command
from mlnorm import cli
from mlnorm.backends.mfr import MfrBackend

OLD = b"previous run\n"
LINES = ["u r late", "", "u wanna go", "ok u"]
TEXT = b"you r late\n\nyou want to go\nok you\n"
FORMATS = {"text": [], "jsonl": ["--format", "jsonl"],
           "alignment": ["--format", "jsonl", "--alignment"]}

needs_permissions = pytest.mark.skipif(
    os.geteuid() == 0, reason="root is not stopped by file permissions")
needs_dev_fd = pytest.mark.skipif(
    not os.path.exists("/dev/fd/0"), reason="needs /dev/fd")


class Run:
    """``mlnorm normalize`` on LINES, one backend call for each line that is not blank."""

    def __init__(self, tmp_path, monkeypatch):
        self.setup = tmp_path / "setup"
        self.dir = tmp_path / "out"
        self.setup.mkdir()
        self.dir.mkdir()
        (self.setup / "mfr_en.json").write_text(
            json.dumps({"u": ["you", 9, 10], "wanna": ["want to", 8, 10]}))
        (self.setup / "mfr.json").write_text(json.dumps({"table_dir": str(self.setup)}))
        self.source = self.write(self.setup / "in.txt")
        self.out = self.dir / "result.txt"
        self.calls = 0
        self.hook = lambda call: None        # called before each backend call
        predict = MfrBackend.predict

        def hooked(backend, *args, **kwargs):
            self.calls += 1
            self.hook(self.calls)
            return predict(backend, *args, **kwargs)
        monkeypatch.setattr(MfrBackend, "predict", hooked)

    @staticmethod
    def write(path):
        path.write_text("\n".join(LINES) + "\n", encoding="utf-8")
        return path

    def fail_at(self, call, error=None):
        def hook(n):
            if n == call:
                raise error or RuntimeError("backend exploded")
        self.hook = hook

    def __call__(self, *extra, output=None, source=None):
        self.calls = 0
        output = self.out if output is None else output
        cli.main(["normalize", "--lang", "en", "--backend", "mfr",
                  "--backend-config", str(self.setup / "mfr.json"),
                  "--input", str(source or self.source), "--batch-lines", "1",
                  *(["--output", str(output)] if output else []), *extra])

    def files(self):
        return sorted(p.name for p in self.dir.iterdir())


@pytest.fixture
def run(tmp_path, monkeypatch):
    return Run(tmp_path, monkeypatch)


def mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def open_descriptors():
    return len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else None


# ---------------------------------------------------------------------------
# A failure before the replacement
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("extra", FORMATS.values(), ids=FORMATS)
@pytest.mark.parametrize("call", [1, 3], ids=["first-batch", "later-batch"])
@pytest.mark.parametrize("existing", [True, False], ids=["existing", "new"])
def test_a_backend_failure_leaves_the_destination_as_it_was(run, existing, call, extra):
    if existing:
        run.out.write_bytes(OLD)
    run.fail_at(call)
    with pytest.raises((SystemExit, RuntimeError)) as exc:
        run(*extra)
    assert getattr(exc.value, "code", 1) == 1
    assert run.calls == call
    assert run.files() == (["result.txt"] if existing else [])
    assert not existing or run.out.read_bytes() == OLD


@pytest.mark.parametrize("error", [KeyboardInterrupt(), SystemExit(143)],
                         ids=["ctrl-c", "system-exit"])
def test_an_interrupted_run_leaves_the_destination_as_it_was(run, error):
    run.out.write_bytes(OLD)
    descriptors = open_descriptors()
    run.fail_at(3, error)                    # two lines and a blank one are written by now
    with pytest.raises(type(error)) as exc:
        run()
    assert exc.value is error
    assert run.files() == ["result.txt"] and run.out.read_bytes() == OLD
    assert open_descriptors() == descriptors


@pytest.mark.parametrize("existing", [True, False], ids=["existing", "new"])
@pytest.mark.parametrize("step", ["fchmod", "open", "open-halfway"])
def test_a_temporary_file_that_cannot_be_prepared(run, monkeypatch, step, existing):
    """
    It exists, but there is no stream for it yet: its descriptor must be closed
    too. A failed open() leaves the descriptor open or, once it has taken it over,
    closes it.
    """
    if existing:
        run.out.write_bytes(OLD)
    taken = []

    def broken(file, *args, **kwargs):
        if not isinstance(file, int):         # the input, not the temporary file
            return open(file, *args, **kwargs)
        taken.append(file)
        if step == "open-halfway":
            open(file, "w", encoding="utf-8").close()
        raise OSError(errno.EIO, "no stream")
    if step == "fchmod":
        monkeypatch.setattr(os, "fchmod", broken)
    else:
        monkeypatch.setattr(command, "open", broken, raising=False)
    descriptors = open_descriptors()
    with pytest.raises(OSError, match="no stream"):
        run()
    assert len(taken) == 1 and run.calls == 0
    with pytest.raises(OSError):
        os.fstat(taken[0])
    assert open_descriptors() == descriptors
    assert run.files() == (["result.txt"] if existing else [])
    assert not existing or run.out.read_bytes() == OLD


def test_a_failure_between_opening_and_the_first_batch(run, monkeypatch):
    run.out.write_bytes(OLD)

    def broken(backend):
        raise RuntimeError("before the first batch")
    monkeypatch.setattr(command, "exports_score_kind", broken)
    with pytest.raises(RuntimeError, match="before the first batch"):
        run()
    assert run.calls == 0
    assert run.files() == ["result.txt"] and run.out.read_bytes() == OLD


def test_a_result_that_cannot_be_encoded(run):
    run.out.write_bytes(OLD)
    (run.setup / "mfr_en.json").write_text(json.dumps({"ok": ["\ud800", 9, 10]}))
    with pytest.raises(UnicodeEncodeError):
        run()
    assert run.calls == 3                    # the earlier lines were written
    assert run.files() == ["result.txt"] and run.out.read_bytes() == OLD


@contextlib.contextmanager
def full_disk():
    """No file can grow past a few bytes (EFBIG). Keep pytest's own files out of it."""
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (4, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))


@pytest.mark.parametrize("words, calls", [(1, 3), (3000, 1)], ids=["while-closing", "while-writing"])
def test_a_write_error(run, words, calls):
    """
    A short output stays in the buffer: the error comes only when the file is
    closed. A line of 300 kB does not (the buffer is 128 KiB on some NFS mounts).
    """
    run.out.write_bytes(OLD)
    run.source.write_text("\n".join(line and line + (" " + "x" * 100) * words for line in LINES) + "\n")
    with pytest.raises(OSError) as exc, full_disk():
        run()
    assert exc.value.errno == errno.EFBIG and run.calls == calls
    assert run.files() == ["result.txt"] and run.out.read_bytes() == OLD


def test_a_failed_replacement(run, monkeypatch):
    run.out.write_bytes(OLD)

    def broken(src, dst):
        raise OSError(errno.EIO, "replace failed")
    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(OSError, match="replace failed"):
        run()
    assert run.files() == ["result.txt"] and run.out.read_bytes() == OLD


def test_a_cleanup_error_does_not_hide_the_first_one(run, monkeypatch):
    """Closing the temporary file fails (EFBIG), and so does removing it."""
    run.out.write_bytes(OLD)
    run.fail_at(3, KeyboardInterrupt("the first error"))

    def broken(path, **kwargs):
        raise PermissionError(errno.EACCES, "unlink failed")
    monkeypatch.setattr(os, "unlink", broken)
    with pytest.raises(KeyboardInterrupt, match="the first error"), full_disk():
        run()
    assert run.out.read_bytes() == OLD


# ---------------------------------------------------------------------------
# Success
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("extra", FORMATS.values(), ids=FORMATS)
@pytest.mark.parametrize("existing", [True, False], ids=["existing", "new"])
def test_success_publishes_the_whole_output_once(run, capsys, monkeypatch, existing, extra):
    if existing:
        run.out.write_bytes(OLD)
    run(*extra, output="")
    printed = capsys.readouterr().out.encode()
    assert printed.count(b"\n") == len(LINES) and printed.splitlines()[1] == b""
    assert extra or printed == TEXT

    seen, published, replace = [], [], os.replace

    def look(call):
        seen.append(run.out.read_bytes() if run.out.exists() else None)
        # The temporary file is in the same directory, so the rename cannot cross file systems.
        [temporary] = set(run.files()) - {"result.txt"}
        assert temporary.startswith(".result.txt.") and temporary.endswith(".tmp")
    run.hook = look
    monkeypatch.setattr(os, "replace", lambda a, b: (published.append(str(b)), replace(a, b)))
    run(*extra)
    assert run.out.read_bytes() == printed
    assert seen == [OLD if existing else None] * 3        # nothing partial is visible
    assert published == [str(run.out)] and run.files() == ["result.txt"]


def test_directories_are_created_and_an_empty_input_gives_an_empty_file(run):
    run.source.write_text("")
    run(output=run.dir / "a" / "b.txt")
    assert (run.dir / "a" / "b.txt").read_bytes() == b"" and run.calls == 0


def test_a_relative_and_a_long_name(run, monkeypatch):
    monkeypatch.chdir(run.dir)
    name = "ệ" * 83 + ".txt"                  # 253 bytes; most file systems allow 255
    run(output=name)
    assert run.files() == [name] and (run.dir / name).read_bytes() == TEXT


@pytest.mark.parametrize("bits", [0o600, 0o200, 0o640, 0o666], ids=oct)
def test_the_mode_of_an_existing_file_is_kept(run, bits):
    """0200 is enough: writing never needed the permission to read."""
    run.out.write_bytes(OLD)
    run.out.chmod(bits)
    run()
    assert mode(run.out) == bits
    run.out.chmod(0o600)
    assert run.out.read_bytes() == TEXT


def test_a_new_file_has_the_mode_the_umask_gives(run):
    before = os.umask(0o027)
    try:
        run()
    finally:
        os.umask(before)
    assert mode(run.out) == 0o640


# ---------------------------------------------------------------------------
# Destinations refused before the first backend call
# ---------------------------------------------------------------------------

def test_a_directory_is_refused(run):
    run.out.mkdir()
    with pytest.raises(IsADirectoryError):
        run()
    assert run.calls == 0 and run.files() == ["result.txt"]


@needs_permissions
def test_a_read_only_file_is_refused(run):
    run.out.write_bytes(OLD)
    run.out.chmod(0o444)
    with pytest.raises(PermissionError):
        run()
    assert run.calls == 0 and run.files() == ["result.txt"]
    assert run.out.read_bytes() == OLD and mode(run.out) == 0o444


@needs_permissions
@pytest.mark.parametrize("existing", [True, False], ids=["existing", "new"])
def test_a_directory_that_takes_no_new_file_is_refused(run, existing):
    if existing:
        run.out.write_bytes(OLD)
    run.dir.chmod(0o555)
    try:
        with pytest.raises(PermissionError):
            run()
    finally:
        run.dir.chmod(0o755)
    assert run.calls == 0 and run.files() == (["result.txt"] if existing else [])
    assert not existing or run.out.read_bytes() == OLD


# ---------------------------------------------------------------------------
# Links, and output onto the input
# ---------------------------------------------------------------------------

@pytest.fixture
def chain(run, tmp_path):
    """result.txt -> hop -> ../real/target.txt; returns the target's path."""
    (tmp_path / "real").mkdir()
    os.symlink("../real/target.txt", run.dir / "hop")
    os.symlink("hop", run.out)
    return tmp_path / "real" / "target.txt"


@pytest.mark.parametrize("fails", [False, True], ids=["success", "failure"])
@pytest.mark.parametrize("existing", [True, False], ids=["existing", "dangling"])
def test_symlinks_are_kept_and_their_target_replaced(run, chain, existing, fails):
    if existing:
        chain.write_bytes(OLD)
        chain.chmod(0o600)
    if fails:
        run.fail_at(3)
        with pytest.raises((SystemExit, RuntimeError)):
            run()
    else:
        run()
    assert os.readlink(run.out) == "hop" and run.files() == ["hop", "result.txt"]
    left = [p.name for p in chain.parent.iterdir()]
    if fails and not existing:
        assert left == []
    else:
        assert left == ["target.txt"] and chain.read_bytes() == (OLD if fails else TEXT)
        assert not existing or mode(chain) == 0o600


@pytest.mark.parametrize("target", ["nowhere/target.txt", "result.txt"], ids=["no-directory", "loop"])
def test_a_symlink_that_leads_nowhere_is_refused(run, target):
    os.symlink(target, run.out)
    with pytest.raises(OSError):
        run()
    assert run.calls == 0 and run.files() == ["result.txt"]


@pytest.mark.parametrize("alias", ["same-path", "symlink"])
@pytest.mark.parametrize("fails", [False, True], ids=["success", "failure"])
def test_the_output_may_be_the_input(run, alias, fails):
    source = run.write(run.dir / "text.txt")
    before = source.read_bytes()
    output = source
    if alias == "symlink":
        output = run.dir / "alias"
        output.symlink_to("text.txt")
    if fails:
        run.fail_at(3)
        with pytest.raises((SystemExit, RuntimeError)):
            run(source=source, output=output)
    else:
        run(source=source, output=output)
    assert source.read_bytes() == (before if fails else TEXT)
    assert alias == "same-path" or output.is_symlink()


def test_a_hard_link_keeps_the_previous_content(run):
    """A documented limit: the destination becomes a new file, its other names do not."""
    run.out.write_bytes(OLD)
    os.link(run.out, run.dir / "other")
    run()
    assert run.out.read_bytes() == TEXT and (run.dir / "other").read_bytes() == OLD


# ---------------------------------------------------------------------------
# Streams: written directly, never replaced
# ---------------------------------------------------------------------------

def test_stdout_is_written_directly_and_left_open(run, capsys, monkeypatch):
    monkeypatch.chdir(run.dir)
    printed = []
    run.hook = lambda call: printed.append(capsys.readouterr().out)
    run(output="")
    printed.append(capsys.readouterr().out)
    assert "".join(printed).encode() == TEXT and printed[1] == "you r late\n\n"
    assert not sys.stdout.closed and run.files() == []


def test_dev_null(run):
    run(output="/dev/null")
    assert run.calls == 3 and stat.S_ISCHR(os.stat("/dev/null").st_mode)


def test_a_named_pipe(run):
    os.mkfifo(run.out)
    reader = os.open(run.out, os.O_RDONLY | os.O_NONBLOCK)
    try:
        run()
        assert os.read(reader, 1000) == TEXT
    finally:
        os.close(reader)
    assert stat.S_ISFIFO(os.stat(run.out).st_mode) and run.files() == ["result.txt"]


@needs_dev_fd
def test_a_pipe_given_as_dev_fd(run):
    """What a shell passes for ``--output >(command)``."""
    reader, writer = os.pipe()
    try:
        run(output=f"/dev/fd/{writer}")
        assert os.read(reader, 1000) == TEXT
    finally:
        os.close(reader)
        os.close(writer)


@needs_dev_fd
@pytest.mark.parametrize("linked", [False, True], ids=["dev-fd", "symlink-to-dev-fd"])
def test_a_regular_file_given_as_dev_fd_is_not_replaced(run, linked):
    """The process that holds the descriptor must see the output through it."""
    run.out.write_bytes(OLD * 10)             # longer than the output
    held = os.open(run.out, os.O_RDWR)
    try:
        output = f"/dev/fd/{held}"
        if linked:
            os.symlink(output, run.dir / "link")
            output = run.dir / "link"
        run(output=output)
        assert os.pread(held, 1000, 0) == TEXT
        assert os.fstat(held).st_ino == os.stat(run.out).st_ino
    finally:
        os.close(held)


# ---------------------------------------------------------------------------
# The manifest is written after the output, and is not part of the replacement
# ---------------------------------------------------------------------------

def test_a_failed_run_keeps_the_previous_manifest_too(run):
    manifest = run.setup / "manifest.json"
    run.out.write_bytes(OLD)
    manifest.write_bytes(b"previous manifest\n")
    run.fail_at(3)
    with pytest.raises((SystemExit, RuntimeError)):
        run("--manifest", str(manifest))
    assert run.out.read_bytes() == OLD and manifest.read_bytes() == b"previous manifest\n"


def test_a_manifest_error_is_reported_but_the_output_is_published(run):
    run.out.write_bytes(OLD)
    manifest = run.setup / "manifest"
    manifest.mkdir()
    with pytest.raises(IsADirectoryError):
        run("--manifest", str(manifest))
    assert run.out.read_bytes() == TEXT and run.files() == ["result.txt"]
