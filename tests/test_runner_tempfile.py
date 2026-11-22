"""
L13: the runner's temporary output is created exclusively, never through a
link, and nothing partial or stale is ever published.

Before the fix the runner wrote to the predictable ``<output>.tmp-<pid>``
with ``open(..., "w")``: a symlink or hard link already at that name was
followed and the linked file — possibly another source — truncated and
overwritten. All fixtures here are synthetic files in pytest's tmp_path.
"""

from __future__ import annotations

import json
import os
import stat
import tempfile

import pytest

from mlnorm.backends.llm.providers import CompletionStatus, LlmProvider, LlmResponse
from mlnorm.llm_trace import TraceWriter, load_trace
from mlnorm.normalizer import Normalizer
from mlnorm.runners import FileReport, normalize_tokens_file

VICTIM = '{"sentence_idx": 0, "tokens": ["other", "source"]}\n'


class Echo(LlmProvider):
    """Answers u -> you, else a COPY; fails on sentence *fail_sid*."""

    def __init__(self, fail_sid=None):
        self.fail_sid = fail_sid

    def complete(self, system, user, **kwargs):
        request = json.loads(user)
        if any(s["sid"] == self.fail_sid for s in request["sentences"]):
            raise ValueError("backend exploded")
        items = [{"sid": s["sid"], "id": t["id"], "src": t["src"],
                  "out": {"u": "you"}.get(t["src"], t["src"])}
                 for s in request["sentences"] for t in s["targets"]]
        return LlmResponse(text=json.dumps({"items": items}),
                           completion=CompletionStatus.COMPLETE, finish_reason="stop")


def nz_with(provider):
    nz = Normalizer(lang="en", backend="llm", backend_config={"model": "Qwen2.5-72B-Instruct",
        "provider": "openai", "cache": "none", "on_reject": "copy",
        "endpoint": "http://localhost:9999/v1", "context_window_tokens": 32768,
        "max_output_tokens": 8192})
    nz._ensure_backend()._provider = provider
    return nz


@pytest.fixture
def files(tmp_path):
    src = tmp_path / "in.tokens.jsonl"
    src.write_text("".join(json.dumps({"sentence_idx": i, "tokens": ["u", "ok"]}) + "\n"
                           for i in range(3)), encoding="utf-8")
    victim = tmp_path / "other_source.jsonl"
    victim.write_text(VICTIM, encoding="utf-8")
    return src, tmp_path / "out.tokens.jsonl", victim


def leftovers(directory):
    return [p.name for p in directory.iterdir() if p.name.endswith(".tmp")
            or ".tmp-" in p.name]


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_link_at_the_old_predictable_name_is_never_written(files, link):
    src, dst, victim = files
    planted = dst.with_name(f"{dst.name}.tmp-{os.getpid()}")
    (os.symlink if link == "symlink" else os.link)(victim, planted)
    normalize_tokens_file(nz_with(Echo()), str(src), str(dst), lang="en",
                          batch_sentences=1)
    assert victim.read_text(encoding="utf-8") == VICTIM
    assert not dst.is_symlink()
    assert [json.loads(l)["tokens"] for l in dst.read_text().splitlines()] == [["you", "ok"]] * 3
    planted.unlink()


def test_a_link_at_the_chosen_temp_name_is_refused_not_followed(files, monkeypatch):
    # Force mkstemp's first candidate name onto a symlink to the victim: the
    # exclusive create refuses it and moves to the next name.
    src, dst, victim = files
    names = iter(["collide", "fresh"])
    monkeypatch.setattr(tempfile, "_get_candidate_names", lambda: names)
    os.symlink(victim, dst.with_name(f".{dst.name}.collide.tmp"))
    normalize_tokens_file(nz_with(Echo()), str(src), str(dst), lang="en")
    assert victim.read_text(encoding="utf-8") == VICTIM
    assert dst.read_text().count("you") == 3
    assert os.path.islink(dst.with_name(f".{dst.name}.collide.tmp"))   # untouched


def test_failure_mid_run_keeps_the_existing_output_and_removes_the_temp(files, tmp_path):
    src, dst, victim = files
    dst.write_text("previous run\n", encoding="utf-8")
    report = FileReport(str(src), str(dst))
    writer = TraceWriter(str(tmp_path / "trace"))
    with pytest.raises(ValueError, match="backend exploded"):
        normalize_tokens_file(nz_with(Echo(fail_sid=2)), str(src), str(dst), lang="en",
                              batch_sentences=1, report=report, trace=writer)
    writer.finish("failed")
    assert dst.read_text(encoding="utf-8") == "previous run\n"
    assert leftovers(tmp_path) == []
    assert report.status == "failed"
    _, events = load_trace(str(tmp_path / "trace"))
    [publication] = [e for e in events if e["kind"] == "publication"]
    assert publication["status"] == "failed_before_publication"
    assert publication["temp_file_removed"] is True
    assert [e["sid"] for e in events if e["kind"] == "written"] == [0, 1]


def test_published_output_has_the_usual_permissions(files):
    src, dst, _ = files
    normalize_tokens_file(nz_with(Echo()), str(src), str(dst), lang="en")
    mask = os.umask(0o022)
    os.umask(mask)
    assert stat.S_IMODE(os.stat(dst).st_mode) == 0o666 & ~mask
    assert leftovers(dst.parent) == []


def test_symlinked_destination_is_replaced_not_written_through(files):
    src, dst, victim = files
    os.symlink(victim, dst)
    normalize_tokens_file(nz_with(Echo()), str(src), str(dst), lang="en")
    assert victim.read_text(encoding="utf-8") == VICTIM
    assert not dst.is_symlink() and dst.read_text().count("you") == 3
