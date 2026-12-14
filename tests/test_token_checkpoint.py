"""
Result checkpoints and resume in ``normalize_tokens_file`` (LLM token mode).

A fake provider answers in-process and records which sentences it was asked
about; no network, no credentials. Batches are two records, so a seven-record
file commits after records 2, 4 and 6.
"""
from __future__ import annotations

import fcntl
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from mlnorm.backends.llm.providers import CompletionStatus, LlmProvider, LlmResponse
from mlnorm.checkpoint import CheckpointError, CheckpointWriter, read_checkpoint
from mlnorm.normalizer import Normalizer
from mlnorm.runners import FileReport, normalize_tokens_file

_ENDPOINT = "http://localhost:9999/v1"
LEX = {"u": "you", "r": "are"}
SIDS = [17 + 3 * i + (5 if i > 3 else 0) for i in range(7)]      # non-contiguous


class Fake(LlmProvider):
    """Answers from LEX; for sids in *fail* it answers with a wrong sid."""

    def __init__(self, fail=()):
        self.fail = set(fail)
        self.sids: list[int] = []

    def complete(self, system, user, **kwargs):
        request = json.loads(user)
        items = []
        for s in request["sentences"]:
            self.sids.append(s["sid"])
            for t in s["targets"]:
                items.append({"sid": s["sid"] + (1000 if s["sid"] in self.fail else 0),
                              "id": t["id"], "src": t["src"], "out": LEX.get(t["src"], t["src"])})
        return LlmResponse(text=json.dumps({"items": items}, ensure_ascii=False),
                           completion=CompletionStatus.COMPLETE, finish_reason="stop")


def nz_with(fake, **cfg):
    nz = Normalizer(lang="en", backend="llm", backend_config={"provider": "local", "model": "Qwen2.5-72B-Instruct",
        "endpoint": _ENDPOINT, "context_window_tokens": 32768, "max_output_tokens": 8192,
        "cache": "none", "on_reject": "copy", "batch_sentences": 1, **cfg})
    nz._ensure_backend()._provider = fake
    return nz


@pytest.fixture
def files(tmp_path):
    src = tmp_path / "in.jsonl"
    src.write_text("".join(
        json.dumps({"sentence_idx": sid, "tokens": ["u", "r", f"w{i}", "."],
                    "meta": {"nhãn": i}}, ensure_ascii=False) + "\n"
        for i, sid in enumerate(SIDS)), encoding="utf-8")
    return dict(tmp=tmp_path, src=src, out=tmp_path / "out.jsonl")


def run(files, provider, checkpoint=None, resume=None, *, nz=None, report=None, **kw):
    options = dict(require_ids=True, batch_sentences=2, protect_tokens=True)
    options.update(kw)
    return normalize_tokens_file(
        nz or nz_with(provider), str(files["src"]), str(files["out"]),
        checkpoint=None if checkpoint is None else str(files["tmp"] / checkpoint),
        resume_checkpoint=None if resume is None else str(files["tmp"] / resume),
        report=report, **options)


def expected_rows():
    return [{"sentence_idx": sid, "tokens": ["you", "are", f"w{i}", "."], "meta": {"nhãn": i}}
            for i, sid in enumerate(SIDS)]


def failed_attempt(files, fail_index=5, name="c1.jsonl"):
    fake = Fake(fail={SIDS[fail_index]})
    with pytest.raises(Exception):
        run(files, fake, name)
    assert not files["out"].exists()
    return fake


def test_fresh_run_without_checkpoint_is_unchanged(files):
    fake = Fake()
    assert run(files, fake) == 7
    assert [json.loads(l) for l in files["out"].read_text().splitlines()] == expected_rows()
    assert not list(files["tmp"].glob("c*.jsonl"))


def test_resume_restores_committed_batches_without_inference(files):
    failed_attempt(files)                                  # records 0-3 committed
    assert len(read_checkpoint(str(files["tmp"] / "c1.jsonl"), {}, partial=True).records) == 4
    fake, rep = Fake(), FileReport(str(files["src"]), str(files["out"]))
    assert run(files, fake, "c2.jsonl", "c1.jsonl", report=rep) == 7
    assert fake.sids == SIDS[4:]                           # the failed record is retried, once
    rows = [json.loads(l) for l in files["out"].read_text().splitlines()]
    assert rows == expected_rows()                         # order, ids, metadata, slots
    assert rep.restored_records == 4
    assert rep.requests == {"provider": 3, "cache": 0, "no_response": 0}
    assert rep.checkpoint["committed_records"] == 7 and rep.checkpoint["resumed_from"].endswith("c1.jsonl")
    # Same bytes as an uninterrupted run.
    resumed = files["out"].read_bytes()
    files["out"].unlink()
    run(files, Fake())
    assert files["out"].read_bytes() == resumed


def test_uncommitted_valid_responses_come_back_from_the_cache(files):
    cache = str(files["tmp"] / "cache.sqlite")
    fake = Fake(fail={SIDS[5]})
    with pytest.raises(Exception):
        run(files, fake, "c1.jsonl", nz=nz_with(fake, cache="sqlite", cache_path=cache))
    fake, rep = Fake(), FileReport(str(files["src"]), str(files["out"]))
    run(files, fake, "c2.jsonl", "c1.jsonl", nz=nz_with(fake, cache="sqlite", cache_path=cache), report=rep)
    # Record 4 (same batch as the failure) was valid and cached, never committed.
    assert fake.sids == SIDS[5:]
    assert rep.requests == {"provider": 2, "cache": 1, "no_response": 0}


def test_checkpoint_is_appended_per_batch_not_rewritten(files, monkeypatch):
    writes = []
    original = CheckpointWriter._write
    monkeypatch.setattr(CheckpointWriter, "_write",
                        lambda self, lines: (writes.append(len(lines)), original(self, lines))[1])
    failed_attempt(files)
    writes.clear()
    run(files, Fake(), "c2.jsonl", "c1.jsonl")
    # header, copied prefix once (4 records + 2 commits), then batches of
    # records followed by their own commit line.
    assert writes == [1, 6, 2, 1, 1, 1]


def test_second_failure_keeps_a_usable_checkpoint(files):
    failed_attempt(files, fail_index=5)
    first = (files["tmp"] / "c1.jsonl").read_bytes()
    fake = Fake(fail={SIDS[6]})
    with pytest.raises(Exception):
        run(files, fake, "c2.jsonl", "c1.jsonl")
    assert fake.sids[:2] == SIDS[4:6] and not files["out"].exists()
    assert (files["tmp"] / "c1.jsonl").read_bytes() == first        # source never modified
    fake = Fake()
    run(files, fake, "c3.jsonl", "c2.jsonl")
    assert fake.sids == [SIDS[6]]
    assert [json.loads(l) for l in files["out"].read_text().splitlines()] == expected_rows()


def test_failed_resume_leaves_existing_output_untouched(files):
    failed_attempt(files)
    files["out"].write_text("previous output\n")
    with pytest.raises(Exception):
        run(files, Fake(fail={SIDS[6]}), "c2.jsonl", "c1.jsonl")
    assert files["out"].read_text() == "previous output\n"
    assert not list(files["tmp"].glob(".out.jsonl.*.tmp"))


def _lines(path):
    return path.read_bytes().split(b"\n")[:-1]


def _write_lines(path, lines, final_newline=True):
    path.write_bytes(b"\n".join(lines) + (b"\n" if final_newline else b""))


@pytest.mark.parametrize("damage", ["torn-record", "torn-commit", "garbage-tail", "no-final-newline"])
def test_uncommitted_or_torn_tail_is_ignored_and_redone(files, damage):
    run(files, Fake(), "c1.jsonl")                 # complete: 4 commits, 7 records
    files["out"].unlink()
    path = files["tmp"] / "c1.jsonl"
    lines = _lines(path)                           # header, then r r c r r c r r c r c
    if damage == "torn-record":                    # crash while writing the last batch
        _write_lines(path, lines[:-2] + [lines[-2][:15]], final_newline=False)
    elif damage == "torn-commit":
        _write_lines(path, lines[:-1] + [lines[-1][:20]], final_newline=False)
    elif damage == "garbage-tail":
        _write_lines(path, lines[:-2] + [b"\x00\x00{not json"])
    else:
        _write_lines(path, lines, final_newline=False)
    fake = Fake()
    run(files, fake, "c2.jsonl", "c1.jsonl")
    assert fake.sids == [SIDS[6]]                  # only the uncommitted last batch
    assert [json.loads(l) for l in files["out"].read_text().splitlines()] == expected_rows()


@pytest.mark.parametrize("damage", ["flip-token", "duplicate-record", "drop-commit", "damaged-middle",
                                    "reordered", "bad-digest"])
def test_damaged_committed_data_fails_before_any_inference(files, damage):
    run(files, Fake(), "c1.jsonl")
    files["out"].write_text("keep me\n")
    path = files["tmp"] / "c1.jsonl"
    lines = _lines(path)
    if damage == "flip-token":
        lines[1] = lines[1].replace(b'"you"', b'"yoU"')
    elif damage == "duplicate-record":
        lines.insert(2, lines[1])
    elif damage == "drop-commit":
        del lines[3]
    elif damage == "damaged-middle":
        lines[4] = lines[4][:10]
    elif damage == "reordered":
        lines[1], lines[2] = lines[2], lines[1]
    else:
        commit = json.loads(lines[3])
        commit["digest"] = "0" * 64
        lines[3] = json.dumps(commit).encode()
    _write_lines(path, lines)
    fake = Fake()
    with pytest.raises(CheckpointError, match="cannot be verified|does not match"):
        run(files, fake, "c2.jsonl", "c1.jsonl")
    assert fake.sids == [] and files["out"].read_text() == "keep me\n"


@pytest.mark.parametrize("change", ["input-text", "input-record-added", "strip_punct", "batch_sentences",
                                    "model", "allow_deletion", "output", "require_ids", "prompt",
                                    "endpoint"])
def test_incompatible_resume_is_refused_before_inference(files, change, monkeypatch):
    failed_attempt(files)
    fake = Fake()
    kw, nz = {}, None
    if change == "input-text":
        files["src"].write_text(files["src"].read_text().replace("w6", "w7"))
    elif change == "input-record-added":
        with files["src"].open("a") as f:
            f.write(json.dumps({"sentence_idx": 999, "tokens": ["u"]}) + "\n")
    elif change in ("strip_punct", "require_ids"):
        kw[change] = change == "strip_punct"
    elif change == "batch_sentences":
        kw["batch_sentences"] = 3
    elif change in ("model", "allow_deletion"):
        nz = nz_with(fake, **({"model": "other-model"} if change == "model" else {"allow_deletion": True}))
    elif change == "endpoint":                       # another server, same everything else
        nz = nz_with(fake, endpoint="http://localhost:9998/v1")
    elif change == "output":
        files["out"] = files["tmp"] / "elsewhere.jsonl"
    else:
        import mlnorm.backends.llm.prompts as prompts
        monkeypatch.setattr(prompts, "TOKEN_PROMPT_VERSION", "token-slots-prompt/99")
    with pytest.raises(CheckpointError, match="incompatible"):
        run(files, fake, "c2.jsonl", "c1.jsonl", nz=nz, **kw)
    assert fake.sids == [] and not (files["tmp"] / "c2.jsonl").exists()


def test_operational_settings_may_change(files):
    failed_attempt(files)
    fake = Fake()
    run(files, fake, "c2.jsonl", "c1.jsonl",
        nz=nz_with(fake, concurrency=2, timeout_s=30, max_retries=2, cache="sqlite",
                   cache_path=str(files["tmp"] / "other.sqlite")))
    assert fake.sids == SIDS[4:]


def test_checkpoint_paths_are_never_reused_or_shared(files):
    failed_attempt(files)
    with pytest.raises(CheckpointError, match="already exists"):
        run(files, Fake(), "c1.jsonl")
    path = files["tmp"] / "c1.jsonl"
    with path.open("rb") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)      # a writer still holds it
        fake = Fake()
        with pytest.raises(CheckpointError, match="another process"):
            run(files, fake, "c2.jsonl", "c1.jsonl")
    assert fake.sids == []


def test_trace_marks_restoration_without_fabricating_model_events(files, tmp_path):
    from mlnorm.llm_trace import TraceWriter, load_trace
    first = TraceWriter(str(tmp_path / "t1"))
    with pytest.raises(Exception):
        normalize_tokens_file(nz_with(Fake(fail={SIDS[5]}), provider="openai"), str(files["src"]),
                              str(files["out"]), require_ids=True, batch_sentences=2,
                              checkpoint=str(tmp_path / "c1.jsonl"), trace=first)
    first.finish("failed")
    second = TraceWriter(str(tmp_path / "t2"))
    normalize_tokens_file(nz_with(Fake(), provider="openai"), str(files["src"]), str(files["out"]),
                          require_ids=True, batch_sentences=2, checkpoint=str(tmp_path / "c2.jsonl"),
                          resume_checkpoint=str(tmp_path / "c1.jsonl"), trace=second)
    second.finish("completed")
    _, events = load_trace(str(tmp_path / "t2"))
    [restored] = [e for e in events if e["kind"] == "checkpoint"]
    assert restored["restored_records"] == 4 and restored["restored_sid_range"] == [SIDS[0], SIDS[3]]
    [source] = restored["source_sessions"]
    assert source["records"] == 4 and source["trace"][0]["dir"] == str(tmp_path / "t1")
    asked = {s["sid"] for e in events if e["kind"] == "request" for s in e["sentences"]}
    assert asked == set(SIDS[4:])
    written = [e["sid"] for e in events if e["kind"] == "written"]
    assert written == SIDS[4:]                    # restored records are not "written" events
    assert [e["records"] for e in events if e["kind"] == "checkpoint_commit"] == [6, 7]
    assert [e["status"] for e in events if e["kind"] == "publication"] == ["published"]


def test_cli_requires_single_file_and_new_checkpoint(files, tmp_path, capsys):
    from mlnorm.cli import main
    base = ["normalize-tokens", "--backend", "llm", "--input", str(files["src"]),
            "--output", str(files["out"])]
    for extra in (["--resume-checkpoint", str(tmp_path / "c.jsonl")],
                  ["--checkpoint", str(files["src"])]):
        with pytest.raises(SystemExit) as exc:
            main(base + extra)
        assert exc.value.code == 2
    assert not files["out"].exists()


# ---------------------------------------------------------------------------
# The LLM mode default moved from string to token. normalize-tokens always
# uses the token protocol, but the checkpoint identity records the configured
# mode: a checkpoint written under the old default (identical to an explicit
# "mode: string") does not resume from a config that leaves mode out.
# ---------------------------------------------------------------------------

def _llm_config(path, mode=None):
    cfg = {"provider": "openai", "model": "gpt-x", "endpoint": _ENDPOINT,
           "context_window_tokens": 32768, "max_output_tokens": 8192,
           "cache": "none", "on_reject": "copy", "batch_sentences": 1}
    if mode is not None:
        cfg["mode"] = mode
    path.write_text(json.dumps(cfg), encoding="utf-8")     # JSON is YAML
    return str(path)


def _sdk_importable(monkeypatch):
    """Let the CLI's preflight import the openai SDK, installed or not: an empty
    module, undone after the test. The provider is a fake; there is no client."""
    monkeypatch.setitem(sys.modules, "openai", ModuleType("openai"))


def _cli(argv):
    from mlnorm.cli import main
    try:
        main(argv)
    except SystemExit as exc:
        return exc.code
    return 0


@pytest.mark.parametrize("first_mode, resume_mode, resumes", [
    ("string", None, False),     # old default vs. the new one
    ("token", "token", True),    # control: only the mode differed above
], ids=["string-then-default", "token-then-token"])
def test_cli_resume_across_the_mode_default_change(files, monkeypatch, capsys,
                                                   first_mode, resume_mode, resumes):
    import mlnorm.backends.llm.backend as backend_module
    _sdk_importable(monkeypatch)
    fakes = [Fake(fail={SIDS[5]}), Fake(), Fake()]
    made = []
    monkeypatch.setattr(backend_module, "make_provider",
                        lambda *a, **k: made.append(fakes[len(made)]) or made[-1])
    base = ["normalize-tokens", "--lang", "en", "--backend", "llm",
            "--input", str(files["src"]), "--output", str(files["out"]),
            "--require-ids", "--protect-tokens", "--batch-sentences", "2"]
    c1, c2 = files["tmp"] / "c1.jsonl", files["tmp"] / "c2.jsonl"

    first = _llm_config(files["tmp"] / "first.yaml", first_mode)
    assert _cli(base + ["--backend-config", first, "--checkpoint", str(c1)]) == 1
    header = json.loads(c1.read_bytes().split(b"\n")[0])
    assert header["binding"]["identity"]["backend"]["config"]["mode"] == first_mode
    committed = len(read_checkpoint(str(c1), {}, partial=True).records)
    assert committed == 4

    files["out"].write_text("old run\n", encoding="utf-8")   # an earlier output
    second = _llm_config(files["tmp"] / "second.yaml", resume_mode)
    code = _cli(base + ["--backend-config", second, "--checkpoint", str(c2),
                        "--resume-checkpoint", str(c1)])
    if resumes:
        assert code == 0
        assert fakes[1].sids == SIDS[committed:]           # committed part restored
        rows = [json.loads(l) for l in files["out"].read_text().splitlines()]
        assert rows == expected_rows()
    else:
        assert code == 1
        assert "incompatible" in capsys.readouterr().err
        assert len(made) == 1 or fakes[1].sids == []        # nothing was asked
        assert files["out"].read_text(encoding="utf-8") == "old run\n"
        assert not c2.exists()
        # The upgrade path: name the mode the checkpoint recorded. The run
        # used the token protocol either way, so it resumes and completes.
        explicit = _llm_config(files["tmp"] / "explicit.yaml", first_mode)
        assert _cli(base + ["--backend-config", explicit, "--checkpoint", str(c2),
                            "--resume-checkpoint", str(c1)]) == 0
        assert made[-1].sids == SIDS[committed:]
        rows = [json.loads(l) for l in files["out"].read_text().splitlines()]
        assert rows == expected_rows()


def test_cli_inline_key_stays_out_of_records_and_out_of_the_binding(files, monkeypatch, capsys):
    """T14: the manifest's redaction is not part of what a resume compares.

    A rotated inline key resumes (credentials are operational); a changed
    model is refused before inference; neither key reaches a checkpoint or a
    manifest.
    """
    import mlnorm.backends.llm.backend as backend_module
    _sdk_importable(monkeypatch)
    made = []

    def factory(*a, **k):
        made.append(Fake(fail={SIDS[5]}) if not made else Fake())
        return made[-1]
    monkeypatch.setattr(backend_module, "make_provider", factory)
    keys = ["sk-test-FIRST-KEY-NOT-TO-BE-RECORDED", "sk-test-SECOND-KEY-NOT-TO-BE-RECORDED"]

    def config(name, key, model="gpt-x"):
        path = files["tmp"] / name
        cfg = {"provider": "openai", "model": model, "endpoint": _ENDPOINT, "api_key": key,
               "context_window_tokens": 32768, "max_output_tokens": 8192,
               "cache": "none", "on_reject": "copy", "batch_sentences": 1}
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return str(path)
    base = ["normalize-tokens", "--lang", "en", "--backend", "llm",
            "--input", str(files["src"]), "--output", str(files["out"]),
            "--require-ids", "--protect-tokens", "--batch-sentences", "2"]
    t = files["tmp"]

    assert _cli(base + ["--backend-config", config("a.yaml", keys[0]),
                        "--checkpoint", str(t / "c1.jsonl"), "--manifest", str(t / "m1.json")]) == 1
    assert len(read_checkpoint(str(t / "c1.jsonl"), {}, partial=True).records) == 4

    capsys.readouterr()
    assert _cli(base + ["--backend-config", config("b.yaml", keys[1], model="other-model"),
                        "--checkpoint", str(t / "c2.jsonl"),
                        "--resume-checkpoint", str(t / "c1.jsonl")]) == 1
    assert "incompatible" in capsys.readouterr().err
    assert all(not f.sids for f in made[1:]) and not (t / "c2.jsonl").exists()

    assert _cli(base + ["--backend-config", config("c.yaml", keys[1]),
                        "--checkpoint", str(t / "c3.jsonl"),
                        "--resume-checkpoint", str(t / "c1.jsonl"),
                        "--manifest", str(t / "m3.json")]) == 0
    assert made[-1].sids == SIDS[4:]
    assert [json.loads(l) for l in files["out"].read_text().splitlines()] == expected_rows()
    manifest = json.loads((t / "m3.json").read_text(encoding="utf-8"))
    assert manifest["totals"]["restored_records"] == 4
    assert manifest["command"]["resolved"]["backend_config"]["redacted"]["fields"] == ["api_key"]
    for name in ("c1.jsonl", "c3.jsonl", "m1.json", "m3.json"):
        text = (t / name).read_text(encoding="utf-8")
        assert not any(key in text for key in keys), name


@pytest.mark.parametrize("cfg, needs", [
    ({"provider": "openai", "model": "gpt-x"}, "context_window_tokens"),
    ({"model": "gpt-x", "context_window_tokens": 32768, "max_output_tokens": 8192},
     "provider"),
    ({"provider": "openai", "model": "gpt-x", "mode": "string"},   # forced to token
     "max_output_tokens"),
], ids=["no-limits", "no-provider", "string-config-no-limits"])
def test_cli_refuses_an_unusable_llm_config_before_reading_input(
        files, monkeypatch, capsys, cfg, needs):
    import mlnorm.backends.llm.backend as backend_module
    import mlnorm.runners as runners
    _sdk_importable(monkeypatch)
    monkeypatch.setattr(backend_module, "make_provider",
                        lambda *a, **k: pytest.fail("a provider client was built"))
    monkeypatch.setattr(runners, "normalize_tokens_file",
                        lambda *a, **k: pytest.fail("the input was read"))
    path = files["tmp"] / "llm.yaml"
    path.write_text(json.dumps({"endpoint": _ENDPOINT, "cache": "none",
                                "on_reject": "copy", **cfg}), encoding="utf-8")
    code = _cli(["normalize-tokens", "--lang", "en", "--backend", "llm",
                 "--backend-config", str(path), "--input", str(files["src"]),
                 "--output", str(files["out"])])
    err = capsys.readouterr().err
    assert code == 2
    assert needs in err and "Traceback" not in err
    assert not files["out"].exists()


# ---------------------------------------------------------------------------
# The one allowed version transition: checkpoints written before
# token-slots-src-recovery/1 have no "src_recovery" in their identity.
# ---------------------------------------------------------------------------

def _old_identity(monkeypatch, value=None):
    import mlnorm.checkpoint as ckpt
    real = ckpt.backend_identity

    def identity(nz, snapshot=None, **kw):
        ident = real(nz, snapshot, **kw)
        if value is None:
            del ident["versions"]["src_recovery"]
        else:
            ident["versions"]["src_recovery"] = value
        return ident
    monkeypatch.setattr(ckpt, "backend_identity", identity)
    return real


def test_old_checkpoint_resumes_under_the_recorded_src_recovery_transition(files, monkeypatch):
    import mlnorm.checkpoint as ckpt
    real = _old_identity(monkeypatch)
    failed_attempt(files)                                         # old-format c1: 4 records
    monkeypatch.setattr(ckpt, "backend_identity", real)
    old = (files["tmp"] / "c1.jsonl").read_bytes()
    assert "src_recovery" not in json.loads(old.split(b"\n")[0])["binding"]["identity"]["versions"]
    fake = Fake(fail={SIDS[6]})
    rep = FileReport(str(files["src"]), str(files["out"]))
    with pytest.raises(Exception):
        run(files, fake, "c2.jsonl", "c1.jsonl", report=rep)          # fails again at record 6
    assert fake.sids[:2] == SIDS[4:6]                                 # committed prefix not asked
    [transition] = rep.checkpoint["version_transitions"]
    assert transition == {"field": "src_recovery", "from": None, "to": "token-slots-src-recovery/1",
                          "records_before": 4, "source": str(files["tmp"] / "c1.jsonl")}
    assert (files["tmp"] / "c1.jsonl").read_bytes() == old                # the old checkpoint is untouched
    header = json.loads((files["tmp"] / "c2.jsonl").read_bytes().split(b"\n")[0])
    assert header["binding"]["identity"]["versions"]["src_recovery"] == "token-slots-src-recovery/1"
    fake, rep = Fake(), FileReport(str(files["src"]), str(files["out"]))
    run(files, fake, "c3.jsonl", "c2.jsonl", report=rep)            # exact match now; history kept
    assert fake.sids == [SIDS[6]]
    assert rep.checkpoint["version_transitions"] == [transition]
    assert [json.loads(l) for l in files["out"].read_text().splitlines()] == expected_rows()


@pytest.mark.parametrize("change", ["other-src-recovery", "prompt", "model"])
def test_the_transition_relaxes_nothing_else(files, monkeypatch, change):
    import mlnorm.checkpoint as ckpt
    real = _old_identity(monkeypatch, "token-slots-src-recovery/0" if change == "other-src-recovery" else None)
    failed_attempt(files)
    monkeypatch.setattr(ckpt, "backend_identity", real)
    fake, nz = Fake(), None
    if change == "prompt":
        import mlnorm.backends.llm.prompts as prompts
        monkeypatch.setattr(prompts, "TOKEN_PROMPT_VERSION", "token-slots-prompt/5")
    elif change == "model":
        nz = nz_with(fake, model="other-model")
    with pytest.raises(CheckpointError, match="incompatible"):
        run(files, fake, "c2.jsonl", "c1.jsonl", nz=nz)
    assert fake.sids == []


def _identity_without(monkeypatch, *fields, **values):
    import mlnorm.checkpoint as ckpt
    real = ckpt.backend_identity

    def identity(nz, snapshot=None, **kw):
        ident = real(nz, snapshot, **kw)
        for f in fields:
            del ident["versions"][f]
        ident["versions"].update(values)
        return ident
    monkeypatch.setattr(ckpt, "backend_identity", identity)
    return real


def test_checkpoint_from_before_src_b64_recovery_resumes_with_the_transition(files, monkeypatch):
    import mlnorm.checkpoint as ckpt
    real = _identity_without(monkeypatch, "src_b64_recovery")      # src_recovery/1 present
    failed_attempt(files)
    monkeypatch.setattr(ckpt, "backend_identity", real)
    fake, rep = Fake(), FileReport(str(files["src"]), str(files["out"]))
    run(files, fake, "c2.jsonl", "c1.jsonl", report=rep)
    assert fake.sids == SIDS[4:]
    assert [(t["field"], t["from"], t["to"], t["records_before"]) for t in rep.checkpoint["version_transitions"]] \
        == [("src_b64_recovery", None, "token-slots-src-b64-recovery/1", 4)]


@pytest.mark.parametrize("values", [{"src_recovery": "token-slots-src-recovery/0"},
                                    {"prompt": "token-slots-prompt/3"}])
def test_src_b64_transition_relaxes_nothing_else(files, monkeypatch, values):
    import mlnorm.checkpoint as ckpt
    real = _identity_without(monkeypatch, "src_b64_recovery", **values)
    failed_attempt(files)
    monkeypatch.setattr(ckpt, "backend_identity", real)
    fake = Fake()
    with pytest.raises(CheckpointError, match="incompatible"):
        run(files, fake, "c2.jsonl", "c1.jsonl")
    assert fake.sids == []


def test_checkpoint_from_before_the_recovery_schedule_resumes_with_the_transition(files, monkeypatch):
    import mlnorm.checkpoint as ckpt
    real = _identity_without(monkeypatch, "recovery_schedule")
    failed_attempt(files)
    monkeypatch.setattr(ckpt, "backend_identity", real)
    fake, rep = Fake(), FileReport(str(files["src"]), str(files["out"]))
    run(files, fake, "c2.jsonl", "c1.jsonl", report=rep)
    assert fake.sids == SIDS[4:]
    assert [(t["field"], t["from"], t["to"], t["records_before"]) for t in rep.checkpoint["version_transitions"]] \
        == [("recovery_schedule", None, "token-slots-recovery-schedule/1", 4)]


def test_checkpoint_from_before_blank_out_recovery_resumes_with_the_transition(files, monkeypatch):
    # A checkpoint written by a wheel without the blank-out note (e.g. 33fcdaa)
    # continues under it as one explicit, recorded transition.
    import mlnorm.checkpoint as ckpt
    real = _identity_without(monkeypatch, "blank_out_recovery")
    failed_attempt(files)
    monkeypatch.setattr(ckpt, "backend_identity", real)
    fake, rep = Fake(), FileReport(str(files["src"]), str(files["out"]))
    run(files, fake, "c2.jsonl", "c1.jsonl", report=rep)
    assert fake.sids == SIDS[4:]
    assert [(t["field"], t["from"], t["to"], t["records_before"]) for t in rep.checkpoint["version_transitions"]] \
        == [("blank_out_recovery", None, "token-slots-blank-out-recovery/1", 4)]


@pytest.mark.parametrize("values", [{"blank_out_recovery": "token-slots-blank-out-recovery/0"},
                                    {"prompt": "token-slots-prompt/3"}])
def test_blank_out_transition_relaxes_nothing_else(files, monkeypatch, values):
    import mlnorm.checkpoint as ckpt
    fields = () if "blank_out_recovery" in values else ("blank_out_recovery",)
    real = _identity_without(monkeypatch, *fields, **values)
    failed_attempt(files)
    monkeypatch.setattr(ckpt, "backend_identity", real)
    fake = Fake()
    with pytest.raises(CheckpointError, match="incompatible"):
        run(files, fake, "c2.jsonl", "c1.jsonl")
    assert fake.sids == []


# ---------------------------------------------------------------------------
# A NUL character (U+0000) is not valid output: it is never committed, and a
# checkpoint that already holds one (written before this guard) is never
# reused. A fake backend stands in for any backend, so no LLM parser runs.
# ---------------------------------------------------------------------------

from mlnorm.backend import Backend, BackendCapabilities, Candidate, TokenPrediction  # noqa: E402
from mlnorm.output_validity import InvalidOutputTokenError, check_output_tokens, nul_slot  # noqa: E402

NUL_SID = SIDS[3]                       # second batch (records 2-3), slot 2


class StubBackend(Backend):
    """Answers u -> you, r -> are; *special* maps a token to another answer."""

    name = "stub"
    capabilities = BackendCapabilities(
        granularity="token", provides_scores=False, provides_candidates=False,
        uses_sentence_context=False, requires_network=False, deterministic=True)

    def __init__(self, special=None):
        self.special = special or {}
        self.seen: list[str] = []

    def predict(self, sentences, lang, options, context=None):
        out = []
        for sentence in sentences:
            self.seen.append(sentence[2].text)
            out.append([TokenPrediction(i, [Candidate(self.special.get(t.text, LEX.get(t.text, t.text)),
                                                      1.0, "stub")], "stub")
                        for i, t in enumerate(sentence)])
        return out


def stub_nz(special=None):
    nz = Normalizer(lang="en", backend="mfr")
    nz._backend = StubBackend(special)
    return nz


def test_helper_tells_a_nul_from_the_text_backslash_u0000():
    assert nul_slot(["a", "b\x00", "\x00"]) == 1
    assert nul_slot(["", "a\\u0000b", "\\x00", "0", "\u0001\t"]) is None     # text, deletion, other controls
    check_output_tokens(["", "a\\u0000b"], path="f", sentence_idx=1)
    with pytest.raises(InvalidOutputTokenError, match=r"out\.jsonl: sentence_idx=42: slot 1 holds a NUL "
                                                      r"character \(U\+0000\)"):
        check_output_tokens(["ok", "x\x00"], path="out.jsonl", sentence_idx=42)


@pytest.mark.parametrize("checkpointed", [False, True])
def test_backend_output_with_a_nul_is_blocked_before_commit_and_publication(files, checkpointed):
    files["out"].write_text("previous output\n")
    nz = stub_nz({"w3": "w3\x00"})
    with pytest.raises(InvalidOutputTokenError) as exc:
        run(files, None, "c1.jsonl" if checkpointed else None, nz=nz)
    message = str(exc.value)
    assert message.startswith(f"{files['src']}: sentence_idx={NUL_SID}: slot 2 holds a NUL character (U+0000)")
    assert files["out"].read_text() == "previous output\n"                  # nothing published
    assert not list(files["tmp"].glob(".out.jsonl.*.tmp"))
    if not checkpointed:
        assert not (files["tmp"] / "c1.jsonl").exists()
        return
    # The whole batch holding the NUL is uncommitted (also its valid record);
    # the first batch stays committed and no line of the file holds a NUL.
    raw = (files["tmp"] / "c1.jsonl").read_bytes()
    assert b"\\u0000" not in raw and b"\x00" not in raw
    committed = read_checkpoint(str(files["tmp"] / "c1.jsonl"), {}, partial=True)
    assert [r["sid"] for r in committed.records] == SIDS[:2] and committed.ignored_tail_lines == 0
    # A valid checkpoint still resumes: the prefix is restored, the rest runs.
    files["out"].unlink()
    fixed = stub_nz()
    rep = FileReport(str(files["src"]), str(files["out"]))
    assert run(files, None, "c2.jsonl", "c1.jsonl", nz=fixed, report=rep) == 7
    assert fixed._backend.seen == [f"w{i}" for i in range(2, 7)] and rep.restored_records == 2
    assert [json.loads(l) for l in files["out"].read_text().splitlines()] == expected_rows()


def test_checkpoint_writer_itself_never_commits_a_nul(tmp_path):
    # The writer's own guard, for any caller that does not go through the runner.
    path = tmp_path / "c.jsonl"
    writer = CheckpointWriter(str(path), {"output": "/data/out.jsonl"})
    writer.commit([(0, 5, "h0", ["a", ""])])
    with pytest.raises(InvalidOutputTokenError, match=r"/data/out\.jsonl: sentence_idx=9: slot 1 holds a NUL"):
        writer.commit([(1, 7, "h1", ["ok"]), (2, 9, "h2", ["ok", "b\x00"])])
    writer.commit([(1, 7, "h1", ["a\\u0000"])])                              # the text, not a NUL
    writer.close()
    prefix = read_checkpoint(str(path), {}, partial=True)
    assert [(r["n"], r["sid"]) for r in prefix.records] == [(0, 5), (1, 7)] and len(prefix.commits) == 2
    assert b"\x00" not in path.read_bytes() and b'"b\\u0000"' not in path.read_bytes()


def _old_checkpoint_with_nul(files, monkeypatch, special):
    """A validly committed checkpoint as code before the guard wrote it; fails at record 5."""
    import mlnorm.checkpoint as ckpt
    import mlnorm.output_validity as validity
    with monkeypatch.context() as old_code:
        old_code.setattr(ckpt, "check_output_tokens", lambda *a, **k: None)
        old_code.setattr(validity, "check_output_tokens", lambda *a, **k: None)   # the runner's guard
        nz = stub_nz(special)
        real = nz._backend.predict

        def fails_late(sentences, lang, options, context=None):
            if any(s[2].text == "w5" for s in sentences):
                raise RuntimeError("stops after two committed batches")
            return real(sentences, lang, options, context)
        nz._backend.predict = fails_late
        with pytest.raises(RuntimeError):
            run(files, None, "c1.jsonl", nz=nz)
    assert not files["out"].exists()
    return files["tmp"] / "c1.jsonl"


def test_checkpoint_with_a_committed_nul_is_refused_because_of_the_nul(files, monkeypatch):
    import mlnorm.checkpoint as ckpt
    path = _old_checkpoint_with_nul(files, monkeypatch, {"w3": "w3\x00"})
    before = path.read_bytes()
    assert b'"w3\\u0000"' in before
    # Its commits and digests are valid: with the token check alone switched
    # off it reads as four committed records.
    with monkeypatch.context() as unchecked:
        unchecked.setattr(ckpt, "nul_slot", lambda tokens: None)
        prefix = read_checkpoint(str(path), {}, partial=True)
        assert len(prefix.records) == 4 and len(prefix.commits) == 2 and prefix.ignored_tail_lines == 0
    fixed = stub_nz()
    with pytest.raises(CheckpointError) as exc:
        run(files, None, "c2.jsonl", "c1.jsonl", nz=fixed)
    message = str(exc.value)
    assert f"committed record 3 (sentence_idx {NUL_SID}) slot 2 holds a NUL character (U+0000)" in message
    assert "cannot be verified" not in message and "incompatible" not in message
    assert fixed._backend.seen == []                                        # nothing inferred
    assert not files["out"].exists() and not (files["tmp"] / "c2.jsonl").exists()
    assert path.read_bytes() == before                                      # not repaired, not truncated


def test_checkpoint_with_the_text_backslash_u0000_resumes_normally(files, monkeypatch):
    literal = "w3\\u0000"                                # seven characters, no NUL
    path = _old_checkpoint_with_nul(files, monkeypatch, {"w3": literal})
    assert b'"w3\\\\u0000"' in path.read_bytes()
    fixed = stub_nz({"w3": literal})
    assert run(files, None, "c2.jsonl", "c1.jsonl", nz=fixed) == 7
    assert fixed._backend.seen == ["w4", "w5", "w6"]
    rows = [json.loads(l) for l in files["out"].read_text().splitlines()]
    assert rows[3]["tokens"][2] == literal and "\x00" not in files["out"].read_text()


def test_deletion_and_expansion_still_commit(files):
    nz = stub_nz({"w1": "", "w2": "two words", "w4": "çá"})
    assert run(files, None, "c1.jsonl", nz=nz) == 7
    rows = [json.loads(l) for l in files["out"].read_text().splitlines()]
    assert [r["tokens"][2] for r in rows[:5]] == ["w0", "", "two words", "w3", "çá"]
    assert [r["sentence_idx"] for r in rows] == SIDS and all(len(r["tokens"]) == 4 for r in rows)


# ---------------------------------------------------------------------------
# Credentials stay out of checkpoints: a cascade stage's key, an endpoint
# ---------------------------------------------------------------------------

_KEYS = ["sk-test-FIRST-STAGE-KEY-NOT-TO-BE-RECORDED",
         "sk-test-SECOND-STAGE-KEY-NOT-TO-BE-RECORDED"]


def _cascade_cli(files, monkeypatch):
    """normalize-tokens with a cascade whose LLM stage has an inline key."""
    pytest.importorskip("yaml", reason="needs PyYAML: pip install 'mlnorm-kit[yaml]'")
    import mlnorm.backends.llm.backend as backend_module
    _sdk_importable(monkeypatch)
    made = []

    def factory(*a, **k):
        made.append(Fake(fail={SIDS[5]}) if not made else Fake())
        return made[-1]
    monkeypatch.setattr(backend_module, "make_provider", factory)

    def config(name, key, model="gpt-x", endpoint=_ENDPOINT):
        path = files["tmp"] / name
        stage = {"name": "llm", "provider": "openai", "model": model, "endpoint": endpoint,
                 "api_key": key, "context_window_tokens": 32768, "max_output_tokens": 8192,
                 "cache": "none", "batch_sentences": 1}
        path.write_text(json.dumps({"stages": [stage]}), encoding="utf-8")
        return str(path)

    def run_cli(cfg, checkpoint, resume=None, manifest=None):
        argv = ["normalize-tokens", "--lang", "en", "--backend", "cascade",
                "--backend-config", cfg, "--input", str(files["src"]),
                "--output", str(files["out"]), "--require-ids", "--protect-tokens",
                "--batch-sentences", "2", "--checkpoint", str(files["tmp"] / checkpoint)]
        if resume:
            argv += ["--resume-checkpoint", str(files["tmp"] / resume)]
        if manifest:
            argv += ["--manifest", str(files["tmp"] / manifest)]
        return _cli(argv)
    return made, config, run_cli


def test_cli_cascade_stage_key_stays_out_and_resume_follows_the_config(
        files, monkeypatch, capsys):
    """
    The stage's inline key is not recorded; a resume with another key restores
    the committed prefix, while another model or endpoint in the stage is
    refused before inference.
    """
    made, config, run_cli = _cascade_cli(files, monkeypatch)
    t = files["tmp"]
    assert run_cli(config("a.json", _KEYS[0]), "c1.jsonl", manifest="m1.json") == 1
    assert len(read_checkpoint(str(t / "c1.jsonl"), {}, partial=True).records) == 4

    for name, change in [("b.json", {"model": "other-model"}),
                         ("e.json", {"endpoint": "http://localhost:9998/v1"})]:
        capsys.readouterr()
        assert run_cli(config(name, _KEYS[1], **change), "c2.jsonl", "c1.jsonl") == 1
        err = capsys.readouterr().err
        assert "incompatible" in err and "stages" in err, name
        assert not (t / "c2.jsonl").exists()
    assert all(not f.sids for f in made[1:])

    assert run_cli(config("c.json", _KEYS[1]), "c3.jsonl", "c1.jsonl", manifest="m3.json") == 0
    assert made[-1].sids == SIDS[4:]
    assert [json.loads(l) for l in files["out"].read_text().splitlines()] == expected_rows()
    assert json.loads((t / "m3.json").read_text())["totals"]["restored_records"] == 4
    for name in ("c1.jsonl", "c3.jsonl", "m1.json", "m3.json"):
        text = (t / name).read_text(encoding="utf-8")
        assert not any(key in text for key in _KEYS), name


def test_a_checkpoint_that_recorded_a_stage_key_is_refused_with_guidance(
        files, monkeypatch, capsys):
    """As earlier versions wrote it: the stage's api_key inside the binding."""
    made, config, run_cli = _cascade_cli(files, monkeypatch)
    t = files["tmp"]
    cfg = config("a.json", _KEYS[0])
    assert run_cli(cfg, "c1.jsonl") == 1
    lines = (t / "c1.jsonl").read_bytes().split(b"\n")
    header = json.loads(lines[0])
    stage = header["binding"]["identity"]["backend"]["config"]["stages"][0]
    assert "api_key" not in stage
    stage["api_key"] = _KEYS[0]
    old = t / "old.jsonl"
    old.write_bytes(b"\n".join([json.dumps(header).encode()] + lines[1:]))
    before = old.read_bytes()
    capsys.readouterr()
    assert run_cli(cfg, "c2.jsonl", "old.jsonl") == 1
    err = capsys.readouterr().err
    assert "recorded a credential" in err and "Start a fresh run" in err
    assert _KEYS[0] not in err
    assert old.read_bytes() == before and not (t / "c2.jsonl").exists()
    assert all(not f.sids for f in made[1:])


def test_a_checkpoint_that_recorded_an_endpoint_with_credentials_is_refused(files):
    """An endpoint carrying a key can no longer be configured; its checkpoint is not resumed."""
    from mlnorm.checkpoint import CheckpointError as Refused
    failed_attempt(files)
    lines = (files["tmp"] / "c1.jsonl").read_bytes().split(b"\n")
    header = json.loads(lines[0])
    assert header["binding"]["identity"]["config"]["endpoint"] == _ENDPOINT
    header["binding"]["identity"]["config"]["endpoint"] = (
        f"http://user:{_KEYS[0]}@localhost:9999/v1")
    (files["tmp"] / "old.jsonl").write_bytes(b"\n".join([json.dumps(header).encode()] + lines[1:]))
    fake = Fake()
    with pytest.raises(Refused, match="recorded a credential") as exc:
        run(files, fake, "c2.jsonl", "old.jsonl")
    assert _KEYS[0] not in str(exc.value) and fake.sids == []


def test_a_clean_configuration_keeps_its_identity():
    """Only credentials are removed: a clean config's recorded identity is unchanged,
    so checkpoints written before this change still resume."""
    from mlnorm.checkpoint import backend_identity
    stages = [{"name": "mfr", "min_confidence": 0.95},
              {"name": "llm", "provider": "openai", "model": "gpt-x", "endpoint": _ENDPOINT,
               "api_key_file": "/keys/openai", "context_window_tokens": 32768,
               "max_output_tokens": 8192, "cache": "none", "batch_sentences": 1}]
    nz = Normalizer(lang="en", backend="cascade", backend_config={"stages": stages})
    content = {"stages": stages, "cache": "none"}
    identity = backend_identity(nz, {"content": content})
    assert identity["config"] == {"stages": stages}          # top-level cache dropped, as before
    keyed = json.loads(json.dumps(content))
    keyed["stages"][1]["api_key"] = _KEYS[0]
    assert backend_identity(nz, {"content": keyed})["config"] == {"stages": stages}


def _caller_identity(key=None, endpoint=_ENDPOINT):
    """An identity a caller builds itself and passes as checkpoint_identity."""
    stage = {"name": "llm", "model": "gpt-x", "endpoint": endpoint}
    if key is not None:
        stage["api_key"] = key
    return {"backend": {"backend": "cascade", "config": {"stages": [stage]}}}


def test_a_caller_identity_goes_through_the_same_filter(files):
    """checkpoint_identity bypasses backend_identity(); the key still stays out."""
    fake = Fake(fail={SIDS[5]})
    with pytest.raises(Exception):
        run(files, fake, "c1.jsonl", checkpoint_identity=_caller_identity(_KEYS[0]))
    assert _KEYS[0] not in (files["tmp"] / "c1.jsonl").read_text(encoding="utf-8")
    fake = Fake()                                    # another key: still compatible
    run(files, fake, "c2.jsonl", "c1.jsonl", checkpoint_identity=_caller_identity(_KEYS[1]))
    assert fake.sids == SIDS[4:]
    assert _KEYS[1] not in (files["tmp"] / "c2.jsonl").read_text(encoding="utf-8")
    with pytest.raises(CheckpointError, match="incompatible"):   # another model: not
        other = _caller_identity()
        other["backend"]["config"]["stages"][0]["model"] = "other-model"
        run(files, Fake(), "c3.jsonl", "c1.jsonl", checkpoint_identity=other)


@pytest.mark.parametrize("resume", [False, True], ids=["new-checkpoint", "resume"])
def test_a_caller_identity_with_an_endpoint_carrying_credentials_is_refused(files, resume):
    endpoint = f"http://user:{_KEYS[0]}@localhost:9999/v1"
    if resume:
        failed_attempt(files)                        # a clean checkpoint to resume
    fake = Fake()
    with pytest.raises(CheckpointError, match="carries credentials") as exc:
        run(files, fake, "c2.jsonl", "c1.jsonl" if resume else None,
            checkpoint_identity=_caller_identity(endpoint=endpoint))
    assert _KEYS[0] not in str(exc.value) and "localhost:9999" not in str(exc.value)
    assert fake.sids == [] and not (files["tmp"] / "c2.jsonl").exists()


def _tuple_identity(key=None, endpoint=_ENDPOINT):
    """A caller identity whose cascade stage uses the ``("llm", {...})`` form."""
    cfg = {"model": "gpt-x", "endpoint": endpoint}
    if key is not None:
        cfg["api_key"] = key
    return {"backend": {"backend": "cascade", "config": {"stages": [("llm", cfg)]}}}


def test_a_tuple_stage_key_stays_out_when_creating_and_resuming(files):
    """A tuple becomes a JSON array when written: it is filtered in that form."""
    fake = Fake(fail={SIDS[5]})
    with pytest.raises(Exception):
        run(files, fake, "c1.jsonl", checkpoint_identity=_tuple_identity(_KEYS[0]))
    assert _KEYS[0] not in (files["tmp"] / "c1.jsonl").read_text(encoding="utf-8")
    fake = Fake()
    run(files, fake, "c2.jsonl", "c1.jsonl", checkpoint_identity=_tuple_identity(_KEYS[1]))
    assert fake.sids == SIDS[4:]
    assert _KEYS[1] not in (files["tmp"] / "c2.jsonl").read_text(encoding="utf-8")


@pytest.mark.parametrize("resume", [False, True], ids=["new-checkpoint", "resume"])
def test_a_tuple_stage_endpoint_carrying_credentials_is_refused(files, resume):
    endpoint = f"//user:{_KEYS[0]}@localhost:9999/v1"
    if resume:
        failed_attempt(files)
    fake = Fake()
    with pytest.raises(CheckpointError, match="carries credentials") as exc:
        run(files, fake, "c2.jsonl", "c1.jsonl" if resume else None,
            checkpoint_identity=_tuple_identity(endpoint=endpoint))
    assert _KEYS[0] not in str(exc.value)
    assert fake.sids == [] and not (files["tmp"] / "c2.jsonl").exists()


def test_backend_identity_filters_a_tuple_stage():
    from mlnorm.checkpoint import backend_identity
    stage = {"provider": "openai", "model": "gpt-x", "endpoint": _ENDPOINT,
             "context_window_tokens": 32768, "max_output_tokens": 8192, "cache": "none"}
    nz = Normalizer(lang="en", backend="cascade", backend_config={"stages": [("llm", stage)]})
    keyed = {"stages": [("llm", {**stage, "api_key": _KEYS[0]})]}
    assert backend_identity(nz, {"content": keyed})["config"] == {"stages": [["llm", stage]]}


# ---------------------------------------------------------------------------
# Python API resume: the run's configuration is recorded and compared
# ---------------------------------------------------------------------------
# A run started from the API has no configuration file to record. For MFR,
# UFAL and cascade its binding held ``config: null`` and resumed whatever the
# backend now was. It now records the Normalizer options, each dictionary by
# the SHA-256 of its content, and a cascade's stages in order with their
# thresholds and own settings.

class _Interrupted(RuntimeError):
    pass


def _normdict(path, mapping):
    from mlnorm.dictionary import DictEntry, NormDict
    nd = NormDict("en")
    for raw, norm in mapping.items():
        nd.entries[raw] = DictEntry(norm, 9, 10, tier=2)
    nd.save(str(path))
    return path


def _sha256(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def dicts(tmp_path):
    out = {}
    for name, mapping in (("a", LEX), ("b", {"u": "U", "w5": "W5"})):
        (tmp_path / name).mkdir()
        out[name] = _normdict(tmp_path / name / "en.normdict.json", mapping)
    return out


@pytest.fixture
def mfr_calls(monkeypatch):
    """MFR as it is, but it records the sentences it sees and fails on those in *fail*."""
    from types import SimpleNamespace
    from mlnorm.backends.mfr import MfrBackend

    real = MfrBackend.predict
    state = SimpleNamespace(fail=set(), seen=[])

    def predict(self, sentences, lang, options, context=None):
        for s in sentences:
            if s[2].text in state.fail:
                raise _Interrupted(s[2].text)
        state.seen.extend(s[2].text for s in sentences)
        return real(self, sentences, lang, options, context)

    monkeypatch.setattr(MfrBackend, "predict", predict)
    return state


def mfr_nz(path, **cfg):
    return Normalizer(lang="en", backend="mfr",
                      backend_config={"normdict_dir": str(Path(path).parent), **cfg})


def cascade_nz(dicts, *, threshold=0.5, order=("a", "b"), first=None, **nz_options):
    return Normalizer(lang="en", backend="cascade", **nz_options, backend_config={"stages": [
        ("mfr", {"normdict_dir": str(dicts[order[0]].parent), "min_confidence": threshold,
                 **(first or {})}),
        {"name": "mfr", "normdict_dir": str(dicts[order[1]].parent)}]})


def _header(files, name):
    return json.loads((files["tmp"] / name).read_text(encoding="utf-8").splitlines()[0])


def _interrupted(files, mfr_calls, nz, name="c1.jsonl"):
    mfr_calls.fail = {"w5"}
    with pytest.raises(_Interrupted):
        run(files, None, name, nz=nz)
    assert not files["out"].exists()
    mfr_calls.fail, mfr_calls.seen = set(), []


def test_api_mfr_binding_records_the_dictionary_by_its_content(files, dicts):
    run(files, None, "c1.jsonl", nz=mfr_nz(dicts["a"], empty_target_policy="copy"))
    config = _header(files, "c1.jsonl")["binding"]["identity"]["config"]
    assert config["backend"]["dictionaries"] == {
        "en": {"kind": "normdict", "sha256": _sha256(dicts["a"])}}
    assert config["backend"]["options"]["empty_target_policy"] == "copy"
    assert config["normalizer"]["bias"] is None and config["normalizer"]["merge_repair"] is False


@pytest.mark.parametrize("change, refused", [
    ("nothing", None),
    ("same-bytes-rewritten", None),
    ("content-at-the-same-path", "identity.config.backend.dictionaries.en.sha256"),
    ("option", "identity.config.backend.options.empty_target_policy"),
    ("normalizer-option", "identity.config.normalizer.merge_repair"),
], ids=["nothing", "same-bytes-rewritten", "content-at-the-same-path", "option",
        "normalizer-option"])
def test_api_mfr_resume_follows_the_dictionary_content(files, dicts, mfr_calls, change, refused):
    _interrupted(files, mfr_calls, mfr_nz(dicts["a"]))
    nz = mfr_nz(dicts["a"])
    if change == "same-bytes-rewritten":
        dicts["a"].write_bytes(dicts["a"].read_bytes())
    elif change == "content-at-the-same-path":
        _normdict(dicts["a"], {"u": "U"})
    elif change == "option":
        nz = mfr_nz(dicts["a"], empty_target_policy="copy")
    elif change == "normalizer-option":
        nz = Normalizer(lang="en", backend="mfr", merge_repair=True,
                        backend_config={"normdict_dir": str(dicts["a"].parent)})
    if refused is None:
        run(files, None, "c2.jsonl", "c1.jsonl", nz=nz)
        assert mfr_calls.seen == ["w4", "w5", "w6"]          # the first two batches restored
        restored = files["out"].read_text(encoding="utf-8")
        files["out"].unlink()
        run(files, None, nz=mfr_nz(dicts["a"]))
        assert restored == files["out"].read_text(encoding="utf-8")
    else:
        with pytest.raises(CheckpointError, match="incompatible") as exc:
            run(files, None, "c2.jsonl", "c1.jsonl", nz=nz)
        assert refused in str(exc.value)
        assert mfr_calls.seen == [] and not (files["tmp"] / "c2.jsonl").exists()
        assert not files["out"].exists()


def test_a_dictionary_replaced_after_the_binding_is_not_loaded(dicts):
    from mlnorm.backends.mfr import ArtifactChangedError, MfrBackend
    backend = MfrBackend(normdict_dir=str(dicts["a"].parent))
    recorded = backend.configuration_identity("en")["dictionaries"]["en"]["sha256"]
    _normdict(dicts["a"], {"u": "U"})
    with pytest.raises(ArtifactChangedError, match="changed after this run recorded it"):
        backend.load("en")
    assert backend.loaded_languages() == []
    # Adopting the new file is explicit; a binding made afterwards names it.
    backend.reload("en")
    assert backend.describe_source("en")["sha256"] == _sha256(dicts["a"]) != recorded
    assert backend.configuration_identity("en")["dictionaries"]["en"]["sha256"] == _sha256(dicts["a"])


def test_the_binding_names_the_loaded_dictionary_not_the_file_now_on_disk(dicts):
    from mlnorm.backends.mfr import MfrBackend
    backend = MfrBackend(normdict_dir=str(dicts["a"].parent))
    backend.load("en")
    loaded = _sha256(dicts["a"])
    _normdict(dicts["a"], {"u": "U"})
    assert backend.configuration_identity("en")["dictionaries"]["en"]["sha256"] == loaded


@pytest.mark.parametrize("kind", ["normdict", "table"])
def test_the_recorded_digest_is_that_of_the_content_loaded(tmp_path, monkeypatch, kind):
    """
    The file is swapped for other content and back while it is being loaded
    (each open sees the next version: A, then B, then A again). Whichever
    content was loaded, the digest recorded is the digest of that content.
    """
    import builtins, io, os
    from mlnorm.backends.mfr import MfrBackend
    from mlnorm.backends.mfr_table import save_mfr_table

    path = tmp_path / ("en.normdict.json" if kind == "normdict" else "mfr_en.json")

    def content(mapping):
        if kind == "normdict":
            _normdict(path, mapping)
        else:
            save_mfr_table({k: (v, 9, 10) for k, v in mapping.items()}, str(path))
        return path.read_bytes()

    a, b = content({"u": "you"}), content({"u": "U"})
    path.write_bytes(a)
    served = [a, b, a]
    real_open = builtins.open

    def swapping_open(file, mode="r", *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and os.fspath(file) == str(path) and "r" in mode:
            data = served.pop(0) if len(served) > 1 else served[0]
            return (io.BytesIO(data) if "b" in mode
                    else io.StringIO(data.decode(kwargs.get("encoding") or "utf-8")))
        return real_open(file, mode, *args, **kwargs)

    backend = MfrBackend(table_dir=str(tmp_path))
    monkeypatch.setattr(builtins, "open", swapping_open)
    backend.load("en")
    monkeypatch.undo()
    digest = backend.describe_source("en")["sha256"]
    by_digest = {_sha256_bytes(a): "you", _sha256_bytes(b): "U"}
    assert by_digest[digest] == backend._tables["en"]["u"][0]


def _sha256_bytes(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def test_the_manifest_checksum_is_that_of_the_loaded_dictionary(dicts):
    """The file is replaced after it was loaded: the manifest keeps one checksum, of what ran."""
    from mlnorm.cli.commands.normalize_tokens import _collect_artifact_info
    nz = mfr_nz(dicts["a"])
    nz._ensure_backend().load("en")
    loaded = _sha256(dicts["a"])
    _normdict(dicts["a"], {"u": "U"})
    artifact = _collect_artifact_info(nz, "en")["artifact"]
    assert artifact["sha256"] == loaded
    assert artifact["checksum"] == f"sha256:{loaded}"


def test_a_dictionary_that_appears_after_the_binding_is_not_loaded(tmp_path):
    from mlnorm.backends.mfr import ArtifactChangedError, MfrBackend
    later = tmp_path / "later.normdict.json"
    backend = MfrBackend(normdict_paths={"en": str(later)})
    assert backend.configuration_identity("en")["dictionaries"] == {"en": {"missing": True}}
    _normdict(later, LEX)
    with pytest.raises(ArtifactChangedError, match="no artifact then"):
        backend.load("en")


def test_api_cascade_binding_records_stages_in_order_with_thresholds(files, dicts):
    run(files, None, "c1.jsonl", nz=cascade_nz(dicts, threshold=0.7))
    config = _header(files, "c1.jsonl")["binding"]["identity"]["config"]
    stages = config["stages"]
    assert [(s["order"], s["backend"], s["min_confidence"]) for s in stages] == [
        (0, "mfr", 0.7), (1, "mfr", None)]
    assert [s["config"]["dictionaries"]["en"]["sha256"] for s in stages] == [
        _sha256(dicts["a"]), _sha256(dicts["b"])]
    assert config["backend"] == {"validate_stages": True}


@pytest.mark.parametrize("change, refused", [
    ("nothing", None),
    ("threshold", "identity.config.stages.0.min_confidence"),
    ("order", "identity.config.stages.0.config.dictionaries.en.sha256"),
    ("stage-dictionary-content", "identity.config.stages.1.config.dictionaries.en.sha256"),
    ("stage-option", "identity.config.stages.0.config.options.empty_target_policy"),
    ("stage-added", "identity.config.stages differ"),
], ids=["nothing", "threshold", "order", "stage-dictionary-content", "stage-option",
        "stage-added"])
def test_api_cascade_resume_follows_each_stage(files, dicts, mfr_calls, change, refused):
    _interrupted(files, mfr_calls, cascade_nz(dicts))
    nz = {
        "threshold": lambda: cascade_nz(dicts, threshold=0.95),
        "order": lambda: cascade_nz(dicts, order=("b", "a")),
        "stage-option": lambda: cascade_nz(dicts, first={"empty_target_policy": "copy"}),
        "stage-added": lambda: Normalizer(lang="en", backend="cascade", backend_config={
            "stages": cascade_nz(dicts)._backend_config["stages"]
            + [("mfr", {"normdict_dir": str(dicts["b"].parent)})]}),
    }.get(change, lambda: cascade_nz(dicts))()
    if change == "stage-dictionary-content":
        _normdict(dicts["b"], {"u": "you!"})
    if refused is None:
        run(files, None, "c2.jsonl", "c1.jsonl", nz=nz)
        assert {"w0", "w1", "w2", "w3"}.isdisjoint(mfr_calls.seen)
        assert "w4" in mfr_calls.seen
        return
    with pytest.raises(CheckpointError, match="incompatible") as exc:
        run(files, None, "c2.jsonl", "c1.jsonl", nz=nz)
    assert refused in str(exc.value)
    assert mfr_calls.seen == [] and not (files["tmp"] / "c2.jsonl").exists()


def test_api_cascade_llm_stage_records_its_resolved_config_without_the_key():
    from mlnorm.checkpoint import api_identity
    stage = {"provider": "local", "model": "Qwen2.5-72B-Instruct", "endpoint": _ENDPOINT,
             "context_window_tokens": 32768, "max_output_tokens": 8192, "cache": "none",
             "api_key": _KEYS[0]}
    nz = Normalizer(lang="en", backend="cascade", backend_config={"stages": [("llm", stage)]})
    identity = api_identity(nz, lang="en")
    assert _KEYS[0] not in json.dumps(identity)
    (recorded,) = identity["config"]["stages"]
    assert recorded["backend"] == "llm" and recorded["min_confidence"] is None
    assert recorded["config"]["model"] == "Qwen2.5-72B-Instruct"
    assert recorded["config"]["endpoint"] == _ENDPOINT
    assert "on_reject" in recorded["config"]                 # defaults, as they take effect
    assert "prompt" in recorded["versions"]


@pytest.mark.parametrize("bumped", [False, True], ids=["same-prompt", "new-prompt-version"])
def test_an_llm_stage_prompt_version_is_compared_on_api_resume(files, monkeypatch, bumped):
    """No transition applies to a cascade stage: a new prompt version refuses the resume."""
    stage = {"provider": "local", "model": "Qwen2.5-72B-Instruct", "endpoint": _ENDPOINT,
             "context_window_tokens": 32768, "max_output_tokens": 8192, "cache": "none",
             "on_reject": "copy", "batch_sentences": 1}

    def nz(fake):
        cascade = Normalizer(lang="en", backend="cascade",
                             backend_config={"stages": [("llm", dict(stage))]})
        cascade._ensure_backend().binding_stages()[0][3]._provider = fake
        return cascade

    with pytest.raises(Exception):
        run(files, None, "c1.jsonl", nz=nz(Fake(fail={SIDS[5]})))
    if bumped:
        import mlnorm.backends.llm.prompts as prompts
        monkeypatch.setattr(prompts, "TOKEN_PROMPT_VERSION", prompts.TOKEN_PROMPT_VERSION + "-next")
    fake = Fake()
    if not bumped:
        run(files, None, "c2.jsonl", "c1.jsonl", nz=nz(fake))
        assert fake.sids == SIDS[4:]
        return
    with pytest.raises(CheckpointError, match="identity.config.stages.0.versions.prompt"):
        run(files, None, "c2.jsonl", "c1.jsonl", nz=nz(fake))
    assert fake.sids == [] and not (files["tmp"] / "c2.jsonl").exists()


def test_a_cascade_config_changed_after_the_build_is_not_recorded(dicts):
    """The cascade keeps the threshold and validate_stages it was built with; so does the binding."""
    from mlnorm.checkpoint import api_identity
    cfg = {"stages": [("mfr", {"normdict_dir": str(dicts["a"].parent), "min_confidence": 0.5}),
                      ("mfr", {"normdict_dir": str(dicts["b"].parent)})],
           "validate_stages": True}
    nz = Normalizer(lang="en", backend="cascade", backend_config=cfg)
    nz._ensure_backend()
    cfg["stages"][0][1]["min_confidence"] = 0.99
    cfg["validate_stages"] = False
    built = nz._ensure_backend()
    assert built.binding_stages()[0][2] == 0.5 and built._validate_stages is True
    config = api_identity(nz, lang="en")["config"]
    assert config["stages"][0]["min_confidence"] == 0.5
    assert config["backend"] == {"validate_stages": True}


def test_a_backend_without_its_own_record_is_recorded_as_built(files, monkeypatch):
    """No configuration_identity(): the arguments it was built with, not the dict as changed since."""
    from mlnorm.backend import _REGISTRY
    monkeypatch.setitem(_REGISTRY, "stub", StubBackend)
    cfg = {"special": {"w0": "W0"}}
    nz = Normalizer(lang="en", backend="stub", backend_config=cfg)
    assert nz._ensure_backend().special == {"w0": "W0"}
    cfg["special"] = {"w0": "changed"}
    run(files, None, "c1.jsonl", nz=nz)
    config = _header(files, "c1.jsonl")["binding"]["identity"]["config"]
    assert config["backend"] == {"special": {"w0": "W0"}}


def test_the_llm_api_identity_is_unchanged():
    """Its LlmConfig is already the resolved configuration: existing checkpoints resume."""
    from mlnorm.checkpoint import api_identity, backend_identity
    nz = nz_with(Fake())
    assert api_identity(nz, lang="en") == backend_identity(nz, lang="en")


def _pre_a_identity(monkeypatch):
    """The API binding as mlnorm wrote it before it recorded the configuration."""
    import mlnorm.checkpoint as ck
    current = ck.api_identity
    monkeypatch.setattr(ck, "api_identity",
                        lambda nz, *, lang=None: ck.backend_identity(nz, lang=lang))
    return lambda: monkeypatch.setattr(ck, "api_identity", current)


@pytest.mark.parametrize("backend", ["mfr", "cascade"])
def test_an_api_checkpoint_without_its_configuration_is_refused_with_the_reason(
        files, dicts, mfr_calls, monkeypatch, backend):
    make = (lambda: mfr_nz(dicts["a"])) if backend == "mfr" else (lambda: cascade_nz(dicts))
    restore = _pre_a_identity(monkeypatch)
    _interrupted(files, mfr_calls, make())
    assert _header(files, "c1.jsonl")["binding"]["identity"]["config"] is None
    restore()
    with pytest.raises(CheckpointError, match="recorded no configuration") as exc:
        run(files, None, "c2.jsonl", "c1.jsonl", nz=make())
    message = str(exc.value)
    assert f"for the '{backend}' backend ('config' is null)" in message
    assert "Start a fresh run with a new checkpoint and output path" in message
    assert mfr_calls.seen == []
    assert not (files["tmp"] / "c2.jsonl").exists() and not files["out"].exists()


def test_a_command_line_checkpoint_is_not_taken_for_an_old_api_one():
    from mlnorm.checkpoint import _predates_api_configuration
    api_now = {"identity": {"backend": "mfr", "config": {"normalizer": {}, "backend": {}}}}
    cli = {"identity": {"backend": {"backend": "mfr", "config": None}, "normalizer": {}}}
    old_api = {"identity": {"backend": "mfr", "config": None}}
    assert _predates_api_configuration(old_api, api_now) == "mfr"
    assert _predates_api_configuration(cli, api_now) is None
    assert _predates_api_configuration(old_api, cli) is None
    assert _predates_api_configuration(api_now, api_now) is None


# ---------------------------------------------------------------------------
# L5: a checkpoint records the endpoint the run actually used
# ---------------------------------------------------------------------------
# Before L5 every LlmConfig defaulted endpoint to http://localhost:8000/v1: an
# openai config without one recorded (and sent to) that address, and 'local'
# needed none. Now openai resolves to the OpenAI API and local must name its
# server, so resuming compares the address requests go to.

OPENAI_API = "https://api.openai.com/v1"
PRE_L5_DEFAULT = "http://localhost:8000/v1"


def llm_nz(fake, **cfg):
    nz = Normalizer(lang="en", backend="llm", backend_config={
        "provider": "openai", "model": "gpt-x", "context_window_tokens": 32768,
        "max_output_tokens": 8192, "cache": "none", "on_reject": "copy",
        "batch_sentences": 1, **cfg})
    nz._ensure_backend()._provider = fake
    return nz


def _endpoint_in(files, name):
    return _header(files, name)["binding"]["identity"]["config"]["endpoint"]


@pytest.mark.parametrize("first, then", [
    ({}, {"endpoint": OPENAI_API}),
    ({"endpoint": OPENAI_API}, {}),
    ({"endpoint": None}, {}),
], ids=["omitted-then-written", "written-then-omitted", "null-then-omitted"])
def test_the_openai_default_written_out_or_not_is_one_checkpoint(files, first, then):
    with pytest.raises(Exception):
        run(files, None, "c1.jsonl", nz=llm_nz(Fake(fail={SIDS[5]}), **first))
    assert _endpoint_in(files, "c1.jsonl") == OPENAI_API
    fake = Fake()
    run(files, None, "c2.jsonl", "c1.jsonl", nz=llm_nz(fake, **then))
    assert fake.sids == SIDS[4:]


def _with_endpoint(files, name, new_name, endpoint):
    lines = (files["tmp"] / name).read_bytes().split(b"\n")
    header = json.loads(lines[0])
    header["binding"]["identity"]["config"]["endpoint"] = endpoint
    (files["tmp"] / new_name).write_bytes(b"\n".join([json.dumps(header).encode()] + lines[1:]))


@pytest.mark.parametrize("recorded", [PRE_L5_DEFAULT, "https://proxy.example.com/v1"],
                         ids=["pre-L5-openai-default", "other-override"])
def test_a_checkpoint_from_another_actual_endpoint_is_refused(files, recorded):
    """An openai checkpoint written before L5 without an endpoint went to localhost:8000."""
    with pytest.raises(Exception):
        run(files, None, "c1.jsonl", nz=llm_nz(Fake(fail={SIDS[5]})))
    _with_endpoint(files, "c1.jsonl", "old.jsonl", recorded)
    fake = Fake()
    with pytest.raises(CheckpointError, match="incompatible.*identity.config.endpoint"):
        run(files, None, "c2.jsonl", "old.jsonl", nz=llm_nz(fake))
    assert fake.sids == [] and not (files["tmp"] / "c2.jsonl").exists()


def test_a_local_checkpoint_resumes_once_its_endpoint_is_written_out(files):
    """
    'local' without an endpoint recorded the pre-L5 default. It now has to be
    named; naming that same URL resumes the checkpoint, anything else does not.
    """
    with pytest.raises(Exception):
        run(files, None, "c1.jsonl",
            nz=llm_nz(Fake(fail={SIDS[5]}), provider="local", endpoint=PRE_L5_DEFAULT))
    assert _endpoint_in(files, "c1.jsonl") == PRE_L5_DEFAULT
    with pytest.raises(ValueError, match="provider 'local' needs an explicit endpoint"):
        llm_nz(Fake(), provider="local")
    other = Fake()
    with pytest.raises(CheckpointError, match="identity.config.endpoint"):
        run(files, None, "c2.jsonl", "c1.jsonl",
            nz=llm_nz(other, provider="local", endpoint="http://127.0.0.1:8000/v1"))
    fake = Fake()
    run(files, None, "c3.jsonl", "c1.jsonl",
        nz=llm_nz(fake, provider="local", endpoint=PRE_L5_DEFAULT))
    assert other.sids == [] and fake.sids == SIDS[4:]


@pytest.mark.parametrize("provider", ["anthropic", "huggingface"])
def test_providers_that_ignore_the_endpoint_resume_as_before(files, provider):
    """Their clean configs record the pre-L5 default, as they did: resume is unchanged."""
    with pytest.raises(Exception):
        run(files, None, "c1.jsonl", nz=llm_nz(Fake(fail={SIDS[5]}), provider=provider))
    assert _endpoint_in(files, "c1.jsonl") == PRE_L5_DEFAULT
    fake = Fake()
    run(files, None, "c2.jsonl", "c1.jsonl", nz=llm_nz(fake, provider=provider))
    assert fake.sids == SIDS[4:]
