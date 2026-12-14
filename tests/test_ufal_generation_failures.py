"""
Generation failures end to end: the public API, the file runner, checkpoints
and the CLI, with the real UFAL backend and engine over a fake model (CPU
tensors, no weights, no network).

The fake model answers each target by its text:
  BAD   -> EOS right after the first two bytes of a 3-byte character
           (invalid UTF-8; the shape of `ko` in job 192198)
  LONG  -> never emits EOS (unfinished at every decoder budget)
  else  -> echoes the target, finished
"""
from __future__ import annotations

import hashlib
import json
import re
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[ufal]'")
pytest.importorskip("transformers", reason="needs transformers: pip install 'mlnorm-kit[ufal]'")

from mlnorm.backend import BackendContractError  # noqa: E402
from mlnorm.backends.ufal.backend import UfalBackend  # noqa: E402
from mlnorm.backends.ufal.inference import InferenceEngine, UfalGenerationFailure  # noqa: E402
from mlnorm.backends.ufal.trace import read_trace  # noqa: E402
from mlnorm.normalizer import Normalizer  # noqa: E402
from mlnorm.runners import FileReport, normalize_tokens_file  # noqa: E402

BAD_BYTES = ("ㅋ" * 2).encode() + b"\xe3\x85"
_TARGET = re.compile(r"<extra_id_0>\s?(.*?)\s?<extra_id_1>")


class FakeTokenizer:
    """Maps each input string to one ID (its index), and decodes like ByT5."""

    def __init__(self):
        self.strings: list[str] = []

    def __call__(self, strings, **kwargs):
        ids = []
        for s in strings:
            self.strings.append(s)
            ids.append([len(self.strings) - 1])
        ids = torch.tensor(ids)
        return SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids))

    def decode(self, ids, **kwargs):
        return bytes(int(i) - 3 for i in ids if 3 <= int(i) <= 258).decode(
            "utf-8", errors="ignore")


class FakeModel:
    #: A target that makes generate() raise, to stop a run part-way (a test
    #: sets it and clears it; the runs after it resume).
    stop_on = None

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.calls = []

    def generate(self, **kwargs):
        length, beams = kwargs["max_length"], kwargs["num_return_sequences"]
        sequences, scores = [], []
        for [index] in kwargs["input_ids"].tolist():
            target = _TARGET.search(self.tokenizer.strings[index]).group(1)
            if target == FakeModel.stop_on:
                raise RuntimeError(f"stopped at {target} for the test")
            self.calls.append((target, length))
            if target == "BAD":
                seq = [0] + [b + 3 for b in BAD_BYTES] + [1]
            elif target == "LONG":
                seq = [0] + [ord("x") + 3] * (length - 1)
            else:
                seq = [0] + [b + 3 for b in target.encode()] + [1]
            for rank in range(beams):
                sequences.append(seq[:length])
                scores.append(-0.1 * (rank + 1))
        width = max(map(len, sequences))
        return SimpleNamespace(
            sequences=torch.tensor([s + [0] * (width - len(s)) for s in sequences]),
            sequences_scores=torch.tensor(scores),
        )


def install_fakes(backend: UfalBackend) -> FakeModel:
    """Give *backend* a fake registry and a real engine over a fake model."""
    tokenizer = FakeTokenizer()
    model = FakeModel(tokenizer)
    registry = SimpleNamespace(
        device="cpu",
        get_model=lambda model_id, lang: model,
        tokenizer_for=lambda m: tokenizer,
        whitespace_mode=lambda m: "spaced",
        target_format=lambda m: "plain",
        remap_input_ids=lambda ids, m: ids,
        model_path_for_lang=lambda lang: "fake/checkpoint",
        loaded_models=lambda: {"fake/checkpoint": {"target_format": "plain",
                                                   "revision": "0" * 40}},
        loaded_languages=lambda: [],
    )
    backend._registry = registry
    backend._engine = InferenceEngine(
        registry, batch_size=2,
        decoder_retry_max_length=backend._decoder_retry_max_length,
        generation_failures=backend._generation_failures,
    )
    return model


def normalizer(mode="fail", ceiling=64) -> Normalizer:
    config = {"generation_failures": mode}
    if ceiling is not None:
        config["decoder_retry_max_length"] = ceiling
    nz = Normalizer(lang="de", backend="ufal", backend_config=config)
    install_fakes(nz._ensure_backend())
    return nz


def write_input(path, records):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                    encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


RECORDS = [
    {"sentence_idx": 4, "tokens": ["gut", "BAD", "."]},
    {"sentence_idx": 9, "tokens": ["LONG", "ja"]},
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class TestApi:
    def test_record_mode_marks_failures_and_reports_slot_status(self):
        nz = normalizer("record")
        statuses = []
        out, alignment = nz.normalize_tokens(
            [r["tokens"] for r in RECORDS], sentence_ids=[4, 9], slot_status=statuses)
        assert out == [["gut", "BAD", "."], ["LONG", "ja"]]
        assert statuses == [["ok", "invalid_utf8", "ok"], ["incomplete_generation", "ok"]]
        entries = {(r["sentence_idx"], e["raw_idx"]): e
                   for r in alignment for e in r["tokens"]}
        assert entries[(0, 1)]["candidate_source"] == "fallback"
        assert entries[(0, 1)]["generation_failure"] == "invalid_utf8"
        assert entries[(1, 0)]["generation_failure"] == "incomplete_generation"
        assert "generation_failure" not in entries[(0, 0)]
        assert nz._backend.take_counters() == {"invalid_utf8": 1, "incomplete_generation": 1}

    def test_fail_mode_raises_on_the_first_failure(self):
        nz = normalizer("fail")
        with pytest.raises(UfalGenerationFailure, match="not valid UTF-8"):
            nz.normalize_tokens([["gut", "BAD"]])

    def test_lenient_mode_marks_failures_whatever_the_setting(self):
        nz = normalizer("fail")
        statuses = []
        out, _ = nz.normalize_tokens([["gut", "BAD"]], strict=False, slot_status=statuses)
        assert out == [["gut", "BAD"]]
        assert statuses == [["ok", "invalid_utf8"]]

    def test_unfinished_slot_gets_every_retry_first(self):
        nz = normalizer("record", ceiling=128)
        model = nz._backend._engine.registry.get_model(None, "de")
        nz.normalize_tokens([["LONG"]], slot_status=[])
        assert [length for target, length in model.calls if target == "LONG"] == [32, 64, 128]

    @pytest.mark.parametrize("lang, lengths", [
        ("de", [32, 64, 128, 192]), ("ja", [48, 96, 192]), ("th", [48, 96, 192])])
    def test_the_v8_retry_plan(self, lang, lengths):
        """Settled 28/11: ceiling 192. Each profile keeps its own first budget;
        only an unfinished beam is retried; invalid UTF-8 after EOS is not."""
        nz = Normalizer(lang=lang, backend="ufal", backend_config={
            "generation_failures": "record", "decoder_retry_max_length": 192})
        model = install_fakes(nz._ensure_backend())
        statuses = []
        nz.normalize_tokens([["LONG", "BAD"]], slot_status=statuses)
        assert statuses == [["incomplete_generation", "invalid_utf8"]]
        assert [n for t, n in model.calls if t == "LONG"] == lengths
        assert [n for t, n in model.calls if t == "BAD"] == lengths[:1]

    def test_protected_slot_is_ok_even_if_the_model_failed_on_it(self):
        nz = normalizer("record")
        statuses = []
        nz.normalize_tokens([["BAD", "@user"]], protect_tokens=True, slot_status=statuses)
        assert statuses == [["invalid_utf8", "ok"]]


# ---------------------------------------------------------------------------
# File runner and checkpoints
# ---------------------------------------------------------------------------

class TestRunner:
    def test_record_mode_writes_one_status_per_slot(self, tmp_path):
        src, dst = tmp_path / "in.tokens.jsonl", tmp_path / "out.tokens.jsonl"
        write_input(src, RECORDS)
        report = FileReport(str(src), str(dst))
        normalize_tokens_file(normalizer("record"), str(src), str(dst), lang="de",
                              require_ids=True, batch_sentences=1, report=report)
        got = read_jsonl(dst)
        assert [r["sentence_idx"] for r in got] == [4, 9]
        assert [r["tokens"] for r in got] == [r["tokens"] for r in RECORDS]
        assert [r["slot_status"] for r in got] == [
            {"version": 1, "values": ["ok", "invalid_utf8", "ok"]},
            {"version": 1, "values": ["incomplete_generation", "ok"]},
        ]
        assert report.backend_counters == {"invalid_utf8": 1, "incomplete_generation": 1}

    def test_fail_mode_publishes_nothing(self, tmp_path):
        src, dst = tmp_path / "in.tokens.jsonl", tmp_path / "out.tokens.jsonl"
        write_input(src, RECORDS)
        with pytest.raises(BackendContractError):
            normalize_tokens_file(normalizer("fail"), str(src), str(dst), lang="de")
        assert not dst.exists()

    def test_a_status_in_the_input_never_passes_through(self, tmp_path):
        src, dst = tmp_path / "in.tokens.jsonl", tmp_path / "out.tokens.jsonl"
        stale = {"version": 1, "values": ["invalid_utf8"]}
        write_input(src, [{"sentence_idx": 0, "tokens": ["gut"], "slot_status": stale,
                           "label": "kept"}])
        normalize_tokens_file(normalizer("fail"), str(src), str(dst), lang="de")
        [record] = read_jsonl(dst)
        assert "slot_status" not in record and record["label"] == "kept"

        normalize_tokens_file(normalizer("record"), str(src), str(tmp_path / "b.jsonl"),
                              lang="de")
        [record] = read_jsonl(tmp_path / "b.jsonl")
        assert record["slot_status"] == {"version": 1, "values": ["ok"]}

    def test_resume_restores_the_status_of_committed_records(self, tmp_path):
        src = tmp_path / "in.tokens.jsonl"
        write_input(src, RECORDS)
        first = tmp_path / "first.ckpt"

        class Interrupt(Exception):
            pass

        nz = normalizer("record")
        engine = nz._backend._engine
        original = engine.run
        calls = []

        def run_twice_then_stop(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise Interrupt()
            return original(*args, **kwargs)

        engine.run = run_twice_then_stop
        with pytest.raises(Interrupt):
            normalize_tokens_file(nz, str(src), str(tmp_path / "out.jsonl"), lang="de",
                                  batch_sentences=1, checkpoint=str(first))
        # The first record (with a recorded failure) was committed.
        committed = [json.loads(line) for line in first.read_text().splitlines()[1:]
                     if '"n"' in line]
        assert committed[0]["slot_status"] == {
            "version": 1, "values": ["ok", "invalid_utf8", "ok"]}

        nz2 = normalizer("record")
        normalize_tokens_file(nz2, str(src), str(tmp_path / "out.jsonl"), lang="de",
                              batch_sentences=1, checkpoint=str(tmp_path / "second.ckpt"),
                              resume_checkpoint=str(first))
        got = read_jsonl(tmp_path / "out.jsonl")
        assert [r["slot_status"]["values"] for r in got] == [
            ["ok", "invalid_utf8", "ok"], ["incomplete_generation", "ok"]]

    def test_resume_with_a_different_mode_is_refused(self, tmp_path):
        from mlnorm.checkpoint import CheckpointError

        src = tmp_path / "in.tokens.jsonl"
        write_input(src, [{"sentence_idx": 0, "tokens": ["gut"]},
                          {"sentence_idx": 1, "tokens": ["ja"]}])
        first = tmp_path / "first.ckpt"
        nz = normalizer("record")
        engine = nz._backend._engine
        original = engine.run
        state = {"n": 0}

        def stop_on_second(*args, **kwargs):
            state["n"] += 1
            if state["n"] == 2:
                raise KeyboardInterrupt
            return original(*args, **kwargs)

        engine.run = stop_on_second
        with pytest.raises(KeyboardInterrupt):
            normalize_tokens_file(nz, str(src), str(tmp_path / "out.jsonl"), lang="de",
                                  batch_sentences=1, checkpoint=str(first))
        with pytest.raises(CheckpointError):
            normalize_tokens_file(normalizer("fail"), str(src), str(tmp_path / "out.jsonl"),
                                  lang="de", batch_sentences=1,
                                  checkpoint=str(tmp_path / "second.ckpt"),
                                  resume_checkpoint=str(first))


# ---------------------------------------------------------------------------
# CLI: --ufal-trace, manifest
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_engine(monkeypatch):
    """Every UfalBackend the CLI builds gets the fake registry and model."""
    def ensure(self):
        if self._engine is None:
            install_fakes(self)
        return self._engine
    monkeypatch.setattr(UfalBackend, "_ensure_engine", ensure)
    monkeypatch.setenv("MLNORM_NETWORK_POLICY", "offline")


def cli(argv):
    from mlnorm.cli.main import main
    try:
        main(["normalize-tokens", *argv])
    except SystemExit as exc:
        return exc.code or 0
    return 0


class TestCli:
    def test_record_mode_with_trace_and_manifest(self, tmp_path, fake_engine):
        src, dst = tmp_path / "in.tokens.jsonl", tmp_path / "out.tokens.jsonl"
        write_input(src, RECORDS)
        config = tmp_path / "ufal.yaml"
        config.write_text("generation_failures: record\ndecoder_retry_max_length: 64\n")
        trace_path, manifest = tmp_path / "ufal.trace.jsonl", tmp_path / "manifest.json"
        assert cli(["--input", str(src), "--output", str(dst), "--lang", "de",
                    "--backend", "ufal", "--backend-config", str(config),
                    "--require-ids", "--device", "cpu", "--manifest", str(manifest),
                    "--ufal-trace", str(trace_path)]) == 0
        got = read_jsonl(dst)
        assert [r["slot_status"]["values"] for r in got] == [
            ["ok", "invalid_utf8", "ok"], ["incomplete_generation", "ok"]]

        record = json.loads(manifest.read_text())
        assert record["ok"] is True
        resolved = record["command"]["resolved"]
        assert resolved["slot_status"] == {"field": "slot_status", "version": 1}
        assert resolved["backend_config"]["content"]["generation_failures"] == "record"
        assert record["totals"]["backend_counters"] == {
            "invalid_utf8": 1, "incomplete_generation": 1}
        artifact = record["resources"]["artifact"]
        assert artifact["generation_failures"] == "record"
        assert artifact["decode_validation_policy"] == "selected_beam_utf8_ids_v1"

        trace = read_trace(str(trace_path))
        header, attempts = trace.header, trace.attempts
        assert header["generation_failures"] == "record"
        assert header["input_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
        assert header["previous_traces"] == [] and trace.restored == []
        assert record["ufal_trace"]["sha256"] == hashlib.sha256(
            trace_path.read_bytes()).hexdigest()
        assert record["ufal_trace"]["trace_id"] == header["trace_id"]
        assert record["ufal_trace"]["attempts"] == len(attempts)
        assert trace.summary["replay_complete"] is True
        assert (record["ufal_trace"]["restored_slots"], record["ufal_trace"]["replay_complete"]) == (0, True)
        # Every slot of the output has exactly one final line.
        finals = [(a["sentence_idx"], a["slot"]) for a in attempts if a["final"]]
        assert sorted(finals) == [(4, 0), (4, 1), (4, 2), (9, 0), (9, 1)]
        bad = [a for a in attempts if a["raw"] == "BAD"]
        assert [(a["sentence_idx"], a["slot"], a["decision"], a["final"]) for a in bad] == [
            (4, 1, "invalid_utf8", True)]
        long_ = [a for a in attempts if a["raw"] == "LONG"]
        assert [(a["decoder_max_length"], a["decision"]) for a in long_] == [
            (32, "retry"), (64, "incomplete_generation")]
        assert long_[-1]["final"] is True and long_[-1]["sentence_idx"] == 9
        dot = [a for a in attempts if a["raw"] == "."]
        assert dot and dot[0]["decision"] == "passthrough"

    def test_default_mode_writes_no_status(self, tmp_path, fake_engine):
        src, dst = tmp_path / "in.tokens.jsonl", tmp_path / "out.tokens.jsonl"
        write_input(src, [{"sentence_idx": 0, "tokens": ["gut", "ja"]}])
        manifest = tmp_path / "manifest.json"
        assert cli(["--input", str(src), "--output", str(dst), "--lang", "de",
                    "--backend", "ufal", "--device", "cpu",
                    "--manifest", str(manifest)]) == 0
        [record] = read_jsonl(dst)
        assert "slot_status" not in record
        assert json.loads(manifest.read_text())["command"]["resolved"]["slot_status"] is None

    def test_default_mode_fails_the_run_on_a_failure(self, tmp_path, fake_engine):
        src, dst = tmp_path / "in.tokens.jsonl", tmp_path / "out.tokens.jsonl"
        write_input(src, RECORDS)
        manifest = tmp_path / "manifest.json"
        assert cli(["--input", str(src), "--output", str(dst), "--lang", "de",
                    "--backend", "ufal", "--device", "cpu",
                    "--manifest", str(manifest)]) == 1
        assert not dst.exists()
        record = json.loads(manifest.read_text())
        # Without a retry ceiling LONG fails at 32 too; whichever slot the engine
        # reaches first stops the run.
        assert record["ok"] is False
        assert ("not valid UTF-8" in record["reason"]
                or "did not finish" in record["reason"])

    @pytest.mark.parametrize("problem", ["dir_mode", "other_backend", "exists", "same_as_output"])
    def test_ufal_trace_is_refused_before_any_work(self, tmp_path, fake_engine, problem, capsys):
        src, dst = tmp_path / "in.tokens.jsonl", tmp_path / "out.tokens.jsonl"
        write_input(src, [{"sentence_idx": 0, "tokens": ["gut"]}])
        trace_path = tmp_path / "trace.jsonl"
        argv = ["--input", str(src), "--output", str(dst), "--lang", "de",
                "--backend", "ufal", "--ufal-trace", str(trace_path)]
        if problem == "dir_mode":
            argv = ["--input-dir", str(tmp_path), "--output-dir", str(tmp_path / "o"),
                    "--lang", "de", "--backend", "ufal", "--ufal-trace", str(trace_path)]
        elif problem == "other_backend":
            argv[argv.index("ufal")] = "mfr"
        elif problem == "exists":
            trace_path.write_text("keep me\n")
        else:
            argv[argv.index(str(trace_path))] = str(dst)
        assert cli(argv) == 2
        assert "--ufal-trace" in capsys.readouterr().err
        assert not dst.exists()
        if problem == "exists":
            assert trace_path.read_text() == "keep me\n"


# ---------------------------------------------------------------------------
# Resume: restored slots in the trace (review 28/11)
# ---------------------------------------------------------------------------

def record_config(tmp_path, mode="record"):
    config = tmp_path / f"{mode}.yaml"
    config.write_text(f"generation_failures: {mode}\ndecoder_retry_max_length: 64\n")
    return config


def first_attempt(tmp_path, *, trace=True, mode="record"):
    """Run RECORDS with one record per batch and stop at LONG (sentence 9):
    sentence 4 is committed to first.ckpt; returns (src, config, first trace)."""
    src = tmp_path / "in.tokens.jsonl"
    write_input(src, RECORDS)
    config = record_config(tmp_path, mode)
    argv = ["--input", str(src), "--output", str(tmp_path / "out.tokens.jsonl"),
            "--lang", "de", "--backend", "ufal", "--backend-config", str(config),
            "--device", "cpu", "--batch-sentences", "1",
            "--checkpoint", str(tmp_path / "first.ckpt"),
            "--manifest", str(tmp_path / "first.manifest.json")]
    trace_path = tmp_path / "first.trace.jsonl"
    if trace:
        argv += ["--ufal-trace", str(trace_path)]
    FakeModel.stop_on = "LONG"
    try:
        assert cli(argv) == 1
    finally:
        FakeModel.stop_on = None
    assert not (tmp_path / "out.tokens.jsonl").exists()
    return src, config, trace_path


def resume(tmp_path, src, config, *extra):
    return cli(["--input", str(src), "--output", str(tmp_path / "out.tokens.jsonl"),
                "--lang", "de", "--backend", "ufal", "--backend-config", str(config),
                "--device", "cpu", "--batch-sentences", "1",
                "--checkpoint", str(tmp_path / "second.ckpt"),
                "--resume-checkpoint", str(tmp_path / "first.ckpt"),
                "--manifest", str(tmp_path / "second.manifest.json"),
                "--ufal-trace", str(tmp_path / "second.trace.jsonl"), *extra])


class TestResumeTrace:
    def test_restored_slots_link_to_their_final_attempts(self, tmp_path, fake_engine):
        src, config, first = first_attempt(tmp_path)
        first_trace = read_trace(str(first))
        assert first_trace.summary is not None            # closed on failure too
        assert resume(tmp_path, src, config, "--ufal-trace-previous", str(first)) == 0

        trace = read_trace(str(tmp_path / "second.trace.jsonl"))
        [ref] = trace.header["previous_traces"]
        assert ref["trace_id"] == first_trace.header["trace_id"]
        assert ref["sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()
        # Sentence 4 was restored, never re-inferred: restored lines, no attempts.
        assert [(r["sentence_idx"], r["slot"], r["status"], r["linked"], r["decision"])
                for r in trace.restored] == [
            (4, 0, "ok", True, "accepted"), (4, 1, "invalid_utf8", True, "invalid_utf8"),
            (4, 2, "ok", True, "passthrough")]
        assert {r["source_trace_id"] for r in trace.restored} == {ref["trace_id"]}
        assert {a["sentence_idx"] for a in trace.attempts} == {9}
        assert trace.summary["replay_complete"] is True
        assert trace.summary["previous_traces"][0]["slots_linked"] == 3

        manifest = json.loads((tmp_path / "second.manifest.json").read_text())
        info = manifest["ufal_trace"]
        assert (info["restored_slots"], info["restored_slots_linked"],
                info["replay_complete"]) == (3, 3, True)
        [file_report] = manifest["files"]
        assert file_report["checkpoint"]["restored_generation_failures"] == {"invalid_utf8": 1}
        assert manifest["totals"]["backend_counters"] == {"incomplete_generation": 1}
        assert [r["slot_status"]["values"] for r in read_jsonl(tmp_path / "out.tokens.jsonl")] == [
            ["ok", "invalid_utf8", "ok"], ["incomplete_generation", "ok"]]

    def test_without_the_earlier_trace_the_replay_is_incomplete(self, tmp_path, fake_engine,
                                                                capsys):
        src, config, first = first_attempt(tmp_path)
        capsys.readouterr()
        assert resume(tmp_path, src, config) == 0
        assert "replay_complete=false" in capsys.readouterr().err
        trace = read_trace(str(tmp_path / "second.trace.jsonl"))
        assert {(r["linked"], r["link"]) for r in trace.restored} == {(False, "trace_not_given")}
        assert all("decision" not in r for r in trace.restored)
        assert trace.summary["replay_complete"] is False
        info = json.loads((tmp_path / "second.manifest.json").read_text())["ufal_trace"]
        assert (info["restored_slots_linked"], info["replay_complete"]) == (0, False)

    def test_an_attempt_without_a_trace_leaves_its_slots_unlinked(self, tmp_path, fake_engine):
        src, config, _ = first_attempt(tmp_path, trace=False)
        assert resume(tmp_path, src, config) == 0
        trace = read_trace(str(tmp_path / "second.trace.jsonl"))
        assert {(r["linked"], r["link"], r["source_trace_id"]) for r in trace.restored} == {
            (False, "no_trace_recorded", None)}
        assert trace.summary["replay_complete"] is False

    def test_a_trace_the_checkpoint_does_not_name_is_refused(self, tmp_path, fake_engine, capsys):
        src, config, first = first_attempt(tmp_path)
        # Same input and settings, another attempt: it committed nothing here.
        other = tmp_path / "other"
        other.mkdir()
        _, _, unrelated = first_attempt(other)
        capsys.readouterr()
        assert resume(tmp_path, src, config, "--ufal-trace-previous", str(unrelated)) == 2
        assert "committed nothing" in capsys.readouterr().err
        assert not (tmp_path / "second.trace.jsonl").exists()

    def test_a_trace_with_other_settings_is_refused(self, tmp_path, fake_engine, capsys):
        src, config, first = first_attempt(tmp_path)
        header, *rest = first.read_text().splitlines(keepends=True)
        changed = json.loads(header)
        changed["decoder_retry_max_length"] = 96
        first.write_text(json.dumps(changed) + "\n" + "".join(rest))
        capsys.readouterr()
        assert resume(tmp_path, src, config, "--ufal-trace-previous", str(first)) == 2
        assert "other settings" in capsys.readouterr().err

    def test_a_trace_that_contradicts_the_checkpoint_stops_the_run(self, tmp_path, fake_engine,
                                                                    capsys):
        src, config, first = first_attempt(tmp_path)
        lines = [json.loads(line) for line in first.read_text().splitlines()]
        for line in lines:
            if line.get("raw") == "BAD":
                line["decision"] = "accepted"          # the checkpoint says invalid_utf8
        first.write_text("".join(json.dumps(line) + "\n" for line in lines))
        capsys.readouterr()
        assert resume(tmp_path, src, config, "--ufal-trace-previous", str(first)) == 1
        assert "the final attempt decided 'accepted'" in capsys.readouterr().err
        assert not (tmp_path / "out.tokens.jsonl").exists()

    def test_a_partial_last_line_of_the_earlier_trace_is_ignored(self, tmp_path, fake_engine):
        src, config, first = first_attempt(tmp_path)
        with first.open("a") as f:
            f.write('{"kind": "attempt", "sentence_idx": 9, "sl')      # killed mid-write
        assert resume(tmp_path, src, config, "--ufal-trace-previous", str(first)) == 0
        trace = read_trace(str(tmp_path / "second.trace.jsonl"))
        assert trace.header["previous_traces"][0]["partial_tail_bytes"] > 0
        assert trace.summary["replay_complete"] is True

    @pytest.mark.parametrize("argv", [
        ["--ufal-trace-previous", "x.jsonl"],
        ["--ufal-trace", "t.jsonl", "--ufal-trace-previous", "x.jsonl"],
    ])
    def test_the_earlier_trace_needs_a_resume_and_a_trace(self, tmp_path, fake_engine, argv,
                                                         capsys):
        src = tmp_path / "in.tokens.jsonl"
        write_input(src, RECORDS)
        (tmp_path / "x.jsonl").write_text("{}\n")
        argv = [a if not a.endswith(".jsonl") else str(tmp_path / a) for a in argv]
        assert cli(["--input", str(src), "--output", str(tmp_path / "o.jsonl"),
                    "--lang", "de", "--backend", "ufal", *argv]) == 2
        assert "--ufal-trace-previous needs" in capsys.readouterr().err

    def test_a_trace_that_cannot_be_closed_fails_the_run(self, tmp_path, fake_engine,
                                                         monkeypatch):
        from mlnorm.backends.ufal import trace as trace_module

        def broken_close(self, extra=None):
            raise OSError(28, "No space left on device")
        monkeypatch.setattr(trace_module.UfalTraceWriter, "close", broken_close)
        src = tmp_path / "in.tokens.jsonl"
        write_input(src, [{"sentence_idx": 0, "tokens": ["gut"]}])
        manifest = tmp_path / "m.json"
        assert cli(["--input", str(src), "--output", str(tmp_path / "o.jsonl"),
                    "--lang", "de", "--backend", "ufal", "--device", "cpu",
                    "--manifest", str(manifest), "--ufal-trace", str(tmp_path / "t.jsonl")]) == 1
        record = json.loads(manifest.read_text())
        assert record["ok"] is False and record["reason"].startswith("UfalTraceError")


# ---------------------------------------------------------------------------
# Where record mode applies (review 28/11)
# ---------------------------------------------------------------------------

class TestRecordScope:
    def test_a_strict_call_without_slot_status_is_refused_before_any_model(self):
        from mlnorm.backend import PredictOptions
        from mlnorm.models import Token, TokenKind

        backend = UfalBackend(generation_failures="record")
        sentence = [[Token(text="gut", kind=TokenKind.WORD, start=0, end=3, space_after=False)]]
        with pytest.raises(BackendContractError, match="keeps no per-slot status"):
            backend.predict(sentence, "de", PredictOptions())
        assert backend._engine is None and backend._registry is None

    def test_normalize_tokens_without_slot_status_is_refused(self):
        nz = normalizer("record")
        with pytest.raises(BackendContractError, match="keeps no per-slot status"):
            nz.normalize_tokens([["gut", "BAD"]])
        statuses = []
        nz.normalize_tokens([["gut", "BAD"]], slot_status=statuses)
        assert statuses == [["ok", "invalid_utf8"]]

    def test_lenient_and_fail_mode_need_no_slot_status(self):
        out, _ = normalizer("record").normalize_tokens([["gut", "BAD"]], strict=False)
        assert out == [["gut", "BAD"]]
        out, _ = normalizer("fail").normalize_tokens([["gut", "ja"]])
        assert out == [["gut", "ja"]]

    def test_a_cascade_refuses_a_recording_stage(self):
        from mlnorm.backend import make_backend

        cascade = make_backend("cascade", stages=[
            ("ufal", {"generation_failures": "record", "min_confidence": -1.0}),
            ("ufal", {})])
        with pytest.raises(ValueError, match="writes no per-slot status"):
            cascade._ensure_stages()

    def test_a_failed_slot_never_passes_with_its_raw_token(self, tmp_path, monkeypatch):
        """The runner refuses a status that says 'failed' next to a token that
        is not RAW, before anything is written."""
        nz = normalizer("record")
        original = nz.normalize_tokens

        def rewrite(*args, **kwargs):
            out, alignment = original(*args, **kwargs)
            return [["XXX" if t == "BAD" else t for t in s] for s in out], alignment
        monkeypatch.setattr(nz, "normalize_tokens", rewrite)
        src, dst = tmp_path / "in.tokens.jsonl", tmp_path / "out.tokens.jsonl"
        write_input(src, RECORDS[:1])
        with pytest.raises(ValueError, match="not the RAW token 'BAD'"):
            normalize_tokens_file(nz, str(src), str(dst), lang="de")
        assert not dst.exists()

    def test_a_restored_failed_slot_must_hold_raw(self, tmp_path, monkeypatch):
        """A checkpoint whose failed slot holds another token is refused on resume."""
        from mlnorm import runners
        from mlnorm.checkpoint import CheckpointError

        nz = normalizer("record")
        original = nz.normalize_tokens

        def rewrite(*args, **kwargs):
            out, alignment = original(*args, **kwargs)
            if out == [["gut", "BAD", "."]]:
                out = [["gut", "XXX", "."]]
            else:
                raise KeyboardInterrupt
            return out, alignment
        monkeypatch.setattr(nz, "normalize_tokens", rewrite)
        monkeypatch.setattr(runners, "_check_batch_status", lambda *a, **k: None)
        src = tmp_path / "in.tokens.jsonl"
        write_input(src, RECORDS)
        with pytest.raises(KeyboardInterrupt):
            normalize_tokens_file(nz, str(src), str(tmp_path / "o.jsonl"), lang="de",
                                  batch_sentences=1, checkpoint=str(tmp_path / "a.ckpt"))
        monkeypatch.undo()
        with pytest.raises(CheckpointError, match="not the RAW token 'BAD'"):
            normalize_tokens_file(normalizer("record"), str(src), str(tmp_path / "o.jsonl"),
                                  lang="de", batch_sentences=1,
                                  checkpoint=str(tmp_path / "b.ckpt"),
                                  resume_checkpoint=str(tmp_path / "a.ckpt"))


def test_trace_sink_refuses_a_slot_without_an_address():
    from mlnorm.backend import PredictOptions, SlotSource

    backend = UfalBackend()
    backend._trace = SimpleNamespace(attempt=lambda record: None)
    sink = backend._trace_sink("de", PredictOptions(slot_sources=(
        SlotSource(sentence_id=4, slots=(0, 1), raw=("a", "b")),)))
    sink({"sentence": 0, "token": 1, "decision": "accepted"})
    with pytest.raises(BackendContractError, match="no slot address"):
        sink({"sentence": 0, "token": 2, "decision": "accepted"})


def _replay_byte_guard(ids):
    """The byte-level guard, re-derived from a trace line's IDs alone (ByT5:
    0 decoder start / padding, 1 EOS, 3..258 bytes), without the engine.
    Returns (status, payload bytes). The IDs include padding to the width of
    the model batch, which is stripped."""
    start = 1 if ids and ids[0] == 0 else 0
    eos = next((i for i in range(start, len(ids)) if ids[i] == 1), None)
    payload = ids[start:eos if eos is not None else len(ids)]
    while payload and payload[-1] == 0:
        payload = payload[:-1]
    data = bytes(i - 3 for i in payload)
    if eos is None:
        return "incomplete", data
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return "invalid_utf8", data
    return "ok", data


def test_the_trace_replays_the_byte_guard_without_the_model(tmp_path, fake_engine):
    """Criterion §6 of the fix plan: the trace is enough to re-check every
    attempt. Each attempt's decision follows from its IDs alone."""
    src, dst = tmp_path / "in.tokens.jsonl", tmp_path / "out.tokens.jsonl"
    write_input(src, RECORDS)
    trace_path = tmp_path / "t.jsonl"
    assert cli(["--input", str(src), "--output", str(dst), "--lang", "de",
                "--backend", "ufal", "--backend-config", str(record_config(tmp_path)),
                "--device", "cpu", "--ufal-trace", str(trace_path)]) == 0
    expected = {"ok": {"accepted"}, "invalid_utf8": {"invalid_utf8"},
                "incomplete": {"retry", "incomplete_generation"}}
    beams = [a for a in read_trace(str(trace_path)).attempts if a["decision"] != "passthrough"]
    assert len(beams) == 5                       # gut, BAD, ja, LONG at 32 and at 64
    for attempt in beams:
        assert attempt["decision"] in expected[_replay_byte_guard(attempt["ids"])[0]], attempt
        assert attempt["eos_index"] == next(
            (i for i, x in enumerate(attempt["ids"]) if x == 1), None)
    # Another guard can be tried on the same trace without the model, e.g. a
    # cap of 16 bytes on the final attempt's payload:
    long_outputs = [a for a in beams
                    if a["final"] and len(_replay_byte_guard(a["ids"])[1]) > 16]
    assert [(a["raw"], a["decision"]) for a in long_outputs] == [
        ("LONG", "incomplete_generation")]
