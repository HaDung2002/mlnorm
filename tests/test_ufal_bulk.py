"""Bounded context, sharding and resume for the bulk UFAL run.

These are regression tests for the machinery that decides what the model sees
and what counts as finished work. The failures they prevent are the expensive
ones: a window that drops its target, a shard boundary that loses records, and
a resume that treats an unverified leftover file as completed work.

No checkpoint is loaded. Encoding boundaries are checked arithmetically against
rules verified elsewhere against the real tokenizer, and execution paths use a
fake model, so the suite runs without a GPU or network.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from mlnorm.backends.ufal.input_construction import (  # noqa: E402
    CONTEXT_POLICY_VERSION, ContextStats, OversizedTargetError,
    construct_inputs, construct_inputs_bounded, encoded_length, plan_window,
)
from mlnorm.models import Token, TokenKind  # noqa: E402
from mlnorm.profiles import get_profile  # noqa: E402



def T(text: str) -> Token:
    return Token(text=text, kind=TokenKind.WORD, start=0, end=len(text),
                 space_after=True)


# ---------------------------------------------------------------------------
# Context below the ceiling must be untouched
# ---------------------------------------------------------------------------

class TestFullContextUnchanged:
    """Windowing must not alter records that already fit.

    Most of the corpus is short. If the bounded path changed those inputs at
    all, every existing result — including the German gold measurement — would
    stop describing what the bulk run does.
    """

    @pytest.mark.parametrize("whitespace", ["legacy", "spaced"])
    def test_identical_to_the_existing_path(self, whitespace):
        profile = get_profile("de")
        sentences = [
            [T(w) for w in "noch in dem selben Jahr den AOWD".split()],
            [T(w) for w in "Das ist ein Test .".split()],
        ]
        old = construct_inputs(sentences, profile, whitespace=whitespace)
        new, stats = construct_inputs_bounded(
            sentences, profile, whitespace=whitespace, max_encoded_length=512)
        assert [m.input_str for m in old] == [m.input_str for m in new]
        assert [(m.sentence_id, m.word_id) for m in old] == \
               [(m.sentence_id, m.word_id) for m in new]
        assert stats.windowed_targets == 0
        assert stats.full_context_targets == len(old)

    def test_no_budget_means_no_windowing(self):
        profile = get_profile("de")
        sentences = [[T("x" * 5000), T("y")]]
        inputs, stats = construct_inputs_bounded(
            sentences, profile, whitespace="legacy", max_encoded_length=None)
        assert stats.windowed_targets == 0
        assert len(inputs) == 2


# ---------------------------------------------------------------------------
# Context over the ceiling
# ---------------------------------------------------------------------------

class TestBoundedWindows:
    @pytest.mark.parametrize("budget", [32, 64, 128, 512])
    @pytest.mark.parametrize("whitespace", ["legacy", "spaced"])
    def test_every_window_fits_and_keeps_its_target(self, budget, whitespace):
        profile = get_profile("de")
        words = [f"w{i}" * (i % 7 + 1) for i in range(60)]
        sentences = [[T(w) for w in words]]
        inputs, stats = construct_inputs_bounded(
            sentences, profile, whitespace=whitespace,
            max_encoded_length=budget)
        assert len(inputs) == len(words)
        for i, model_input in enumerate(inputs):
            body = (model_input.input_str
                    .replace("<extra_id_0>", "").replace("<extra_id_1>", ""))
            assert len(body.encode("utf-8")) + 3 <= budget
            # The target is present, whole, and is the one addressed.
            assert model_input.word_id == i
            assert model_input.raw_token.text == words[i]
            assert words[i] in model_input.input_str

    def test_slot_addresses_are_global_not_window_local(self):
        """`word_id` must index the record, not the window.

        A window-local index would silently write every prediction to the wrong
        slot of the output record.
        """
        profile = get_profile("de")
        words = ["tok%02d" % i for i in range(40)]
        inputs, _ = construct_inputs_bounded(
            [[T(w) for w in words]], profile, whitespace="legacy",
            max_encoded_length=48, sentence_ids=[7])
        assert [(m.sentence_id, m.word_id) for m in inputs] == \
               [(7, i) for i in range(40)]

    def test_windows_may_overlap_without_duplicating_predictions(self):
        profile = get_profile("de")
        words = ["alpha"] * 30
        inputs, stats = construct_inputs_bounded(
            [[T(w) for w in words]], profile, whitespace="legacy",
            max_encoded_length=40)
        assert len(inputs) == 30
        assert len({m.word_id for m in inputs}) == 30
        assert stats.windowed_targets + stats.full_context_targets == 30

    def test_expansion_and_deletion_slots_survive(self):
        """An empty slot and a multi-word slot each stay exactly one target."""
        profile = get_profile("de")
        words = ["a", "", "chúng tôi", "b" * 200, "c"]
        inputs, _ = construct_inputs_bounded(
            [[T(w) for w in words]], profile, whitespace="legacy",
            max_encoded_length=256)
        assert len(inputs) == len(words)
        assert [m.raw_token.text for m in inputs] == words

    def test_unicode_does_not_break_addressing(self):
        profile = get_profile("de")
        words = ["日本語", "über", "😀" * 40, "straße"]   # emoji is 4 bytes each
        inputs, _ = construct_inputs_bounded(
            [[T(w) for w in words]], profile, whitespace="legacy",
            max_encoded_length=192)
        assert [m.word_id for m in inputs] == [0, 1, 2, 3]
        assert [m.raw_token.text for m in inputs] == words

    def test_window_growth_is_deterministic(self):
        lengths = [10] * 21
        a = plan_window(lengths, 10, budget=80, whitespace="legacy")
        b = plan_window(lengths, 10, budget=80, whitespace="legacy")
        assert a == b
        lo, hi = a
        assert lo <= 10 < hi

    def test_lowercase_lengths_are_measured_on_what_the_model_sees(self):
        """`en` lowercases before inference, which can change byte length."""
        profile = get_profile("en")
        assert profile.lowercase
        words = ["ÄÖÜ" * 30, "tail"]        # 180 bytes, unchanged by .lower()
        inputs, _ = construct_inputs_bounded(
            [[T(w) for w in words]], profile, whitespace="legacy",
            max_encoded_length=200)
        for model_input in inputs:
            body = (model_input.input_str
                    .replace("<extra_id_0>", "").replace("<extra_id_1>", ""))
            assert len(body.encode("utf-8")) + 3 <= 200
            assert body == body.lower()      # measured on the lowercased form


class TestOversizedTarget:
    """A target that cannot fit must stop, not be trimmed."""

    def test_detected_with_its_address(self):
        profile = get_profile("nl")
        words = ["short", "x" * 900, "tail"]
        with pytest.raises(OversizedTargetError) as exc:
            construct_inputs_bounded(
                [[T(w) for w in words]], profile, whitespace="legacy",
                max_encoded_length=512, sentence_ids=[4146])
        assert exc.value.sentence_id == 4146
        assert exc.value.word_id == 1
        assert exc.value.required > 512

    def test_message_names_the_budget_and_the_need(self):
        profile = get_profile("nl")
        with pytest.raises(OversizedTargetError, match="over the budget of 512"):
            construct_inputs_bounded(
                [[T("y" * 900)]], profile, whitespace="legacy",
                max_encoded_length=512)

    def test_a_long_record_of_short_tokens_is_not_oversized(self):
        """Only a single over-long *target* blocks; a long record windows."""
        profile = get_profile("nl")
        words = ["ok"] * 4000
        inputs, stats = construct_inputs_bounded(
            [[T(w) for w in words]], profile, whitespace="legacy",
            max_encoded_length=512)
        assert len(inputs) == 4000
        assert stats.windowed_targets == 4000


def test_encoded_length_matches_build_sentinel_input_arithmetic():
    """The byte arithmetic must agree with the string actually built."""
    from mlnorm.backends.ufal.input_construction import build_sentinel_input

    words = ["a", "bb", "ccc", "über", "日本", ""]
    tokens = [T(w) for w in words]
    lengths = [len(w.encode("utf-8")) for w in words]
    for whitespace in ("legacy", "spaced"):
        for lo in range(len(words)):
            for target in range(lo, len(words)):
                for hi in range(target + 1, len(words) + 1):
                    text = build_sentinel_input(
                        tokens[lo:hi], target - lo, lowercase=False,
                        whitespace=whitespace)
                    body = (text.replace("<extra_id_0>", "")
                                .replace("<extra_id_1>", ""))
                    assert len(body.encode("utf-8")) + 3 == encoded_length(
                        lengths, lo, hi, target, whitespace=whitespace)


def test_context_stats_totals_are_consistent():
    stats = ContextStats(full_context_targets=3, windowed_targets=4)
    data = stats.to_dict()
    assert data["completed_targets"] == 7
    assert data["context_policy"] == CONTEXT_POLICY_VERSION


# ---------------------------------------------------------------------------
# Inventory, shards, resume and merge
#
# No model: shard outputs are fabricated so the commit/resume rules can be
# driven into states a real run only reaches by crashing.
# ---------------------------------------------------------------------------

from mlnorm import bulk_tokens as bt  # noqa: E402

CONFIG = {
    "policy_id": "test",
    "context_policy": {"max_encoded_length": 512},
    "shard": {"max_records": 3, "max_slots": 10},
    "execution": {"batch_sentences": 1, "require_ids": True, "order": "input"},
    "models": {"de": {"model": "ufal/byt5-small-multilexnorm2021-de",
                      "revision": "d" * 40}},
    "blocked_models": {"vi": {"model": "hadung1802/ufal-vi",
                              "reason": "different toolchain generation"}},
}


def _corpus(root: Path, name: str, lang: str, records: list[list[str]]) -> Path:
    d = root / name / "task"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"lang": lang}), encoding="utf-8")
    path = d / "train.csv.tokens.jsonl"
    path.write_text("".join(
        json.dumps({"sentence_idx": i, "tokens": toks}, ensure_ascii=False) + "\n"
        for i, toks in enumerate(records)), encoding="utf-8")
    return path


@pytest.fixture
def planned(tmp_path: Path):
    root = tmp_path / "raw"
    _corpus(root, "DS", "de", [["a", "b"], ["c"], ["d", "e", "f"],
                               ["g"], ["h", "i"], ["j"]])
    _corpus(root, "VIDS", "vi", [["x"], ["y"]])
    run_dir = tmp_path / "run"
    plan = bt.build_plan(root, run_dir, CONFIG)
    return {"root": root, "run_dir": run_dir, "plan": plan}


class TestPlanAndInventory:
    def test_blocked_language_stays_in_the_expected_total(self, planned):
        """A blocked model must not shrink what the run is expected to produce."""
        plan = planned["plan"]
        assert plan["expected"]["files"] == 2
        assert plan["runnable"]["files"] == 1
        assert plan["blocked"]["files"] == 1
        # Its records still count toward the whole-run expectation.
        assert plan["expected"]["records"] == 8
        assert plan["runnable"]["records"] == 6

    def test_shards_cover_every_record_exactly_once(self, planned):
        entries = bt.load_inventory(planned["run_dir"])
        de = [e for e in entries if e.lang == "de"][0]
        covered = []
        for spec in sorted(de.shards, key=lambda s: s.start_record):
            covered.extend(range(spec.start_record, spec.end_record))
        assert covered == list(range(de.n_records))

    def test_shard_limits_are_respected(self, planned):
        entries = bt.load_inventory(planned["run_dir"])
        de = [e for e in entries if e.lang == "de"][0]
        for spec in de.shards:
            assert spec.n_records <= CONFIG["shard"]["max_records"]

    def test_file_ids_do_not_collide_across_datasets(self, planned):
        entries = bt.load_inventory(planned["run_dir"])
        # Both corpora use the same basename; ids must still differ.
        assert len({e.file_id for e in entries}) == len(entries)
        assert all(e.rel_path.endswith("train.csv.tokens.jsonl") for e in entries)

    def test_plan_refuses_an_existing_run_dir(self, tmp_path):
        root = tmp_path / "raw"
        _corpus(root, "DS", "de", [["a"]])
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        with pytest.raises(bt.BulkError, match="already exists"):
            bt.build_plan(root, run_dir, CONFIG)

    def test_duplicate_ids_are_rejected_before_any_gpu_time(self, tmp_path):
        root = tmp_path / "raw"
        d = root / "DS" / "task"
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"lang": "de"}))
        (d / "train.csv.tokens.jsonl").write_text(
            json.dumps({"sentence_idx": 0, "tokens": ["a"]}) + "\n"
            + json.dumps({"sentence_idx": 0, "tokens": ["b"]}) + "\n")
        with pytest.raises(bt.BulkError, match="duplicate"):
            bt.build_plan(root, tmp_path / "run", CONFIG)

    def test_missing_meta_blocks_the_file_rather_than_guessing(self, tmp_path):
        root = tmp_path / "raw"
        d = root / "DS" / "task"
        d.mkdir(parents=True)
        (d / "train.csv.tokens.jsonl").write_text(
            json.dumps({"sentence_idx": 0, "tokens": ["a"]}) + "\n")
        plan = bt.build_plan(root, tmp_path / "run", CONFIG)
        assert plan["blocked"]["files"] == 1
        assert plan["expected"]["files"] == 1


class TestSplitSelection:
    @pytest.mark.parametrize("name,selected", [
        ("dev.tokens.jsonl", True),
        ("dev.csv.tokens.jsonl", True),
        ("dev.conllu.tokens.jsonl", True),
        ("2-dev.csv.tokens.jsonl", True),
        ("train.csv.tokens.jsonl", False),
        ("3-test.csv.tokens.jsonl", False),
        ("developer.csv.tokens.jsonl", False),
        ("train-dev.csv.tokens.jsonl", False),
    ])
    def test_exact_basename_match_not_directory_or_substring(self, tmp_path, name, selected):
        root = tmp_path / "raw"
        path = _corpus(root, "dev-dataset", "de", [["a"]])
        path.rename(path.with_name(name))
        entries = bt.discover(root, CONFIG, splits=["dev"])
        assert [Path(e.abs_path).name for e in entries] == ([name] if selected else [])

    def test_no_filter_keeps_unrecognized_names(self, tmp_path):
        root = tmp_path / "raw"
        path = _corpus(root, "DS", "de", [["a"]])
        path.with_name("custom.tokens.jsonl").write_bytes(path.read_bytes())
        plan = bt.build_plan(root, tmp_path / "run", CONFIG)
        assert plan["expected"]["files"] == 2
        assert plan["selection"] == {"splits": None}

    def test_multiple_splits_are_pinned_and_excluded_records_not_read(self, tmp_path):
        root, run_dir = tmp_path / "raw", tmp_path / "run"
        path = _corpus(root, "DS", "de", [["a", "b"]])
        for name in ("2-dev.csv.tokens.jsonl", "test.conllu.tokens.jsonl"):
            path.with_name(name).write_bytes(path.read_bytes())
        path.write_text("invalid JSON in excluded train\n")
        plan = bt.build_plan(root, run_dir, CONFIG, splits=[" Dev ", "test", "dev"])
        assert plan["selection"] == {"splits": ["dev", "test"]}
        assert plan["expected"] == {"files": 2, "records": 2, "slots": 4, "shards": 2}
        assert len(bt.load_inventory(run_dir)) == 2
        assert bt.collect_status(run_dir)["selection"] == plan["selection"]
        assert bt.verify(run_dir)["selection"] == plan["selection"]

    @pytest.mark.parametrize("splits", [[], ["deev"], [""], "dev"])
    def test_invalid_selection_fails_before_creating_run(self, tmp_path, splits):
        run_dir = tmp_path / "run"
        with pytest.raises(bt.BulkError, match="split"):
            bt.build_plan(tmp_path / "raw", run_dir, CONFIG, splits=splits)
        assert not run_dir.exists()

    def test_no_matching_file_fails_before_creating_run(self, tmp_path):
        root, run_dir = tmp_path / "raw", tmp_path / "run"
        _corpus(root, "DS", "de", [["a"]])
        with pytest.raises(bt.BulkError, match="no .*splits=dev"):
            bt.build_plan(root, run_dir, CONFIG, splits=["dev"])
        assert not run_dir.exists()

    def test_selected_blocked_model_is_still_counted(self, tmp_path):
        root = tmp_path / "raw"
        path = _corpus(root, "DS", "vi", [["a"]])
        path.rename(path.with_name("dev.tokens.jsonl"))
        plan = bt.build_plan(root, tmp_path / "run", CONFIG, splits=["dev"])
        assert plan["expected"]["files"] == plan["blocked"]["files"] == 1
        assert plan["runnable"]["files"] == 0

    def test_dev_only_can_complete_without_train_or_test_outputs(self, tmp_path):
        root, run_dir = tmp_path / "raw", tmp_path / "run"
        path = _corpus(root, "DS", "de", [["a", "b"], ["c"]])
        original = path.read_bytes()
        path.with_name("dev.csv.tokens.jsonl").write_bytes(original)
        path.with_name("test.csv.tokens.jsonl").write_bytes(original)
        plan = bt.build_plan(root, run_dir, CONFIG, splits=["dev"])
        [entry] = bt.load_inventory(run_dir)
        for spec in entry.shards:
            _commit(run_dir, entry, spec, tokens_for=lambda ts: [t.upper() for t in ts])
        assert bt.merge_file(run_dir, entry, plan) is not None
        status = bt.collect_status(run_dir)
        assert status["run_complete"] and status["coverage"] == 1
        result = bt.verify(run_dir)
        assert result["verified"] and result["files_expected"] == 1
        assert result["selection"] == status["selection"] == {"splits": ["dev"]}
        assert [p.name for p in (run_dir / "outputs").rglob("*.jsonl")] == [
            "dev.csv.tokens.jsonl"]
        assert path.read_bytes() == original
        assert path.with_name("test.csv.tokens.jsonl").read_bytes() == original


def _commit(run_dir: Path, entry, spec, *, tokens_for, state="done"):
    """Fabricate a finished shard the way run_shard would leave it."""
    d = bt.shard_dir(run_dir, spec)
    d.mkdir(parents=True, exist_ok=True)
    output = d / "output.tokens.jsonl"
    rows = []
    source = [json.loads(l) for l in
              Path(entry.abs_path).read_text().splitlines()]
    for record in source[spec.start_record:spec.end_record]:
        rows.append({"sentence_idx": record["sentence_idx"],
                     "tokens": tokens_for(record["tokens"])})
    output.write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest = {"state": state, "shard_id": spec.shard_id,
                "file_id": spec.file_id, "n_records": len(rows),
                "n_slots": sum(len(r["tokens"]) for r in rows),
                "changed_slots": 0, "empty_slots": 0,
                "output_sha256": bt.sha256_file(output)}
    (d / "manifest.json").write_text(json.dumps(manifest))
    return d


class TestShardStateAndResume:
    def test_output_without_manifest_is_not_done(self, planned):
        """A crash between writing output and committing the manifest.

        The file looks complete. Treating it as done would publish a shard
        nothing ever checked.
        """
        run_dir = planned["run_dir"]
        entry = [e for e in bt.load_inventory(run_dir) if e.lang == "de"][0]
        spec = entry.shards[0]
        d = bt.shard_dir(run_dir, spec)
        d.mkdir(parents=True)
        (d / "output.tokens.jsonl").write_text(
            json.dumps({"sentence_idx": 0, "tokens": ["a", "b"]}) + "\n")
        assert bt.shard_state(run_dir, spec) == "pending"

    def test_tampered_output_is_not_done(self, planned):
        run_dir = planned["run_dir"]
        entry = [e for e in bt.load_inventory(run_dir) if e.lang == "de"][0]
        spec = entry.shards[0]
        d = _commit(run_dir, entry, spec, tokens_for=lambda t: list(t))
        assert bt.shard_state(run_dir, spec) == "done"
        (d / "output.tokens.jsonl").write_text(
            json.dumps({"sentence_idx": 0, "tokens": ["TAMPERED"]}) + "\n")
        assert bt.shard_state(run_dir, spec) == "corrupt"

    def test_committed_shard_is_skipped(self, planned):
        run_dir = planned["run_dir"]
        entry = [e for e in bt.load_inventory(run_dir) if e.lang == "de"][0]
        _commit(run_dir, entry, entry.shards[0], tokens_for=lambda t: list(t))
        assert bt.shard_state(run_dir, entry.shards[0]) == "done"
        assert bt.shard_state(run_dir, entry.shards[1]) == "pending"

    def test_failed_shard_does_not_break_a_done_one(self, planned):
        run_dir = planned["run_dir"]
        entry = [e for e in bt.load_inventory(run_dir) if e.lang == "de"][0]
        _commit(run_dir, entry, entry.shards[0], tokens_for=lambda t: list(t))
        d = bt.shard_dir(run_dir, entry.shards[1])
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.json").write_text(json.dumps(
            {"state": "failed", "error": "boom"}))
        assert bt.shard_state(run_dir, entry.shards[0]) == "done"
        assert bt.shard_state(run_dir, entry.shards[1]) == "failed"


class TestMergeAndStatus:
    def test_merge_waits_for_every_shard(self, planned):
        run_dir, plan = planned["run_dir"], planned["plan"]
        entry = [e for e in bt.load_inventory(run_dir) if e.lang == "de"][0]
        _commit(run_dir, entry, entry.shards[0], tokens_for=lambda t: list(t))
        assert bt.merge_file(run_dir, entry, plan) is None

    def test_merge_restores_planned_record_order(self, planned):
        run_dir, plan = planned["run_dir"], planned["plan"]
        entry = [e for e in bt.load_inventory(run_dir) if e.lang == "de"][0]
        for spec in entry.shards:
            _commit(run_dir, entry, spec, tokens_for=lambda t: [x.upper() for x in t])
        final = bt.merge_file(run_dir, entry, plan)
        assert final is not None
        produced = [json.loads(l) for l in final.read_text().splitlines()]
        source = [json.loads(l) for l in Path(entry.abs_path).read_text().splitlines()]
        assert [r["sentence_idx"] for r in produced] == \
               [r["sentence_idx"] for r in source]
        assert [len(r["tokens"]) for r in produced] == \
               [len(r["tokens"]) for r in source]

    def test_status_is_incomplete_while_a_language_is_blocked(self, planned):
        run_dir, plan = planned["run_dir"], planned["plan"]
        entry = [e for e in bt.load_inventory(run_dir) if e.lang == "de"][0]
        for spec in entry.shards:
            _commit(run_dir, entry, spec, tokens_for=lambda t: list(t))
        bt.merge_file(run_dir, entry, plan)
        status = bt.write_status(run_dir)
        # Every runnable shard is done, yet the run is not complete.
        assert status["shards"]["blocked"] >= 1
        assert status["run_complete"] is False
        assert status["linguistic_quality"] == "not_assessed"

    def test_verify_reports_the_earliest_specific_reason(self, planned):
        """With nothing run, the complaint is unrun shards, not a missing file.

        Ordering matters: "no final output" would be true but uninformative, and
        would read the same whether the run had not started or had silently
        lost its work.
        """
        result = bt.verify(planned["run_dir"])
        assert result["verified"] is False
        assert any("not done" in p["problem"] for p in result["problems"])

    def test_verify_rejects_a_deleted_output_after_a_real_merge(self, planned):
        run_dir, plan = planned["run_dir"], planned["plan"]
        entry = [e for e in bt.load_inventory(run_dir) if e.lang == "de"][0]
        for spec in entry.shards:
            _commit(run_dir, entry, spec, tokens_for=lambda t: list(t))
        final = bt.merge_file(run_dir, entry, plan)
        # The de file verifies before the output is removed.
        assert not any(p["rel_path"] == entry.rel_path
                       for p in bt.verify(run_dir)["problems"])
        final.unlink()
        result = bt.verify(run_dir)
        assert any("no final output" in p["problem"]
                   for p in result["problems"] if p["rel_path"] == entry.rel_path)

    def test_verify_rejects_raw_copied_into_the_output(self, planned):
        """A copy of RAW has exactly the right shape and must still fail.

        The shards here genuinely change the tokens, so RAW is *not* the
        correct output and substituting it is a real tamper rather than a
        coincidentally identical file.
        """
        run_dir, plan = planned["run_dir"], planned["plan"]
        entry = [e for e in bt.load_inventory(run_dir) if e.lang == "de"][0]
        for spec in entry.shards:
            _commit(run_dir, entry, spec,
                    tokens_for=lambda t: [x.upper() for x in t])
        final = bt.merge_file(run_dir, entry, plan)
        final.write_bytes(Path(entry.abs_path).read_bytes())
        result = bt.verify(run_dir)
        assert any("checksum" in p["problem"]
                   for p in result["problems"] if p["rel_path"] == entry.rel_path)

    def test_merge_refuses_to_write_through_a_symlink_into_raw(self, planned, tmp_path):
        """outputs/DS -> raw/DS must not let a merge rewrite the corpus."""
        import hashlib
        run_dir, plan = planned["run_dir"], planned["plan"]
        entry = [e for e in bt.load_inventory(run_dir) if e.lang == "de"][0]
        source = Path(entry.abs_path)
        before = hashlib.sha256(source.read_bytes()).hexdigest()
        os.symlink(source.parent.parent, run_dir / "outputs" / entry.dataset)
        for spec in entry.shards:
            _commit(run_dir, entry, spec,
                    tokens_for=lambda t: [x.upper() for x in t])
        with pytest.raises(bt.BulkError, match="inside the corpus"):
            bt.merge_file(run_dir, entry, plan)
        assert hashlib.sha256(source.read_bytes()).hexdigest() == before

    def test_resume_refuses_a_done_shard_from_different_code(self, planned):
        run_dir = planned["run_dir"]
        entry = [e for e in bt.load_inventory(run_dir) if e.lang == "de"][0]
        spec = entry.shards[0]
        d = _commit(run_dir, entry, spec, tokens_for=lambda t: list(t))
        manifest = json.loads((d / "manifest.json").read_text())
        manifest["plan_source_hashes"] = {"runners.py": "0" * 64}
        manifest["context_policy"] = planned["plan"]["context_policy"]
        manifest["max_encoded_length"] = planned["plan"]["max_encoded_length"]
        (d / "manifest.json").write_text(json.dumps(manifest))
        reason = bt.reusable_shard(run_dir, spec, planned["plan"])
        assert reason is not None and "different code" in reason

    def test_resume_accepts_a_shard_from_matching_code(self, planned):
        run_dir, plan = planned["run_dir"], planned["plan"]
        entry = [e for e in bt.load_inventory(run_dir) if e.lang == "de"][0]
        spec = entry.shards[0]
        d = _commit(run_dir, entry, spec, tokens_for=lambda t: list(t))
        manifest = json.loads((d / "manifest.json").read_text())
        manifest["plan_source_hashes"] = bt.source_hashes()
        manifest["context_policy"] = plan["context_policy"]
        manifest["max_encoded_length"] = plan["max_encoded_length"]
        (d / "manifest.json").write_text(json.dumps(manifest))
        assert bt.reusable_shard(run_dir, spec, plan) is None


class TestRunLock:
    """Only one coordinator may write a run.

    The failure this prevents is two workers interleaving shard commits into
    one run directory, which produces a manifest set that describes neither.
    """

    def test_concurrent_acquirers_get_exactly_one_winner(self, tmp_path):
        import multiprocessing as mp

        def worker(d, q):
            import sys as _sys
            _sys.path.insert(0, str(REPO / "src"))
            from mlnorm.bulk_tokens import BulkError, RunLock
            import time as _time
            try:
                lock = RunLock(Path(d))
                lock.__enter__()
                _time.sleep(0.3)
                q.put("acquired")
                lock.__exit__()
            except BulkError:
                q.put("refused")

        ctx = mp.get_context("fork")
        q = ctx.Queue()
        procs = [ctx.Process(target=worker, args=(str(tmp_path), q))
                 for _ in range(8)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        results = [q.get() for _ in range(8)]
        assert results.count("acquired") == 1, results

    def test_a_dead_owners_lock_is_reclaimed(self, tmp_path):
        """A killed run must not leave the directory permanently unusable."""
        (tmp_path / "run.lock").write_text(
            json.dumps({"pid": 999999, "started": "x"}))
        with bt.RunLock(tmp_path):
            pass
        assert not (tmp_path / "run.lock").exists()

    def test_an_unreadable_lock_is_not_assumed_stale(self, tmp_path):
        """A half-written lock must not be deleted as though its owner died."""
        (tmp_path / "run.lock").write_text("{not json")
        with pytest.raises(bt.BulkError, match="already locked"):
            with bt.RunLock(tmp_path):
                pass
        assert (tmp_path / "run.lock").exists()


class TestContextTelemetry:
    def test_backend_accumulates_across_calls_and_resets_on_take(self):
        from mlnorm.backends.ufal.backend import UfalBackend
        from mlnorm.backends.ufal.input_construction import ContextStats

        backend = UfalBackend.__new__(UfalBackend)
        backend._context_stats = None
        assert backend.take_context_stats() is None
        backend._context_stats = ContextStats(full_context_targets=2)
        backend._context_stats.merge(ContextStats(windowed_targets=3))
        taken = backend.take_context_stats()
        assert taken["full_context_targets"] == 2
        assert taken["windowed_targets"] == 3
        assert taken["completed_targets"] == 5
        # Taken, not read: the next shard must not inherit these.
        assert backend.take_context_stats() is None

    def test_status_reports_the_windowed_ratio(self, planned):
        run_dir, plan = planned["run_dir"], planned["plan"]
        entry = [e for e in bt.load_inventory(run_dir) if e.lang == "de"][0]
        for i, spec in enumerate(entry.shards):
            d = _commit(run_dir, entry, spec, tokens_for=lambda t: list(t))
            manifest = json.loads((d / "manifest.json").read_text())
            manifest["context_stats"] = {"full_context_targets": 3,
                                         "windowed_targets": 1}
            (d / "manifest.json").write_text(json.dumps(manifest))
        status = bt.collect_status(run_dir)
        n = len(entry.shards)
        assert status["full_context_targets"] == 3 * n
        assert status["windowed_targets"] == 1 * n
        assert status["windowed_ratio"] == pytest.approx(0.25)


class TestDeclaredConfigIsEnforced:
    """The plan's declaration must reach the loader and be checked after load.

    Before this, the YAML's compatibility block and every pinned revision were
    decorative: the loader fell back to hardcoded values, and the manifest
    recorded the request rather than what ran.
    """

    PLAN = {
        "models": {"de": {"model": "ufal/byt5-small-multilexnorm2021-de",
                          "revision": "d" * 40}},
        "default_compatibility": {"whitespace": "legacy",
                                  "target_format": "plain",
                                  "sentinel_id_0_model": 383},
        "execution": {},
        "max_encoded_length": 512,
    }

    class _FakeNormalizer:
        def __init__(self, runtime):
            self._runtime = runtime

        def _ensure_backend(self):
            runtime = self._runtime

            class _Backend:
                def describe_source(self, lang):
                    return runtime

            return _Backend()

    def _runtime(self, **over):
        base = {"path": "ufal/byt5-small-multilexnorm2021-de",
                "revision": "d" * 40, "whitespace": "legacy",
                "target_format": "plain", "sentinel_id_0_model": 383}
        base.update(over)
        return base

    def test_matching_bundle_is_accepted_and_returned(self):
        runtime = bt.verify_loaded_bundle(
            self._FakeNormalizer(self._runtime()), "de", self.PLAN)
        assert runtime["revision"] == "d" * 40

    @pytest.mark.parametrize("field,value", [
        ("revision", "f" * 40),
        ("whitespace", "spaced"),
        ("target_format", "span"),
        ("sentinel_id_0_model", 259),
        ("path", "ufal/byt5-small-multilexnorm2021-nl"),
    ])
    def test_any_mismatch_stops_the_run(self, field, value):
        with pytest.raises(bt.ProvenanceError):
            bt.verify_loaded_bundle(
                self._FakeNormalizer(self._runtime(**{field: value})),
                "de", self.PLAN)

    def test_no_loaded_checkpoint_is_a_provenance_failure(self):
        with pytest.raises(bt.ProvenanceError, match="no loaded checkpoint"):
            bt.verify_loaded_bundle(
                self._FakeNormalizer(None), "de", self.PLAN)

    def test_build_normalizer_refuses_to_default_the_convention(self):
        plan = {"models": {"de": {"model": "m", "revision": "d" * 40}},
                "execution": {}, "max_encoded_length": 512}
        with pytest.raises(bt.BulkError, match="declares no"):
            bt.build_normalizer(plan, "de", "cpu")

    def test_plan_persists_the_declared_compatibility(self, tmp_path):
        root = tmp_path / "raw"
        _corpus(root, "DS", "de", [["a"]])
        config = dict(CONFIG)
        config["default_compatibility"] = {"whitespace": "spaced",
                                           "target_format": "span",
                                           "sentinel_id_0_model": 259}
        plan = bt.build_plan(root, tmp_path / "run", config)
        assert plan["default_compatibility"]["whitespace"] == "spaced"


class TestRetryPolicyAndShardTelemetry:
    @pytest.mark.parametrize("ceiling", [True, 0, -1, 1, "512", 512.0, 16])
    def test_plan_refuses_invalid_decode_ceiling_before_writing(self, tmp_path, ceiling):
        root = tmp_path / "raw"
        _corpus(root, "DS", "de", [["token"]])
        config = {**CONFIG, "execution": {"decoder_retry_max_length": ceiling}}
        with pytest.raises(bt.BulkError, match="decoder_retry_max_length"):
            bt.build_plan(root, tmp_path / "run", config)
        assert not (tmp_path / "run").exists()

    def test_plan_and_normalizer_forward_decode_policy(self, tmp_path, monkeypatch):
        import mlnorm.normalizer as normalizer
        root = tmp_path / "raw"
        _corpus(root, "DS", "de", [["token"]])
        config = {**CONFIG, "execution": {"decoder_retry_max_length": 512},
                  "default_compatibility": {"whitespace": "legacy",
                                            "target_format": "plain",
                                            "sentinel_id_0_model": 383}}
        plan = bt.build_plan(root, tmp_path / "run", config)
        monkeypatch.setattr(normalizer, "Normalizer", lambda **kwargs: kwargs)
        kwargs = bt.build_normalizer(plan, "de", "cpu")
        assert kwargs['backend_config']['decoder_retry_max_length'] == 512
        assert json.loads((tmp_path / "run/plan.json").read_text())['execution'][
            'decoder_retry_max_length'] == 512

    def test_resume_refuses_a_changed_decode_policy(self, planned):
        entry = next(e for e in bt.load_inventory(planned['run_dir']) if e.lang == 'de')
        spec = entry.shards[0]
        d = _commit(planned['run_dir'], entry, spec, tokens_for=list)
        data = json.loads((d / 'manifest.json').read_text())
        data['plan_source_hashes'] = bt.source_hashes()
        data['context_policy'] = planned['plan']['context_policy']
        data['max_encoded_length'] = planned['plan']['max_encoded_length']
        data['decoder_retry_max_length'] = 128
        (d / 'manifest.json').write_text(json.dumps(data))
        plan = {**planned['plan'], 'execution': {'decoder_retry_max_length': 512}}
        assert 'decoder_retry_max_length' in bt.reusable_shard(planned['run_dir'], spec, plan)

    def test_runtime_must_report_the_requested_decode_policy(self):
        helper = TestDeclaredConfigIsEnforced()
        plan = {**helper.PLAN, 'execution': {'decoder_retry_max_length': 512}}
        with pytest.raises(bt.ProvenanceError, match='decoder_retry_max_length'):
            bt.verify_loaded_bundle(helper._FakeNormalizer(helper._runtime()), 'de', plan)
        runtime = helper._runtime(decoder_retry_max_length=512)
        assert bt.verify_loaded_bundle(helper._FakeNormalizer(runtime), 'de', plan) == runtime

    @pytest.mark.parametrize('error_type', [RuntimeError, KeyboardInterrupt])
    def test_failed_shard_counters_do_not_leak_to_next_success(self, planned, monkeypatch, error_type):
        from types import SimpleNamespace
        from mlnorm.backends.ufal.backend import UfalBackend
        import mlnorm.runners as runners
        backend = UfalBackend()
        backend._context_stats = ContextStats(full_context_targets=999)
        nz = SimpleNamespace(_ensure_backend=lambda: backend)
        runtime = TestDeclaredConfigIsEnforced()._runtime()
        backend.describe_source = lambda lang: runtime
        entry = next(e for e in bt.load_inventory(planned['run_dir']) if e.lang == 'de')
        offsets = bt.scan_file(Path(entry.abs_path))['offsets']
        failed, good = entry.shards
        attempt = 0

        def normalize(nz, source, output, **kwargs):
            nonlocal attempt
            attempt += 1
            assert backend._context_stats is None
            rows = [json.loads(l) for l in Path(source).read_text().splitlines()]
            slots = sum(len(r['tokens']) for r in rows)
            backend._context_stats = ContextStats(full_context_targets=slots)
            if attempt == 1:
                raise error_type('failed after accumulating some targets')
            Path(output).write_text(Path(source).read_text())

        monkeypatch.setattr(runners, 'normalize_tokens_file', normalize)
        with pytest.raises(error_type):
            bt.run_shard(nz, planned['run_dir'], entry, failed, planned['plan'], offsets)
        assert backend.take_context_stats() is None
        assert not (bt.shard_dir(planned['run_dir'], failed) / 'manifest.json').exists()
        manifest = bt.run_shard(nz, planned['run_dir'], entry, good, planned['plan'], offsets)
        assert manifest['context_stats']['completed_targets'] == manifest['n_slots'] == good.n_slots
        assert backend.take_context_stats() is None
        status = bt.collect_status(planned['run_dir'])
        assert status['full_context_targets'] == status['slots_completed'] == good.n_slots

    def test_bad_telemetry_cannot_be_committed(self, planned, monkeypatch):
        from types import SimpleNamespace
        from mlnorm.backends.ufal.backend import UfalBackend
        import mlnorm.runners as runners
        backend = UfalBackend()
        backend.describe_source = lambda lang: TestDeclaredConfigIsEnforced()._runtime()
        nz = SimpleNamespace(_ensure_backend=lambda: backend)
        entry = next(e for e in bt.load_inventory(planned['run_dir']) if e.lang == 'de')
        spec = entry.shards[0]
        offsets = bt.scan_file(Path(entry.abs_path))['offsets']

        def normalize(nz, source, output, **kwargs):
            backend._context_stats = ContextStats(full_context_targets=spec.n_slots + 1)
            Path(output).write_text(Path(source).read_text())

        monkeypatch.setattr(runners, 'normalize_tokens_file', normalize)
        with pytest.raises(bt.BulkError, match='context telemetry'):
            bt.run_shard(nz, planned['run_dir'], entry, spec, planned['plan'], offsets)
        assert backend.take_context_stats() is None
        assert not (bt.shard_dir(planned['run_dir'], spec) / 'manifest.json').exists()
