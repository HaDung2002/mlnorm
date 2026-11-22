"""Context-dependent gold observations must not become context-free MFR rules.

The defect: ``resources/multilexnorm++/en/test.norm`` writes the merge
``ya self → yourself`` as::

    ya      yourself
    self    <empty>

Read as independent pairs, that taught the dictionary ``self → ""`` (1/1, score
1.0) and put ``yourself`` among ``ya``'s alternatives. MFR looks the table up
before checking the vocabulary, so the standard word ``self`` was deleted
everywhere — 22 UD_English-EWT slots — with or without punctuation stripping.

Two guards, each tested here through the real builder, backend, Normalizer and
runner:

* build policy ``context_free_v1`` withholds merge-like head/tail groups and
  unpaired empty targets from the lookup statistics, with provenance;
* runtime ``empty_target_policy="copy"`` never emits a table's empty result.

No GPU, checkpoint or full corpus is needed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from mlnorm import Normalizer
from mlnorm.backend import BackendContractError, TokenPrediction
from mlnorm.backends.mfr import (
    EMPTY_TARGET_BLOCKED_SOURCE,
    MfrBackend,
)
from mlnorm.dict_build import build_dict
from mlnorm.dict_provenance import (
    ContaminatedArtifactError,
    MIXED_OBSERVATION_POLICY,
    chain_observation_policy,
    verify_provenance,
)
from mlnorm.dict_sources.multilexnorm import MultiLexNormSource
from mlnorm.dict_sources.observation_policy import (
    POLICY_CONTEXT_FREE,
    POLICY_INDEPENDENT,
    REASON_MERGE_HEAD,
    REASON_MERGE_TAIL,
    REASON_UNPAIRED_EMPTY,
    classify_sentence,
)
from mlnorm.dictionary import NormDict
from mlnorm.norm_data import (
    GoldStatus,
    MaskedDataError,
    iter_gold_pairs,
    iter_norm_lines,
    iter_norm_sentences,
    scan_norm_file,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

#: The real merge, plus independent evidence for both of its tokens.
GOLD = (
    "go\tgo\nfuck\tfuck\nya\tyourself\nself\t\n...\t...\n\n"   # merge-like group
    "i\ti\nlove\tlove\nya\tyou\n\n"                              # independent: ya → you
    "ya\tyou\nthere\tthere\n\n"                                  # independent: ya → you
    "see\tsee\nya\tya\n\n"                                       # independent: ya → ya
    "my\tmy\nself\tself\n\n"                                     # independent: self → self
    "u\tyou\nr\tare\ngonna\tgoing to\n\n"                        # ordinary mappings
)


def _write(tmp_path: Path, text: str, name: str = "train.norm") -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def _build(path: str, policy: str, **kwargs) -> NormDict:
    source = MultiLexNormSource(
        paths={"en": [path]}, observation_policy=policy, **kwargs)
    return build_dict("en", [source])


def _save(nd: NormDict, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "en.normdict.json"
    nd.save(str(path))
    return directory


def _normalizer(normdict_dir: Path, **config) -> Normalizer:
    return Normalizer(lang="en", backend="mfr", backend_config={
        "normdict_dir": str(normdict_dir), **config,
    })


def _run(nz: Normalizer, tokens: list[str], strip: bool = True):
    out, alignment = nz.normalize_tokens([tokens], lang="en", strip_punct=strip)
    sources = [t["candidate_source"] for t in alignment[0]["tokens"]]
    return out[0], sources


@pytest.fixture
def old_artifact(tmp_path: Path) -> Path:
    """An artifact built the historical way, with ``self`` in the vocabulary.

    Reproduces the released state: an empty 1/1 mapping for a standard word.
    """
    nd = _build(_write(tmp_path, "ya\tyourself\nself\t\n\n"), POLICY_INDEPENDENT)
    nd.add_vocab("self", 320)
    assert nd.lookup("self").norm == "" and nd.is_known("self")
    return _save(nd, tmp_path / "old")


@pytest.fixture
def new_artifact(tmp_path: Path) -> Path:
    nd = _build(_write(tmp_path, GOLD), POLICY_CONTEXT_FREE)
    nd.add_vocab("self", 320)
    return _save(nd, tmp_path / "new")


# ---------------------------------------------------------------------------
# 1–3. The builder
# ---------------------------------------------------------------------------

class TestBuilder:
    def test_no_unconditional_deletion_rule_is_created(self, tmp_path):
        """(1) ``self → ""`` from a merge tail is not learned as a rule."""
        nd = _build(_write(tmp_path, "ya\tyourself\nself\t\n\n"), POLICY_CONTEXT_FREE)
        assert nd.lookup("self") is None
        assert nd.empty_target_entries() == []

    def test_the_merge_head_is_withheld_too(self, tmp_path):
        """(2) Dropping only the tail would leave ``ya → yourself`` behind.

        Here the head *wins* under the old policy, so the half-fix produces
        exactly the failure the task describes.
        """
        text = "ya\tyourself\nself\t\n\nya\tya\n\n"
        legacy = _build(_write(tmp_path, text, "a.norm"), POLICY_INDEPENDENT)
        assert legacy.lookup("ya").norm == "yourself"          # 1 of 2, first seen
        fixed = _build(_write(tmp_path, text, "b.norm"), POLICY_CONTEXT_FREE)
        assert fixed.lookup("ya").norm == "ya"
        assert "yourself" not in fixed.lookup("ya").alternatives

    def test_independent_observations_are_still_counted(self, tmp_path):
        """(3) Other ``ya`` and ``self`` observations keep their counts."""
        nd = _build(_write(tmp_path, GOLD), POLICY_CONTEXT_FREE)
        ya = nd.lookup("ya")
        assert (ya.norm, ya.count, ya.total) == ("you", 2.0, 3.0)
        assert ya.alternatives == {"ya": 1.0}
        self_entry = nd.lookup("self")
        assert (self_entry.norm, self_entry.count, self_entry.total) == ("self", 1.0, 1.0)
        assert self_entry.alternatives == {}

    def test_counts_are_recomputed_not_carried_over(self, tmp_path):
        """Totals and alternatives shrink by exactly the withheld observations."""
        path = _write(tmp_path, GOLD)
        legacy = _build(path, POLICY_INDEPENDENT)
        fixed = _build(path, POLICY_CONTEXT_FREE)
        assert legacy.lookup("ya").total == 4.0
        assert legacy.lookup("ya").alternatives == {"yourself": 1.0, "ya": 1.0}
        assert fixed.lookup("ya").total == 3.0
        assert legacy.lookup("self").alternatives == {"self": 1.0}
        assert fixed.lookup("self").alternatives == {}

    def test_gold_is_not_rewritten_as_copy(self, tmp_path):
        """No ``self → self`` observation is invented from the empty label."""
        nd = _build(_write(tmp_path, "ya\tyourself\nself\t\n\n"), POLICY_CONTEXT_FREE)
        assert nd.lookup("self") is None           # withheld, not turned into COPY

    def test_ordinary_mappings_and_expansions_survive(self, tmp_path):
        """(7) Non-empty mappings, including a multi-word target, are untouched."""
        nd = _build(_write(tmp_path, GOLD), POLICY_CONTEXT_FREE)
        assert nd.lookup("u").norm == "you"
        assert nd.lookup("r").norm == "are"
        assert nd.lookup("gonna").norm == "going to"


class TestGroupingRule:
    """The classifier: scope, connectors, sentence boundaries."""

    @staticmethod
    def _classify(tmp_path, text):
        path = _write(tmp_path, text)
        out = []
        for s_idx, sent in enumerate(iter_norm_sentences(path)):
            out.append([None if x is None else (x.slot, x.reason, x.head_slot)
                        for x in classify_sentence(sent, sentence_index=s_idx)])
        return out

    def test_non_adjacent_merge_through_punctuation(self, tmp_path):
        """``didn ; t → didn't ; ''`` — the head is two slots back."""
        [sent] = self._classify(tmp_path, "didn\tdidn't\n;\t;\nt\t\n\n")
        assert sent == [(0, REASON_MERGE_HEAD, None), None, (2, REASON_MERGE_TAIL, 0)]

    def test_censored_word_spread_over_several_slots(self, tmp_path):
        text = "s\tseks\n*\t*\ne\t\n*\t*\nk\t\n\n"
        [sent] = self._classify(tmp_path, text)
        assert sent[0] == (0, REASON_MERGE_HEAD, None)
        assert sent[2] == (2, REASON_MERGE_TAIL, 0)
        assert sent[4] == (4, REASON_MERGE_TAIL, 0)
        assert sent[1] is None and sent[3] is None         # separators kept

    def test_sentence_boundary_stops_the_head_search(self, tmp_path):
        """A changed token ending one sentence is never another's head."""
        sents = self._classify(tmp_path, "ya\tyourself\n\nself\t\n\n")
        assert sents[0] == [None]                          # head not claimed
        assert sents[1] == [(0, REASON_UNPAIRED_EMPTY, None)]

    def test_an_unchanged_word_is_not_a_head(self, tmp_path):
        [sent] = self._classify(tmp_path, "met\tmet\ndie\tdie\nje\t\n\n")
        assert sent == [None, None, (2, REASON_UNPAIRED_EMPTY, None)]

    def test_an_unlabelled_neighbour_is_not_a_head(self, tmp_path):
        [sent] = self._classify(tmp_path, "ya\nself\t\n\n")
        assert sent == [None, (1, REASON_UNPAIRED_EMPTY, None)]


# ---------------------------------------------------------------------------
# 8–9. Provenance and label semantics
# ---------------------------------------------------------------------------

class TestProvenance:
    def test_save_load_verify_round_trip(self, tmp_path):
        """(8) Counts, alternatives and provenance survive save → load → verify."""
        nd = _build(_write(tmp_path, GOLD), POLICY_CONTEXT_FREE)
        path = tmp_path / "en.normdict.json"
        nd.save(str(path))
        loaded = NormDict.load(str(path), require_provenance=True)

        assert loaded.lookup("ya").total == 3.0
        assert loaded.lookup("ya").alternatives == {"ya": 1.0}
        [rec] = loaded.provenance.files
        assert rec.observation_policy == POLICY_CONTEXT_FREE
        assert rec.n_accepted + rec.n_excluded == rec.n_observations
        assert rec.n_observations == rec.n_gold + rec.n_empty_target
        assert {x["reason"] for x in rec.excluded} == {
            REASON_MERGE_HEAD, REASON_MERGE_TAIL}
        tail = next(x for x in rec.excluded if x["reason"] == REASON_MERGE_TAIL)
        assert (tail["line"], tail["raw"], tail["gold"], tail["head_slot"]) == (
            4, "self", "", 2)
        assert loaded.verify(require_provenance=True).ok
        assert chain_observation_policy(loaded.provenance) == POLICY_CONTEXT_FREE
        summary = loaded.provenance.policy["sources"]["multilexnorm"]["observations"]
        assert summary["excluded"] == 2 and summary["read"] == rec.n_observations

    @pytest.mark.parametrize("field,value", [
        ("n_accepted", 999), ("n_excluded", 0), ("n_observations", 1),
    ])
    def test_tampered_accounting_fails_verification(self, tmp_path, field, value):
        nd = _build(_write(tmp_path, GOLD), POLICY_CONTEXT_FREE)
        path = tmp_path / "en.normdict.json"
        nd.save(str(path))
        data = json.loads(path.read_text())
        data["_meta"]["provenance"]["files"][0][field] = value
        path.write_text(json.dumps(data))
        loaded = NormDict.load(str(path), verify=False)
        codes = {i.code for i in loaded.verify().errors}
        assert "inconsistent_observation_accounting" in codes

    def test_an_empty_observation_left_in_the_statistics_is_caught(self, tmp_path):
        """Under context_free_v1 every empty observation must be withheld."""
        nd = _build(_write(tmp_path, GOLD), POLICY_CONTEXT_FREE)
        rec = nd.provenance.files[0]
        tail = next(x for x in rec.excluded if x["reason"] == REASON_MERGE_TAIL)
        rec.excluded.remove(tail)
        rec.n_excluded -= 1
        rec.n_accepted += 1
        codes = {i.code for i in verify_provenance(nd.provenance).errors}
        assert "inconsistent_observation_accounting" in codes

    def test_legacy_records_round_trip_unchanged(self, tmp_path):
        """An independent build writes no policy fields on its file records."""
        nd = _build(_write(tmp_path, GOLD), POLICY_INDEPENDENT)
        assert "observation_policy" not in nd.provenance.files[0].to_dict()
        assert chain_observation_policy(nd.provenance) == POLICY_INDEPENDENT

    def test_context_free_build_refuses_an_independent_base(self, tmp_path):
        """A base's counts cannot be un-merged, so layering is refused."""
        base = _build(_write(tmp_path, GOLD, "base.norm"), POLICY_INDEPENDENT)
        source = MultiLexNormSource(
            paths={"en": [_write(tmp_path, "u\tyou\n\n", "more.norm")]},
            observation_policy=POLICY_CONTEXT_FREE)
        with pytest.raises(ContaminatedArtifactError, match="cannot subtract"):
            build_dict("en", [source], base=base)

    def test_unknown_policy_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="observation_policy"):
            MultiLexNormSource(paths={"en": []}, observation_policy="context_free")


class TestLabelSemantics:
    """(9) ``None``, ``""`` and masked files stay distinct."""

    def test_empty_label_and_missing_label_are_distinct(self, tmp_path):
        path = _write(tmp_path, "a\ta\nb\t\nc\n\n")
        lines = list(iter_norm_lines(path))
        assert [x.norm for x in lines] == ["a", "", None]
        assert list(iter_gold_pairs(path)) == [("a", "a"), ("b", "")]
        [sent] = list(iter_norm_sentences(path))
        assert [x.norm for x in sent] == ["a", "", None]

    def test_unlabelled_line_is_not_an_observation(self, tmp_path):
        nd = _build(_write(tmp_path, "a\ta\nb\n\n"), POLICY_CONTEXT_FREE)
        rec = nd.provenance.files[0]
        assert rec.n_observations == 1 and rec.n_excluded == 0

    def test_masked_file_is_still_rejected(self, tmp_path):
        path = _write(tmp_path, "a\t\nb\t\n\n")
        assert scan_norm_file(path).gold_status is GoldStatus.MASKED
        with pytest.raises(MaskedDataError):
            _build(path, POLICY_CONTEXT_FREE, on_masked="error")


# ---------------------------------------------------------------------------
# 4–7, 10. Runtime
# ---------------------------------------------------------------------------

class TestRuntime:
    def test_old_artifact_is_handled_safely(self, old_artifact):
        """(4) The empty mapping for a known word is not emitted."""
        nz = _normalizer(old_artifact, empty_target_policy="copy")
        out, src = _run(nz, ["self"])
        assert out == ["self"] and src == [EMPTY_TARGET_BLOCKED_SOURCE]

    def test_a_perfect_score_does_not_bypass_the_guard(self, old_artifact):
        """(5) ``self → ""`` is 1/1 = 1.0; a confidence threshold cannot stop it."""
        def nz(policy):
            return Normalizer(lang="en", backend="mfr", abstain_below=0.99,
                              backend_config={"normdict_dir": str(old_artifact),
                                              "empty_target_policy": policy})
        out, _ = nz("allow").normalize_tokens([["self"]], lang="en")
        assert out[0] == [""]                        # 1.0 clears any threshold
        out, _ = nz("copy").normalize_tokens([["self"]], lang="en")
        assert out[0] == ["self"]

    @pytest.mark.parametrize("strip", [True, False])
    @pytest.mark.parametrize("token", ["self", "self!", "(self)"])
    def test_punctuation_around_a_blocked_deletion(self, old_artifact, token, strip):
        """(6) The token keeps its punctuation, stripped or not."""
        nz = _normalizer(old_artifact, empty_target_policy="copy")
        out, _ = _run(nz, [token], strip=strip)
        assert out == [token]

    @pytest.mark.parametrize("strip", [True, False])
    @pytest.mark.parametrize("token", ["!", "...", "-", "("])
    def test_punctuation_only_tokens(self, old_artifact, token, strip):
        """(6) Punctuation-only slots are unaffected by the guard."""
        nz = _normalizer(old_artifact, empty_target_policy="copy")
        out, src = _run(nz, [token], strip=strip)
        assert out == [token]
        assert EMPTY_TARGET_BLOCKED_SOURCE not in src

    def test_the_old_failure_under_legacy_semantics(self, old_artifact):
        """(10) ``allow`` keeps the historical behaviour, including its defect."""
        nz = _normalizer(old_artifact, empty_target_policy="allow")
        assert _run(nz, ["self!"])[0] == ["!"]
        assert _run(nz, ["(self)"])[0] == ["()"]
        assert _run(nz, ["ya", "self"])[0] == ["yourself", ""]

    def test_default_is_the_legacy_semantics(self, old_artifact):
        """Nothing changes for callers that do not choose a policy."""
        assert _run(_normalizer(old_artifact), ["self"])[0] == [""]

    def test_new_artifact_under_the_new_policy(self, new_artifact):
        """(2, 7) End to end: no deletion, no half-merge, mappings intact."""
        nz = _normalizer(new_artifact, empty_target_policy="copy",
                         require_observation_policy=POLICY_CONTEXT_FREE)
        assert _run(nz, ["ya", "self"])[0] == ["you", "self"]
        assert _run(nz, ["my", "self"])[0] == ["my", "self"]
        out, src = _run(nz, ["u", "r", "gonna", "go"])
        assert out == ["you", "are", "going to", "go"]      # one slot each
        assert src[:3] == ["lookup", "lookup", "lookup"]

    def test_policy_copy_is_distinguishable_from_known_and_unmapped(
        self, old_artifact,
    ):
        """Policy copy ≠ known standard word ≠ token with no mapping."""
        nz = _normalizer(old_artifact, empty_target_policy="copy")
        out, src = _run(nz, ["self", "yourself", "zzqx"], strip=False)
        assert out == ["self", "yourself", "zzqx"]
        assert src == [EMPTY_TARGET_BLOCKED_SOURCE, "known", "copy"]

    def test_policy_copy_is_distinguishable_from_a_lookup_copy(self, tmp_path):
        """A table that *chooses* the identity reports ``lookup``, not the policy.

        Uses a legacy table: NormDict drops identity entries when it builds
        its lookup table, so there an identity surfaces as ``known`` instead.
        """
        (tmp_path / "mfr_en.json").write_text(
            json.dumps({"self": ["", 1, 1], "hey": ["hey", 2, 2]}))
        nz = Normalizer(lang="en", backend="mfr", backend_config={
            "table_dir": str(tmp_path), "empty_target_policy": "copy"})
        out, src = _run(nz, ["self", "hey"], strip=False)
        assert out == ["self", "hey"]
        assert src == [EMPTY_TARGET_BLOCKED_SOURCE, "lookup"]

    def test_legacy_table_format_is_guarded_too(self, tmp_path):
        (tmp_path / "mfr_en.json").write_text(
            json.dumps({"self": ["", 1, 1], "u": ["you", 3, 3]}))
        nz = Normalizer(lang="en", backend="mfr", backend_config={
            "table_dir": str(tmp_path), "empty_target_policy": "copy"})
        out, src = _run(nz, ["u", "self"])
        assert out == ["you", "self"]
        assert src == ["lookup", EMPTY_TARGET_BLOCKED_SOURCE]

    def test_required_build_policy_refuses_an_old_artifact(self, old_artifact):
        nz = _normalizer(old_artifact, empty_target_policy="copy",
                         require_observation_policy=POLICY_CONTEXT_FREE)
        with pytest.raises(ContaminatedArtifactError, match="context_free_v1"):
            _run(nz, ["self"])

    def test_required_build_policy_refuses_a_mixed_chain(self, tmp_path):
        """A context-free layer does not clean an independent base."""
        base = _build(_write(tmp_path, GOLD, "b.norm"), POLICY_INDEPENDENT)
        source = MultiLexNormSource(
            paths={"en": [_write(tmp_path, "u\tyou\n\n", "m.norm")]},
            observation_policy=POLICY_CONTEXT_FREE)
        nd = build_dict("en", [source], base=base, allow_dirty_base=True)
        assert chain_observation_policy(nd.provenance) == MIXED_OBSERVATION_POLICY
        directory = _save(nd, tmp_path / "mixed")
        nz = _normalizer(directory, require_observation_policy=POLICY_CONTEXT_FREE)
        with pytest.raises(ContaminatedArtifactError):
            _run(nz, ["u"])

    @pytest.mark.parametrize("key,value", [
        ("empty_target_policy", "delete"), ("empty_target_policy", True),
        ("require_observation_policy", "context_free"),
    ])
    def test_invalid_policy_values_fail_before_loading(self, key, value):
        with pytest.raises(ValueError):
            MfrBackend(**{key: value})

    def test_describe_source_records_both_policies(self, new_artifact):
        nz = _normalizer(new_artifact, empty_target_policy="copy",
                         require_observation_policy=POLICY_CONTEXT_FREE)
        _run(nz, ["u"])
        info = nz._ensure_backend().describe_source("en")
        assert info["empty_target_policy"] == "copy"
        assert info["observation_policy"] == POLICY_CONTEXT_FREE
        assert info["required_observation_policy"] == POLICY_CONTEXT_FREE


# ---------------------------------------------------------------------------
# 11. Failures still surface
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode,error", [
    ("raise", RuntimeError),
    ("missing", BackendContractError),
    ("index", BackendContractError),
    ("duplicate", BackendContractError),
])
def test_backend_failures_are_not_hidden_by_the_guard(
    old_artifact, monkeypatch, mode, error,
):
    """(11) The copy policy never stands in for a failed or malformed result."""
    original = MfrBackend.predict

    def broken(self, sentences, lang, options, context=None):
        result = original(self, sentences, lang, options, context)
        if mode == "raise":
            raise RuntimeError("backend exploded")
        if mode == "missing":
            return [preds[:-1] for preds in result]
        if mode == "index":
            return [[TokenPrediction(p.token_index + 5, p.candidates, p.backend)
                     for p in preds] for preds in result]
        return [[preds[0], preds[0]] for preds in result]

    monkeypatch.setattr(MfrBackend, "predict", broken)
    nz = _normalizer(old_artifact, empty_target_policy="copy")
    with pytest.raises(error):
        nz.normalize_tokens([["ya", "self"]], lang="en")


# ---------------------------------------------------------------------------
# 12. Runner
# ---------------------------------------------------------------------------

def _jsonl(path: Path, records: list[dict]) -> str:
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return str(path)


class TestRunner:
    RECORDS = [
        {"sentence_idx": 3, "tokens": ["self", "-", "drove"], "meta": "a"},
        {"sentence_idx": 7, "tokens": ["my", "self!"], "meta": "b"},
        {"sentence_idx": 9, "tokens": ["(self)", "ya", "self"], "meta": "c"},
    ]

    def test_records_ids_slots_and_counters_are_preserved(
        self, old_artifact, tmp_path,
    ):
        from mlnorm.runners import FileReport, normalize_tokens_file

        src = _jsonl(tmp_path / "in.jsonl", self.RECORDS)
        dst = tmp_path / "out.jsonl"
        nz = _normalizer(old_artifact, empty_target_policy="copy")
        rep = FileReport(src, str(dst))
        normalize_tokens_file(nz, src, str(dst), lang="en", strip_punct=True,
                              require_ids=True, batch_sentences=1, report=rep)
        out = [json.loads(line) for line in dst.read_text().splitlines()]
        assert [r["sentence_idx"] for r in out] == [3, 7, 9]
        assert [len(r["tokens"]) for r in out] == [3, 2, 3]
        assert [r["meta"] for r in out] == ["a", "b", "c"]
        assert out[0]["tokens"][0] == "self"
        assert out[1]["tokens"][1] == "self!"
        assert out[2]["tokens"][0] == "(self)"
        assert rep.empty_outputs == 0
        assert rep.backend_counters == {EMPTY_TARGET_BLOCKED_SOURCE: 4}
        assert rep.to_dict()["backend_counters"] == {EMPTY_TARGET_BLOCKED_SOURCE: 4}

    def test_a_failed_file_leaves_no_output_and_leaks_no_counts(
        self, old_artifact, tmp_path, monkeypatch,
    ):
        """Counts from a batch that raised are not charged to the next file."""
        from mlnorm.runners import FileReport, normalize_tokens_file

        dst = tmp_path / "bad.jsonl"
        dst.write_text("previous output\n")
        original = MfrBackend.predict
        calls = {"n": 0}

        def fail_second_batch(self, sentences, lang, options, context=None):
            result = original(self, sentences, lang, options, context)  # counts
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("second batch failed after counting")
            return result

        monkeypatch.setattr(MfrBackend, "predict", fail_second_batch)
        nz = _normalizer(old_artifact, empty_target_policy="copy")
        bad = _jsonl(tmp_path / "bad_in.jsonl", self.RECORDS)
        # strip_punct so that "self!" in the failing batch really is blocked:
        # without a count left behind, this test could not detect a leak.
        with pytest.raises(RuntimeError):
            normalize_tokens_file(nz, bad, str(dst), lang="en", batch_sentences=1,
                                  strip_punct=True,
                                  report=FileReport(bad, str(dst)))
        stale = nz._ensure_backend()._counters[EMPTY_TARGET_BLOCKED_SOURCE]
        assert stale == 1, "the failed batch must leave a count to leak"
        assert dst.read_text() == "previous output\n"        # untouched
        assert not [p for p in os.listdir(tmp_path) if p.endswith(".tmp")]

        monkeypatch.setattr(MfrBackend, "predict", original)
        good = _jsonl(tmp_path / "good_in.jsonl",
                      [{"sentence_idx": 0, "tokens": ["self", "u"]}])
        rep = FileReport(good, str(tmp_path / "good.jsonl"))
        normalize_tokens_file(nz, good, str(tmp_path / "good.jsonl"),
                              lang="en", report=rep)
        assert rep.backend_counters == {EMPTY_TARGET_BLOCKED_SOURCE: 1}


# ---------------------------------------------------------------------------
# C3 through the CLI: dict-build defaults to context_free_v1
# ---------------------------------------------------------------------------

def _dict_build(argv, capsys):
    from mlnorm.cli import main
    try:
        main(["dict-build", "--lang", "en", *argv])
        code = 0
    except SystemExit as exc:
        code = exc.code
    return code, capsys.readouterr().err


class TestDictBuildCliPolicy:
    def test_default_build_is_context_free(self, tmp_path, capsys):
        out = tmp_path / "en.normdict.json"
        code, _ = _dict_build(["--train", _write(tmp_path, GOLD),
                               "--output", str(out)], capsys)
        assert code == 0
        nd = NormDict.load(str(out))
        assert chain_observation_policy(nd.provenance) == POLICY_CONTEXT_FREE
        assert nd.entries["self"].norm == "self"         # the merge tail is no rule

    def test_independent_base_is_refused_and_both_remedies_work(self, tmp_path, capsys):
        base = _save(_build(_write(tmp_path, GOLD, "base.norm"), POLICY_INDEPENDENT),
                     tmp_path / "base") / "en.normdict.json"
        before = base.read_bytes()
        more = _write(tmp_path, "u\tyou\nok\tok\n\n", "more.norm")
        out = tmp_path / "out.normdict.json"

        # Default policy on an independent base: refused, naming both ways out.
        code, err = _dict_build(["--train", more, "--base", str(base),
                                 "--output", str(out)], capsys)
        assert code == 1
        assert "without --base" in err and "--observation-policy independent" in err
        assert not out.exists() and base.read_bytes() == before

        # Way 1: keep the base's build, chosen explicitly.
        code, _ = _dict_build(["--train", more, "--base", str(base),
                               "--observation-policy", "independent",
                               "--output", str(out)], capsys)
        assert code == 0
        kept = NormDict.load(str(out))
        assert chain_observation_policy(kept.provenance) == POLICY_INDEPENDENT
        assert {"ya", "u", "ok"} <= set(kept.entries)       # base entries carried over
        assert base.read_bytes() == before

        # Way 2: rebuild from the equivalent sources without --base.
        rebuilt = tmp_path / "rebuilt.normdict.json"
        code, _ = _dict_build(["--train", _write(tmp_path, GOLD), more,
                               "--output", str(rebuilt)], capsys)
        assert code == 0
        fresh = NormDict.load(str(rebuilt))
        assert chain_observation_policy(fresh.provenance) == POLICY_CONTEXT_FREE
        assert fresh.entries["self"].norm == "self"
