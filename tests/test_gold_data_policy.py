"""
Regression tests for the gold-label / split policy.

Covers the contamination path found in the MFR masked-test audit: unlabelled
benchmark data being counted as supervision, turning ordinary words into
deletion rules. Each class below maps to one of the audit's acceptance
criteria.

The distinction under test throughout is between:
  - an *empty label* (``raw<TAB>``) that an annotator wrote — a merge tail or
    a deletion, which must be preserved; and
  - a *missing label* — no supervision at all, which must never be counted.
"""

import json

import pytest

from mlnorm.backends.mfr import MfrBackend
from mlnorm.backends.mfr_table import (
    build_mfr_table,
    iter_norm_pairs,
    load_mfr_provenance,
    load_mfr_table,
    save_mfr_table,
    table_stats,
)
from mlnorm.dict_build import build_dict, build_dict_from_config
from mlnorm.dict_provenance import (
    BUILDER_PREFIX,
    BUILDER_VERSION,
    BaseRecord,
    BuildProvenance,
    ContaminatedArtifactError,
    SourceFileRecord,
    chain_observation_policy,
    verify_provenance,
)
from mlnorm.dict_sources.multilexnorm import MultiLexNormSource
from mlnorm.dict_sources.observation_policy import POLICY_CONTEXT_FREE, POLICY_INDEPENDENT
from mlnorm.dictionary import NormDict
from mlnorm.backend import PredictOptions
from mlnorm.models import Token, TokenKind
from mlnorm.norm_data import (
    DATA_POLICY_VERSION,
    GoldStatus,
    MaskedDataError,
    NormFormatError,
    OneColumnPolicy,
    iter_gold_pairs,
    scan_norm_file,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write(path, lines):
    """Write raw ``.norm`` lines (each already tab-formatted)."""
    path.write_text("".join(f"{ln}\n" for ln in lines), encoding="utf-8")
    return str(path)


def _masked(path, tokens):
    """A file with every gold label withheld (``raw<TAB>``)."""
    return _write(path, [f"{t}\t" for t in tokens])


def _gold(path, pairs):
    return _write(path, [f"{r}\t{n}" for r, n in pairs])


def _tokens(words):
    out = []
    pos = 0
    for w in words:
        out.append(Token(
            text=w, kind=TokenKind.WORD,
            start=pos, end=pos + len(w), space_after=True,
        ))
        pos += len(w) + 1
    return out


#: Backends take a PredictOptions; defaults are fine for these tests.
_OPTS = PredictOptions()


# ---------------------------------------------------------------------------
# 1. Label status is parsed, not guessed
# ---------------------------------------------------------------------------

class TestLabelStatus:
    def test_missing_label_is_not_identity(self, tmp_path):
        """A line with no target column carries no supervision."""
        p = _write(tmp_path / "a.norm", ["hello", "world"])
        lines = list(iter_gold_pairs(p))
        assert lines == []

    def test_empty_label_is_preserved(self, tmp_path):
        """``raw<TAB>`` is a real annotation and must survive."""
        p = _write(tmp_path / "a.norm", ["gon\tgonna", "na\t"])
        assert list(iter_gold_pairs(p)) == [("gon", "gonna"), ("na", "")]

    def test_identity_policy_is_opt_in(self, tmp_path):
        p = _write(tmp_path / "a.norm", ["hello", "world"])
        pairs = list(iter_gold_pairs(p, one_column=OneColumnPolicy.IDENTITY))
        assert pairs == [("hello", "hello"), ("world", "world")]

    def test_error_policy_rejects_one_column(self, tmp_path):
        p = _write(tmp_path / "a.norm", ["hello"])
        with pytest.raises(NormFormatError):
            list(iter_gold_pairs(p, one_column=OneColumnPolicy.ERROR))


# ---------------------------------------------------------------------------
# 4. Detection scans the whole file, not a 200-line prefix
# ---------------------------------------------------------------------------

class TestFullFileScan:
    def test_gold_after_200_empty_lines_is_not_masked(self, tmp_path):
        """The old sampling detector called this masked; it is not."""
        p = _write(
            tmp_path / "a.norm",
            [f"tok{i}\t" for i in range(250)] + ["u\tyou"],
        )
        report = scan_norm_file(p)
        assert report.gold_status is GoldStatus.GOLD
        assert report.n_gold == 1
        assert report.n_empty_target == 250

    def test_empty_tail_after_gold_is_flagged_suspicious(self, tmp_path):
        """A mixed file still yields gold, but is reported as suspicious."""
        p = _write(
            tmp_path / "a.norm",
            ["u\tyou"] + [f"tok{i}\t" for i in range(250)],
        )
        report = scan_norm_file(p)
        assert report.gold_status is GoldStatus.GOLD
        assert report.suspicious is True

    def test_one_column_file_is_masked_consistently(self, tmp_path):
        """Detector and parser agree: one-column lines carry no label."""
        p = _write(tmp_path / "a.norm", ["hello", "world"])
        assert scan_norm_file(p).gold_status is GoldStatus.MASKED
        assert list(iter_gold_pairs(p)) == []

    def test_merge_tail_file_is_gold(self, tmp_path):
        p = _write(tmp_path / "a.norm", ["gon\tgonna", "na\t"])
        assert scan_norm_file(p).gold_status is GoldStatus.GOLD

    def test_fully_masked_file_detected(self, tmp_path):
        p = _masked(tmp_path / "test.norm", [f"tok{i}" for i in range(5)])
        report = scan_norm_file(p)
        assert report.gold_status is GoldStatus.MASKED
        assert report.n_gold == 0

    def test_empty_file_is_not_masked(self, tmp_path):
        p = _write(tmp_path / "a.norm", [])
        assert scan_norm_file(p).gold_status is GoldStatus.EMPTY


# ---------------------------------------------------------------------------
# 1. No build path may learn from unlabelled data
# ---------------------------------------------------------------------------

class TestNoBuildPathAcceptsMaskedData:
    def test_source_skips_masked_via_data_dir(self, tmp_path):
        d = tmp_path / "id"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you")])
        _masked(d / "test.norm", ["diambil", "ikan", "tersebut"])
        src = MultiLexNormSource(data_dir=str(tmp_path), splits=["train", "test"])
        raws = [e.raw for e in src.iter_entries("id")]
        assert raws == ["u"]

    def test_source_skips_masked_via_explicit_paths(self, tmp_path):
        """Explicit paths are gold-verified too — no bypass route."""
        p = _masked(tmp_path / "test.norm", ["a", "b"])
        src = MultiLexNormSource(paths={"id": [p]})
        assert list(src.iter_entries("id")) == []

    def test_source_on_masked_error_raises(self, tmp_path):
        p = _masked(tmp_path / "test.norm", ["a", "b"])
        src = MultiLexNormSource(paths={"id": [p]}, on_masked="error")
        with pytest.raises(MaskedDataError):
            list(src.iter_entries("id"))

    def test_legacy_builder_rejects_masked_file(self, tmp_path):
        """The gap the audit found: build_mfr_table had no gold check."""
        p = _masked(tmp_path / "test.norm", ["diambil", "ikan", "tersebut"])
        with pytest.raises(MaskedDataError):
            build_mfr_table(p)

    def test_legacy_builder_keeps_gold_merge_tail(self, tmp_path):
        p = _gold(tmp_path / "train.norm", [("gon", "gonna"), ("na", "")])
        table = build_mfr_table(p)
        assert table["na"][0] == ""

    def test_config_build_skips_masked(self, tmp_path):
        d = tmp_path / "id"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you")])
        _masked(d / "test.norm", ["ikan"])
        config = {
            "sources": {
                "multilexnorm": {
                    "data_dir": str(tmp_path),
                    "splits": ["train", "dev", "test"],
                },
            },
        }
        nd = build_dict_from_config("id", config)
        assert "ikan" not in nd.entries

    def test_cli_mfr_build_rejects_masked(self, tmp_path):
        from mlnorm.cli import main

        p = _masked(tmp_path / "test.norm", ["a", "b"])
        with pytest.raises(SystemExit) as exc:
            main(["mfr-build", "--lang", "id", "--train", p,
                  "--output", str(tmp_path / "out.json")])
        assert exc.value.code == 1
        assert not (tmp_path / "out.json").exists()


# ---------------------------------------------------------------------------
# 2. Held-out splits stay out of the default build
# ---------------------------------------------------------------------------

class TestSplitPolicy:
    def test_default_excludes_test_even_when_it_has_gold(self, tmp_path):
        """Split policy is independent of gold status."""
        d = tmp_path / "en"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you")])
        _gold(d / "test.norm", [("brb", "be right back")])
        src = MultiLexNormSource(data_dir=str(tmp_path))
        raws = [e.raw for e in src.iter_entries("en")]
        assert raws == ["u"]

    def test_gold_test_split_is_flagged_as_leakage(self, tmp_path):
        d = tmp_path / "en"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you")])
        _gold(d / "test.norm", [("brb", "be right back")])
        # Undeclared held-out data is refused by the build itself…
        with pytest.raises(ContaminatedArtifactError):
            build_dict("en", [MultiLexNormSource(
                data_dir=str(tmp_path), splits=["train", "test"],
            )])
        # …and the resulting artifact, if forced, still fails verification.
        nd = build_dict(
            "en",
            [MultiLexNormSource(data_dir=str(tmp_path), splits=["train", "test"])],
            allow_undeclared_held_out=True,
        )
        assert "brb" in nd.entries
        verdict = nd.verify()
        assert not verdict.ok
        assert any(i.code == "held_out_split_used" for i in verdict.errors)


# ---------------------------------------------------------------------------
# 3. Legitimate merge/delete labels survive
# ---------------------------------------------------------------------------

class TestGoldEmptyTargetsPreserved:
    def test_merge_tail_survives_dict_build(self, tmp_path):
        d = tmp_path / "en"
        d.mkdir()
        _gold(d / "train.norm", [
            ("gon", "gonna"), ("na", ""),
            ("u", "you"), ("ok", "ok"),
        ])
        nd = build_dict("en", [MultiLexNormSource(data_dir=str(tmp_path))])
        assert nd.entries["na"].norm == ""
        assert nd.entries["gon"].norm == "gonna"

    def test_mixed_fixture_keeps_both_kinds(self, tmp_path):
        p = _gold(tmp_path / "train.norm", [
            ("u", "you"), ("xx", ""), ("hello", "hello"),
        ])
        table = build_mfr_table(p)
        assert table["u"][0] == "you"
        assert table["xx"][0] == ""
        assert table["hello"][0] == "hello"

    def test_empty_target_still_reaches_mfr_backend(self, tmp_path):
        """Deletion labels must remain expressible at inference time."""
        nd = NormDict("en")
        nd.add_entry("na", "", source="test")
        path = tmp_path / "en.normdict.json"
        nd.save(str(path))

        b = MfrBackend(normdict_paths={"en": str(path)})
        preds = b.predict([_tokens(["na"])], "en", _OPTS)
        assert preds[0][0].candidates[0].text == ""


# ---------------------------------------------------------------------------
# 8. The Indonesian case from the audit
# ---------------------------------------------------------------------------

class TestIndonesianRegression:
    """``diambil ikan tersebut`` was normalized to the empty string."""

    def _build(self, tmp_path, splits):
        d = tmp_path / "id"
        d.mkdir()
        # train: the two words that also occur in the masked test file
        _gold(d / "train.norm", [
            ("ikan", "ikan"),
            ("tersebut", "tersebut"),
            ("tersebut", "tersebut"),
        ])
        # test: gold withheld, including a word unseen in train
        _masked(d / "test.norm", [
            "ikan", "tersebut", "tersebut", "diambil",
        ])
        src = MultiLexNormSource(data_dir=str(tmp_path), splits=splits)
        nd = build_dict("id", [src])
        nd.add_vocab("diambil", freq=1777)
        path = tmp_path / "id.normdict.json"
        nd.save(str(path))
        return nd, str(path)

    def test_no_word_is_deleted(self, tmp_path):
        nd, path = self._build(tmp_path, ["train", "dev", "test"])

        assert nd.entries["ikan"].norm == "ikan"
        assert nd.entries["tersebut"].norm == "tersebut"
        assert "diambil" not in nd.entries      # no evidence for any mapping
        assert nd.audit()["empty_target"] == 0

        b = MfrBackend(normdict_paths={"id": path})
        preds = b.predict([_tokens(["diambil", "ikan", "tersebut"])], "id", _OPTS)
        outputs = [p.candidates[0].text for p in preds[0]]
        assert outputs == ["diambil", "ikan", "tersebut"]

    def test_diambil_is_copied_via_vocabulary(self, tmp_path):
        """Unmapped but known: copied, not deleted."""
        _, path = self._build(tmp_path, ["train", "dev", "test"])
        b = MfrBackend(normdict_paths={"id": path})
        preds = b.predict([_tokens(["diambil"])], "id", _OPTS)
        cand = preds[0][0].candidates[0]
        assert cand.text == "diambil"
        assert cand.source == "known"


# ---------------------------------------------------------------------------
# 9. High-confidence wrong mappings inside a cascade
# ---------------------------------------------------------------------------

class TestCascadeHighConfidence:
    def test_contaminated_mapping_has_confidence_one(self, tmp_path):
        """
        Why thresholds are not a fix: a token seen only in masked data gets
        count == total, i.e. score 1.0, and sails through any min_confidence.
        """
        nd = NormDict("id")
        nd.add_entry("diambil", "", source="masked")   # what the old build did
        path = tmp_path / "id.normdict.json"
        nd.save(str(path))

        b = MfrBackend(normdict_paths={"id": str(path)})
        preds = b.predict([_tokens(["diambil"])], "id", _OPTS)
        cand = preds[0][0].candidates[0]
        assert cand.text == ""
        assert cand.score == 1.0        # threshold-proof, hence the build-time fix

    def test_cascade_accepts_such_a_mapping(self, tmp_path):
        from mlnorm.backends.cascade import CascadeBackend

        nd = NormDict("id")
        nd.add_entry("diambil", "", source="masked")
        path = tmp_path / "id.normdict.json"
        nd.save(str(path))

        cascade = CascadeBackend(stages=[
            ("mfr", {"normdict_paths": {"id": str(path)}, "min_confidence": 0.95}),
        ])
        preds = cascade.predict([_tokens(["diambil"])], "id", _OPTS)
        assert preds[0][0].candidates[0].text == ""

    def test_rebuilt_dictionary_is_safe_in_cascade(self, tmp_path):
        from mlnorm.backends.cascade import CascadeBackend

        d = tmp_path / "id"
        d.mkdir()
        _gold(d / "train.norm", [("ikan", "ikan")])
        _masked(d / "test.norm", ["diambil"])
        nd = build_dict("id", [
            MultiLexNormSource(data_dir=str(tmp_path), splits=["train", "test"]),
        ])
        path = tmp_path / "id.normdict.json"
        nd.save(str(path))

        cascade = CascadeBackend(stages=[
            ("mfr", {"normdict_paths": {"id": str(path)}, "min_confidence": 0.95}),
        ])
        preds = cascade.predict([_tokens(["diambil"])], "id", _OPTS)
        assert preds[0][0].candidates[0].text == "diambil"


# ---------------------------------------------------------------------------
# 5./10. Artifact provenance and verification
# ---------------------------------------------------------------------------

class TestArtifactProvenance:
    def test_build_records_accepted_and_rejected_files(self, tmp_path):
        d = tmp_path / "id"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you")])
        _masked(d / "test.norm", ["ikan"])
        nd = build_dict("id", [
            MultiLexNormSource(data_dir=str(tmp_path), splits=["train", "test"]),
        ])
        prov = nd.provenance
        assert prov is not None
        accepted = {f.path for f in prov.accepted_files}
        rejected = {f.path for f in prov.files if not f.accepted}
        assert any(p.endswith("train.norm") for p in accepted)
        assert any(p.endswith("test.norm") for p in rejected)
        assert all(f.checksum.startswith("sha256:") for f in prov.files)

    def test_provenance_round_trips_through_save_load(self, tmp_path):
        d = tmp_path / "en"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you")])
        nd = build_dict("en", [MultiLexNormSource(data_dir=str(tmp_path))])
        path = tmp_path / "en.normdict.json"
        nd.save(str(path))

        loaded = NormDict.load(str(path))
        assert loaded.provenance is not None
        assert loaded.provenance.splits_used == ["train"]
        assert loaded.verify().ok

    def test_missing_provenance_is_not_treated_as_clean(self, tmp_path):
        """A schema-v2 file says nothing about how it was built."""
        raw = {
            "_meta": {"lang": "id", "version": 2, "sources": ["multilexnorm"]},
            "entries": {"ikan": {"norm": "", "count": 1, "total": 2, "tier": 2}},
            "_vocab": {},
        }
        path = tmp_path / "id.normdict.json"
        path.write_text(json.dumps(raw), encoding="utf-8")

        nd = NormDict.load(str(path), verify=False)
        assert nd.provenance is None
        verdict = nd.verify()
        assert not verdict.ok
        assert any(i.code == "missing_provenance" for i in verdict.issues)

    def test_require_provenance_refuses_to_load(self, tmp_path):
        raw = {
            "_meta": {"lang": "id", "version": 2},
            "entries": {}, "_vocab": {},
        }
        path = tmp_path / "id.normdict.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ContaminatedArtifactError):
            NormDict.load(str(path), require_provenance=True)

    def test_audit_reports_empty_target_ratio(self, tmp_path):
        nd = NormDict("id")
        nd.add_entry("a", "")
        nd.add_entry("b", "b")
        stats = nd.audit()
        assert stats["empty_target"] == 1
        assert stats["empty_target_ratio"] == 0.5

    def test_audit_counts_empty_alternatives(self, tmp_path):
        """Losing empty labels still distort ``total`` and confidence."""
        nd = NormDict("id")
        nd.add_entry("ikan", "")
        nd.add_entry("ikan", "ikan")
        nd.add_entry("ikan", "ikan")
        assert nd.entries["ikan"].norm == "ikan"
        assert nd.audit()["empty_alternatives"] == 1

    def test_cli_dict_verify_fails_on_contaminated_artifact(self, tmp_path):
        from mlnorm.cli import main

        raw = {
            "_meta": {"lang": "id", "version": 2},
            "entries": {
                f"tok{i}": {"norm": "", "count": 1, "total": 1, "tier": 2}
                for i in range(10)
            },
            "_vocab": {},
        }
        path = tmp_path / "id.normdict.json"
        path.write_text(json.dumps(raw), encoding="utf-8")

        with pytest.raises(SystemExit) as exc:
            main(["dict-verify", str(path), "--strict", "--max-empty-ratio", "0.05"])
        assert exc.value.code == 1

    def test_cli_dict_verify_passes_on_clean_artifact(self, tmp_path):
        from mlnorm.cli import main

        d = tmp_path / "en"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you")])
        nd = build_dict("en", [MultiLexNormSource(data_dir=str(tmp_path))])
        path = tmp_path / "en.normdict.json"
        nd.save(str(path))

        main(["dict-verify", str(path), "--strict", "--max-empty-ratio", "0.05"])

    def test_legacy_table_provenance_round_trip(self, tmp_path):
        table = {"u": ("you", 2, 2)}
        path = tmp_path / "mfr_en.json"
        save_mfr_table(table, str(path), provenance={"builder_version": "x"})
        assert load_mfr_table(str(path)) == table

    def test_legacy_table_without_provenance_still_loads(self, tmp_path):
        table = {"u": ("you", 2, 2)}
        path = tmp_path / "mfr_en.json"
        save_mfr_table(table, str(path))
        assert load_mfr_table(str(path)) == table


# ---------------------------------------------------------------------------
# 6. Incremental build is not a cleaning mechanism
# ---------------------------------------------------------------------------

class TestIncrementalBuild:
    def _dirty_base(self):
        base = NormDict("id")
        base.add_entry("diambil", "", source="multilexnorm")
        return base

    def test_dirty_base_is_refused(self, tmp_path):
        d = tmp_path / "id"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you")])
        src = MultiLexNormSource(data_dir=str(tmp_path))
        with pytest.raises(ContaminatedArtifactError):
            build_dict("id", [src], base=self._dirty_base())

    def test_dirty_base_requires_explicit_opt_in(self, tmp_path):
        d = tmp_path / "id"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you")])
        src = MultiLexNormSource(data_dir=str(tmp_path))
        nd = build_dict("id", [src], base=self._dirty_base(), allow_dirty_base=True)
        # The contaminated entry is still there: merging cannot subtract it.
        assert nd.entries["diambil"].norm == ""
        # The base could not account for itself, and that is recorded.
        assert nd.provenance.base.provenance is None
        assert nd.provenance.has_unproven_ancestor()

    def test_incremental_build_is_flagged_in_provenance(self, tmp_path):
        d = tmp_path / "en"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you")])
        clean = build_dict("en", [MultiLexNormSource(data_dir=str(tmp_path))])
        again = build_dict(
            "en", [MultiLexNormSource(data_dir=str(tmp_path))], base=clean,
        )
        assert again.provenance.stats["incremental"] is True


# ---------------------------------------------------------------------------
# 7. Runtime picks and reloads the right artifact
# ---------------------------------------------------------------------------

class TestRuntimeArtifactSelection:
    def _dict_at(self, path, lang, raw, norm):
        nd = NormDict(lang)
        nd.add_entry(raw, norm, source="test")
        nd.save(str(path))
        return str(path)

    def test_explicit_normdict_path_wins_over_dir(self, tmp_path):
        explicit = self._dict_at(tmp_path / "explicit.json", "en", "u", "you")
        other = tmp_path / "dir"
        other.mkdir()
        self._dict_at(other / "en.normdict.json", "en", "u", "WRONG")

        b = MfrBackend(
            normdict_paths={"en": explicit}, normdict_dir=str(other),
        )
        b.load("en")
        assert b.describe_source("en")["path"] == explicit
        preds = b.predict([_tokens(["u"])], "en", _OPTS)
        assert preds[0][0].candidates[0].text == "you"

    def test_explicit_table_path_not_shadowed_by_bundled_normdict(self, tmp_path):
        """A user-supplied legacy table must not lose to a cached NormDict."""
        table_path = tmp_path / "mfr_en.json"
        save_mfr_table({"u": ("you", 2, 2)}, str(table_path))

        b = MfrBackend(table_paths={"en": str(table_path)})
        b.load("en")
        src = b.describe_source("en")
        assert src["kind"] == "table"
        assert src["path"] == str(table_path)

    def test_reload_picks_up_replaced_file(self, tmp_path):
        path = tmp_path / "en.normdict.json"
        self._dict_at(path, "en", "u", "you")
        b = MfrBackend(normdict_paths={"en": str(path)})
        preds = b.predict([_tokens(["u"])], "en", _OPTS)
        assert preds[0][0].candidates[0].text == "you"

        # Replace the artifact on disk — in-memory table must not change…
        self._dict_at(path, "en", "u", "yoo")
        preds = b.predict([_tokens(["u"])], "en", _OPTS)
        assert preds[0][0].candidates[0].text == "you"

        # …until an explicit reload.
        b.reload("en")
        preds = b.predict([_tokens(["u"])], "en", _OPTS)
        assert preds[0][0].candidates[0].text == "yoo"

    def test_describe_source_reports_verification(self, tmp_path):
        d = tmp_path / "en"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you")])
        nd = build_dict("en", [MultiLexNormSource(data_dir=str(tmp_path))])
        path = tmp_path / "en.normdict.json"
        nd.save(str(path))

        b = MfrBackend(normdict_paths={"en": str(path)})
        b.load("en")
        info = b.describe_source("en")
        assert info["verified"] is True
        assert info["provenance"]["policy"]["sources"]["multilexnorm"]["splits"] == [
            "train", "dev",
        ]


# ---------------------------------------------------------------------------
# Provenance verification unit tests
# ---------------------------------------------------------------------------

class TestVerifyProvenance:
    def _policy(self):
        return {"conflict": "weighted",
                "sources": {"multilexnorm": {"kind": "entries", "tier": 2}}}

    def test_clean_provenance_passes(self):
        prov = BuildProvenance(policy=self._policy(), files=[
            SourceFileRecord(
                path="en/train.norm", split="train", checksum="sha256:x",
                gold_status=GoldStatus.GOLD.value, accepted=True,
                n_tokens=10, n_gold=10,
            ),
        ])
        assert verify_provenance(prov).ok

    def test_masked_file_accepted_is_an_error(self):
        prov = BuildProvenance(policy=self._policy(), files=[
            SourceFileRecord(
                path="id/test.norm", split="train", checksum="sha256:x",
                gold_status=GoldStatus.MASKED.value, accepted=True,
                n_tokens=10, n_gold=0,
            ),
        ])
        verdict = verify_provenance(prov)
        assert any(i.code == "masked_source_accepted" for i in verdict.errors)

    def test_rejected_test_file_does_not_fail(self):
        """Recording that a file was *skipped* is not contamination."""
        prov = BuildProvenance(policy=self._policy(), files=[
            SourceFileRecord(
                path="id/train.norm", split="train", checksum="sha256:x",
                gold_status=GoldStatus.GOLD.value, accepted=True,
                n_tokens=10, n_gold=10,
            ),
            SourceFileRecord(
                path="id/test.norm", split="test", checksum="sha256:y",
                gold_status=GoldStatus.MASKED.value, accepted=False,
                reason="no usable gold label", n_tokens=10, n_gold=0,
            ),
        ])
        assert verify_provenance(prov).ok

    def test_missing_provenance_severity_depends_on_policy(self):
        assert verify_provenance(None).errors == []
        assert verify_provenance(None, require_provenance=True).errors


# ---------------------------------------------------------------------------
# Backward compatibility of the legacy reader
# ---------------------------------------------------------------------------

class TestLegacyReaderCompat:
    def test_iter_norm_pairs_keeps_identity_default(self, tmp_path):
        p = _write(tmp_path / "a.norm", ["hello"])
        assert list(iter_norm_pairs(p)) == [("hello", "hello")]

    def test_table_stats_reports_empty_share(self):
        stats = table_stats({"a": ("", 1, 1), "b": ("b", 1, 1)})
        assert stats["empty_target"] == 1
        assert stats["empty_target_ratio"] == 0.5


# ---------------------------------------------------------------------------
# Strict verification must not be satisfiable by a hollow record
# ---------------------------------------------------------------------------

class TestStrictVerificationGaps:
    """
    Regressions for artifacts that passed strict verification without being
    shown to be clean.
    """

    def _norm_dir(self, tmp_path, lang="id"):
        d = tmp_path / lang
        d.mkdir(parents=True, exist_ok=True)
        _gold(d / "train.norm", [("u", "you"), ("ok", "ok"), ("im", "I am")])
        return MultiLexNormSource(data_dir=str(tmp_path))

    # -- 1. contaminated base -------------------------------------------

    def test_artifact_from_dirty_base_fails_strict(self, tmp_path):
        base = NormDict("id")
        base.add_entry("diambil", "", source="multilexnorm")
        nd = build_dict(
            "id", [self._norm_dir(tmp_path)],
            base=base, allow_dirty_base=True,
        )
        path = tmp_path / "id.normdict.json"
        nd.save(str(path))

        assert any(
            i.code == "unverified_base"
            for i in nd.verify(require_provenance=True).errors
        )
        with pytest.raises(ContaminatedArtifactError):
            NormDict.load(str(path), require_provenance=True)

    def test_dirty_base_taint_survives_later_generations(self, tmp_path):
        """A clean-looking rebuild on top of a tainted artifact stays tainted."""
        base = NormDict("id")
        base.add_entry("diambil", "", source="multilexnorm")
        gen1 = build_dict(
            "id", [self._norm_dir(tmp_path)],
            base=base, allow_dirty_base=True,
        )
        gen2 = build_dict(
            "id", [self._norm_dir(tmp_path / "second")],
            base=gen1, allow_dirty_base=True,
        )
        gen3 = build_dict("id", [], base=gen2, allow_dirty_base=True)

        assert gen3.provenance.generations == 3
        assert gen3.provenance.has_unproven_ancestor()
        assert any(
            i.code == "unverified_base"
            for i in gen3.verify(require_provenance=True).errors
        )

    def test_dirty_base_taint_survives_a_save_load_cycle(self, tmp_path):
        base = NormDict("id")
        base.add_entry("diambil", "", source="multilexnorm")
        gen1 = build_dict(
            "id", [self._norm_dir(tmp_path)],
            base=base, allow_dirty_base=True,
        )
        p1 = tmp_path / "gen1.normdict.json"
        gen1.save(str(p1))

        reloaded = NormDict.load(str(p1), verify=False)
        assert reloaded.provenance.has_unproven_ancestor()
        gen2 = build_dict("id", [], base=reloaded, allow_dirty_base=True)
        assert any(
            i.code == "unverified_base"
            for i in gen2.verify(require_provenance=True).errors
        )

    def test_clean_base_chain_still_passes_strict(self, tmp_path):
        clean = build_dict("id", [self._norm_dir(tmp_path)])
        layered = build_dict("id", [], base=clean)
        assert layered.verify(require_provenance=True).ok

    # -- 2. hollow provenance -------------------------------------------

    def _artifact(self, tmp_path, provenance, entries=None):
        raw = {
            "_meta": {"lang": "id", "version": 2, "provenance": provenance},
            "entries": entries if entries is not None else {
                "a": {"norm": "", "count": 1, "total": 1, "tier": 2},
            },
            "_vocab": {},
        }
        path = tmp_path / "id.normdict.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        return path

    def test_empty_provenance_object_fails_strict(self, tmp_path):
        path = self._artifact(tmp_path, {})
        nd = NormDict.load(str(path), verify=False)
        codes = {i.code for i in nd.verify(require_provenance=True).errors}
        assert "unrecognized_builder" in codes
        assert "unstated_data_policy" in codes
        assert "missing_policy" in codes
        with pytest.raises(ContaminatedArtifactError):
            NormDict.load(str(path), require_provenance=True)

    def test_unrecognized_builder_fails_strict(self, tmp_path):
        path = self._artifact(tmp_path, {
            "builder_version": "homemade/1",
            "data_policy_version": 1,
            "policy": {"sources": {}},
            "files": [],
        })
        nd = NormDict.load(str(path), verify=False)
        codes = {i.code for i in nd.verify(require_provenance=True).errors}
        assert "unrecognized_builder" in codes

    def test_future_data_policy_is_always_an_error(self, tmp_path):
        """An artifact from a newer policy must not be assumed compatible."""
        prov = BuildProvenance.from_dict({
            "builder_version": f"{BUILDER_PREFIX}999",
            "data_policy_version": 999,
            "policy": {"sources": {}},
            "files": [],
        })
        verdict = verify_provenance(prov)                 # even without strict
        assert any(i.code == "unsupported_data_policy" for i in verdict.errors)
        assert verdict.fatal                              # unusable in any mode

        # And the loader enforces it rather than only logging it.
        path = self._artifact(tmp_path, {
            "builder_version": f"{BUILDER_PREFIX}999",
            "data_policy_version": 999,
            "policy": {"sources": {}},
            "files": [],
        })
        with pytest.raises(ContaminatedArtifactError):
            NormDict.load(str(path), verify=False)

    def test_mappings_without_a_recorded_source_fail_strict(self, tmp_path):
        path = self._artifact(tmp_path, {
            "builder_version": BUILDER_VERSION,
            "data_policy_version": DATA_POLICY_VERSION,
            "policy": {"conflict": "weighted", "sources": {}},
            "files": [],
        })
        nd = NormDict.load(str(path), verify=False)
        codes = {i.code for i in nd.verify(require_provenance=True).errors}
        assert "unaccounted_mappings" in codes

    def test_empty_dictionary_needs_no_source_record(self, tmp_path):
        """No mappings to account for, so no accounting is demanded."""
        path = self._artifact(tmp_path, {
            "builder_version": BUILDER_VERSION,
            "data_policy_version": DATA_POLICY_VERSION,
            "policy": {"conflict": "weighted", "sources": {}},
            "files": [],
        }, entries={})
        nd = NormDict.load(str(path), verify=False)
        assert nd.verify(require_provenance=True).ok

    def test_self_contradictory_file_record_is_an_error(self, tmp_path):
        """Accepted + gold, but zero gold tokens: the counts win."""
        path = self._artifact(tmp_path, {
            "builder_version": BUILDER_VERSION,
            "data_policy_version": DATA_POLICY_VERSION,
            "policy": {"sources": {"multilexnorm": {"kind": "entries"}}},
            "files": [{
                "path": "id/train.norm", "split": "train", "gold_status": "gold",
                "accepted": True, "n_tokens": 100, "n_gold": 0,
                "checksum": "sha256:x",
            }],
        })
        nd = NormDict.load(str(path), verify=False)
        codes = {i.code for i in nd.verify().errors}
        assert "inconsistent_file_record" in codes

    def test_legacy_base_record_is_read_as_unproven(self, tmp_path):
        """A stored `verified: true` claim is not a provenance record."""
        path = self._artifact(tmp_path, {
            "builder_version": BUILDER_VERSION,
            "data_policy_version": DATA_POLICY_VERSION,
            "policy": {"sources": {"multilexnorm": {"kind": "entries"}}},
            "files": [],
            "base": {"lang": "id", "verified": True, "entry_count": 10},
        })
        nd = NormDict.load(str(path), verify=False)
        assert nd.provenance.base is not None
        assert nd.provenance.base.provenance is None
        assert any(
            i.code == "unverified_base"
            for i in nd.verify(require_provenance=True).errors
        )

    # -- 3. legacy tables ------------------------------------------------

    def test_legacy_table_without_provenance_fails_strict(self, tmp_path):
        path = tmp_path / "mfr_id.json"
        save_mfr_table({"diambil": ("", 1, 1)}, str(path))
        b = MfrBackend(table_paths={"id": str(path)}, require_provenance=True)
        with pytest.raises(ContaminatedArtifactError):
            b.load("id")

    def test_rejected_artifact_is_not_left_loaded(self, tmp_path):
        path = tmp_path / "mfr_id.json"
        save_mfr_table({"diambil": ("", 1, 1)}, str(path))
        b = MfrBackend(table_paths={"id": str(path)}, require_provenance=True)
        with pytest.raises(ContaminatedArtifactError):
            b.load("id")
        assert b.describe_source("id") is None

    def test_legacy_table_verdict_is_exposed(self, tmp_path):
        path = tmp_path / "mfr_id.json"
        save_mfr_table({"diambil": ("", 1, 1)}, str(path))
        b = MfrBackend(table_paths={"id": str(path)})
        b.load("id")
        info = b.describe_source("id")
        assert info["verified"] is False
        assert any("missing_provenance" in i for i in info["issues"])
        assert info["mapping_stats"]["empty_target"] == 1

    def test_mfr_build_output_passes_strict(self, tmp_path):
        from mlnorm.cli import main

        norm = _gold(tmp_path / "train.norm", [
            ("gon", "gonna"), ("na", ""), ("u", "you"),
            ("ok", "ok"), ("im", "I am"), ("brb", "be right back"),
        ])
        out = tmp_path / "mfr_en.json"
        main(["mfr-build", "--lang", "en", "--train", norm, "--output", str(out)])

        b = MfrBackend(table_paths={"en": str(out)}, require_provenance=True)
        b.load("en")
        assert b.describe_source("en")["verified"] is True

    def test_normdict_verdict_still_exposed(self, tmp_path):
        nd = build_dict("id", [self._norm_dir(tmp_path)])
        path = tmp_path / "id.normdict.json"
        nd.save(str(path))
        b = MfrBackend(normdict_paths={"id": str(path)})
        b.load("id")
        assert b.describe_source("id")["verified"] is True

    # -- 4. provenance history across incremental builds -----------------

    def test_base_history_is_preserved(self, tmp_path):
        clean = build_dict("id", [self._norm_dir(tmp_path)])
        merged = build_dict("id", [], base=clean)

        assert merged.provenance.files == []             # this build read nothing
        assert len(merged.provenance.all_files()) == 1   # but the chain did
        assert merged.provenance.splits_used == ["train"]
        assert merged.provenance.generations == 2

    def test_base_history_survives_serialization(self, tmp_path):
        clean = build_dict("id", [self._norm_dir(tmp_path)])
        merged = build_dict("id", [], base=clean)
        path = tmp_path / "id.normdict.json"
        merged.save(str(path))

        loaded = NormDict.load(str(path), verify=False)
        assert loaded.provenance.splits_used == ["train"]
        assert loaded.provenance.generations == 2
        assert loaded.provenance.base.provenance is not None

    def test_leakage_in_a_base_is_inherited(self, tmp_path):
        """A held-out split used by an ancestor still fails the descendant."""
        d = tmp_path / "en"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you")])
        _gold(d / "test.norm", [("brb", "be right back")])
        leaky = build_dict(
            "en",
            [MultiLexNormSource(data_dir=str(tmp_path), splits=["train", "test"])],
            allow_undeclared_held_out=True,
        )
        layered = build_dict("en", [], base=leaky, allow_dirty_base=True)
        assert any(
            i.code == "held_out_split_used"
            for i in layered.verify().errors
        )

    def test_entry_sources_recorded_for_vocab_and_entry_sources(self, tmp_path):
        nd = build_dict("id", [self._norm_dir(tmp_path)])
        sources = nd.provenance.policy["sources"]
        assert sources["multilexnorm"]["kind"] == "entries"
        assert nd.provenance.entry_sources() == ["multilexnorm"]

    # -- 6. legacy-table metadata collision ------------------------------

    def test_metadata_key_tokens_round_trip(self, tmp_path):
        """A token named `_meta` must not destroy the table's provenance."""
        table = {
            "_meta": ("x", 1, 1),
            "_format": ("y", 1, 1),
            "table": ("z", 1, 1),
            "u": ("you", 1, 1),
        }
        path = tmp_path / "mfr_en.json"
        save_mfr_table(table, str(path), provenance={"builder_version": "test"})
        assert load_mfr_table(str(path)) == table
        assert load_mfr_provenance(str(path)) == {"builder_version": "test"}

    def test_flat_layout_kept_when_no_provenance(self, tmp_path):
        """Existing consumers of the flat format keep working."""
        path = tmp_path / "mfr_en.json"
        save_mfr_table({"u": ("you", 1, 1)}, str(path))
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert raw == {"u": ["you", 1, 1]}


# ---------------------------------------------------------------------------
# 5. The rebuild script fails loudly
# ---------------------------------------------------------------------------

class TestRebuildScript:
    def _script(self):
        import importlib.util
        import pathlib

        path = (
            pathlib.Path(__file__).resolve().parent.parent
            / "scripts" / "rebuild_normdicts.py"
        )
        spec = importlib.util.spec_from_file_location("rebuild_normdicts", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    @staticmethod
    def _dic(root, lang, words):
        """A self-written Hunspell ``{lang}/{lang}.dic`` under *root*."""
        (root / lang).mkdir(parents=True, exist_ok=True)
        (root / lang / f"{lang}.dic").write_text(
            f"{len(words)}\n" + "".join(f"{w}\n" for w in words), encoding="utf-8")
        return root

    @staticmethod
    def _corpus(root, langs):
        for lang in langs:
            (root / lang).mkdir(parents=True)
            _gold(root / lang / "train.norm", [("u", "you"), ("ok", "ok")])
        return root

    @staticmethod
    def _report(path):
        return {row["lang"]: row for row in json.loads(path.read_text(encoding="utf-8"))}

    def test_missing_data_dir_is_an_error(self, tmp_path):
        assert self._script().main([
            "--dry-run", "--data-dir", str(tmp_path / "nope"), "--langs", "id",
        ]) == 2

    def test_data_dir_must_be_given(self):
        with pytest.raises(SystemExit) as exc:
            self._script().main(["--dry-run"])
        assert exc.value.code == 2

    def test_unknown_language_is_an_error(self, tmp_path):
        (tmp_path / "en").mkdir()
        _gold(tmp_path / "en" / "train.norm", [("u", "you")])
        assert self._script().main([
            "--dry-run", "--data-dir", str(tmp_path), "--langs", "zz",
        ]) == 2

    def test_masked_only_language_fails(self, tmp_path):
        d = tmp_path / "id"
        d.mkdir()
        _masked(d / "train.norm", ["a", "b"])
        report = tmp_path / "report.json"
        assert self._script().main([
            "--dry-run", "--data-dir", str(tmp_path), "--langs", "id",
            "--allow-missing-vocab", "id", "--report", str(report),
        ]) == 1
        assert "masked: train" in self._report(report)["id"]["reason"]

    def test_test_split_is_refused(self, tmp_path):
        (tmp_path / "en").mkdir()
        _gold(tmp_path / "en" / "train.norm", [("u", "you")])
        assert self._script().main([
            "--dry-run", "--data-dir", str(tmp_path), "--splits", "train,test",
        ]) == 2

    def test_output_is_required_to_write(self, tmp_path):
        self._corpus(tmp_path / "data", ["en"])
        assert self._script().main(["--data-dir", str(tmp_path / "data")]) == 2

    @pytest.mark.parametrize("flag", ["--wortschatz-dir", "--hunspell-dir", "--compare-to"])
    def test_given_directory_that_does_not_exist_is_an_error(self, tmp_path, flag):
        self._corpus(tmp_path / "data", ["en"])
        assert self._script().main([
            "--dry-run", "--data-dir", str(tmp_path / "data"),
            "--allow-missing-vocab", "en", flag, str(tmp_path / "nope"),
        ]) == 2

    def test_clean_build_succeeds_and_writes(self, tmp_path):
        data = self._corpus(tmp_path / "data", ["en"])
        hunspell = self._dic(tmp_path / "hunspell", "en", ["hello", "world"])
        out, report = tmp_path / "out", tmp_path / "report.json"
        rc = self._script().main([
            "--data-dir", str(data), "--hunspell-dir", str(hunspell),
            "--output", str(out), "--report", str(report),
        ])
        assert rc == 0
        nd = NormDict.load(str(out / "en.normdict.json"))
        assert nd.lookup("u").norm == "you" and nd.is_known("hello")
        assert chain_observation_policy(nd.provenance) == POLICY_CONTEXT_FREE   # the default
        row = self._report(report)["en"]
        assert row["vocab_sources"] == ["hunspell"] and row["missing_vocab_allowed"] is False
        assert row["compared_to"] is None and row["entries_old"] is None       # nothing compared

    def test_independent_policy_only_when_chosen(self, tmp_path):
        data = self._corpus(tmp_path / "data", ["en"])
        hunspell = self._dic(tmp_path / "hunspell", "en", ["hello"])
        out = tmp_path / "out"
        assert self._script().main([
            "--data-dir", str(data), "--hunspell-dir", str(hunspell),
            "--output", str(out), "--observation-policy", "independent",
        ]) == 0
        nd = NormDict.load(str(out / "en.normdict.json"))
        assert chain_observation_policy(nd.provenance) == POLICY_INDEPENDENT

    def test_missing_vocabulary_is_allowed_only_for_named_languages(self, tmp_path):
        data = self._corpus(tmp_path / "data", ["en", "iden", "nl", "trde"])
        hunspell = self._dic(tmp_path / "hunspell", "en", ["hello"])
        out, report = tmp_path / "out", tmp_path / "report.json"
        args = ["--data-dir", str(data), "--hunspell-dir", str(hunspell),
                "--allow-missing-vocab", "iden,trde",
                "--output", str(out), "--report", str(report)]
        assert self._script().main(args) == 1                   # nl has no vocabulary
        rows = self._report(report)
        assert rows["nl"]["ok"] is False and rows["nl"]["reason"].startswith("no vocabulary")
        assert {lang for lang, r in rows.items() if r.get("missing_vocab_allowed")} == {"iden", "trde"}
        assert rows["en"]["missing_vocab_allowed"] is False
        assert sorted(p.name for p in out.iterdir()) == [
            "en.normdict.json", "iden.normdict.json", "trde.normdict.json"]
        # With vocabulary for nl as well, the same one-pass build succeeds.
        self._dic(hunspell, "nl", ["goed"])
        assert self._script().main(args) == 0
        assert (out / "nl.normdict.json").is_file()

    @staticmethod
    def _empty_vocab(root, kind):
        """A vocabulary file for en that exists but holds no valid word."""
        (root / "en").mkdir(parents=True)
        if kind == "hunspell":
            (root / "en" / "en.dic").write_text("0\n", encoding="utf-8")
        else:
            (root / "en" / "en_web-words.txt").write_text(
                "1\t.\t50\n2\t!!\t7\nnot three columns\n", encoding="utf-8")
        return root

    @pytest.mark.parametrize("kind", ["hunspell", "wortschatz"])
    def test_vocabulary_file_without_a_valid_word_does_not_count(self, tmp_path, kind):
        data = self._corpus(tmp_path / "data", ["en"])
        vocab = self._empty_vocab(tmp_path / kind, kind)
        out, report = tmp_path / "out", tmp_path / "report.json"
        args = ["--data-dir", str(data), f"--{kind}-dir", str(vocab),
                "--output", str(out), "--report", str(report)]
        assert self._script().main(args) == 1
        row = self._report(report)["en"]
        assert row["ok"] is False and "no valid word" in row["reason"]
        assert row["empty_vocab_sources"] == [kind]
        assert not (out / "en.normdict.json").exists()
        # Named as a language without vocabulary, it builds, and the report says so.
        assert self._script().main(args + ["--allow-missing-vocab", "en"]) == 0
        row = self._report(report)["en"]
        assert row["missing_vocab_allowed"] is True and row["vocab_new"] == 0
        assert row["empty_vocab_sources"] == [kind]

    def test_an_empty_source_next_to_a_usable_one_is_reported(self, tmp_path):
        data = self._corpus(tmp_path / "data", ["en"])
        hunspell = self._dic(tmp_path / "hunspell", "en", ["hello"])
        wortschatz = self._empty_vocab(tmp_path / "wortschatz", "wortschatz")
        report = tmp_path / "report.json"
        assert self._script().main([
            "--dry-run", "--data-dir", str(data), "--hunspell-dir", str(hunspell),
            "--wortschatz-dir", str(wortschatz), "--report", str(report),
        ]) == 0
        row = self._report(report)["en"]
        assert row["vocab_sources"] == ["hunspell"] and row["empty_vocab_sources"] == ["wortschatz"]
        assert row["missing_vocab_allowed"] is False and row["vocab_new"] == 1

    @pytest.mark.parametrize("value, langs", [("", "en"), (" , ", "en"), ("iden", "en")],
                             ids=["empty", "only-commas", "not-in-build"])
    def test_allow_missing_vocab_names_languages_of_this_build(self, tmp_path, value, langs):
        self._corpus(tmp_path / "data", ["en", "iden"])
        assert self._script().main([
            "--dry-run", "--data-dir", str(tmp_path / "data"), "--langs", langs,
            "--allow-missing-vocab", value,
        ]) == 2

    def test_allow_missing_vocab_needs_a_value(self, tmp_path):
        self._corpus(tmp_path / "data", ["en"])
        with pytest.raises(SystemExit) as exc:
            self._script().main(["--dry-run", "--data-dir", str(tmp_path / "data"),
                                 "--allow-missing-vocab"])
        assert exc.value.code == 2

    def test_unreadable_source_fails_even_for_an_allowed_language(self, tmp_path):
        data = self._corpus(tmp_path / "data", ["iden"])
        wortschatz = tmp_path / "wortschatz"
        (wortschatz / "iden").mkdir(parents=True)
        (wortschatz / "iden" / "iden_web-words.txt").write_bytes(b"1\t\xff\xfe\t3\n")
        out, report = tmp_path / "out", tmp_path / "report.json"
        assert self._script().main([
            "--data-dir", str(data), "--wortschatz-dir", str(wortschatz),
            "--allow-missing-vocab", "iden", "--output", str(out), "--report", str(report),
        ]) == 1
        assert "could not read a vocabulary source" in self._report(report)["iden"]["reason"]
        assert not (out / "iden.normdict.json").exists()

    def test_dry_run_writes_only_the_report(self, tmp_path):
        data = self._corpus(tmp_path / "data", ["en"])
        out, report = tmp_path / "out", tmp_path / "report.json"
        assert self._script().main([
            "--dry-run", "--data-dir", str(data), "--allow-missing-vocab", "en",
            "--output", str(out), "--report", str(report),
        ]) == 0
        assert not out.exists() and self._report(report)["en"]["ok"] is True

    def test_failing_language_is_not_written(self, tmp_path):
        d = tmp_path / "id"
        d.mkdir()
        _masked(d / "train.norm", ["a"])
        out = tmp_path / "out"
        rc = self._script().main([
            "--data-dir", str(tmp_path), "--langs", "id", "--allow-missing-vocab", "id",
            "--output", str(out),
        ])
        assert rc == 1
        assert not (out / "id.normdict.json").exists()

    def test_relative_paths_from_another_directory_pass_strict_verification(self, tmp_path):
        import os
        import pathlib
        import subprocess
        import sys

        project = pathlib.Path(__file__).resolve().parent.parent
        self._corpus(tmp_path / "inputs" / "data", ["en"])
        self._dic(tmp_path / "inputs" / "hunspell", "en", ["hello"])
        work = tmp_path / "work"
        work.mkdir()
        env = {**os.environ, "PYTHONPATH": str(project / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
        build = subprocess.run(
            [sys.executable, str(project / "scripts" / "rebuild_normdicts.py"),
             "--data-dir", "../inputs/data", "--hunspell-dir", "../inputs/hunspell",
             "--output", "staged"],
            cwd=work, env=env, capture_output=True, text=True, timeout=120)
        assert build.returncode == 0, build.stdout + build.stderr
        assert (work / "staged" / "en.normdict.json").is_file()
        verify = subprocess.run(
            [sys.executable, "-c", "import sys; from mlnorm.cli.main import main; "
             "sys.exit(main(sys.argv[1:]))", "dict-verify", "staged", "--strict"],
            cwd=work, env=env, capture_output=True, text=True, timeout=120)
        assert verify.returncode == 0, verify.stdout + verify.stderr


# ---------------------------------------------------------------------------
# Bypass paths: laundering by descent, and caching before verification
# ---------------------------------------------------------------------------

class TestAccountingIsPerGeneration:
    """
    A clean source added later must not account for entries inherited from an
    ancestor that never explained them.
    """

    def _sources(self, tmp_path, lang="id"):
        d = tmp_path / lang
        d.mkdir(parents=True, exist_ok=True)
        _gold(d / "train.norm", [("u", "you"), ("ok", "ok"), ("im", "I am")])
        return MultiLexNormSource(data_dir=str(tmp_path))

    def _unaccounted_base(self):
        """Well-formed provenance that names no contributing source."""
        base = NormDict("id")
        base.add_entry("diambil", "", source="multilexnorm")
        base.provenance = BuildProvenance(
            builder_version=BUILDER_VERSION,
            data_policy_version=DATA_POLICY_VERSION,
            policy={"conflict": "weighted", "sources": {}},
            files=[],
            stats={},
        )
        return base

    def test_base_alone_is_unaccounted(self):
        base = self._unaccounted_base()
        codes = {i.code for i in base.verify(require_provenance=True).errors}
        assert "unaccounted_mappings" in codes

    def test_clean_descendant_does_not_launder_the_base(self, tmp_path):
        child = build_dict(
            "id", [self._sources(tmp_path)],
            base=self._unaccounted_base(), allow_dirty_base=True,
        )
        assert child.entries["diambil"].norm == ""
        issues = child.verify(require_provenance=True).errors
        assert any(i.code == "unaccounted_mappings" for i in issues)
        # …and it is attributed to the generation that actually failed.
        assert any("inherited from base" in i.message for i in issues)

    def test_laundering_fails_after_save_and_load(self, tmp_path):
        child = build_dict(
            "id", [self._sources(tmp_path)],
            base=self._unaccounted_base(), allow_dirty_base=True,
        )
        path = tmp_path / "id.normdict.json"
        child.save(str(path))
        with pytest.raises(ContaminatedArtifactError):
            NormDict.load(str(path), require_provenance=True)

    def test_taint_survives_further_generations(self, tmp_path):
        gen1 = build_dict(
            "id", [self._sources(tmp_path)],
            base=self._unaccounted_base(), allow_dirty_base=True,
        )
        gen2 = build_dict(
            "id", [self._sources(tmp_path / "b")], base=gen1, allow_dirty_base=True,
        )
        gen3 = build_dict("id", [], base=gen2, allow_dirty_base=True)
        assert any(
            i.code == "unaccounted_mappings"
            for i in gen3.verify(require_provenance=True).errors
        )

    def test_a_generation_that_adds_nothing_needs_no_source(self, tmp_path):
        """Only entries a build *introduces* require accounting."""
        clean = build_dict("id", [self._sources(tmp_path)])
        layered = build_dict("id", [], base=clean)
        assert layered.verify(require_provenance=True).ok

    def test_entry_count_of_ancestor_comes_from_the_child_record(self, tmp_path):
        clean = build_dict("id", [self._sources(tmp_path)])
        layered = build_dict("id", [], base=clean)
        assert layered.provenance.base.entry_count == len(clean.entries)


class TestLoadIsAtomic:
    """A load that fails must leave no state a retry could reuse."""

    def _broken_table(self, tmp_path):
        path = tmp_path / "mfr_id.json"
        save_mfr_table(
            {"diambil": ("", 1, 1)}, str(path),
            provenance={
                "builder_version": BUILDER_VERSION,
                "data_policy_version": "broken",
            },
        )
        return str(path)

    def test_failed_strict_load_caches_nothing(self, tmp_path):
        path = self._broken_table(tmp_path)
        b = MfrBackend(table_paths={"id": path}, require_provenance=True)
        with pytest.raises(ContaminatedArtifactError):
            b.load("id")
        assert "id" not in b._tables
        assert b.describe_source("id") is None

    def test_retry_after_failure_fails_again(self, tmp_path):
        path = self._broken_table(tmp_path)
        b = MfrBackend(table_paths={"id": path}, require_provenance=True)
        for _ in range(2):
            with pytest.raises(ContaminatedArtifactError):
                b.load("id")

    def test_malformed_provenance_is_fatal_in_lenient_mode(self, tmp_path):
        path = self._broken_table(tmp_path)
        with pytest.raises(ContaminatedArtifactError):
            MfrBackend(table_paths={"id": path}).load("id")

    def test_malformed_metadata_does_not_raise_valueerror(self, tmp_path):
        """Corrupt metadata is a verification failure, not a parse crash."""
        prov = BuildProvenance.from_dict({
            "builder_version": 42,
            "data_policy_version": "broken",
            "policy": [],
            "files": "nope",
        })
        assert prov.parse_errors
        assert prov.data_policy_version == 0

    def test_failed_normdict_load_caches_nothing(self, tmp_path):
        raw = {
            "_meta": {
                "lang": "id", "version": 2,
                "provenance": {
                    "builder_version": BUILDER_VERSION,
                    "data_policy_version": 999,
                    "policy": {"sources": {}},
                    "files": [],
                },
            },
            "entries": {}, "_vocab": {},
        }
        path = tmp_path / "id.normdict.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        b = MfrBackend(normdict_paths={"id": str(path)})
        with pytest.raises(ContaminatedArtifactError):
            b.load("id")
        assert "id" not in b._tables
        assert "id" not in b._normdicts

    def test_unsupported_policy_is_rejected_in_every_mode(self, tmp_path):
        """Lenient mode may excuse an undocumented artifact, not an unreadable one."""
        raw = {
            "_meta": {
                "lang": "id", "version": 2,
                "provenance": {
                    "builder_version": BUILDER_VERSION,
                    "data_policy_version": 999,
                    "policy": {"sources": {}},
                    "files": [],
                },
            },
            "entries": {}, "_vocab": {},
        }
        path = tmp_path / "id.normdict.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ContaminatedArtifactError):
            NormDict.load(str(path), verify=False)

    def test_successful_load_still_commits(self, tmp_path):
        d = tmp_path / "id"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you")])
        nd = build_dict("id", [MultiLexNormSource(data_dir=str(tmp_path))])
        path = tmp_path / "id.normdict.json"
        nd.save(str(path))
        b = MfrBackend(normdict_paths={"id": str(path)}, require_provenance=True)
        b.load("id")
        assert b.describe_source("id")["verified"] is True


# ---------------------------------------------------------------------------
# Malformed metadata in nested records
# ---------------------------------------------------------------------------

class TestNestedParseErrors:
    """
    A corrupt field anywhere in a provenance record must surface as a fatal
    verification failure — never a silent default, never a ValueError.

    A coerced-away ``base.entry_count`` is the dangerous case: zero is exactly
    the value that makes the per-generation accounting check pass vacuously.
    """

    #: A base that records no contributing source for its entries.
    UNACCOUNTED_BASE = {
        "builder_version": BUILDER_VERSION,
        "data_policy_version": DATA_POLICY_VERSION,
        "policy": {"conflict": "weighted", "sources": {}},
        "files": [],
        "stats": {},
    }

    def _artifact(self, tmp_path, *, base_entry_count=1, n_tokens=3):
        raw = {
            "_meta": {
                "lang": "id", "version": 2,
                "provenance": {
                    "builder_version": BUILDER_VERSION,
                    "data_policy_version": DATA_POLICY_VERSION,
                    "policy": {
                        "conflict": "weighted",
                        "sources": {"multilexnorm": {"kind": "entries", "tier": 2}},
                    },
                    "files": [{
                        "path": "id/train.norm", "split": "train",
                        "gold_status": "gold", "accepted": True,
                        "n_tokens": n_tokens, "n_gold": 3,
                        "checksum": "sha256:x",
                    }],
                    "base": {
                        "lang": "id", "entry_count": base_entry_count,
                        "provenance": self.UNACCOUNTED_BASE,
                    },
                },
            },
            "entries": {
                "diambil": {"norm": "", "count": 1, "total": 1, "tier": 2},
                "u": {"norm": "you", "count": 1, "total": 1, "tier": 2},
            },
            "_vocab": {},
        }
        path = tmp_path / "id.normdict.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        return path

    def test_baseline_unaccounted_base_is_caught(self, tmp_path):
        """Control: with a readable entry_count the ancestor is flagged."""
        path = self._artifact(tmp_path, base_entry_count=1)
        nd = NormDict.load(str(path), verify=False)
        assert nd.provenance.parse_errors == []
        assert any(
            i.code == "unaccounted_mappings"
            for i in nd.verify(require_provenance=True).errors
        )

    def test_corrupt_base_entry_count_is_not_silently_zeroed(self, tmp_path):
        path = self._artifact(tmp_path, base_entry_count="broken")
        prov = BuildProvenance.from_dict(
            json.loads(path.read_text(encoding="utf-8"))["_meta"]["provenance"]
        )
        assert any("base.entry_count" in e for e in prov.parse_errors)
        verdict = verify_provenance(prov, n_mapping_entries=2)
        assert any(i.code == "malformed_provenance" for i in verdict.errors)

    def test_corrupt_base_entry_count_is_rejected_in_every_mode(self, tmp_path):
        path = self._artifact(tmp_path, base_entry_count="broken")
        with pytest.raises(ContaminatedArtifactError):
            NormDict.load(str(path), require_provenance=True)
        with pytest.raises(ContaminatedArtifactError):
            NormDict.load(str(path), verify=False)

    def test_corrupt_file_record_does_not_raise_valueerror(self, tmp_path):
        """`n_tokens="broken"` used to escape as a ValueError from int()."""
        record = SourceFileRecord.from_dict({"path": "x", "n_tokens": "broken"})
        assert any("n_tokens" in e for e in record.parse_errors)
        assert record.n_tokens == 0

    def test_corrupt_file_record_propagates_to_the_owner(self, tmp_path):
        path = self._artifact(tmp_path, n_tokens="broken")
        prov = BuildProvenance.from_dict(
            json.loads(path.read_text(encoding="utf-8"))["_meta"]["provenance"]
        )
        assert any("files[0].n_tokens" in e for e in prov.parse_errors)
        with pytest.raises(ContaminatedArtifactError):
            NormDict.load(str(path), verify=False)

    def test_non_object_file_entry_is_reported(self):
        prov = BuildProvenance.from_dict({"files": ["not-an-object"]})
        assert any("files[0]" in e for e in prov.parse_errors)

    def test_wrong_typed_scalars_are_reported(self):
        record = SourceFileRecord.from_dict({
            "path": 7, "checksum": [], "accepted": "yes",
            "gold_status": None, "suspicious": 1,
        })
        joined = " ".join(record.parse_errors)
        for fieldname in ("path", "checksum", "accepted", "gold_status", "suspicious"):
            assert fieldname in joined

    def test_boolean_is_not_accepted_as_a_count(self):
        """`True` would otherwise coerce to 1 and look like a real count."""
        record = SourceFileRecord.from_dict({"path": "x", "n_gold": True})
        assert any("n_gold" in e for e in record.parse_errors)
        assert record.n_gold == 0

    def test_absent_optional_fields_are_not_errors(self):
        record = SourceFileRecord.from_dict({"path": "x"})
        assert record.parse_errors == []
        assert BuildProvenance.from_dict(
            BuildProvenance().to_dict()
        ).parse_errors == []

    def test_parse_errors_are_never_serialized(self, tmp_path):
        """They describe a failed read, not the build."""
        assert "parse_errors" not in BuildProvenance().to_dict()
        assert "parse_errors" not in SourceFileRecord(path="x").to_dict()
        assert "parse_errors" not in BaseRecord(lang="id").to_dict()

    def test_clean_artifact_still_verifies(self, tmp_path):
        d = tmp_path / "id"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you"), ("ok", "ok"), ("im", "I am")])
        nd = build_dict("id", [MultiLexNormSource(data_dir=str(tmp_path))])
        path = tmp_path / "id.normdict.json"
        nd.save(str(path))
        assert NormDict.load(str(path), require_provenance=True).verify().ok


# ---------------------------------------------------------------------------
# Count fields must be non-negative integers
# ---------------------------------------------------------------------------

class TestCountValidation:
    """
    Counts gate the per-generation accounting check, so every route to a
    plausible-looking number must fail rather than coerce.

    ``base.entry_count`` is the dangerous one: any value that resolves to 0
    makes an ancestor look as though it introduced no mappings, which is
    exactly how an unaccounted base slips through.
    """

    UNACCOUNTED_BASE = {
        "builder_version": BUILDER_VERSION,
        "data_policy_version": DATA_POLICY_VERSION,
        "policy": {"conflict": "weighted", "sources": {}},
        "files": [],
        "stats": {},
    }

    def _provenance(self, entry_count, *, omit=False):
        base = {"lang": "id", "provenance": self.UNACCOUNTED_BASE}
        if not omit:
            base["entry_count"] = entry_count
        return BuildProvenance.from_dict({
            "builder_version": BUILDER_VERSION,
            "data_policy_version": DATA_POLICY_VERSION,
            "policy": {
                "conflict": "weighted",
                "sources": {"multilexnorm": {"kind": "entries", "tier": 2}},
            },
            "files": [{
                "path": "id/train.norm", "split": "train", "gold_status": "gold",
                "accepted": True, "n_tokens": 3, "n_gold": 3,
                "checksum": "sha256:x",
            }],
            "base": base,
        })

    def _verdict(self, prov):
        return verify_provenance(
            prov, require_provenance=True, n_mapping_entries=2,
        )

    def test_valid_count_flags_the_unaccounted_ancestor(self):
        """Control: a readable count exposes the real problem."""
        prov = self._provenance(1)
        assert prov.parse_errors == []
        assert any(
            i.code == "unaccounted_mappings" for i in self._verdict(prov).errors
        )

    @pytest.mark.parametrize(
        "value",
        ["broken", True, False, 0.5, 1.0, -1, [], {}],
        ids=["string", "true", "false", "fraction", "whole_float",
             "negative", "list", "object"],
    )
    def test_non_integer_counts_are_rejected(self, value):
        prov = self._provenance(value)
        assert prov.parse_errors, f"{value!r} was silently accepted"
        assert any(
            i.code == "malformed_provenance" for i in self._verdict(prov).errors
        )

    def test_null_entry_count_is_rejected(self):
        prov = self._provenance(None)
        assert any("base.entry_count" in e for e in prov.parse_errors)
        assert any(
            i.code == "malformed_provenance" for i in self._verdict(prov).errors
        )

    def test_missing_entry_count_is_rejected(self):
        """A base record must say how many entries it held."""
        prov = self._provenance(None, omit=True)
        assert any("required" in e for e in prov.parse_errors)
        assert any(
            i.code == "malformed_provenance" for i in self._verdict(prov).errors
        )

    def test_zero_entry_count_is_legitimate(self):
        """An empty base really did add nothing; only 0 *written as 0* counts."""
        prov = self._provenance(0)
        assert prov.parse_errors == []

    def test_negative_file_counts_are_rejected(self):
        record = SourceFileRecord.from_dict({"path": "x", "n_tokens": -5})
        assert any("negative" in e for e in record.parse_errors)
        assert record.n_tokens == 0

    def test_float_file_counts_are_rejected(self):
        record = SourceFileRecord.from_dict({"path": "x", "n_gold": 2.5})
        assert any("n_gold" in e for e in record.parse_errors)

    def test_absent_file_counts_stay_optional(self):
        """Only base.entry_count is required; file counts default to 0."""
        record = SourceFileRecord.from_dict({"path": "x"})
        assert record.parse_errors == []
        assert record.n_tokens == 0

    def test_negative_data_policy_version_is_rejected(self):
        prov = BuildProvenance.from_dict({"data_policy_version": -1})
        assert any("data_policy_version" in e for e in prov.parse_errors)

    def test_float_data_policy_version_is_rejected(self):
        prov = BuildProvenance.from_dict({"data_policy_version": 1.5})
        assert any("data_policy_version" in e for e in prov.parse_errors)

    def test_invalid_counts_are_fatal_in_every_mode(self, tmp_path):
        raw = {
            "_meta": {
                "lang": "id", "version": 2,
                "provenance": self._provenance(-1).to_dict() | {
                    "base": {
                        "lang": "id", "entry_count": -1,
                        "provenance": self.UNACCOUNTED_BASE,
                    },
                },
            },
            "entries": {"diambil": {"norm": "", "count": 1, "total": 1, "tier": 2}},
            "_vocab": {},
        }
        path = tmp_path / "id.normdict.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ContaminatedArtifactError):
            NormDict.load(str(path), verify=False)
        with pytest.raises(ContaminatedArtifactError):
            NormDict.load(str(path), require_provenance=True)

    def test_real_build_round_trips_without_parse_errors(self, tmp_path):
        """The validator must not reject what the builder actually writes."""
        d = tmp_path / "id"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you"), ("na", ""), ("ok", "ok")])
        clean = build_dict("id", [MultiLexNormSource(data_dir=str(tmp_path))])
        layered = build_dict("id", [], base=clean)
        path = tmp_path / "id.normdict.json"
        layered.save(str(path))

        loaded = NormDict.load(str(path), require_provenance=True)
        assert loaded.provenance.parse_errors == []
        assert loaded.provenance.base.entry_count == len(clean.entries)
        assert loaded.verify(require_provenance=True).ok


# ---------------------------------------------------------------------------
# Opting into annotated held-out splits
# ---------------------------------------------------------------------------

class TestIncludeHeldOut:
    """
    ``include_held_out`` trades evaluation independence for coverage.

    Three properties must hold together: it only ever picks up test splits
    that carry real annotations, the trade-off is recorded so a consumer can
    see it, and an *undeclared* held-out contribution stays an error.
    """

    def _corpus(self, tmp_path, *, masked_test=False):
        d = tmp_path / "en"
        d.mkdir(parents=True, exist_ok=True)
        _gold(d / "train.norm", [("u", "you"), ("ok", "ok")])
        _gold(d / "dev.norm", [("im", "I am")])
        if masked_test:
            _masked(d / "test.norm", ["brb", "lol"])
        else:
            _gold(d / "test.norm", [("brb", "be right back"), ("lol", "laughing")])
        return str(tmp_path)

    def _build(self, tmp_path, *, masked_test=False, _allow_undeclared=False, **kw):
        root = self._corpus(tmp_path, masked_test=masked_test)
        return build_dict(
            "en", [MultiLexNormSource(data_dir=root, **kw)],
            allow_undeclared_held_out=_allow_undeclared,
        )

    # -- default stays independent ---------------------------------------

    def test_default_excludes_test(self, tmp_path):
        nd = self._build(tmp_path)
        assert "brb" not in nd.entries
        assert nd.provenance.splits_used == ["dev", "train"]
        assert nd.provenance.eval_independent()
        assert nd.verify(require_provenance=True).ok

    # -- opting in --------------------------------------------------------

    def test_include_held_out_adds_annotated_test(self, tmp_path):
        nd = self._build(tmp_path, include_held_out=True)
        assert nd.entries["brb"].norm == "be right back"
        assert nd.provenance.splits_used == ["dev", "test", "train"]

    def test_include_held_out_needs_no_explicit_splits(self, tmp_path):
        """The flag alone widens discovery; no second knob to remember."""
        nd = self._build(tmp_path, include_held_out=True)
        assert "test" in nd.provenance.policy["sources"]["multilexnorm"]["splits"]

    def test_declaration_is_recorded(self, tmp_path):
        nd = self._build(tmp_path, include_held_out=True)
        assert nd.provenance.declares_held_out()
        assert not nd.provenance.eval_independent()
        assert nd.provenance.includes_held_out_data()

    def test_declared_use_is_a_warning_not_an_error(self, tmp_path):
        """A deliberate coverage build is legitimate and must still build."""
        nd = self._build(tmp_path, include_held_out=True)
        verdict = nd.verify(require_provenance=True)
        assert verdict.errors == []
        assert any(i.code == "held_out_split_declared" for i in verdict.warnings)

    def test_declared_use_fails_when_independence_is_required(self, tmp_path):
        nd = self._build(tmp_path, include_held_out=True)
        verdict = nd.verify(require_eval_independence=True)
        assert any(i.code == "held_out_split_declared" for i in verdict.errors)

    # -- gold verification is not relaxed ---------------------------------

    def test_masked_test_is_still_rejected(self, tmp_path):
        """The whole point: opting in never resurrects withheld labels."""
        nd = self._build(tmp_path, masked_test=True, include_held_out=True)
        assert "brb" not in nd.entries
        assert nd.provenance.splits_used == ["dev", "train"]
        assert nd.provenance.eval_independent()
        assert nd.verify(require_provenance=True).ok
        assert nd.audit()["empty_target"] == 0

    def test_masked_test_is_recorded_as_skipped(self, tmp_path):
        nd = self._build(tmp_path, masked_test=True, include_held_out=True)
        skipped = [f for f in nd.provenance.files if not f.accepted]
        assert any(f.path.endswith("test.norm") for f in skipped)

    def test_explicit_path_to_masked_test_also_rejected(self, tmp_path):
        root = self._corpus(tmp_path, masked_test=True)
        src = MultiLexNormSource(
            paths={"en": [str(tmp_path / "en" / "test.norm")]},
            include_held_out=True,
        )
        assert list(src.iter_entries("en")) == []

    # -- undeclared use stays an error ------------------------------------

    def test_undeclared_held_out_is_refused_at_build_time(self, tmp_path):
        """The build fails before an artifact exists, not at verify time."""
        root = self._corpus(tmp_path)
        with pytest.raises(ContaminatedArtifactError) as exc:
            build_dict("en", [MultiLexNormSource(
                data_dir=root, splits=["train", "test"],
            )])
        assert "include_held_out" in str(exc.value)

    def test_undeclared_held_out_is_still_an_error(self, tmp_path):
        nd = self._build(
            tmp_path, splits=["train", "test"], _allow_undeclared=True,
        )
        assert any(
            i.code == "held_out_split_used" for i in nd.verify().errors
        )

    def test_undeclared_error_names_the_remedy(self, tmp_path):
        nd = self._build(
            tmp_path, splits=["train", "test"], _allow_undeclared=True,
        )
        issue = next(
            i for i in nd.verify().errors if i.code == "held_out_split_used"
        )
        assert "include_held_out" in issue.message

    # -- persistence and inheritance --------------------------------------

    def test_declaration_survives_save_load(self, tmp_path):
        nd = self._build(tmp_path, include_held_out=True)
        path = tmp_path / "en.normdict.json"
        nd.save(str(path))
        loaded = NormDict.load(str(path), require_provenance=True)
        assert loaded.provenance.declares_held_out()
        assert not loaded.provenance.eval_independent()
        with pytest.raises(ContaminatedArtifactError):
            NormDict.load(str(path), require_eval_independence=True)

    def test_independence_loss_is_inherited(self, tmp_path):
        """A later train-only rebuild on top does not restore independence."""
        leaky = self._build(tmp_path, include_held_out=True)
        layered = build_dict(
            "en", [MultiLexNormSource(data_dir=self._corpus(tmp_path / "b"))],
            base=leaky, allow_dirty_base=True,
        )
        assert not layered.provenance.eval_independent()
        assert any(
            i.code == "held_out_split_declared"
            for i in layered.verify(require_eval_independence=True).errors
        )

    # -- runtime ----------------------------------------------------------

    def test_backend_reports_independence(self, tmp_path):
        nd = self._build(tmp_path, include_held_out=True)
        path = tmp_path / "en.normdict.json"
        nd.save(str(path))
        b = MfrBackend(normdict_paths={"en": str(path)})
        b.load("en")
        info = b.describe_source("en")
        assert info["eval_independent"] is False
        assert "test" in info["splits_used"]

    def test_backend_can_refuse_non_independent_artifact(self, tmp_path):
        nd = self._build(tmp_path, include_held_out=True)
        path = tmp_path / "en.normdict.json"
        nd.save(str(path))
        b = MfrBackend(
            normdict_paths={"en": str(path)}, require_eval_independence=True,
        )
        with pytest.raises(ContaminatedArtifactError):
            b.load("en")
        assert "en" not in b._tables

    def test_independent_artifact_passes_the_stricter_check(self, tmp_path):
        nd = self._build(tmp_path)
        path = tmp_path / "en.normdict.json"
        nd.save(str(path))
        b = MfrBackend(
            normdict_paths={"en": str(path)}, require_eval_independence=True,
        )
        b.load("en")
        assert b.describe_source("en")["eval_independent"] is True

    # -- CLI ---------------------------------------------------------------

    def test_cli_include_test_declares_it(self, tmp_path):
        from mlnorm.cli import main

        root = self._corpus(tmp_path)
        out = tmp_path / "en.normdict.json"
        main(["dict-build", "--lang", "en", "--sources", "multilexnorm",
              "--data-dir", root, "--include-test", "--output", str(out)])
        nd = NormDict.load(str(out), verify=False)
        assert nd.provenance.declares_held_out()
        assert "brb" in nd.entries

    def test_cli_verify_reports_and_can_fail_on_it(self, tmp_path):
        from mlnorm.cli import main

        root = self._corpus(tmp_path)
        out = tmp_path / "dicts"
        main(["dict-build", "--lang", "en", "--sources", "multilexnorm",
              "--data-dir", root, "--include-test", "--output", str(out / "en.normdict.json")])
        # Legitimate build: strict alone accepts it.
        main(["dict-verify", str(out / "en.normdict.json"), "--strict"])
        # But not when independence is required.
        with pytest.raises(SystemExit) as exc:
            main(["dict-verify", str(out / "en.normdict.json"), "--strict",
                  "--require-eval-independent"])
        assert exc.value.code == 1


# ---------------------------------------------------------------------------
# Enforcing the two policies consistently
# ---------------------------------------------------------------------------

class TestIndependenceRequiresEvidence:
    """
    Requiring evidence of independence implies requiring evidence at all.
    An artifact that cannot say where it came from must never be reported as
    evaluation-independent.
    """

    def _no_provenance(self, tmp_path):
        raw = {
            "_meta": {"lang": "en", "version": 2},
            "entries": {"u": {"norm": "you", "count": 1, "total": 1, "tier": 2}},
            "_vocab": {},
        }
        path = tmp_path / "en.normdict.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        return path

    def test_load_refuses_unknown_provenance(self, tmp_path):
        path = self._no_provenance(tmp_path)
        with pytest.raises(ContaminatedArtifactError):
            NormDict.load(str(path), require_eval_independence=True)

    def test_verify_escalates_missing_provenance(self, tmp_path):
        path = self._no_provenance(tmp_path)
        nd = NormDict.load(str(path), verify=False)
        assert any(
            i.code == "missing_provenance"
            for i in nd.verify(require_eval_independence=True).errors
        )

    def test_backend_refuses_unknown_provenance(self, tmp_path):
        path = self._no_provenance(tmp_path)
        b = MfrBackend(
            normdict_paths={"en": str(path)}, require_eval_independence=True,
        )
        with pytest.raises(ContaminatedArtifactError):
            b.load("en")
        assert "en" not in b._tables

    def test_describe_source_never_claims_unproven_independence(self, tmp_path):
        path = self._no_provenance(tmp_path)
        b = MfrBackend(normdict_paths={"en": str(path)})
        b.load("en")
        assert b.describe_source("en")["eval_independent"] is False

    def test_cli_verify_fails_on_unknown_provenance(self, tmp_path):
        from mlnorm.cli import main

        path = self._no_provenance(tmp_path)
        with pytest.raises(SystemExit) as exc:
            main(["dict-verify", str(path), "--require-eval-independent"])
        assert exc.value.code == 1

    def test_unproven_ancestor_is_not_independent(self, tmp_path):
        """A descendant of an unaccountable base cannot claim independence."""
        d = tmp_path / "en"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you"), ("ok", "ok")])
        base = NormDict("en")
        base.add_entry("mystery", "solved", source="unknown")
        derived = build_dict(
            "en", [MultiLexNormSource(data_dir=str(tmp_path))],
            base=base, allow_dirty_base=True,
        )
        assert derived.provenance.has_unproven_ancestor()
        assert derived.provenance.eval_independent() is False

    def test_malformed_record_is_not_independent(self):
        prov = BuildProvenance.from_dict({"data_policy_version": "broken"})
        assert prov.eval_independent() is False


class TestDeclarationMustBeBoolean:
    """A truthy stand-in must not switch the held-out guard off."""

    @pytest.mark.parametrize("value", ["false", "true", 0, 1, "", None])
    def test_constructor_rejects_non_bool(self, value):
        with pytest.raises(TypeError):
            MultiLexNormSource(data_dir="x", include_held_out=value)

    def test_constructor_accepts_real_bools(self):
        for value in (True, False):
            src = MultiLexNormSource(data_dir="x", include_held_out=value)
            assert src.policy()["include_held_out"] is value

    def test_quoted_false_does_not_enable_test_data(self, tmp_path):
        """The YAML trap: `include_held_out: "false"` must not opt in."""
        d = tmp_path / "en"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you")])
        _gold(d / "test.norm", [("brb", "be right back")])
        cfg = {"sources": {"multilexnorm": {
            "data_dir": str(tmp_path), "include_held_out": "false",
        }}}
        with pytest.raises(TypeError):
            build_dict_from_config("en", cfg)

    @pytest.mark.parametrize("value", ["false", "true", 1, 0])
    def test_wrong_typed_provenance_flag_is_malformed(self, value):
        prov = BuildProvenance.from_dict({
            "builder_version": BUILDER_VERSION,
            "data_policy_version": DATA_POLICY_VERSION,
            "policy": {"sources": {"multilexnorm": {
                "kind": "entries", "include_held_out": value,
            }}},
            "files": [],
        })
        assert any("include_held_out" in e for e in prov.parse_errors)
        assert prov.declares_held_out() is False

    def test_wrong_typed_flag_is_fatal_on_load(self, tmp_path):
        raw = {
            "_meta": {"lang": "en", "version": 2, "provenance": {
                "builder_version": BUILDER_VERSION,
                "data_policy_version": DATA_POLICY_VERSION,
                "policy": {"sources": {"multilexnorm": {
                    "kind": "entries", "include_held_out": "true",
                }}},
                "files": [{
                    "path": "en/test.norm", "split": "test",
                    "gold_status": "gold", "accepted": True,
                    "n_tokens": 2, "n_gold": 2, "checksum": "sha256:x",
                }],
            }},
            "entries": {"brb": {"norm": "b r b", "count": 1, "total": 1, "tier": 2}},
            "_vocab": {},
        }
        path = tmp_path / "en.normdict.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ContaminatedArtifactError):
            NormDict.load(str(path), verify=False)


class TestUndeclaredHeldOutBlockedBeforeWriting:
    """Every entry point fails in the shared build path, before any output."""

    def _corpus(self, tmp_path):
        d = tmp_path / "en"
        d.mkdir(parents=True, exist_ok=True)
        _gold(d / "train.norm", [("u", "you"), ("ok", "ok")])
        _gold(d / "test.norm", [("brb", "be right back")])
        return str(tmp_path)

    def test_build_dict_refuses(self, tmp_path):
        root = self._corpus(tmp_path)
        with pytest.raises(ContaminatedArtifactError):
            build_dict("en", [MultiLexNormSource(
                data_dir=root, splits=["train", "test"],
            )])

    def test_config_path_refuses(self, tmp_path):
        root = self._corpus(tmp_path)
        cfg = {"sources": {"multilexnorm": {
            "data_dir": root, "splits": ["train", "test"],
        }}}
        with pytest.raises(ContaminatedArtifactError):
            build_dict_from_config("en", cfg)

    def test_explicit_paths_refuse(self, tmp_path):
        self._corpus(tmp_path)
        src = MultiLexNormSource(
            paths={"en": [str(tmp_path / "en" / "test.norm")]},
        )
        with pytest.raises(ContaminatedArtifactError):
            build_dict("en", [src])

    def test_cli_exits_nonzero_and_writes_nothing(self, tmp_path):
        from mlnorm.cli import main

        root = self._corpus(tmp_path)
        out = tmp_path / "en.normdict.json"
        with pytest.raises(SystemExit) as exc:
            main(["dict-build", "--lang", "en", "--sources", "multilexnorm",
                  "--data-dir", root, "--splits", "train,test",
                  "--output", str(out)])
        assert exc.value.code != 0
        assert not out.exists()

    def test_declared_build_succeeds(self, tmp_path):
        from mlnorm.cli import main

        root = self._corpus(tmp_path)
        out = tmp_path / "en.normdict.json"
        main(["dict-build", "--lang", "en", "--sources", "multilexnorm",
              "--data-dir", root, "--splits", "train,test", "--include-test",
              "--output", str(out)])
        assert out.is_file()
        nd = NormDict.load(str(out), verify=False)
        assert "brb" in nd.entries

    def test_escape_hatch_still_available(self, tmp_path):
        root = self._corpus(tmp_path)
        nd = build_dict(
            "en",
            [MultiLexNormSource(data_dir=root, splits=["train", "test"])],
            allow_undeclared_held_out=True,
        )
        assert any(i.code == "held_out_split_used" for i in nd.verify().errors)


class TestSplitsAndIncludeTestCompose:
    """``--splits`` and ``--include-test`` must not cancel each other."""

    def _corpus(self, tmp_path):
        d = tmp_path / "en"
        d.mkdir(parents=True, exist_ok=True)
        _gold(d / "train.norm", [("u", "you")])
        _gold(d / "dev.norm", [("im", "I am")])
        _gold(d / "test.norm", [("brb", "be right back")])
        return str(tmp_path)

    def test_explicit_splits_plus_include_test(self, tmp_path):
        root = self._corpus(tmp_path)
        nd = build_dict("en", [MultiLexNormSource(
            data_dir=root, splits=["train", "dev"], include_held_out=True,
        )])
        assert nd.provenance.splits_used == ["dev", "test", "train"]
        assert "brb" in nd.entries

    def test_narrow_splits_plus_include_test(self, tmp_path):
        root = self._corpus(tmp_path)
        nd = build_dict("en", [MultiLexNormSource(
            data_dir=root, splits=["train"], include_held_out=True,
        )])
        assert nd.provenance.splits_used == ["test", "train"]
        assert "im" not in nd.entries          # dev was genuinely not requested

    def test_no_duplicate_when_test_already_listed(self, tmp_path):
        root = self._corpus(tmp_path)
        src = MultiLexNormSource(
            data_dir=root, splits=["train", "test"], include_held_out=True,
        )
        assert src.policy()["splits"].count("test") == 1

    def test_cli_matches_library_semantics(self, tmp_path):
        from mlnorm.cli import main

        root = self._corpus(tmp_path)
        out = tmp_path / "en.normdict.json"
        main(["dict-build", "--lang", "en", "--sources", "multilexnorm",
              "--data-dir", root, "--splits", "train,dev", "--include-test",
              "--output", str(out)])
        nd = NormDict.load(str(out), verify=False)
        assert nd.provenance.splits_used == ["dev", "test", "train"]


class TestDeclaredBaseIsUsable:
    """A base that openly declared held-out data is a legitimate starting point."""

    def _corpus(self, tmp_path, name="en"):
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        _gold(d / "train.norm", [("u", "you"), ("ok", "ok")])
        _gold(d / "test.norm", [("brb", "be right back")])
        return str(tmp_path)

    def test_declared_base_needs_no_allow_dirty_base(self, tmp_path):
        root = self._corpus(tmp_path)
        base = build_dict(
            "en", [MultiLexNormSource(data_dir=root, include_held_out=True)],
        )
        derived = build_dict(
            "en", [MultiLexNormSource(data_dir=root)], base=base,
        )
        assert "brb" in derived.entries

    def test_derived_dictionary_stays_non_independent(self, tmp_path):
        root = self._corpus(tmp_path)
        base = build_dict(
            "en", [MultiLexNormSource(data_dir=root, include_held_out=True)],
        )
        derived = build_dict(
            "en", [MultiLexNormSource(data_dir=root)], base=base,
        )
        assert derived.provenance.eval_independent() is False
        assert any(
            i.code == "held_out_split_declared"
            for i in derived.verify(require_eval_independence=True).errors
        )

    def test_base_without_provenance_is_still_refused(self, tmp_path):
        """Distinguishing a warning from missing evidence, not ignoring both."""
        root = self._corpus(tmp_path)
        base = NormDict("en")
        base.add_entry("mystery", "solved", source="unknown")
        with pytest.raises(ContaminatedArtifactError):
            build_dict("en", [MultiLexNormSource(data_dir=root)], base=base)

    def test_base_with_undeclared_leak_is_still_refused(self, tmp_path):
        root = self._corpus(tmp_path)
        leaky = build_dict(
            "en",
            [MultiLexNormSource(data_dir=root, splits=["train", "test"])],
            allow_undeclared_held_out=True,
        )
        with pytest.raises(ContaminatedArtifactError):
            build_dict("en", [MultiLexNormSource(data_dir=root)], base=leaky)

    def test_base_with_malformed_provenance_is_still_refused(self, tmp_path):
        root = self._corpus(tmp_path)
        base = build_dict("en", [MultiLexNormSource(data_dir=root, include_held_out=True)])
        base.provenance = BuildProvenance.from_dict({"data_policy_version": "broken"})
        with pytest.raises(ContaminatedArtifactError):
            build_dict("en", [MultiLexNormSource(data_dir=root)], base=base)


# ---------------------------------------------------------------------------
# A failed build must not leave anything behind
# ---------------------------------------------------------------------------

class TestBuildIsAtomic:
    """
    Sources are read lazily during the merge, so a build can fail after
    earlier sources were already counted. The base must survive that
    untouched — otherwise held-out mappings persist under provenance that
    still describes a clean train-only build.
    """

    def _files(self, tmp_path):
        d = tmp_path / "en"
        d.mkdir(parents=True, exist_ok=True)
        _gold(d / "train.norm", [("u", "you"), ("ok", "ok")])
        _gold(d / "test.norm", [("brb", "be right back")])
        _masked(d / "dev.norm", ["zzz", "yyy"])
        return d

    def _clean_base(self, tmp_path):
        d = self._files(tmp_path)
        return build_dict(
            "en", [MultiLexNormSource(paths={"en": [str(d / "train.norm")]})],
        )

    def _failing_source(self, tmp_path):
        """Reads an annotated test file, then hits a masked one and raises."""
        d = tmp_path / "en"
        return MultiLexNormSource(
            paths={"en": [str(d / "test.norm"), str(d / "dev.norm")]},
            include_held_out=True,
            on_masked="error",
        )

    def test_failed_build_does_not_mutate_the_base(self, tmp_path):
        base = self._clean_base(tmp_path)
        before = {r: (e.norm, e.count, e.total) for r, e in base.entries.items()}
        with pytest.raises(MaskedDataError):
            build_dict(
                "en", [self._failing_source(tmp_path)],
                base=base, allow_dirty_base=True,
            )
        after = {r: (e.norm, e.count, e.total) for r, e in base.entries.items()}
        assert after == before
        assert "brb" not in base.entries

    def test_failed_build_leaves_provenance_truthful(self, tmp_path):
        base = self._clean_base(tmp_path)
        with pytest.raises(MaskedDataError):
            build_dict(
                "en", [self._failing_source(tmp_path)],
                base=base, allow_dirty_base=True,
            )
        assert base.provenance.splits_used == ["train"]
        assert base.provenance.eval_independent() is True

    def test_base_still_passes_independence_after_a_failed_build(self, tmp_path):
        """The reported bug: contaminated entries surviving a clean verdict."""
        base = self._clean_base(tmp_path)
        with pytest.raises(MaskedDataError):
            build_dict(
                "en", [self._failing_source(tmp_path)],
                base=base, allow_dirty_base=True,
            )
        path = tmp_path / "en.normdict.json"
        base.save(str(path))
        reloaded = NormDict.load(str(path), require_eval_independence=True)
        assert "brb" not in reloaded.entries

    def test_successful_build_still_updates_the_base_in_place(self, tmp_path):
        base = self._clean_base(tmp_path)
        d = tmp_path / "en"
        result = build_dict(
            "en",
            [MultiLexNormSource(
                paths={"en": [str(d / "test.norm")]}, include_held_out=True,
            )],
            base=base, allow_dirty_base=True,
        )
        assert result is base
        assert "brb" in base.entries
        assert base.provenance.eval_independent() is False

    def test_clone_isolates_nested_containers(self, tmp_path):
        """A shallow copy would share `sources` and `alternatives`."""
        nd = NormDict("en")
        nd.add_entry("u", "you", source="a")
        nd.add_entry("u", "yoo", source="b")
        nd.add_vocab("hello", freq=5)

        clone = nd.clone()
        clone.entries["u"].alternatives["extra"] = 1.0
        clone.entries["u"].sources.append("c")
        clone.entries["u"].count += 99
        clone.add_entry("new", "entry")
        clone.add_vocab("world", freq=3)

        assert "extra" not in nd.entries["u"].alternatives
        assert "c" not in nd.entries["u"].sources
        assert nd.entries["u"].count != clone.entries["u"].count
        assert "new" not in nd.entries
        assert "world" not in nd.known_words

    def test_failed_build_from_scratch_leaves_no_partial_dict(self, tmp_path):
        """With no base there is nothing to corrupt, but it must still raise."""
        self._files(tmp_path)
        with pytest.raises(MaskedDataError):
            build_dict("en", [self._failing_source(tmp_path)])


class TestEvalIndependenceMatchesVerifier:
    """
    The runtime independence query must not disagree with the verifier.
    Anything that makes ``dict-verify --strict --require-eval-independent``
    fail must also make ``eval_independent()`` false.
    """

    def _assert_agrees(self, prov, n_entries=None):
        verdict = verify_provenance(
            prov, require_provenance=True, require_eval_independence=True,
            n_mapping_entries=n_entries,
        )
        assert prov.eval_independent() is (not verdict.errors)

    def test_unrecognized_builder_is_not_independent(self):
        prov = BuildProvenance.from_dict({
            "builder_version": "homemade/1", "data_policy_version": 1,
            "policy": {}, "files": [],
        })
        assert prov.eval_independent() is False
        self._assert_agrees(prov)

    def test_ancestor_parse_errors_are_not_independent(self):
        prov = BuildProvenance.from_dict({
            "builder_version": BUILDER_VERSION,
            "data_policy_version": DATA_POLICY_VERSION,
            "policy": {"sources": {"multilexnorm": {"kind": "entries"}}},
            "files": [{
                "path": "en/train.norm", "split": "train", "gold_status": "gold",
                "accepted": True, "n_tokens": 2, "n_gold": 2,
                "checksum": "sha256:x",
            }],
            "base": {
                "lang": "en", "entry_count": 1,
                "provenance": {"data_policy_version": "broken"},
            },
        })
        assert prov.eval_independent() is False

    def test_masked_source_accepted_is_not_independent(self):
        prov = BuildProvenance.from_dict({
            "builder_version": BUILDER_VERSION,
            "data_policy_version": DATA_POLICY_VERSION,
            "policy": {"sources": {"multilexnorm": {"kind": "entries"}}},
            "files": [{
                "path": "en/train.norm", "split": "train",
                "gold_status": "masked", "accepted": True,
                "n_tokens": 5, "n_gold": 0, "checksum": "sha256:x",
            }],
        })
        assert prov.eval_independent() is False

    def test_unaccounted_mappings_are_not_independent(self):
        """Accounting is part of the verdict, so it is part of the answer."""
        prov = BuildProvenance.from_dict({
            "builder_version": BUILDER_VERSION,
            "data_policy_version": DATA_POLICY_VERSION,
            "policy": {"conflict": "weighted", "sources": {}},
            "files": [],
            "stats": {"entries": 42},
        })
        assert prov.eval_independent() is False

    def test_a_real_clean_build_is_independent(self, tmp_path):
        d = tmp_path / "en"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you"), ("ok", "ok")])
        nd = build_dict("en", [MultiLexNormSource(data_dir=str(tmp_path))])
        assert nd.provenance.eval_independent() is True
        assert nd.verify(require_eval_independence=True).ok

    def test_declared_held_out_is_not_independent(self, tmp_path):
        d = tmp_path / "en"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you")])
        _gold(d / "test.norm", [("brb", "be right back")])
        nd = build_dict("en", [MultiLexNormSource(
            data_dir=str(tmp_path), include_held_out=True,
        )])
        assert nd.provenance.eval_independent() is False


class TestMalformedPolicySources:
    """``policy.sources`` is untrusted input and may be any JSON value."""

    @pytest.mark.parametrize(
        "value", ["broken", [{}], True, 5, 1.5],
        ids=["string", "list", "bool", "int", "float"],
    )
    def test_wrong_typed_sources_is_malformed_not_a_crash(self, value):
        prov = BuildProvenance.from_dict({"policy": {"sources": value}})
        assert any("policy.sources" in e for e in prov.parse_errors)
        assert prov.declares_held_out() is False
        assert prov.entry_sources() == []

    def test_wrong_typed_source_entry_is_reported(self):
        prov = BuildProvenance.from_dict({
            "policy": {"sources": {"multilexnorm": "not-an-object"}},
        })
        assert any("policy.sources.multilexnorm" in e for e in prov.parse_errors)

    def test_wrong_typed_sources_is_fatal_on_load(self, tmp_path):
        raw = {
            "_meta": {"lang": "en", "version": 2, "provenance": {
                "builder_version": BUILDER_VERSION,
                "data_policy_version": DATA_POLICY_VERSION,
                "policy": {"sources": "broken"},
                "files": [],
            }},
            "entries": {}, "_vocab": {},
        }
        path = tmp_path / "en.normdict.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(ContaminatedArtifactError):
            NormDict.load(str(path), verify=False)

    def test_missing_sources_key_is_not_an_error(self):
        prov = BuildProvenance.from_dict({"policy": {"conflict": "weighted"}})
        assert prov.parse_errors == []

    def test_wellformed_sources_still_read(self):
        prov = BuildProvenance.from_dict({
            "policy": {"sources": {
                "multilexnorm": {"kind": "entries", "include_held_out": True},
            }},
        })
        assert prov.parse_errors == []
        assert prov.declares_held_out() is True
        assert prov.entry_sources() == ["multilexnorm"]


# ---------------------------------------------------------------------------
# Independence is judged against the dictionary, not its self-report
# ---------------------------------------------------------------------------

class TestEntryCountIsAuthoritative:
    """
    The accounting check needs an entry count. Taking it from the provenance's
    own ``stats`` lets a record exonerate itself: claim zero mappings, and the
    check that would have flagged them passes vacuously.
    """

    MISSING = object()

    def _artifact(self, tmp_path, entries_stat):
        stats = {} if entries_stat is self.MISSING else {"entries": entries_stat}
        raw = {
            "_meta": {"lang": "en", "version": 2, "provenance": {
                "builder_version": BUILDER_VERSION,
                "data_policy_version": DATA_POLICY_VERSION,
                # No contributing source recorded, so a real accounting check
                # must flag the one mapping below.
                "policy": {"conflict": "weighted", "sources": {}},
                "files": [],
                "stats": stats,
            }},
            "entries": {"u": {"norm": "you", "count": 1, "total": 1, "tier": 2}},
            "_vocab": {},
        }
        path = tmp_path / "en.normdict.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        return path

    @pytest.mark.parametrize(
        "stat", [1, MISSING, 0], ids=["truthful", "missing", "understated"],
    )
    def test_query_agrees_with_strict_verification(self, tmp_path, stat):
        path = self._artifact(tmp_path, stat)
        nd = NormDict.load(str(path), verify=False)
        assert nd.eval_independent() is False
        with pytest.raises(ContaminatedArtifactError):
            NormDict.load(str(path), require_eval_independence=True)

    def test_understated_count_cannot_launder_the_artifact(self, tmp_path):
        """`stats.entries: 0` while holding a mapping must not report clean."""
        path = self._artifact(tmp_path, 0)
        nd = NormDict.load(str(path), verify=False)
        assert len(nd.entries) == 1
        assert nd.provenance.stats["entries"] == 0
        assert nd.eval_independent() is False

    @pytest.mark.parametrize(
        "stat", [-1, "broken", 1.0, True],
        ids=["negative", "string", "float", "bool"],
    )
    def test_malformed_count_is_rejected_outright(self, tmp_path, stat):
        path = self._artifact(tmp_path, stat)
        prov = BuildProvenance.from_dict(
            json.loads(path.read_text(encoding="utf-8"))["_meta"]["provenance"]
        )
        assert any("stats.entries" in e for e in prov.parse_errors)
        # Malformed provenance is fatal, so the query never gets to answer.
        with pytest.raises(ContaminatedArtifactError):
            NormDict.load(str(path), verify=False)

    def test_backend_uses_the_dictionary_count(self, tmp_path):
        path = self._artifact(tmp_path, 0)
        b = MfrBackend(normdict_paths={"en": str(path)})
        b.load("en")
        assert b.describe_source("en")["eval_independent"] is False

    def test_backend_uses_the_legacy_table_count(self, tmp_path):
        """The legacy path has a real count too: the table's own size."""
        path = tmp_path / "mfr_en.json"
        save_mfr_table({"u": ("you", 1, 1)}, str(path), provenance={
            "builder_version": BUILDER_VERSION,
            "data_policy_version": DATA_POLICY_VERSION,
            "policy": {"conflict": "weighted", "sources": {}},
            "files": [],
            "stats": {"entries": 0},
        })
        b = MfrBackend(table_paths={"en": str(path)})
        b.load("en")
        assert b.describe_source("en")["eval_independent"] is False

    def test_bare_provenance_without_a_count_is_conservative(self):
        """No authoritative count and nothing recorded: cannot demonstrate it."""
        prov = BuildProvenance.from_dict({
            "builder_version": BUILDER_VERSION,
            "data_policy_version": DATA_POLICY_VERSION,
            "policy": {"conflict": "weighted", "sources": {}},
            "files": [],
        })
        assert prov.eval_independent() is False

    def test_supplied_count_overrides_the_recorded_one(self):
        prov = BuildProvenance.from_dict({
            "builder_version": BUILDER_VERSION,
            "data_policy_version": DATA_POLICY_VERSION,
            "policy": {"conflict": "weighted", "sources": {}},
            "files": [],
            "stats": {"entries": 0},
        })
        assert prov.eval_independent() is True            # trusts the record
        assert prov.eval_independent(n_mapping_entries=1) is False

    def test_cli_verify_reports_the_authoritative_answer(self, tmp_path):
        from mlnorm.cli import main

        path = self._artifact(tmp_path, 0)
        with pytest.raises(SystemExit) as exc:
            main(["dict-verify", str(path), "--require-eval-independent"])
        assert exc.value.code == 1

    def test_a_real_build_is_still_independent(self, tmp_path):
        """The tightened check must not reject what the builder produces."""
        d = tmp_path / "en"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you"), ("ok", "ok")])
        nd = build_dict("en", [MultiLexNormSource(data_dir=str(tmp_path))])
        path = tmp_path / "en.normdict.json"
        nd.save(str(path))

        loaded = NormDict.load(str(path), require_eval_independence=True)
        assert loaded.eval_independent() is True
        assert loaded.provenance.stats["entries"] == len(loaded.entries)

    def test_no_provenance_reports_false(self, tmp_path):
        raw = {
            "_meta": {"lang": "en", "version": 2},
            "entries": {"u": {"norm": "you", "count": 1, "total": 1, "tier": 2}},
            "_vocab": {},
        }
        path = tmp_path / "en.normdict.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        nd = NormDict.load(str(path), verify=False)
        assert nd.eval_independent() is False

    def test_empty_dictionary_stays_independent(self, tmp_path):
        """Zero entries genuinely need no accounting."""
        d = tmp_path / "en"
        d.mkdir()
        _gold(d / "train.norm", [("u", "you")])
        nd = build_dict("en", [MultiLexNormSource(data_dir=str(tmp_path))])
        nd.entries.clear()
        assert nd.eval_independent() is True
