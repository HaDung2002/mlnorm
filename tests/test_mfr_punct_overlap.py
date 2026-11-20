"""MFR punctuation restoration through the real lookup and token pipeline."""

import json

import pytest

from mlnorm import Normalizer
from mlnorm.backend import Candidate, TokenPrediction
from mlnorm.backends.mfr import save_mfr_table
from mlnorm.dictionary import NormDict


MAPPINGS = {
    "po": "po'", "oz": "oz.", "St": "St.", "snachts": "'s nachts",
    "u": "you!", "wow": "wow..", "sad": ":)", "self": "",
    "ann": "@other",
}


@pytest.fixture(params=["normdict", "table"])
def config(tmp_path, request):
    """Exercise both supported artifact formats without production resources."""
    if request.param == "normdict":
        nd = NormDict("en")
        for raw, norm in MAPPINGS.items():
            nd.add_entry(raw, norm, source="test")
        path = tmp_path / "en.normdict.json"
        nd.save(str(path))
        return {"normdict_paths": {"en": str(path)}}
    path = tmp_path / "mfr_en.json"
    save_mfr_table({raw: (norm, 1, 1) for raw, norm in MAPPINGS.items()}, str(path))
    return {"table_paths": {"en": str(path)}}


@pytest.mark.parametrize("raw,expected", [
    ("po'", "po'"),
    ("oz.", "oz."),
    ("St.", "St."),
    ("'snachts", "'s nachts"),
    ("oz.,", "oz.,"),
    ("(po')", "(po')"),
    ("oz...", "oz..."),            # retain the RAW ellipsis
    ("u!!!", "you!!!"),            # retain the RAW emphasis
    ("wow.", "wow.."),             # never trim punctuation from the target
    ("(sad).", "(:))."),           # punctuation-only target stays intact
])
def test_lookup_reattaches_only_missing_punctuation(config, raw, expected):
    nz = Normalizer(lang="en", backend="mfr", backend_config=config)
    out, alignment = nz.normalize_tokens(
        [[raw, "unchanged"]], strip_punct=True, sentence_ids=[47])
    assert out == [[expected, "unchanged"]]
    assert alignment[0]["sentence_id"] == 47
    token = alignment[0]["tokens"][0]
    assert (token["raw"], token["norm"], token["changed"]) == (
        raw, expected, raw != expected)
    assert token["candidate_source"] == "lookup"


def test_copy_protection_and_empty_target_guard_keep_raw(config):
    nz = Normalizer(lang="en", backend="mfr", backend_config={
        **config, "empty_target_policy": "copy"})
    raw = ["hello!!", "...", "self!", "(self)", "(@ann),"]
    out, _ = nz.normalize_tokens([raw], strip_punct=True, protect_tokens=True)
    assert out == [raw]


def test_allow_empty_target_keeps_existing_deletion_behavior(config):
    nz = Normalizer(lang="en", backend="mfr", backend_config=config)
    out, _ = nz.normalize_tokens([["self", "self!"]], strip_punct=True)
    assert out == [["", "!"]]


def test_no_strip_uses_exact_lookup_without_reattachment(config):
    nz = Normalizer(lang="en", backend="mfr", backend_config=config)
    raw = ["po'", "oz.", "'snachts", "po", "oz", "snachts"]
    out, _ = nz.normalize_tokens([raw], strip_punct=False)
    assert out == [["po'", "oz.", "'snachts", "po'", "oz.", "'s nachts"]]


@pytest.mark.parametrize("depth", [0, 1])
def test_mfr_policy_survives_cascade_routing(config, depth):
    stage = {"name": "mfr", **config}
    for _ in range(depth):
        stage = {"name": "cascade", "stages": [stage]}
    nz = Normalizer(lang="en", backend="cascade", backend_config={"stages": [stage]})
    out, alignment = nz.normalize_tokens([["po'", "oz.,"]], strip_punct=True)
    assert out == [["po'", "oz.,"]]
    assert alignment[0]["tokens"][0]["backend"] == (
        "cascade:mfr" if depth == 0 else "cascade:cascade")


def test_ufal_reattachment_is_unchanged(monkeypatch):
    # Real UFAL backend identity/policy; fixed predictions avoid model loading.
    from mlnorm.backends.ufal.backend import UfalBackend

    def predict(self, sentences, lang, options, context=None):
        return [[TokenPrediction(i, [Candidate("oz.", 1.0, "model")], "ufal")
                 for i, _ in enumerate(sent)] for sent in sentences]

    monkeypatch.setattr(UfalBackend, "predict", predict)
    nz = Normalizer(lang="en", backend="ufal")
    out, _ = nz.normalize_tokens([["oz."]], strip_punct=True)
    assert out == [["oz.."]]  # UFAL's existing append-only policy


def test_cli_manifest_records_policy_and_actual_change_count(config, tmp_path):
    from mlnorm.cli import main

    src = tmp_path / "input.jsonl"
    dst = tmp_path / "output.jsonl"
    manifest = tmp_path / "manifest.json"
    cfg = tmp_path / "backend.json"
    cfg.write_text(json.dumps(config), encoding="utf-8")
    src.write_text(json.dumps({"sentence_idx": 47, "tokens": ["po'", "oz.,", "po"]})
                   + "\n", encoding="utf-8")
    try:
        main(["normalize-tokens", "--backend", "mfr", "--lang", "en",
              "--backend-config", str(cfg), "--input", str(src), "--output", str(dst),
              "--strip-punct", "--require-ids", "--manifest", str(manifest)])
    except SystemExit as exc:
        assert exc.code == 0
    assert json.loads(dst.read_text()) == {
        "sentence_idx": 47, "tokens": ["po'", "oz.,", "po'"]}
    m = json.loads(manifest.read_text())
    assert m["ok"] is True
    assert m["totals"]["changed_tokens"] == 1
    assert m["totals"]["tokens"] == 3
    assert m["resources"]["artifact"]["overlap_aware_reattachment"] is True
    assert m["resources"]["artifacts"]["en"]["overlap_aware_reattachment"] is True
