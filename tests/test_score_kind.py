"""
``score_kind``: every score says what it stands for, in results and in files.

The label belongs to the candidate that carries the number, so whatever is
built from a prediction must take both. Files name it only when a slot can be
without a score (``scoring: slot_logprobs``); that the files of every other
configuration are unchanged is checked in ``test_llm_baseline.py``. Offline;
the tests of the command line need PyYAML and the OpenAI SDK.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from mlnorm.backend import (
    _REGISTRY, Backend, BackendCapabilities, PredictOptions, apply_abstention, exports_score_kind,
    register_backend, resolve_copy_score,
)
from mlnorm.backends.llm.backend import LlmBackend
from mlnorm.models import Candidate, EditOp, NormalizedToken, TokenPrediction
from mlnorm.normalizer import Normalizer
from tests import llm_baseline as baseline
from tests.test_llm_slot_scoring_mode import (
    Model, cascade, expected, normalizer, reply_tokens, respond,
)


@pytest.fixture
def plain_backend():
    """A backend that scores as MFR and UFAL do: without saying what its scores are."""
    @register_backend("score_kind_plain")
    class Plain(Backend):
        name = "score_kind_plain"
        capabilities = BackendCapabilities(
            granularity="token", provides_scores=True, provides_candidates=False,
            uses_sentence_context=False, requires_network=False, deterministic=True)

        def predict(self, sentences, lang, options, context=None):
            return [[TokenPrediction(i, [Candidate(tok.text.upper(), 0.9 if tok.text == "go" else 0.1,
                                                   "plain")], self.name, copy_score=0.05)
                     for i, tok in enumerate(sentence)] for sentence in sentences]
    yield Plain
    del _REGISTRY["score_kind_plain"]


def labels(tokens):
    return [(t.output, t.score_kind) for t in tokens]


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def test_the_label_is_the_one_of_the_chosen_candidate():
    chosen = Candidate("a", 0.0, "copy", "convention")
    other = Candidate("b", 0.0, "llm", "unavailable")
    pred = TokenPrediction(0, [chosen, other], "llm")
    assert pred.score_kind == "convention" and pred.alternatives[0].score_kind == "unavailable"
    assert Candidate("a", 0.5, "model").score_kind is None
    assert NormalizedToken([], "a", "a", EditOp.COPY).score_kind is None


def test_raw_text_results_carry_it():
    model = Model(shared=("wanna",))
    result = normalizer(model).normalize("u wanna go !")
    assert labels(result.tokens) == [
        ("you", "slot"), ("want to", "unavailable"), ("go", "slot"), ("!", "convention")]
    assert [t.score for t in result.tokens] == pytest.approx(
        [expected(0, 0, "you"), 0.0, expected(0, 2, "go"), 1.0])
    results = normalizer(Model()).normalize_batch(["u", "", "wanna go"])
    assert [labels(r.tokens) for r in results] == [
        [("you", "slot")], [], [("want to", "slot"), ("go", "slot")]]


def test_a_repaired_merge_keeps_score_and_label():
    nz = normalizer(Model(answers={"pre": "preorder"}), options={"merge_repair": True})
    head, tail = nz.normalize("pre order").tokens
    assert (tail.op, tail.output, tail.score_kind) == (EditOp.MERGE, "", "slot")
    assert tail.score == pytest.approx(expected(0, 1, "order")) and head.score_kind == "slot"


def test_string_mode_has_only_fixed_numbers():
    provider = baseline.fake_provider("you are late", logprob=-0.4)
    result = normalizer(provider, scoring="logprobs", mode="string").normalize("u r late")
    assert [(t.score, t.score_kind) for t in result.tokens] == [
        (0.5, "placeholder"), (0.5, "placeholder"), (1.0, "convention")]


@pytest.mark.parametrize("scoring, kind", [("logprobs", "response"), ("none", "placeholder")])
def test_the_other_scoring_modes_label_results_too(scoring, kind):
    provider = baseline.fake_provider(logprob=-0.2)
    result = normalizer(provider, scoring=scoring).normalize("u late !")
    assert labels(result.tokens) == [("you", kind), ("late", "convention"), ("!", "convention")]


# ---------------------------------------------------------------------------
# Runner-up candidates
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("build", [
    pytest.param(lambda model, **o: normalizer(model, options=o), id="llm"),
    pytest.param(lambda model, **o: cascade([{}], [model], **o), id="cascade"),
    pytest.param(lambda model, abstain_below, **o: cascade(
        [[{"abstain_below": abstain_below}]], [model], **o), id="nested stage"),
])
def test_a_reverted_answer_keeps_its_own_label(build):
    nz = build(Model(shared=("wanna",)), abstain_below=0.5, return_candidates=True)
    unsure, unscored, kept = nz.normalize("u wanna go").tokens
    for token, answer, score, kind in ((unsure, "you", expected(0, 0, "you"), "slot"),
                                       (unscored, "want to", 0.0, "unavailable")):
        assert (token.output, token.score, token.score_kind) == (token.raw, 0.0, "convention")
        [rejected] = token.alternatives
        assert token.abstained and rejected == Candidate(answer, pytest.approx(score), "llm", kind)
    assert kept.alternatives == [] and kept.score_kind == "slot"


def test_a_score_of_zero_is_not_a_missing_score():
    """Only the label tells them apart: a threshold of 0 keeps one and reverts the other."""
    def reply(user):
        return respond([(raw, -9000.0 if raw == b"you" else lp)
                        for raw, lp in reply_tokens(user, shared=("r",))])
    result = normalizer(Model(reply)).normalize("u r")
    assert [(t.output, t.score, t.score_kind) for t in result.tokens] == [
        ("you", 0.0, "slot"), ("are", 0.0, "unavailable")]
    result = normalizer(Model(reply), options={"abstain_below": 0.0}).normalize("u r")
    assert [(t.output, t.abstained) for t in result.tokens] == [("you", False), ("r", True)]


def test_a_copy_without_a_score_is_no_copy_score():
    def pred(kind):
        return TokenPrediction(0, [Candidate("you", 0.9, "llm", "slot"),
                                   Candidate("u", 0.0, "llm", kind)], "llm")
    assert resolve_copy_score(pred("unavailable"), "u") is None
    assert resolve_copy_score(pred("slot"), "u") == 0.0 == resolve_copy_score(pred(None), "u")


# ---------------------------------------------------------------------------
# Alignment records and files
# ---------------------------------------------------------------------------

OLD_FIELDS = ["raw_idx", "raw", "norm", "changed", "score", "backend", "candidate_source", "abstained"]
NEW_FIELDS = [*OLD_FIELDS[:5], "score_kind", *OLD_FIELDS[5:]]


def kinds(alignment, fields=NEW_FIELDS):
    entries = [entry for record in alignment for entry in record["tokens"]]
    assert all(list(entry) == fields for entry in entries)
    return [entry.get("score_kind") for entry in entries]


def test_alignment_names_the_kind_of_every_score():
    model = Model(shared=("wanna",))
    nz = normalizer(model, options={"abstain_below": 0.02})
    _, alignment = nz.normalize_tokens([["u", "r", "!"], ["wanna", "late"]])
    assert kinds(alignment) == ["convention", "convention", "convention", "convention", "slot"]
    # With stripped punctuation a record also has the "core" that was sent.
    _, alignment = nz.normalize_tokens([["late?"]], strip_punct=True)
    [entry] = alignment[0]["tokens"]
    assert (entry["norm"], entry["score"], entry["score_kind"]) == ("late?", 0.009, "slot")
    records = []
    normalizer(Model(shared=("wanna",))).normalize_batch(["u wanna"], collect_alignment=records)
    assert kinds(records) == ["slot", "unavailable"]


def test_a_sentence_that_was_not_sent_has_no_score_of_the_model():
    model = Model()
    _, alignment = normalizer(model).normalize_tokens([["u"], ["r", "u", "r"]], max_tokens=2, strict=False)
    assert kinds(alignment) == ["slot", "convention", "convention", "convention"]


@pytest.mark.parametrize("overrides", [
    dict(scoring="logprobs"), dict(scoring="none"), dict(scoring="logprobs", mode="string")])
def test_records_of_the_other_modes_keep_their_fields(overrides):
    records = []
    provider = baseline.fake_provider(*(["you go"] if "mode" in overrides else []), logprob=-0.2)
    normalizer(provider, **overrides).normalize("u go", collect_alignment=records)
    assert kinds(records, OLD_FIELDS) == [None, None]


def test_a_cascade_names_the_kind_for_the_tokens_of_every_stage(plain_backend):
    plain = {"name": "score_kind_plain", "min_confidence": 0.5}

    def run(scoring):
        nz = Normalizer(lang="en", backend="cascade", backend_config={"stages": [
            plain, {"name": "llm", **baseline.llm_config(scoring=scoring)}]})
        nz._ensure_backend()._ensure_stages()[1][0]._provider = Model(shared=("u",))
        result = nz.normalize_tokens([["go", "u", "r"]])
        return result[0], result[1]
    tokens, alignment = run("slot_logprobs")
    assert tokens == [["GO", "you", "are"]] and kinds(alignment) == [None, "unavailable", "slot"]
    assert kinds(run("logprobs")[1], OLD_FIELDS) == [None] * 3


def test_backends_without_labels_are_as_before(plain_backend):
    nz = Normalizer(lang="en", backend="score_kind_plain", abstain_below=0.5, return_candidates=True)
    records = []
    result = nz.normalize("go u", collect_alignment=records)
    assert [(t.output, t.score, t.score_kind, t.abstained) for t in result.tokens] == [
        ("GO", 0.9, None, False), ("u", 0.05, None, True)]
    assert result.tokens[1].alternatives == [Candidate("U", 0.1, "plain")]
    assert kinds(records, OLD_FIELDS) == [None, None]


def test_who_writes_the_label(plain_backend):
    def llm(scoring):
        return LlmBackend(**baseline.llm_config(scoring=scoring))
    assert [exports_score_kind(llm(s)) for s in ("slot_logprobs", "logprobs", "none")] == [True, False, False]
    assert exports_score_kind(plain_backend()) is False
    assert exports_score_kind(object()) is False and exports_score_kind(MagicMock()) is False
    nested = cascade([{"scoring": "logprobs", "min_confidence": 0.5}, [{}]], [Model(), Model()])
    assert exports_score_kind(nested._ensure_backend()) is True


@pytest.fixture
def run_cli(tmp_path, monkeypatch):
    yaml = pytest.importorskip("yaml", reason="needs PyYAML: pip install 'mlnorm-kit[yaml]'")
    # The model is a fake; the command still checks that the SDK is installed.
    pytest.importorskip("openai", reason="needs openai: pip install 'mlnorm-kit[llm]'")
    from mlnorm.cli import main

    def run(scoring, *arguments):
        monkeypatch.setattr(LlmBackend, "_get_provider", lambda self: Model(shared=("wanna",)))
        config = tmp_path / f"{scoring}.yaml"
        config.write_text(yaml.safe_dump(baseline.llm_config(scoring=scoring)), encoding="utf-8")
        try:
            main([*arguments, "--backend", "llm", "--backend-config", str(config), "--lang", "en"])
        except SystemExit as exc:
            assert exc.code in (0, None)
    return run


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def test_the_jsonl_of_normalize(run_cli, tmp_path):
    source, target = tmp_path / "in.txt", tmp_path / "out.jsonl"
    source.write_text("u wanna go !\n", encoding="utf-8")
    fields = {}
    for scoring in ("logprobs", "slot_logprobs"):
        run_cli(scoring, "normalize", "--input", str(source), "--output", str(target),
                "--format", "jsonl", "--alignment")
        [record] = read_lines(target)
        fields[scoring] = [list(token) for token in record["tokens"]]
    assert [t["score_kind"] for t in record["tokens"]] == ["slot", "unavailable", "slot", "convention"]
    assert all(names[names.index("score") + 1] == "score_kind" for names in fields["slot_logprobs"])
    assert fields["logprobs"] == [[n for n in names if n != "score_kind"] for names in fields["slot_logprobs"]]
    run_cli("slot_logprobs", "normalize", "--input", str(source), "--output", str(target), "--format", "jsonl")
    assert "score" not in target.read_text(encoding="utf-8")


def test_the_alignment_file_of_normalize_dataset(tmp_path):
    from mlnorm.runners import normalize_dataset
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "a.txt").write_text("#1\nu wanna go\n{A#B, positive}\n", encoding="utf-8")
    normalize_dataset(normalizer(Model(shared=("wanna",))), str(tmp_path / "raw"), str(tmp_path / "out"),
                      "vlsp-txt", save_alignment=True, lang="en")
    assert kinds(read_lines(tmp_path / "out" / "a.alignment.jsonl")) == ["slot", "unavailable", "slot"]


def test_the_output_of_normalize_tokens_has_no_scores_in_any_mode(run_cli, tmp_path):
    source = tmp_path / "in.jsonl"
    source.write_text(json.dumps({"sentence_idx": 0, "tokens": ["u", "wanna"]}) + "\n", encoding="utf-8")
    texts = set()
    for scoring in ("logprobs", "slot_logprobs"):
        target = tmp_path / f"{scoring}.jsonl"
        run_cli(scoring, "normalize-tokens", "--input", str(source), "--output", str(target), "--require-ids")
        texts.add(target.read_text(encoding="utf-8"))
    [text] = texts
    assert json.loads(text)["tokens"] == ["you", "want to"] and "score" not in text


def test_abstention_labels_the_copy_only_when_the_answer_was_labelled():
    options = PredictOptions(abstain_below=0.5)
    for kind, copy_kind in ((None, None), ("slot", "convention"), ("response", "convention"),
                            ("placeholder", "convention")):
        pred = TokenPrediction(0, [Candidate("you", 0.1, "llm", kind)], "llm")
        assert apply_abstention(pred, "u", options).candidates == [Candidate("u", 0.0, "copy", copy_kind)]
