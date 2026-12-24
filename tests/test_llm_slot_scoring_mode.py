"""
``scoring: slot_logprobs`` from the configuration to the predictions.

Every slot gets the score of its own answer, whatever batch, order or retry it
came through; a slot without a score meets no threshold; a run that cannot be
scored is refused. The other scoring modes are compared with 0.1.1 in
``test_llm_baseline.py``. Offline; the OpenAI SDK is needed by one test only.
"""

from __future__ import annotations

import contextlib
import json
import math
import sqlite3
import threading

import pytest

from mlnorm.backend import (
    PredictOptions, apply_abstention, meets_score_threshold, validate_predictions,
)
from mlnorm.backends.llm import LlmBackend
from mlnorm.backends.llm.backend import TokenAbstentionError, TokenSlotScoringError
from mlnorm.backends.llm.providers import (
    CompletionStatus, LlmProvider, LlmResponse, make_provider,
)
from mlnorm.backends.llm.slot_scores import TokenLogprobs
from mlnorm.models import Candidate, TokenPrediction
from mlnorm.normalizer import Normalizer
from mlnorm.tokenization import tokenize_from_gold
from tests import llm_baseline as baseline

NEW_TABLE, OLD_TABLE = "completion_cache_slot_v1", "completion_cache_v2"
NAN = float("nan")
#: The probability of every closing quote; an opening one is certain.
QUOTE = 0.9

ANSWERS = {"u": "you", "wanna": "want to", "r": "are", "lol": None}


# ---------------------------------------------------------------------------
# A model whose certainty is known for each address
# ---------------------------------------------------------------------------

def probability(sid, slot):
    """The probability of each content token of one answer; no two slots share it."""
    return (10 * (sid % 9) + slot + 1) / 100


def expected(sid, slot, answer):
    """``exp(S / n)`` by hand: *n* tokens of the same probability, then a quote."""
    lp = math.log(probability(sid, slot))
    n = 1 if answer is None else len(answer.split())
    return math.exp(math.fsum([lp] * n + ([] if answer is None else [math.log(QUOTE)])) / n)


def reply_tokens(user, *, answers=ANSWERS, prob=probability, shared=(), blind=()):
    """
    The tokens of a reply to *user*, items last to first and ``out`` before the
    address. The answer to a source in *shared* is in one token with the source
    of its item; that of one in *blind* has no usable log-probability.
    """
    tokens = [(b'{"items":[', 0.0)]
    items = [(s["sid"], t) for s in json.loads(user)["sentences"] for t in s["targets"]]
    for n, (sid, target) in enumerate(reversed(items)):
        field = "src_b64" if "src_b64" in target else "src"
        src, lp = target["src"], math.log(prob(sid, target["id"]))
        answer = answers.get(src, src)
        if n:
            tokens.append((b",", 0.0))
        tokens.append((b'{"out":', 0.0))
        if answer is None:
            literal = [(b"null", lp)]
        else:
            words = json.dumps(answer, ensure_ascii=False)[1:-1].split(" ")
            literal = [(b'"', 0.0), *((w.encode() if i == 0 else f" {w}".encode(), lp)
                                      for i, w in enumerate(words)), (b'"', math.log(QUOTE))]
        if src in blind:
            literal = [(raw, -9999.0) for raw, _ in literal]
        value = json.dumps(target[field], ensure_ascii=False).encode()
        if src in shared:
            literal = [(b"".join(raw for raw, _ in literal) + f',"{field}":'.encode() + value, lp)]
            value = b""
        else:
            value = f',"{field}":'.encode() + value
        tokens += [*literal, (value + b',"sid":%d,"id":%d}' % (sid, target["id"]), 0.0)]
    return [*tokens, (b"]}", 0.0), (b"<|end|>", -0.5)]


def respond(tokens, **fields):
    content = b"".join(raw for raw, _ in tokens if not raw.startswith(b"<|")).decode()
    values = [lp for _, lp in tokens]
    return LlmResponse(**{
        "text": content, "logprob": sum(values) / len(values), "prompt_tokens": 7,
        "completion_tokens": 9, "completion": CompletionStatus.COMPLETE, "finish_reason": "stop",
        "token_logprobs": TokenLogprobs.from_tokens(content, tokens), **fields})


class Model(LlmProvider):
    """Gives *replies* in order (callables of the user message), then follows the protocol."""
    supports_logprobs = supports_token_logprobs = True

    def __init__(self, *replies, **options):
        self.replies, self.options = list(replies), options
        self.calls, self.lock = [], threading.Lock()

    def complete(self, system, user, *, temperature=0.0, seed=None, max_tokens=256,
                 logprobs=False, timeout=None):
        with self.lock:
            self.calls.append({"user": json.loads(user), "logprobs": logprobs})
            reply = self.replies.pop(0) if self.replies else None
        return reply(user) if reply else respond(reply_tokens(user, **self.options))


def normalizer(provider, *, options=None, **overrides):
    return baseline.llm_normalizer(provider, normalizer=options,
                                   **{"scoring": "slot_logprobs", **overrides})


def predict(provider, sentences, options=PredictOptions(), **overrides):
    """The backend's own predictions, before anything shared touches them."""
    backend = normalizer(provider, **overrides)._ensure_backend()
    tokens = [tokenize_from_gold(sentence, True)[0] for sentence in sentences]
    return validate_predictions(tokens, backend.predict(tokens, "en", options), "llm", options)


def view(pred):
    return pred.output, pred.score, pred.score_kind


def scores_of(alignment):
    return [[token["score"] for token in record["tokens"]] for record in alignment]


# ---------------------------------------------------------------------------
# Each slot has the score of its own answer
# ---------------------------------------------------------------------------

SENTENCES = [["u", "r", "late", "!"], ["wanna", "go", "lol"], ["u", "u"]]


def check_scores(preds, sentences, sids=None):
    for i, (sentence, row) in enumerate(zip(sentences, preds)):
        sid = i if sids is None else sids[i]
        for slot, (raw, pred) in enumerate(zip(sentence, row)):
            if not raw.isalnum():
                assert view(pred) == (raw, 1.0, "convention")
                continue
            answer = ANSWERS.get(raw, raw)
            assert view(pred) == ("" if answer is None else answer,
                                  pytest.approx(expected(sid, slot, answer)), "slot")


def test_a_reply_for_several_sentences_scores_every_slot_by_address():
    model = Model()
    preds = predict(model, SENTENCES)
    assert len(model.calls) == 1 and model.calls[0]["logprobs"] is True
    check_scores(preds, SENTENCES)
    scores = [p.score for row in preds for p in row if p.score_kind == "slot"]
    assert len(set(scores)) == len(scores) == 8


def test_scores_reach_the_results_of_the_normalizer():
    tokens, alignment = normalizer(Model()).normalize_tokens(SENTENCES, sentence_ids=[4, 8, 6])
    assert tokens == [["you", "are", "late", "!"], ["want to", "go", ""], ["you", "you"]]
    assert scores_of(alignment) == [
        [1.0 if raw == "!" else round(expected(sid, slot, ANSWERS.get(raw, raw)), 4)
         for slot, raw in enumerate(sentence)]
        for sid, sentence in zip([4, 8, 6], SENTENCES)]
    result = normalizer(Model()).normalize("u wanna go")
    assert [t.score for t in result.tokens] == pytest.approx(
        [expected(0, 0, "you"), expected(0, 1, "want to"), expected(0, 2, "go")])


@pytest.mark.parametrize("overrides", [
    dict(batch_sentences=1), dict(batch_sentences=2, concurrency=4), dict(batch_sentences=1, concurrency=4)])
def test_the_batches_and_their_order_do_not_matter(overrides):
    sentences = SENTENCES * 3
    model = Model()
    check_scores(predict(model, sentences, **overrides), sentences)
    assert len(model.calls) == math.ceil(len(sentences) / overrides["batch_sentences"])


def not_an_answer(user):
    return respond([(b"{}", 0.0)])


def rejected(user):
    """A complete reply, certain of everything, to sources that were not asked about."""
    text = respond(reply_tokens(user)).text.replace('"src":"', '"src":"x')
    return respond([(text.encode(), 0.0)])


def truncated(user):
    return respond(reply_tokens(user, prob=lambda sid, slot: 1.0),
                   completion=CompletionStatus.TRUNCATED, finish_reason="length")


@pytest.mark.parametrize("replies, calls", [
    pytest.param([rejected], 2, id="retry"),
    pytest.param([not_an_answer], 2, id="not an answer"),
    pytest.param([rejected] * 2, 5, id="split"),
    pytest.param([rejected] * 3, 6, id="split and retry"),
    pytest.param([truncated], 2, id="truncated"),
])
def test_scores_come_from_the_reply_that_was_accepted(replies, calls):
    model = Model(*replies)
    check_scores(predict(model, SENTENCES), SENTENCES)
    assert len(model.calls) == calls


def test_a_base64_recovery_reply_is_scored():
    model = Model(rejected, answers={'5"': "5 inches"})
    [[pred]] = predict(model, [['5"']])
    assert "src_b64" in model.calls[1]["user"]["sentences"][0]["targets"][0]
    assert view(pred) == ("5 inches", pytest.approx(expected(0, 0, "5 inches")), "slot")


# ---------------------------------------------------------------------------
# What the number stands for
# ---------------------------------------------------------------------------

def test_an_answer_that_keeps_the_input_has_the_score_of_the_model():
    [[changed, kept]] = predict(Model(), [["u", "late"]])
    assert changed.copy_score is None
    assert view(kept) == ("late", pytest.approx(expected(0, 1, "late")), "slot")
    assert kept.copy_score == kept.score and kept.candidates[0].source == "copy"


def test_a_slot_that_cannot_be_scored_keeps_its_answer_and_says_so():
    model = Model(shared=("u", "late"), blind=("lol",))
    [[changed, kept, deleted, scored]] = predict(model, [["u", "late", "lol", "r"]])
    assert view(changed) == ("you", 0.0, "unavailable")
    assert view(kept) == ("late", 0.0, "unavailable")
    assert view(deleted) == ("", 0.0, "unavailable")
    assert changed.copy_score is kept.copy_score is deleted.copy_score is None
    assert view(scored) == ("are", pytest.approx(expected(0, 3, "are")), "slot")


def without_logprob(*pieces):
    """
    A reply read by the real OpenAI adapter in which each token of *pieces*, in
    the order of the reply, has ``logprob: null``.
    """
    pytest.importorskip("openai", reason="needs openai: pip install 'mlnorm-kit[llm]'")

    def reply(user):
        missing, tokens = list(pieces), []
        for raw, lp in reply_tokens(user):
            null = bool(missing) and raw == missing[0]
            if null:
                missing.pop(0)
            tokens.append({"token": raw.decode(), "bytes": list(raw), "top_logprobs": [],
                           "logprob": None if null else lp})
        assert not missing
        content = b"".join(raw for raw, _ in reply_tokens(user) if not raw.startswith(b"<|")).decode()
        response = baseline.openai_provider(
            {"message": {"role": "assistant", "content": content}, "logprobs": {"content": tokens}},
            []).complete("system", user, max_tokens=64, logprobs=True)
        assert response.logprob is None
        return response
    return reply


@pytest.mark.parametrize("piece, slot", [
    (b"you", 0), (b"are", 1), (b" to", 2), (b"null", 3), (b"late", 4)])
def test_a_token_without_a_logprob_costs_only_its_own_slot_the_score(tmp_path, piece, slot):
    from mlnorm.llm_trace import TraceWriter, load_trace
    sentence, answers = ["u", "r", "wanna", "lol", "late"], ["you", "are", "want to", None, "late"]
    [preds] = predict(Model(without_logprob(piece)), [sentence])
    for i, (pred, answer) in enumerate(zip(preds, answers)):
        assert view(pred) == (answer or "", *(
            (0.0, "unavailable") if i == slot
            else (pytest.approx(expected(0, i, answer)), "slot")))
    writer = TraceWriter(str(tmp_path / "trace"))
    scope = writer.start_job("in", "out", {}).batch([0])
    normalizer(Model(without_logprob(piece))).normalize_tokens([sentence], trace=scope)
    writer.finish("completed")
    [event] = [e for e in load_trace(str(tmp_path / "trace"))[1] if e["kind"] == "prediction"]
    assert [s["answer_score"]["reason"] for s in event["slots"]] == [
        "logprob_not_reported" if i == slot else None for i in range(5)]


def test_a_quote_without_a_logprob_counts_as_part_of_the_answer():
    # Items come last to first: the first quote is that of "late".
    [[changed, kept]] = predict(Model(without_logprob(b'"')), [["u", "late"]])
    assert view(kept) == ("late", 0.0, "unavailable")
    assert view(changed) == ("you", pytest.approx(expected(0, 0, "you")), "slot")


def test_tokens_without_a_logprob_outside_the_answers_change_no_score():
    outside = [b'{"items":[', b'{"out":', b",", b"]}", b"<|end|>"]
    preds = predict(Model(without_logprob(*outside)), SENTENCES)
    check_scores(preds, SENTENCES)
    assert preds == predict(Model(), SENTENCES)


def test_a_threshold_reverts_only_the_slot_without_a_logprob():
    options = {"abstain_below": 0.0}
    [out], [record] = normalizer(Model(without_logprob(b"you")), options=options).normalize_tokens(
        [["u", "r", "late"]])
    assert out == ["u", "are", "late"]
    assert [t["abstained"] for t in record["tokens"]] == [True, False, False]
    assert record["tokens"][1]["score"] == round(expected(0, 1, "are"), 4)


@pytest.mark.parametrize("piece", [b"you", b"]}"])
def test_the_mode_logprobs_has_no_score_for_a_reply_without_a_mean(piece):
    [preds] = predict(Model(without_logprob(piece)), [["u", "late", "lol", "!"]], scoring="logprobs")
    assert [view(p) for p in preds] == [("you", 0.5, "placeholder"), ("late", 1.0, "convention"),
                                        ("", 0.5, "placeholder"), ("!", 1.0, "convention")]


def test_tokens_that_do_not_spell_the_reply_leave_no_slot_a_score():
    def other_tokens(user):
        response = respond(reply_tokens(user))
        return respond(reply_tokens(user), token_logprobs=TokenLogprobs.from_tokens(
            response.text, reply_tokens(user)[1:]))
    [preds] = predict(Model(other_tokens), [["u", "late"]])
    assert [view(p) for p in preds] == [("you", 0.0, "unavailable"), ("late", 0.0, "unavailable")]


def test_a_number_fixed_by_a_rule_is_called_a_convention():
    [[guarded, passed]] = predict(Model(), [["u", "!"]], token_max_edit_ratio=0.1)
    assert view(guarded) == ("u", 1.0, "convention") and guarded.copy_score == 1.0
    assert view(passed) == ("!", 1.0, "convention")
    [[fallback]] = predict(Model(*[rejected] * 9), [["u"]], PredictOptions(strict=False))
    assert view(fallback) == ("u", 0.0, "convention") and fallback.copy_score is None


@pytest.mark.parametrize("scoring, provider, score, kind", [
    ("logprobs", dict(logprob=-1.0), 0.5, "response"),
    ("logprobs", dict(logprob=None), 0.5, "placeholder"),
    ("logprobs", dict(supports_logprobs=False), 0.5, "placeholder"),
    ("none", dict(logprob=-1.0), 0.5, "placeholder"),
])
def test_the_other_modes_say_what_their_number_is(scoring, provider, score, kind):
    [[changed, kept, deleted, passed]] = predict(
        baseline.fake_provider(**provider), [["u", "late", "lol", "!"]], scoring=scoring)
    assert view(changed) == ("you", score, kind) and view(deleted) == ("", score, kind)
    assert view(kept) == ("late", 1.0, "convention") and view(passed) == ("!", 1.0, "convention")


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

def prediction(score, kind, text="you"):
    return TokenPrediction(0, [Candidate(text, score, "llm", kind)], "llm")


@pytest.mark.parametrize("threshold", [-1.0, 0.0, 0.3, 1.0, NAN])
def test_no_score_meets_no_threshold(threshold):
    for number in (0.0, 0.5, 1.0):
        pred = prediction(number, "unavailable")
        assert meets_score_threshold(pred, threshold) is False
        reverted = apply_abstention(pred, "u", PredictOptions(abstain_below=threshold))
        assert (view(reverted), reverted.abstained) == (("u", 0.0, "convention"), True)
    assert apply_abstention(pred, "u", PredictOptions()) is pred


@pytest.mark.parametrize("kind", [None, "slot", "response", "convention", "placeholder"])
def test_every_other_kind_is_compared_as_before(kind):
    for score in (-2.5, 0.0, 0.3, 0.5, 1.0):
        for threshold in (-3.0, -2.5, 0.0, 0.3, 0.5, 0.9, NAN):
            pred = prediction(score, kind)
            assert meets_score_threshold(pred, threshold) is (score >= threshold)
            result = apply_abstention(pred, "u", PredictOptions(abstain_below=threshold))
            assert result.abstained is (score < threshold)
            assert result.score_kind == (None if kind is None else "convention"
                                         if result.abstained else kind)


@pytest.mark.parametrize("where", ["config", "normalizer"])
@pytest.mark.parametrize("threshold, kept", [
    (-1.0, ["you", "are", "want to"]), (0.0, ["you", "are", "want to"]),
    (expected(0, 2, "are"), ["u", "are", "want to"]),              # exactly at the threshold
    (expected(0, 3, "want to"), ["u", "r", "want to"]), (0.9, ["u", "r", "wanna"]),
])
def test_abstention_compares_the_score_of_each_slot(where, threshold, kept):
    setting = ({"abstain_below": threshold} if where == "config"
               else {"options": {"abstain_below": threshold}})
    model = Model(shared=("lol",))                                 # its deletion has no score
    tokens, alignment = normalizer(model, **setting).normalize_tokens([["u", "lol", "r", "wanna"]])
    assert tokens == [[kept[0], "lol", *kept[1:]]]
    raws = ["u", "r", "wanna"]
    assert [t["abstained"] for t in alignment[0]["tokens"]] == [
        kept[0] == raws[0], True, kept[1] == raws[1], kept[2] == raws[2]]


def test_the_normalizer_setting_still_wins_over_the_configuration():
    nz = normalizer(Model(), options={"abstain_below": 0.001}, abstain_below=0.99)
    assert nz.normalize_tokens([["u"]])[0] == [["you"]]


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("setting", [
    pytest.param(dict(abstain_below=NAN), id="configuration"),
    pytest.param(dict(options={"abstain_below": NAN}), id="normalizer"),
    pytest.param(dict(options={"abstain_below": NAN}, abstain_below=0.5), id="normalizer over configuration"),
])
def test_a_threshold_that_is_not_a_number_is_refused_before_any_request(setting, strict):
    model = Model(shared=("u",))
    with pytest.raises(TokenAbstentionError, match="abstain_below=nan .* is not a number"):
        normalizer(model, **setting).normalize_tokens([["u"]], strict=strict)
    assert model.calls == []


def test_only_the_threshold_that_applies_has_to_be_a_number():
    model = Model(shared=("u",))
    nz = normalizer(model, options={"abstain_below": 0.0}, abstain_below=NAN)
    assert nz.normalize_tokens([["u", "r"]])[0] == [["u", "are"]] and len(model.calls) == 1


@pytest.mark.parametrize("setting", [
    dict(abstain_below=NAN), dict(options={"abstain_below": NAN})])
def test_the_default_mode_still_accepts_it_and_keeps_every_change(setting):
    provider = baseline.fake_provider(logprob=-5.0)
    tokens, alignment = normalizer(provider, scoring="logprobs", **setting).normalize_tokens([["u"]])
    assert tokens == [["you"]] and alignment[0]["tokens"][0]["abstained"] is False


def test_a_margin_is_still_refused():
    model = Model()
    with pytest.raises(TokenAbstentionError, match="abstain_margin"):
        normalizer(model, options={"abstain_margin": 0.1}).normalize_tokens([["u"]])
    assert model.calls == []


# ---------------------------------------------------------------------------
# Cascade
# ---------------------------------------------------------------------------

def cascade(stages, providers, **options):
    """Stages given as ``overrides`` of the LLM configuration, or a list of them (nested)."""
    def spec(stage):
        if isinstance(stage, list):
            return {"name": "cascade", "stages": [spec(s) for s in stage]}
        return {"name": "llm", **baseline.llm_config(**{"scoring": "slot_logprobs", **stage})}

    nz = Normalizer(lang="en", backend="cascade", **options,
                    backend_config={"stages": [spec(s) for s in stages]})
    pending = list(providers)

    def attach(backend):
        for stage, _ in backend._ensure_stages():
            if hasattr(stage, "_ensure_stages"):
                attach(stage)
            else:
                stage._provider = pending.pop(0)
    attach(nz._ensure_backend())
    return nz


@pytest.mark.parametrize("threshold, passed_on", [
    (-1.0, ["lol", "late"]), (0.0, ["lol", "late"]), (expected(0, 2, "are"), ["u", "lol", "late"]),
    (0.99, ["u", "lol", "r", "late"])])
def test_a_slot_without_a_score_goes_on_to_the_next_stage(threshold, passed_on):
    sentence = ["u", "lol", "r", "late"]
    other = {"u": "U2", "lol": "LOL2", "r": "R2", "late": "LATE2"}
    first, last = Model(shared=("lol", "late")), Model(answers=other)
    nz = cascade([{"min_confidence": threshold}, {}], [first, last])
    tokens, _ = nz.normalize_tokens([sentence])
    assert tokens == [[other[raw] if raw in passed_on else ANSWERS[raw] for raw in sentence]]
    assert (len(first.calls), len(last.calls)) == (1, 1)


def test_a_kept_token_is_compared_as_well():
    """In this mode COPY is an answer with a score, not a fixed 1.0 that always passes."""
    first, last = Model(prob=lambda sid, slot: 0.2), Model(answers={"late": "later"})
    nz = cascade([{"min_confidence": 0.5}, {}], [first, last])
    assert nz.normalize_tokens([["late"]])[0] == [["later"]]


@pytest.mark.parametrize("stages, models", [
    pytest.param([{}], 1, id="only stage"),
    pytest.param([{}, {}], 2, id="no threshold"),
    pytest.param([[{}]], 1, id="nested"),
])
def test_where_no_score_is_needed_the_answer_is_used(stages, models):
    model = Model(shared=("u",))
    nz = cascade(stages, [model] + [Model() for _ in range(models - 1)])
    assert nz.normalize_tokens([["u"]])[0] == [["you"]] and len(model.calls) == 1
    tokens = [tokenize_from_gold(["u"], True)[0]]
    [[pred]] = nz._ensure_backend().predict(tokens, "en", PredictOptions())
    assert view(pred) == ("you", 0.0, "unavailable")


@pytest.mark.parametrize("stages, options", [
    pytest.param([{}], {"abstain_below": 0.0}, id="shared"),
    pytest.param([{"abstain_below": 0.0}], {}, id="its own"),
    pytest.param([[{}]], {"abstain_below": 0.0}, id="shared, nested"),
    pytest.param([[{"abstain_below": 0.0}]], {}, id="its own, nested"),
])
def test_abstention_in_a_cascade_reverts_a_slot_without_a_score(stages, options):
    nz = cascade(stages, [Model(shared=("u",))], **options)
    tokens, alignment = nz.normalize_tokens([["u", "r"]])
    assert tokens == [["u", "are"]]
    assert [t["abstained"] for t in alignment[0]["tokens"]] == [True, False]


@pytest.mark.parametrize("stages, options", [
    pytest.param([{}], {"abstain_below": NAN}, id="shared"),
    pytest.param([{"abstain_below": NAN}], {}, id="its own"),
    pytest.param([[{}]], {"abstain_below": NAN}, id="shared, nested"),
    pytest.param([[{"abstain_below": NAN}]], {}, id="its own, nested"),
    pytest.param([{"scoring": "logprobs", "min_confidence": 0.9}, {"abstain_below": NAN}], {}, id="second stage"),
])
def test_a_stage_refuses_a_threshold_that_is_not_a_number_before_any_stage_runs(stages, options):
    models = [Model(shared=("u",)) for _ in stages]
    with pytest.raises(TokenAbstentionError, match="is not a number"):
        cascade(stages, models, **options).normalize_tokens([["u"]])
    assert all(model.calls == [] for model in models)


def test_a_minimum_confidence_that_is_not_a_number_is_refused_too():
    for stages in ([{"min_confidence": NAN}, {}], [[{"min_confidence": NAN}, {}]]):
        models = [Model(), Model()]
        nz = cascade(stages, models)
        for _ in range(2):                                          # every call, not only the first
            with pytest.raises(ValueError, match="min_confidence=nan, which is not a number"):
                nz.normalize_tokens([["u"]])
        assert models[0].calls == models[1].calls == []
    # A stage of the default mode accepts it, and passes on every slot, as before.
    first, last = Model(), Model(answers={"u": "U2"})
    nz = cascade([{"min_confidence": NAN, "scoring": "logprobs"}, {}], [first, last])
    assert nz.normalize_tokens([["u"]])[0] == [["U2"]]
    assert (len(first.calls), len(last.calls)) == (1, 1)


# ---------------------------------------------------------------------------
# Refused
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("overrides, message", [
    (dict(mode="string"), "mode='string' has no slots"),
    (dict(provider="anthropic"), "not 'anthropic'"),
    (dict(provider="huggingface"), "not 'huggingface'"),
    (dict(scoring="slot"), "Must be one of .*'slot_logprobs'"),
])
def test_a_configuration_without_slot_scores_is_refused(overrides, message, tmp_path):
    config = baseline.llm_config(**{"scoring": "slot_logprobs", **overrides},
                                 api_key_file=str(tmp_path / "not read"))
    with pytest.raises(ValueError, match=message):
        LlmBackend(**config)


@pytest.mark.parametrize("abstain_below", [None, 0.5])
@pytest.mark.parametrize("provider", [
    pytest.param(baseline.fake_provider, id="written for 0.1.1"),
    pytest.param(lambda: make_provider("openai", "gpt-6-luna", api_key="not-a-key"), id="luna"),
])
def test_a_provider_without_token_logprobs_is_refused_before_any_request(
        provider, abstain_below, monkeypatch):
    provider = provider()
    monkeypatch.setattr(provider, "complete", lambda *a, **k: pytest.fail("a request was made"))
    nz = normalizer(provider, options={"abstain_below": abstain_below})
    with pytest.raises(TokenSlotScoringError, match="does not report the log-probability"):
        nz.normalize_tokens([["u"]], strict=False)


def without_logprobs(user):
    return respond(reply_tokens(user), logprob=None, token_logprobs=None)


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("abstain_below", [None, 0.5])
def test_a_reply_without_logprobs_stops_the_run_and_is_not_cached(tmp_path, strict, abstain_below):
    path = str(tmp_path / "cache.sqlite")
    model = Model(without_logprobs)
    nz = normalizer(model, options={"abstain_below": abstain_below}, cache="sqlite", cache_path=path)
    with pytest.raises(TokenSlotScoringError, match="carried no log-probabilities"):
        nz.normalize_tokens(SENTENCES, strict=strict)
    assert len(model.calls) == 1                                    # neither retried nor split
    assert all(not table["rows"] for table in baseline.read_cache(path).values())


def test_the_trace_shows_why_the_run_stopped(tmp_path):
    from mlnorm.llm_trace import TraceWriter, load_trace
    writer = TraceWriter(str(tmp_path / "trace"))
    scope = writer.start_job("in", "out", {}).batch([0])
    with pytest.raises(TokenSlotScoringError):
        normalizer(Model(without_logprobs)).normalize_tokens([["u"]], trace=scope)
    writer.finish("failed")
    _, events = load_trace(str(tmp_path / "trace"))
    [parse] = [e for e in events if e["kind"] == "parse"]
    assert (parse["outcome"], parse["consequence"]) == ("rejected_unscored", "raised")


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "cache.sqlite")


def run(path, model, **overrides):
    """One process: the predictions, and how many requests it made."""
    preds = predict(model, SENTENCES, cache="sqlite", cache_path=path, **overrides)
    return preds, len(model.calls)


def test_a_replay_gives_the_same_predictions_without_a_request(path):
    options = dict(shared=("r",), blind=("lol",))
    first, calls = run(path, Model(**options))
    assert calls == 1 and {p.score_kind for row in first for p in row} == {
        "slot", "unavailable", "convention"}
    assert run(path, Model(**options)) == (first, 0)


@pytest.mark.parametrize("pieces", [(b"you",), (b"]}",), (b"null", b"]}")])
def test_a_replay_keeps_what_was_not_reported(path, pieces):
    first, calls = run(path, Model(without_logprob(*pieces)))
    assert calls == 1 and run(path, Model()) == (first, 0)
    kinds = [p.score_kind for row in first for p in row]
    assert kinds.count("unavailable") == sum(piece != b"]}" for piece in pieces)


def test_a_missing_mean_does_not_make_a_scored_reply_unusable(path):
    """
    A NaN mean comes back from the cache as None. Both runs must read the
    tokens instead: same scores, no error, no second request.
    """
    def nan_mean(user):
        return respond(reply_tokens(user, blind=("lol",)), logprob=NAN)
    results = []
    for calls in (1, 0):
        model = Model(nan_mean)
        nz = normalizer(model, options={"abstain_below": 0.0}, cache="sqlite", cache_path=path)
        results.append(nz.normalize_tokens(SENTENCES))
        assert len(model.calls) == calls
    assert results[0] == results[1]
    assert results[0][0] == [["you", "are", "late", "!"], ["want to", "go", "lol"], ["you", "you"]]
    with contextlib.closing(sqlite3.connect(path)) as conn:
        assert conn.execute(f"SELECT logprob FROM {NEW_TABLE}").fetchall() == [(None,)]


def test_an_entry_that_fails_validation_is_removed_and_replaced(path):
    """
    Reading, removing and storing name the same entry: one that does not answer
    the request costs one new call, and the next run replays the new one.
    """
    nz = normalizer(Model(), cache="sqlite", cache_path=path)
    cache = nz._ensure_backend()._get_cache()
    put = cache.put
    cache.put = lambda *args, **kwargs: put(*args[:-1], not_an_answer(None), **kwargs)
    nz.normalize_tokens(SENTENCES)
    [bad] = baseline.read_cache(path)[NEW_TABLE]["rows"]
    assert bad["response_text"] == "{}"

    model = Model()
    nz = normalizer(model, cache="sqlite", cache_path=path)
    cache = nz._ensure_backend()._get_cache()
    delete, removed = cache.delete, []
    cache.delete = lambda *args, **kwargs: removed.append(delete(*args, **kwargs)) or removed[-1]
    result = nz.normalize_tokens(SENTENCES)
    assert removed == [True] and len(model.calls) == 1
    [good] = baseline.read_cache(path)[NEW_TABLE]["rows"]
    assert good["key"] == bad["key"] and good["response_text"] != "{}"

    replay = Model()
    assert normalizer(replay, cache="sqlite", cache_path=path).normalize_tokens(SENTENCES) == result
    assert replay.calls == []


def test_the_modes_share_a_file_and_never_an_entry(path):
    old = Model()
    run(path, old, scoring="logprobs")
    before = baseline.read_cache(path)
    assert set(before) >= {OLD_TABLE} and NEW_TABLE not in before
    assert run(path, Model())[1] == 1                               # not served by the old entry
    after = baseline.read_cache(path)
    assert after.pop(NEW_TABLE)["rows"] and after == before
    assert run(path, Model(), scoring="logprobs")[1] == run(path, Model())[1] == 0


# ---------------------------------------------------------------------------
# The real adapter
# ---------------------------------------------------------------------------

def test_the_request_is_the_one_of_the_default_mode_and_its_tokens_are_scored():
    pytest.importorskip("openai", reason="needs openai: pip install 'mlnorm-kit[llm]'")
    pieces = [('{"items":[{"sid":0,"id":0,"src":"u', 1), ('","out":"', 1), ("you", .3), ('"}]}', .9)]
    reply = {"message": {"role": "assistant", "content": "".join(text for text, _ in pieces)},
             "logprobs": {"content": [baseline.entry(text, math.log(p)) for text, p in pieces]}}
    bodies, scores = [], {}
    for scoring in ("logprobs", "slot_logprobs"):
        [[pred]] = predict(baseline.openai_provider(reply, bodies), [["u"]], scoring=scoring)
        scores[pred.score_kind] = pred.score
    assert bodies[0] == bodies[1] and bodies[0]["logprobs"] is True
    assert scores["slot"] == pytest.approx(.27) and scores["response"] != scores["slot"]
