"""The casing-only → COPY safety rule applies only to lowercasing profiles.

German (``lowercase=False``) scores case-sensitively and 37.5% of its gold
test edits are case-only (``endlich`` → ``Endlich``). When the model sees the
original casing, a case-only change is its normalization and must survive,
with or without ``enhance``. Profiles that lowercase the model input still get
the RAW casing back for case-only outputs — except that ``trde`` keeps capitals
added to an all-lowercase token (``schule`` → ``Schule``), which the lowercased
input cannot explain. No weights: CPU tensors only.
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from mlnorm.postprocessor import CleanupRules

torch = pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[ufal]'")
pytest.importorskip("transformers", reason="needs transformers: pip install 'mlnorm-kit[ufal]'")

from mlnorm.backends.ufal.inference import InferenceEngine  # noqa: E402
from mlnorm.backends.ufal.input_construction import ModelInput  # noqa: E402
from mlnorm.models import Token, TokenKind  # noqa: E402
from mlnorm.profiles import SUPPORTED_LANGUAGES, get_profile  # noqa: E402


# --- CleanupRules ---------------------------------------------------------

def test_default_still_reverts_casing_only():
    rules = CleanupRules("de")
    assert rules.safety_clean("endlich", "Endlich") == "endlich"


@pytest.mark.parametrize("raw, output", [
    ("endlich", "Endlich"), ("NOCH", "noch"), ("todesgruppe", "Todesgruppe"),
])
def test_disabled_keeps_case_only_normalization(raw, output):
    rules = CleanupRules("de", revert_casing_only=False)
    assert rules.safety_clean(raw, output) == output
    beams = [(output, -0.1), ("other", -9.0)]
    assert rules.clean(raw, output, beams) == output


def test_disabled_keeps_the_other_safety_rules():
    rules = CleanupRules("de", revert_casing_only=False)
    assert rules.safety_clean("ich", "") == "ich"          # 6d false merge
    assert rules.safety_clean("abc", "...") == "abc"       # 6c punctuation
    assert CleanupRules("sr", revert_casing_only=False).safety_clean(
        "nece", "-neće") == "neće"                          # 6a hyphen


# --- InferenceEngine.run wiring -------------------------------------------

class Tokenizer:
    def __call__(self, strings, **kwargs):
        ids = torch.tensor([[int(s)] for s in strings])
        return SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids))

    def decode(self, ids, **kwargs):
        return bytes(int(i) - 3 for i in ids if 3 <= int(i) <= 258).decode(
            "utf-8", errors="replace")


class Model:
    """Two complete beams per input: ``best`` first, then an unrelated one."""

    def __init__(self, best):
        self.best = best

    def generate(self, **kwargs):
        targets = kwargs["input_ids"][:, 0].tolist()
        sequences, scores = [], []
        for target in targets:
            for text, score in ((self.best[target], -0.1), ("zzz", -9.0)):
                sequences.append([0] + [b + 3 for b in text.encode("utf-8")] + [1])
                scores.append(score)
        width = max(map(len, sequences))
        return SimpleNamespace(
            sequences=torch.tensor([s + [0] * (width - len(s)) for s in sequences]),
            sequences_scores=torch.tensor(scores),
        )


def run_engine(lang, raws, best, *, enhance=False):
    model = Model(best)
    registry = SimpleNamespace(
        device="cpu",
        get_model=lambda name, lang: model,
        tokenizer_for=lambda model: Tokenizer(),
        remap_input_ids=lambda ids, model: ids,
        target_format=lambda model: "plain",
    )
    engine = InferenceEngine(registry, decoder_retry_max_length=128)
    inputs = [ModelInput(
        input_str=str(i), sentence_id=0, word_id=i,
        raw_token=Token(text=t, kind=TokenKind.WORD, start=0, end=len(t),
                        space_after=True),
    ) for i, t in enumerate(raws)]
    profile = replace(get_profile(lang), beams=2)
    return [p.output for p in engine.run(inputs, profile, enhance=enhance)]


@pytest.mark.parametrize("enhance", [False, True])
def test_german_keeps_model_casing_with_or_without_enhance(enhance):
    assert get_profile("de").lowercase is False
    outputs = run_engine("de", ["endlich", "NOCH", "hab"],
                         ["Endlich", "noch", "habe"], enhance=enhance)
    assert outputs == ["Endlich", "noch", "habe"]


def test_lowercasing_profile_still_restores_raw_casing():
    assert get_profile("en").lowercase is True
    # The model sees "hello" and answers in lowercase; COPY keeps RAW casing.
    assert run_engine("en", ["Hello"], ["hello"]) == ["Hello"]


# --- trde: capitals added to an all-lowercase token are kept ----------------

@pytest.mark.parametrize("raw, output, expected", [
    ("schule", "Schule", "Schule"),    # adds a capital to a lowercase token: kept
    ("liste", "Liste", "Liste"),
    ("Haha", "haha", "Haha"),          # drops a capital the token had: reverted
    ("Wenn", "wenn", "Wenn"),
    (":D", ":d", ":D"),
    ("Ahaha", "AHAHA", "Ahaha"),       # raw already has capitals: reverted
])
def test_trde_keeps_only_capitals_added_to_a_lowercase_token(raw, output, expected):
    rules = CleanupRules("trde")
    assert rules.safety_clean(raw, output) == expected
    assert rules.clean(raw, output, [(output, -0.1), ("other", -9.0)]) == expected


@pytest.mark.parametrize("enhance", [False, True])
def test_trde_engine_keeps_added_capitals_and_restores_dropped_ones(enhance):
    assert get_profile("trde").lowercase is True          # input still lowercased
    raws = ["schule", "Haha", ":D", "liste", "Wenn"]
    best = ["Schule", "haha", ":d", "Liste", "wenn"]
    assert run_engine("trde", raws, best, enhance=enhance) == [
        "Schule", "Haha", ":D", "Liste", "Wenn"]


OTHER_LOWERCASING = [lang for lang in SUPPORTED_LANGUAGES
                     if get_profile(lang).lowercase and lang != "trde"]


@pytest.mark.parametrize("lang", OTHER_LOWERCASING)
def test_other_lowercasing_profiles_keep_the_old_rule(lang):
    rules = CleanupRules(lang)
    assert rules.safety_clean("schule", "Schule") == "schule"
    assert rules.safety_clean("Haha", "haha") == "Haha"


def test_iden_engine_keeps_the_old_rule():
    assert "iden" in OTHER_LOWERCASING
    assert run_engine("iden", ["schule", "Haha"], ["Schule", "haha"]) == ["schule", "Haha"]
