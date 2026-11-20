"""Exercise real generation/selection/retry code with CPU tensors, no weights."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm[ufal]'")
pytest.importorskip("transformers", reason="needs transformers: pip install 'mlnorm[ufal]'")

from mlnorm.backend import BackendContractError
from mlnorm.backends.ufal.backend import UfalBackend
from mlnorm.backends.ufal.inference import InferenceEngine
from mlnorm.backends.ufal.input_construction import ModelInput
from mlnorm.models import Token, TokenKind
from mlnorm.profiles import get_profile


class Tokenizer:
    def __call__(self, strings, **kwargs):
        ids = torch.tensor([[int(s)] for s in strings])
        return SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids))

    def decode(self, ids, **kwargs):
        return bytes(int(i) - 3 for i in ids if 3 <= int(i) <= 258).decode(
            "utf-8", errors="replace")


class Model:
    def __init__(self, candidates):
        self.candidates = candidates
        self.calls = []

    def generate(self, **kwargs):
        length = kwargs['max_length']
        targets = kwargs['input_ids'][:, 0].tolist()
        self.calls.append((length, targets))
        sequences = []
        scores = []
        for target in targets:
            for rank, candidate in enumerate(self.candidates(target, length)):
                # (text, complete) or (text, complete, score): an explicit
                # score lets a test steer the real postprocessor to a beam
                # other than beam 0 without changing its bias.
                text, complete = candidate[0], candidate[1]
                seq = [0] + [b + 3 for b in text.encode('utf-8')]
                if complete:
                    seq.append(1)
                sequences.append(seq[:length])
                scores.append(candidate[2] if len(candidate) > 2
                              else -0.1 * (rank + 1))
        width = max(map(len, sequences))
        return SimpleNamespace(
            sequences=torch.tensor([s + [0] * (width - len(s)) for s in sequences]),
            sequences_scores=torch.tensor(scores),
        )


class Postprocessor:
    def is_passthrough(self, raw):
        return False

    def __call__(self, raw, beams):
        return beams[0][0]


class Cleanup:
    def safety_clean(self, raw, output):
        return output

    def clean(self, raw, output, beams):
        return beams[1][0]


def run(model, *, texts=("raw",), ceiling=128, strict=True,
        enhance=False, target_format="plain"):
    registry = SimpleNamespace(
        device="cpu", remap_input_ids=lambda ids, model: ids,
        target_format=lambda model: target_format,
    )
    engine = InferenceEngine(registry, decoder_retry_max_length=ceiling)
    inputs = [ModelInput(
        input_str=str(i), sentence_id=7, word_id=19+i,
        raw_token=Token(text=t, kind=TokenKind.WORD, start=0, end=len(t),
                        space_after=True),
    ) for i, t in enumerate(texts)]
    profile = replace(get_profile("de"), beams=2)
    result = engine._run_batch(inputs, model, Tokenizer(), profile,
                               Postprocessor(), Cleanup(), enhance=enhance,
                               strict=strict)
    assert profile.decoder_max_length == 32  # No mutation of shared profiles.
    return result


@pytest.mark.parametrize("text", [
    "https://surfingann.blogspot.nl/2018/03/het-masker-van-de-massamoordenaar-kevin.html.",
    "grundtvigianske-socialdemokratiske", "👍🏻👍🏻👍🏻👍🏻",
])
def test_long_bytes_retry_to_complete_without_truncation(text):
    model = Model(lambda target, length: [(text, True), ("other", True)])
    [prediction] = run(model, texts=(text,))
    assert prediction.output == text
    assert (prediction.sentence_id, prediction.word_id) == (7, 19)
    assert model.calls[0][0] == 32 and model.calls[-1][0] > 32


def test_short_raw_can_require_retry_too():
    model = Model(lambda target, length: [
        ("x" * 31, False) if length == 32 else ("fixed", True), ("other", True)])
    assert run(model, texts=("ar",))[0].output == "fixed"
    assert model.calls == [(32, [0]), (64, [0])]


def test_retry_only_incomplete_slots_preserves_neighbours_and_order():
    def candidates(target, length):
        text = "ok" if target != 1 else "x" * 80
        return [(text, True), ("other", True)]
    model = Model(candidates)
    results = run(model, texts=("first", "long", "last"))
    assert [p.output for p in results] == ["ok", "x" * 80, "ok"]
    assert [p.word_id for p in results] == [19, 20, 21]
    assert model.calls == [(32, [0, 1, 2]), (64, [1]), (128, [1])]


def test_retry_follows_cleanup_selected_beam_not_beam_zero():
    model = Model(lambda target, length: [("finished", True), ("y" * 40, True)])
    assert run(model, enhance=True)[0].output == "y" * 40
    assert model.calls == [(32, [0]), (64, [0])]


def test_unselected_incomplete_beam_does_not_trigger_retry():
    model = Model(lambda target, length: [("finished", True), ("y" * 80, True)])
    assert run(model)[0].output == "finished"
    assert model.calls == [(32, [0])]


def test_retry_exhaustion_refuses_prefix_and_copy_at_exact_ceiling():
    model = Model(lambda target, length: [("x" * length, False), ("raw", True)])
    with pytest.raises(BackendContractError, match="decoder_max_length=100"):
        run(model, ceiling=100)
    assert model.calls == [(32, [0]), (64, [0]), (100, [0])]


def test_retry_disabled_preserves_original_strict_failure():
    model = Model(lambda target, length: [("x" * 60, True), ("other", True)])
    with pytest.raises(BackendContractError, match="decoder_max_length=32"):
        run(model, ceiling=None)
    assert model.calls == [(32, [0])]


def test_lenient_mode_keeps_explicit_legacy_behaviour():
    model = Model(lambda target, length: [("x" * 60, True), ("other", True)])
    assert run(model, strict=False)[0].output == "x" * 31
    assert model.calls == [(32, [0])]


def test_eos_only_deletion_is_complete_without_retry():
    model = Model(lambda target, length: [("", True), ("other", True)])
    assert run(model)[0].output == ""
    assert model.calls == [(32, [0])]


def test_format_mismatch_is_not_hidden_by_retry():
    model = Model(lambda target, length: [("wrong format", True), ("other", True)])
    with pytest.raises(BackendContractError, match="content with no sentinel span"):
        run(model, target_format="span")
    assert model.calls == [(32, [0])]


@pytest.mark.parametrize("failure", ["sequence", "score", "runtime"])
def test_retry_does_not_swallow_other_generation_failures(failure):
    class BrokenModel(Model):
        def generate(self, **kwargs):
            result = super().generate(**kwargs)
            if kwargs['max_length'] > 32:
                if failure == "runtime":
                    raise RuntimeError("generation failed")
                if failure == "sequence":
                    result.sequences = result.sequences[:-1]
                else:
                    result.sequences_scores = result.sequences_scores[:-1]
            return result
    model = BrokenModel(lambda target, length: [("x" * 40, True), ("other", True)])
    error = RuntimeError if failure == "runtime" else BackendContractError
    with pytest.raises(error):
        run(model)
    assert model.calls == [(32, [0]), (64, [0])]


@pytest.mark.parametrize("invalid", [True, False, 0, -1, 1, 32.0, "64", []])
def test_invalid_retry_budget_rejected_before_loading(invalid):
    with pytest.raises(ValueError, match="decoder_retry_max_length"):
        UfalBackend(decoder_retry_max_length=invalid)
    with pytest.raises(ValueError, match="decoder_retry_max_length"):
        InferenceEngine(SimpleNamespace(), decoder_retry_max_length=invalid)


def test_ceiling_cannot_be_below_initial_profile_length():
    model = Model(lambda target, length: [("ok", True), ("other", True)])
    with pytest.raises(ValueError, match="below the initial"):
        run(model, ceiling=16)
    assert model.calls == []


def test_backend_forwards_budget_to_engine_and_provenance():
    backend = UfalBackend(device="cpu", decoder_retry_max_length=128)
    backend._ensure_engine()  # Constructs objects only; loads no checkpoint.
    assert backend._engine.decoder_retry_max_length == 128
    backend._registry = SimpleNamespace(
        model_path_for_lang=lambda lang: "checkpoint",
        loaded_models=lambda: {"checkpoint": {"target_format": "plain"}},
    )
    info = backend.describe_source("de")
    assert info['decoder_max_length_initial'] == 32
    assert info['decoder_retry_max_length'] == 128
    assert info['decoder_retry_policy'] == 'incomplete_selected_beam_double_v1'


# ---------------------------------------------------------------------------
# Passthrough output versus model-dependent output.
#
# Every test below drives the real `_run_batch` loop with the *real*
# AlnumPostprocessor and CleanupRules for Vietnamese — the configuration of the
# two production failures (UD_Vietnamese-VTB dev, "..." at slot 42;
# Small-LexNormViHSD test, ":)))" at slot 18). The stub Postprocessor above
# never passes a token through, which is why none of the earlier tests could
# reach this path.
# ---------------------------------------------------------------------------

from mlnorm.postprocessor import CleanupRules, get_postprocessor  # noqa: E402


def run_real(model, texts, *, ceiling=512, enhance=False, strict=True,
             postprocessor=None, cleanup=None, target_format="plain"):
    registry = SimpleNamespace(
        device="cpu", remap_input_ids=lambda ids, model: ids,
        target_format=lambda model: target_format,
    )
    engine = InferenceEngine(registry, decoder_retry_max_length=ceiling)
    inputs = [ModelInput(
        input_str=str(i), sentence_id=3, word_id=40 + i,
        raw_token=Token(text=t, kind=TokenKind.WORD, start=0, end=len(t),
                        space_after=True),
    ) for i, t in enumerate(texts)]
    profile = replace(get_profile("vi"), beams=2)
    result = engine._run_batch(
        inputs, model, Tokenizer(), profile,
        postprocessor or get_postprocessor(profile.postprocess, profile.bias),
        cleanup or CleanupRules("vi"), enhance=enhance, strict=strict,
    )
    assert profile.decoder_max_length == 32  # shared profile not mutated
    return result


def degenerate(token):
    """Beam 0 repeats the token's last character and never emits EOS."""
    return lambda target, length: [(token[-1] * length, False), ("xyz", True)]


@pytest.mark.parametrize("token", ["...", ":)))"])
def test_passthrough_ignores_an_unused_incomplete_beam(token):
    """The two production failures: output is fixed by the rule, not a beam.

    Before the fix this doubled the decoder length to the ceiling (32 → 512)
    and then raised "did not finish within decoder_max_length=512".
    """
    model = Model(degenerate(token))
    [prediction] = run_real(model, [token])
    assert prediction.output == token
    assert prediction.source == "passthrough"
    assert (prediction.sentence_id, prediction.word_id) == (3, 40)
    assert prediction.raw_token_text == token
    assert model.calls == [(32, [0])], "an unused beam must not trigger retry"


@pytest.mark.parametrize("token", ["...", ":)))"])
def test_passthrough_ignores_an_incomplete_beam_that_matches_the_token(token):
    """A beam can equal the token after whitespace stripping yet be unfinished.

    It would be *selected* by text, but the output still came from the rule.
    """
    model = Model(lambda target, length, t=token: [
        (t + " " * length, False), ("xyz", True)])
    [prediction] = run_real(model, [token])
    assert prediction.output == token
    assert model.calls == [(32, [0])]


def test_mixed_batch_retries_only_the_model_dependent_token():
    """Passthrough slots keep their place; only the ordinary slot retries."""
    def candidates(target, length):
        if target == 1:                          # the ordinary token
            return [("n" * 40, length > 32), ("other", True)]
        return [(".." * length, False), ("xyz", True)]   # passthrough slots
    model = Model(candidates)
    results = run_real(model, ["...", "nguoi", ":)))"])
    assert [p.output for p in results] == ["...", "n" * 40, ":)))"]
    assert [(p.sentence_id, p.word_id) for p in results] == [(3, 40), (3, 41), (3, 42)]
    assert [p.source for p in results] == ["passthrough", "model", "passthrough"]
    assert model.calls == [(32, [0, 1, 2]), (64, [1])]


def test_ordinary_incomplete_selected_beam_still_retries_then_raises():
    """The exemption must not reach tokens whose output comes from a beam."""
    model = Model(lambda target, length: [("n" * length, False), ("other", True)])
    with pytest.raises(BackendContractError, match="decoder_max_length=128"):
        run_real(model, ["nguoi"], ceiling=128)
    assert model.calls == [(32, [0]), (64, [0]), (128, [0])]


def test_model_chosen_copy_is_still_validated():
    """Output equal to RAW is not the criterion: the model may choose COPY.

    Beam 0 is the COPY candidate "abc" but never finishes. The same beam shape
    that is harmless for "..." must still be rejected here.
    """
    model = Model(lambda target, length: [("abc", False), ("other", True)])
    with pytest.raises(BackendContractError, match="did not finish"):
        run_real(model, ["abc"], ceiling=64)
    assert model.calls == [(32, [0]), (64, [0])]


def test_cleanup_restoring_raw_does_not_weaken_validation():
    """A safety rule returning RAW is not a passthrough rule.

    "Abc" is alphanumeric, so the postprocessor consults the beams and picks
    "abc"; the casing-only rule then restores "Abc". The output equals RAW, but
    it was reached through a beam, and that beam must be complete.
    """
    model = Model(lambda target, length: [("abc", False), ("other", True)])
    with pytest.raises(BackendContractError, match="did not finish"):
        run_real(model, ["Abc"], ceiling=64)
    assert model.calls == [(32, [0]), (64, [0])]


def test_the_selected_beam_is_checked_when_beam_zero_is_complete():
    """The real postprocessor picks beam 1 here; beam 0 must not stand in."""
    model = Model(lambda target, length: [
        ("finished", True, -2.0),            # complete, lower score
        ("n" * length, False, -0.1),         # selected, never finishes
    ])
    with pytest.raises(BackendContractError, match="decoder_max_length=64"):
        run_real(model, ["nguoi"], ceiling=64)
    assert model.calls == [(32, [0]), (64, [0])]


def test_eos_only_deletion_stays_a_deletion():
    """A legitimate empty prediction must not be turned into COPY."""
    model = Model(lambda target, length: [("", True), ("other", True)])
    [prediction] = run_real(model, ["abc"])
    assert prediction.output == ""
    assert prediction.source == "model"
    assert model.calls == [(32, [0])]


def test_enhanced_cleanup_keeps_passthrough_tokens_validated():
    """Under enhance, cleanup receives the beams and can return one of them.

    The output of a passthrough token then depends on a beam again, so the
    exemption must not apply: the beam that cleanup chose is validated.
    """
    model = Model(lambda target, length: [("xyz", True), ("." * length, False)])
    with pytest.raises(BackendContractError, match="did not finish"):
        run_real(model, ["..."], ceiling=64, enhance=True, cleanup=Cleanup())
    assert model.calls == [(32, [0]), (64, [0])]


def test_a_postprocessor_that_consults_beams_is_not_exempted():
    """`is_passthrough` alone is not trusted: the returned value must be RAW.

    This postprocessor claims passthrough but returns a beam, so its output is
    model-dependent and the beam it returned must be complete.
    """
    class Inconsistent:
        def is_passthrough(self, raw):
            return True

        def __call__(self, raw, beams):
            return beams[0][0]

    model = Model(lambda target, length: [("." * length, False), ("xyz", True)])
    with pytest.raises(BackendContractError, match="did not finish"):
        run_real(model, ["..."], ceiling=64, postprocessor=Inconsistent())


@pytest.mark.parametrize("failure", ["sequence", "score", "runtime"])
def test_passthrough_batch_still_surfaces_generation_failures(failure):
    """Structural and runtime errors are raised before any per-token logic."""
    class BrokenModel(Model):
        def generate(self, **kwargs):
            if failure == "runtime":
                raise RuntimeError("CUDA out of memory")
            result = super().generate(**kwargs)
            if failure == "sequence":
                result.sequences = result.sequences[:-1]
            else:
                result.sequences_scores = result.sequences_scores[:-1]
            return result

    model = BrokenModel(degenerate("..."))
    error = RuntimeError if failure == "runtime" else BackendContractError
    with pytest.raises(error):
        run_real(model, ["...", ":)))"])


def test_lenient_mode_is_unchanged_for_passthrough():
    model = Model(degenerate("..."))
    [prediction] = run_real(model, ["..."], strict=False)
    assert prediction.output == "..."
    assert model.calls == [(32, [0])]
