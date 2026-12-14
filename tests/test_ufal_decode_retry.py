"""Exercise real generation/selection/retry code with CPU tensors, no weights."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[ufal]'")
pytest.importorskip("transformers", reason="needs transformers: pip install 'mlnorm-kit[ufal]'")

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
                # text may be bytes, to produce invalid UTF-8 on purpose.
                text, complete = candidate[0], candidate[1]
                raw = text if isinstance(text, bytes) else text.encode('utf-8')
                seq = [0] + [b + 3 for b in raw]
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
    """Models the dictionary pass returning beam 1 (as CleanupRules reports it)."""
    def safety_clean(self, raw, output):
        return output

    def clean(self, raw, output, beams):
        return beams[1][0]

    def clean_with_source(self, raw, output, beams):
        return beams[1][0], beams[1][0]


def run(model, *, texts=("raw",), ceiling=128, strict=True,
        enhance=False, target_format="plain", tokenizer=None,
        generation_failures="fail", trace=None, postprocessor=None, cleanup=None):
    registry = SimpleNamespace(
        device="cpu", remap_input_ids=lambda ids, model: ids,
        target_format=lambda model: target_format,
    )
    engine = InferenceEngine(registry, decoder_retry_max_length=ceiling,
                             generation_failures=generation_failures)
    if trace is not None:
        engine.trace_sink = trace.append
    inputs = [ModelInput(
        input_str=str(i), sentence_id=7, word_id=19+i,
        raw_token=Token(text=t, kind=TokenKind.WORD, start=0, end=len(t),
                        space_after=True),
    ) for i, t in enumerate(texts)]
    profile = replace(get_profile("de"), beams=2)
    result = engine._run_batch(inputs, model, tokenizer or Tokenizer(), profile,
                               postprocessor or Postprocessor(), cleanup or Cleanup(),
                               enhance=enhance, strict=strict)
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


def test_lenient_mode_retries_and_never_returns_a_prefix():
    """strict=False used to return the 31-byte prefix; it now gets the same
    retries as a strict run."""
    model = Model(lambda target, length: [("x" * 60, True), ("other", True)])
    prediction = run(model, strict=False)[0]
    assert prediction.output == "x" * 60 and prediction.failure is None
    assert model.calls == [(32, [0]), (64, [0])]


def test_lenient_mode_marks_an_unfinished_beam_after_retries():
    model = Model(lambda target, length: [("x" * 60, True), ("other", True)])
    prediction = run(model, strict=False, ceiling=None)[0]
    assert (prediction.output, prediction.source, prediction.failure) == (
        "raw", "fallback", "incomplete_generation")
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
             postprocessor=None, cleanup=None, target_format="plain",
             tokenizer=None, generation_failures="fail", trace=None, beams=2):
    registry = SimpleNamespace(
        device="cpu", remap_input_ids=lambda ids, model: ids,
        target_format=lambda model: target_format,
    )
    engine = InferenceEngine(registry, decoder_retry_max_length=ceiling,
                             generation_failures=generation_failures)
    if trace is not None:
        engine.trace_sink = trace.append
    inputs = [ModelInput(
        input_str=str(i), sentence_id=3, word_id=40 + i,
        raw_token=Token(text=t, kind=TokenKind.WORD, start=0, end=len(t),
                        space_after=True),
    ) for i, t in enumerate(texts)]
    profile = replace(get_profile("vi"), beams=beams)
    result = engine._run_batch(
        inputs, model, tokenizer or Tokenizer(), profile,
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


# ---------------------------------------------------------------------------
# Generation failures: invalid UTF-8, unfinished beams, generation_failures.
#
# Validity is read from the generated IDs. The tokenizer below decodes like
# ByT5 in Transformers 5.9.0 — invalid bytes dropped — which is what made an
# output with a dangling partial character look valid (`ko`, job 192198).
# ---------------------------------------------------------------------------

from mlnorm.backends.ufal.inference import UfalGenerationFailure  # noqa: E402

KO_PARTIAL = ("ㅋ" * 3).encode() + b"\xe3\x85"   # EOS right after 2 of 3 bytes


class IgnoringTokenizer(Tokenizer):
    def decode(self, ids, **kwargs):
        return bytes(int(i) - 3 for i in ids if 3 <= int(i) <= 258).decode(
            "utf-8", errors="ignore")


def test_invalid_utf8_after_eos_fails_without_retry():
    model = Model(lambda target, length: [(KO_PARTIAL, True), ("other", True)])
    with pytest.raises(UfalGenerationFailure, match="not valid UTF-8") as err:
        run(model, tokenizer=IgnoringTokenizer())
    assert err.value.kind == "invalid_utf8"
    assert model.calls == [(32, [0])], "EOS already came: more budget cannot fix the bytes"


def test_record_mode_marks_invalid_utf8_and_keeps_neighbours():
    def candidates(target, length):
        return [(KO_PARTIAL, True) if target == 1 else ("ok", True), ("other", True)]
    model = Model(candidates)
    results = run(model, texts=("first", "ㅋㅋㅋ", "last"), tokenizer=IgnoringTokenizer(),
                  generation_failures="record")
    assert [p.output for p in results] == ["ok", "ㅋㅋㅋ", "ok"]
    assert [p.failure for p in results] == [None, "invalid_utf8", None]
    assert [p.source for p in results] == ["model", "fallback", "model"]
    assert [p.word_id for p in results] == [19, 20, 21]
    assert model.calls == [(32, [0, 1, 2])]


def test_record_mode_retries_before_recording_an_unfinished_beam():
    model = Model(lambda target, length: [("x" * length, False), ("other", True)])
    [prediction] = run(model, ceiling=64, generation_failures="record")
    assert (prediction.output, prediction.failure) == ("raw", "incomplete_generation")
    assert model.calls == [(32, [0]), (64, [0])]


def test_record_mode_keeps_other_contract_errors():
    model = Model(lambda target, length: [("wrong format", True), ("other", True)])
    with pytest.raises(BackendContractError, match="content with no sentinel span") as err:
        run(model, target_format="span", generation_failures="record")
    assert not isinstance(err.value, UfalGenerationFailure)


def test_record_mode_keeps_structural_generation_errors():
    class Short(Model):
        def generate(self, **kwargs):
            result = super().generate(**kwargs)
            result.sequences = result.sequences[:-1]
            return result
    model = Short(lambda target, length: [("ok", True), ("other", True)])
    with pytest.raises(BackendContractError, match="sequence"):
        run(model, generation_failures="record")


def test_lenient_mode_marks_invalid_utf8():
    model = Model(lambda target, length: [(KO_PARTIAL, True), ("other", True)])
    [prediction] = run(model, tokenizer=IgnoringTokenizer(), strict=False)
    assert (prediction.output, prediction.source, prediction.failure) == (
        "raw", "fallback", "invalid_utf8")


@pytest.mark.parametrize("invalid", ["maybe", "", True, None, 1])
def test_invalid_generation_failures_rejected_before_loading(invalid):
    with pytest.raises(ValueError, match="generation_failures"):
        UfalBackend(generation_failures=invalid)
    with pytest.raises(ValueError, match="generation_failures"):
        InferenceEngine(SimpleNamespace(), generation_failures=invalid)


# --- which beam is checked ---------------------------------------------------

@pytest.mark.parametrize("mode", ["fail", "record"])
def test_collision_with_a_valid_beam_does_not_hide_invalid_bytes(mode):
    """`ko` at 192/384: beam 0 (EOS, invalid bytes) decodes to the same string
    as beam 1 (EOS, valid) once the tokenizer drops the dangling bytes. The
    postprocessor chose beam 0, and beam 0 is what is checked — the collision
    is recorded, not treated as ambiguous, and beam 1 is never substituted."""
    model = Model(lambda target, length: [
        (KO_PARTIAL, True, -0.1), ("ㅋ" * 3, True, -0.2)])
    trace = []
    if mode == "fail":
        with pytest.raises(UfalGenerationFailure) as err:
            run_real(model, ["ㅋㅋ"], tokenizer=IgnoringTokenizer(), trace=trace)
        assert err.value.kind == "invalid_utf8"
    else:
        [prediction] = run_real(model, ["ㅋㅋ"], tokenizer=IgnoringTokenizer(),
                                trace=trace, generation_failures="record")
        assert (prediction.output, prediction.failure) == ("ㅋㅋ", "invalid_utf8")
    [attempt] = trace
    assert (attempt["source_beam"], attempt["selection"]) == (0, "postprocessor_index")
    assert attempt["decision"] == "invalid_utf8" and attempt["final"] is True
    assert attempt["same_text_beams"] == [
        {"index": 1, "complete": True, "utf8_valid": True, "format_problem": False}]


def test_truncated_beam_equal_to_a_finished_one_is_still_unfinished():
    """`ja` at 96: the chosen beam stops without EOS where another beam ends
    with EOS, so both decode to the same string. The chosen one is unfinished."""
    model = Model(lambda target, length: [("鍵山", False, -0.1), ("鍵山", True, -0.2)])
    trace = []
    [prediction] = run_real(model, ["雛"], ceiling=64, trace=trace,
                            generation_failures="record")
    assert (prediction.output, prediction.failure) == ("雛", "incomplete_generation")
    assert [(a["decoder_max_length"], a["decision"], a["final"]) for a in trace] == [
        (32, "retry", False), (64, "incomplete_generation", True)]
    assert all(a["same_text_beams"][0]["complete"] for a in trace)


@pytest.mark.parametrize("mode", ["fail", "record"])
def test_enhance_choosing_a_string_shared_by_beams_in_different_states_stops(mode):
    """Cleanup returns a string two beams decode to — one finished, one not.
    Which of them produced the output cannot be told, so the call fails, in
    record mode too; no beam is picked because it would pass."""
    class PicksShared:
        def clean(self, raw, output, beams):
            return "ab"

        def safety_clean(self, raw, output):
            return output

    model = Model(lambda target, length: [
        ("zz", True, -0.1), ("ab", True, -0.2), ("ab", False, -0.3)])
    with pytest.raises(BackendContractError, match="cannot tell which beam") as err:
        run_real(model, ["xy"], enhance=True, cleanup=PicksShared(), beams=3,
                 generation_failures=mode)
    assert not isinstance(err.value, UfalGenerationFailure)


def test_postprocessor_without_index_and_a_mixed_collision_stops():
    model = Model(lambda target, length: [("ab", False), ("ab", True)])
    with pytest.raises(BackendContractError, match="cannot tell which beam"):
        run(model, generation_failures="record")


def test_postprocessor_index_must_name_its_output():
    class Lying(Postprocessor):
        def select_index(self, raw, beams):
            return 1

    model = Model(lambda target, length: [("ok", True), ("other", True)])
    with pytest.raises(BackendContractError, match="names beam 1"):
        run(model, postprocessor=Lying())


def test_safety_rule_rewrite_is_checked_against_the_beam_that_fed_it():
    """Without enhance, a safety rule only rewrites the chosen beam's string.
    That beam is checked even when the new string equals a finished beam."""
    class RewritesToOther:
        def safety_clean(self, raw, output):
            return "other"

        def clean(self, raw, output, beams):
            return output

    model = Model(lambda target, length: [("x" * length, False, -0.1), ("other", True, -0.2)])
    with pytest.raises(UfalGenerationFailure, match="decoder_max_length=64"):
        run(model, ceiling=64, cleanup=RewritesToOther(),
            postprocessor=get_postprocessor("alnum", 1.0))
    assert model.calls == [(32, [0]), (64, [0])]


# --- trace ---------------------------------------------------------------------

def test_trace_records_every_attempt_and_marks_the_last():
    model = Model(lambda target, length: [("x" * 40, length > 32), ("other", True)])
    trace = []
    [prediction] = run(model, trace=trace)
    assert prediction.output == "x" * 40
    assert [(a["decoder_max_length"], a["decision"], a["final"]) for a in trace] == [
        (32, "retry", False), (64, "accepted", True)]
    last = trace[-1]
    assert (last["sentence"], last["token"], last["raw"]) == (7, 19, "raw")
    assert last["ids"][0] == 0 and last["ids"][last["eos_index"]] == 1
    assert last["complete"] is True and last["utf8_valid"] is True


def test_trace_records_passthrough_without_a_beam():
    trace = []
    run_real(Model(degenerate("...")), ["..."], trace=trace)
    assert trace == [{"sentence": 3, "token": 40, "raw": "...", "decoder_max_length": 32,
                      "decision": "passthrough", "final": True}]


# --- backend -----------------------------------------------------------------

def test_backend_forwards_generation_failures_to_engine_and_provenance():
    backend = UfalBackend(device="cpu", generation_failures="record")
    backend._ensure_engine()  # Constructs objects only; loads no checkpoint.
    assert backend._engine.generation_failures == "record"
    assert backend.slot_status_enabled is True
    assert UfalBackend().slot_status_enabled is False
    assert backend.configuration_identity("de")["generation_failures"] == "record"
    backend._registry = SimpleNamespace(
        model_path_for_lang=lambda lang: "checkpoint",
        loaded_models=lambda: {"checkpoint": {"target_format": "plain"}},
    )
    info = backend.describe_source("de")
    assert info["generation_failures"] == "record"
    assert info["decode_validation_policy"] == "selected_beam_utf8_ids_v1"


def test_reassemble_turns_a_recorded_failure_into_a_marked_fallback():
    from mlnorm.backends.ufal.inference import WordPrediction

    token = Token(text="ㅋㅋ", kind=TokenKind.WORD, start=0, end=2, space_after=True)
    wp = WordPrediction(sentence_id=0, word_id=0, raw_token_text="ㅋㅋ", output="ㅋㅋ",
                        score=0.0, all_beams=[("ㅋㅋ", -0.1)], source="fallback",
                        failure="invalid_utf8")
    [[prediction]] = UfalBackend._reassemble([[token]], [wp], return_candidates=True)
    assert prediction.output == "ㅋㅋ"
    assert prediction.generation_failure == "invalid_utf8"
    assert [c.source for c in prediction.candidates] == ["fallback"]
    assert prediction.copy_score is None


# ---------------------------------------------------------------------------
# Review 28/11: under enhance, a safety rule on the selected beam can produce a
# string another beam holds. The guard checks the beam that fed the rule.
# ---------------------------------------------------------------------------

def _punctuation_rule_case(**kwargs):
    """The postprocessor picks the unfinished "!!!" (higher score); the
    punctuation-only rule turns it into RAW "gud", which beam 1 also holds,
    finished. Looking the result up by its string would check beam 1."""
    model = Model(lambda target, length: [("!!!", False, -0.1), ("gud", True, -0.2)])
    return model, run(model, texts=("gud",), enhance=True, cleanup=CleanupRules("de"),
                      postprocessor=get_postprocessor("alnum", 1.0), **kwargs)


def test_enhance_safety_rewrite_is_checked_on_the_beam_that_fed_it():
    with pytest.raises(UfalGenerationFailure, match="did not finish") as err:
        _punctuation_rule_case()
    assert err.value.kind == "incomplete_generation"


def test_enhance_safety_rewrite_in_record_mode_is_a_marked_fallback():
    trace = []
    model, [prediction] = _punctuation_rule_case(generation_failures="record", trace=trace)
    assert (prediction.output, prediction.source, prediction.failure) == (
        "gud", "fallback", "incomplete_generation")
    assert [(t["decision"], t["source_beam"], t["selection"]) for t in trace] == [
        ("retry", 0, "postprocessor_index"), ("retry", 0, "postprocessor_index"),
        ("incomplete_generation", 0, "postprocessor_index")]
    assert [length for length, _ in model.calls] == [32, 64, 128]


def test_cleanup_rules_report_the_dictionary_choice():
    class Dict:
        def is_known(self, word):
            return word == "good"

        def rerank(self, raw, beams):
            return sorted(beams, key=lambda b: b[0] != "good")

    rules = CleanupRules("en", dict_validator=Dict())
    beams = [("gud", -0.1), ("good", -0.2)]
    assert rules.clean_with_source("gudd", "gud", beams) == ("good", "good")
    assert rules.clean_with_source("gudd", "good", beams) == ("good", None)
    assert rules.clean("gudd", "gud", beams) == "good"
