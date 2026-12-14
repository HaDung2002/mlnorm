"""
Boundary-overlap policy for putting stripped punctuation back
(``normalize_tokens(strip_punct=True)``), LLM backend.

The model is shown the core without its RAW punctuation (``e.a`` for
``e.a.``) and may restore some of it itself; the pipeline must then not add
that part a second time (``e.a..``), and must never take anything away from
the prediction. See ``mlnorm.normalizer._reattach_punctuation``.

Everything goes through ``Normalizer.normalize_tokens()`` with a fake provider
that answers from a table by ``src`` and confirms completion. UFAL keeps
the previous append-only behaviour; MFR opts in, tested separately.
"""

from __future__ import annotations

import json

import pytest

from mlnorm.backend import Backend, BackendCapabilities, Candidate, TokenPrediction
from mlnorm.backends.llm.providers import CompletionStatus, LlmProvider, LlmResponse
from mlnorm.normalizer import Normalizer, _reattach_punctuation

_ENDPOINT = "http://localhost:9999/v1"
_LIMITS = {"context_window_tokens": 32768, "max_output_tokens": 8192}


class Table(LlmProvider):
    def __init__(self, table):
        self.table = table
        self.requests: list[dict] = []

    def complete(self, system, user, **kwargs):
        request = json.loads(user)
        self.requests.append(request)
        items = [{"sid": s["sid"], "id": t["id"], "src": t["src"],
                  "out": self.table.get(t["src"], t["src"])}
                 for s in request["sentences"] for t in s["targets"]]
        return LlmResponse(text=json.dumps({"items": items}, ensure_ascii=False),
                           completion=CompletionStatus.COMPLETE, finish_reason="stop")


def run(raw, table, *, strip=True, **cfg):
    fake = Table(table)
    nz = Normalizer(lang="en", backend="llm", backend_config={"provider": "local", "model": "Qwen2.5-72B-Instruct",
        "cache": "none", "on_reject": "copy", "endpoint": _ENDPOINT, **_LIMITS, **cfg})
    nz._ensure_backend()._provider = fake
    out, _ = nz.normalize_tokens([raw], strip_punct=strip)
    return out[0], fake


@pytest.mark.parametrize("raw, src, out, final", [
    # The reproduction: the model restores the stripped period.
    ("e.a.", "e.a", "e.a.", "e.a."),
    # ...and a comma after it is still put back.
    ("e.a.,", "e.a", "e.a.", "e.a.,"),
    # Unchanged from before: a wrapper around a punctuated prediction.
    ("(u).", "u", "-you", "(-you)."),
    # RAW punctuation absent from the prediction is restored.
    ("u.", "u", "you", "you."),
    ("u!!!", "u", "you", "you!!!"),
    # Suffix only / prefix only / both, reproduced by the model.
    ("u.", "u", "you.", "you."),
    ("¿u", "u", "¿you", "¿you"),
    ("¿u", "u", "you", "¿you"),
    ("(u).", "u", "(you).", "(you)."),
    ('"u"', "u", '"you"', '"you"'),
    ('"u"', "u", "you", '"you"'),
    # Partly reproduced: only the rest is added.
    ("u!!!", "u", "you!", "you!!!"),
    ("(u).", "u", "(you", "(you)."),
    # New or repeated punctuation of the model is kept, never stripped.
    ("u.", "u", "you!", "you!."),
    ("wow.", "wow", "wow..", "wow.."),
    ("u.", "u", "y.o.u", "y.o.u."),
    # A prediction with no word in it is kept whole; the wrapper is added.
    ("(u).", "u", ":)", "(:))."),
    ("(u).", "u", "...", "(...)."),
    ("(u).", "u", ")", "())."),
    ("(u).", "u", ".", "(.)."),
    # L03 values: leading punctuation of the prediction survives.
    ("(u).", "u", "...word", "(...word)."),
    ("(u).", "u", "-5", "(-5)."),
])
def test_reattachment(raw, src, out, final):
    got, fake = run([raw, "x"], {src: out})
    assert fake.requests[0]["sentences"][0]["targets"][0]["src"] == src
    assert got[0] == final


def test_copy_restores_raw_exactly():
    got, _ = run(["e.a.", "(u)."], {})          # every answer is out == src
    assert got == ["e.a.", "(u)."]


def test_protected_token_keeps_raw():
    fake = Table({"u": "you"})
    nz = Normalizer(lang="en", backend="llm", backend_config={"provider": "local", "model": "Qwen2.5-72B-Instruct",
        "cache": "none", "on_reject": "copy", "endpoint": _ENDPOINT, **_LIMITS})
    nz._ensure_backend()._provider = fake
    out, _ = nz.normalize_tokens([["(@ann),", "u."]], strip_punct=True, protect_tokens=True)
    assert out == [["(@ann),", "you."]]
    assert [t["src"] for t in fake.requests[0]["sentences"][0]["targets"]] == ["u"]


def test_deletion_stays_empty():
    got, _ = run(["u.", "(x)."], {"u": None, "x": None}, allow_deletion=True)
    assert got == ["", ""]


def test_strip_punct_off_is_unchanged():
    got, fake = run(["e.a.", "u."], {"e.a.": "e.a..", "u.": "you."}, strip=False)
    assert [t["src"] for t in fake.requests[0]["sentences"][0]["targets"]] == ["e.a.", "u."]
    assert got == ["e.a..", "you."]              # the model's answer, as given


def test_helper_never_cuts_the_prediction():
    for prefix, out, suffix in [("(", "((x", ")"), ("", "x..", "."), ("[", "[[", "]]")]:
        value, _, _ = _reattach_punctuation(prefix, out, suffix, True)
        assert out in value


def test_trace_names_the_reproduced_affix(tmp_path):
    from mlnorm.llm_trace import TraceWriter, load_trace
    writer = TraceWriter(str(tmp_path / "t"))
    scope = writer.start_job("in", "out", {}).batch([0])
    fake = Table({"e.a": "e.a."})
    nz = Normalizer(lang="en", backend="llm", backend_config={"model": "Qwen2.5-72B-Instruct",
        "provider": "openai", "cache": "none", "on_reject": "copy",
        "endpoint": _ENDPOINT, **_LIMITS})
    nz._ensure_backend()._provider = fake
    nz.normalize_tokens([["e.a."]], strip_punct=True, trace=scope)
    writer.finish("completed")
    _, events = load_trace(str(tmp_path / "t"))
    [final] = [e for e in events if e["kind"] == "final"]
    stage = final["slots"][0]["stages"][0]
    assert stage["value"] == "e.a."
    assert "suffix '.'" in stage["reason"] and "not repeated" in stage["reason"]


class _Stub(Backend):
    """A token backend that has not opted into boundary-overlap handling."""

    name = "stub"
    capabilities = BackendCapabilities(
        granularity="token", provides_scores=False, provides_candidates=False,
        uses_sentence_context=False, requires_network=False, deterministic=True)

    def __init__(self, table):
        self.table = table

    def predict(self, sentences, lang, options, context=None):
        return [[TokenPrediction(i, [Candidate(self.table.get(t.text, t.text), 1.0,
                                               "stub")], "stub")
                 for i, t in enumerate(s)] for s in sentences]


def test_other_backends_keep_append_only_reattachment():
    nz = Normalizer(lang="en", backend="mfr")
    nz._backend = _Stub({"e.a": "e.a."})
    out, _ = nz.normalize_tokens([["e.a."]], strip_punct=True)
    assert out == [["e.a.."]]                    # unchanged for opt-out backends


def test_scoping_flags():
    from mlnorm.backends.llm import LlmBackend
    from mlnorm.backends.mfr import MfrBackend
    assert LlmBackend.overlap_aware_reattachment is True
    assert MfrBackend.overlap_aware_reattachment is True
    ufal = pytest.importorskip("mlnorm.backends.ufal.backend", reason="needs the UFAL backend: pip install 'mlnorm-kit[ufal]'")
    assert all(not getattr(cls, "overlap_aware_reattachment", False)
               for cls in vars(ufal).values()
               if isinstance(cls, type) and issubclass(cls, Backend))


# ---------------------------------------------------------------------------
# Inside a cascade: the policy of the stage that produced each prediction
# ---------------------------------------------------------------------------

from mlnorm.backend import _REGISTRY, register_backend  # noqa: E402

_STUB = "test_overlap_stub"
if _STUB not in _REGISTRY:
    @register_backend(_STUB)
    class _ScoredStub(Backend):
        """A non-LLM stage: answers from its table with score 1, else defers."""

        name = _STUB
        capabilities = BackendCapabilities(
            granularity="token", provides_scores=True, provides_candidates=False,
            uses_sentence_context=False, requires_network=False, deterministic=True)

        def __init__(self, table=None, **kwargs):
            self.table = table or {}

        def predict(self, sentences, lang, options, context=None):
            return [[TokenPrediction(i, [Candidate(self.table.get(t.text, t.text),
                                                   1.0 if t.text in self.table else 0.0,
                                                   "stub")], _STUB)
                     for i, t in enumerate(s)] for s in sentences]


def _cascade(stages, provider):
    nz = Normalizer(lang="en", backend="cascade", backend_config={"stages": stages})
    for backend, _ in nz._ensure_backend()._ensure_stages():
        if backend.name == "llm":
            backend._provider = provider
    return nz


_LLM_STAGE = {"provider": "local", "model": "Qwen2.5-72B-Instruct", "name": "llm", "mode": "token", "cache": "none", "on_reject": "copy",
              "endpoint": _ENDPOINT, **_LIMITS}


def test_llm_stage_in_a_cascade_uses_the_overlap_policy():
    nz = _cascade([_LLM_STAGE], Table({"e.a": "e.a."}))
    out, _ = nz.normalize_tokens([["e.a.", "(u)."]], strip_punct=True)
    assert out == [["e.a.", "(u)."]]


def test_each_prediction_follows_the_stage_that_produced_it():
    # One sentence: "e.a." is answered by the non-LLM stage (append-only, as
    # UFAL), "x.y." falls through to the LLM stage (overlap-aware).
    nz = _cascade([{"name": _STUB, "min_confidence": 0.5, "table": {"e.a": "e.a."}},
                   _LLM_STAGE], Table({"x.y": "x.y."}))
    out, alignment = nz.normalize_tokens([["e.a.", "x.y."]], strip_punct=True)
    assert [e["backend"] for e in alignment[0]["tokens"]] == [
        f"cascade:{_STUB}", "cascade:llm"]
    assert out == [["e.a..", "x.y."]]


def _nested(depth):
    stage = _LLM_STAGE
    for _ in range(depth):
        stage = {"name": "cascade", "stages": [stage]}
    return stage


def _leaves(backend):
    stages = getattr(backend, "_ensure_stages", None)
    if stages is None:
        yield backend
        return
    for stage, _ in stages():
        yield from _leaves(stage)


@pytest.mark.parametrize("depth", [1, 2])
def test_nested_cascades_keep_the_llm_policy(depth):
    # cascade > cascade > llm (depth 1) and one level deeper: the outer
    # label is "cascade:cascade", but the prediction still came from the LLM.
    nz = Normalizer(lang="en", backend="cascade",
                    backend_config={"stages": [_nested(depth)]})
    for leaf in _leaves(nz._ensure_backend()):
        leaf._provider = Table({"e.a": "e.a."})
    out, alignment = nz.normalize_tokens([["e.a.", "(u)."]], strip_punct=True)
    assert out == [["e.a.", "(u)."]]
    assert alignment[0]["tokens"][0]["backend"] == "cascade:cascade"   # label unchanged


def test_nested_mixed_cascade_follows_each_producer():
    # Outer: a non-LLM stage, then a cascade holding the LLM. The non-LLM
    # answer keeps append-only reattachment; the nested LLM answer does not.
    nz = Normalizer(lang="en", backend="cascade", backend_config={"stages": [
        {"name": _STUB, "min_confidence": 0.5, "table": {"e.a": "e.a."}},
        _nested(1)]})
    for leaf in _leaves(nz._ensure_backend()):
        if leaf.name == "llm":
            leaf._provider = Table({"x.y": "x.y."})
    out, alignment = nz.normalize_tokens([["e.a.", "x.y."]], strip_punct=True)
    assert [e["backend"] for e in alignment[0]["tokens"]] == [
        f"cascade:{_STUB}", "cascade:cascade"]
    assert out == [["e.a..", "x.y."]]
