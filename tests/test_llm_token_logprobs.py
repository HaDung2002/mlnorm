"""
The OpenAI adapter keeps each token's log-probability and place in the text.

``LlmResponse.logprob`` (the mean of 0.1.1) and the request are unchanged, see
``test_llm_baseline.py``. Real ``OpenAIProvider`` and openai SDK over
``httpx.MockTransport``; sockets are blocked.
"""

from __future__ import annotations

import math
import socket

import pytest

pytest.importorskip("httpx", reason="needs httpx (installed with openai): pip install 'mlnorm-kit[llm]'")
pytest.importorskip("openai", reason="needs openai: pip install 'mlnorm-kit[llm]'")

from mlnorm.backends.llm.providers import (                    # noqa: E402
    AnthropicProvider, HuggingFaceProvider, LlmProvider, LlmResponse, OpenAIProvider,
)
from mlnorm.backends.llm.parsing import _parse_token_slot_response  # noqa: E402
from mlnorm.backends.llm.slot_scores import TOKEN_TEXT_MISMATCH, score_slots  # noqa: E402
from tests.llm_baseline import entry, openai_provider           # noqa: E402


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MLNORM_NETWORK_POLICY", "offline")

    def refuse(*args, **kwargs):
        raise AssertionError("real network access attempted")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def ask(content, logprobs, *, ask_for=True, finish="stop", **options):
    seen = []
    reply = {"message": {"role": "assistant", "content": content}, "logprobs": logprobs,
             "finish_reason": finish}
    return openai_provider(reply, seen, **options).complete(
        "system", "user", max_tokens=64, logprobs=ask_for)


def part(raw: bytes, logprob, **extra):
    """A token given by its bytes, with the lossy string a server shows for it."""
    return {"token": raw.decode("utf-8", "replace"), "bytes": list(raw), "logprob": logprob, **extra}


def test_tokens_are_kept_with_the_text_exactly_as_received():
    response = ask("\n you ", {"content": [entry("\n", -0.5), entry(" yo", -0.1), entry("u ", -0.3)]})
    kept = response.token_logprobs
    assert kept.content == "\n you " and response.text == "you"
    assert kept.lengths == (1, 3, 2) and kept.logprobs == (-0.5, -0.1, -0.3)
    assert kept.problem is None
    assert response.logprob == pytest.approx(-0.3)          # the mean, as before


def test_a_character_split_between_tokens_needs_its_bytes():
    raw = "👍".encode("utf-8")
    kept = ask("👍", {"content": [part(raw[:3], -0.1), part(raw[3:], -0.2)]}).token_logprobs
    assert kept.lengths == (3, 1) and kept.problem is None
    kept = ask("👍", {"content": [part(raw[:3], -0.1, bytes=None),
                                 part(raw[3:], -0.2, bytes=None)]}).token_logprobs
    assert kept.problem == TOKEN_TEXT_MISMATCH and kept.lengths == kept.logprobs == ()


@pytest.mark.parametrize("extra", [{"bytes": None}, {}])
def test_the_token_string_is_used_without_bytes(extra):
    tokens = [{"token": t, "logprob": -0.1, **extra} for t in ("kh", "ông")]
    kept = ask("không", {"content": tokens}).token_logprobs
    assert kept.problem is None and kept.lengths == (2, 4)


@pytest.mark.parametrize("name, tokens", [
    ("other text", [entry("something", -0.1)]),
    ("text missing at the start", [entry("ou", -0.1)]),
    ("text missing at the end", [entry("yo", -0.1)]),
    ("text before the content", [entry("<think>", -0.1), entry("you", -0.1)]),
    ("bytes of another token", [entry("you", -0.1, bytes=[1, 2])]),
    ("not byte values", [entry("you", -0.1, bytes=[300, -1])]),
    ("bytes as text", [entry("you", -0.1, bytes="you")]),
    ("neither bytes nor token", [{"logprob": -0.1}]),
])
def test_tokens_that_do_not_spell_the_reply_give_no_positions(name, tokens):
    response = ask("you", {"content": tokens})
    assert response.token_logprobs.problem == TOKEN_TEXT_MISMATCH
    assert response.token_logprobs.lengths == () == response.token_logprobs.logprobs
    assert response.text == "you" and response.logprob == pytest.approx(-0.1)


@pytest.mark.parametrize("values, kept", [
    ([-0.1, None, -0.3], (-0.1, None, -0.3)), ([None, None, None], (None, None, None)),
])
def test_a_token_without_a_logprob_leaves_the_reply_without_a_mean(values, kept):
    """The others keep theirs; the mean is neither made without it nor with 0 for it."""
    response = ask("you", {"content": [entry(t, v) for t, v in zip(["y", "o", "u"], values)]})
    assert response.logprob is None and response.text == "you"
    assert response.token_logprobs.logprobs == kept and response.token_logprobs.lengths == (1, 1, 1)
    assert response.token_logprobs.problem is None


def test_a_token_that_does_not_name_its_logprob_is_the_same():
    last = entry("u", 0)
    del last["logprob"]
    response = ask("you", {"content": [entry("yo", -0.1), last]})
    assert response.logprob is None and response.token_logprobs.logprobs == (-0.1, None)


def test_tokens_after_the_end_of_the_text_do_not_move_anything():
    kept = ask("you", {"content": [entry("you", -0.1), entry("<|im_end|>", -0.2),
                                   entry("", -0.3)]}).token_logprobs
    assert kept.problem is None and kept.lengths == (3, 10, 0)


def test_the_kept_tokens_give_each_slot_its_score():
    thumb = "👍".encode("utf-8")
    pieces = [(b"\n", 1), (b'{"items":[{"sid":0,"id":0,"src":"u', 1), (b'","out":"', 1), (b"you", .3), (b'"},', .9),
              (b'{"sid":0,"id":1,"src":"+1', 1), (b'","out":"', 1), (thumb[:3], .5), (thumb[3:], .8), (b'"}', 1),
              (b',{"sid":0,"id":2,"src":"uh', 1), (b'","out":', 1), (b"null", .4), (b"}]}", 1), (b"<|im_end|>", 1)]
    content = b"".join(raw for raw, _ in pieces[:-1]).decode("utf-8")
    response = ask(content, {"content": [part(raw, math.log(p)) for raw, p in pieces]})
    answers = _parse_token_slot_response(
        response.text, {(0, 0): "u", (0, 1): "+1", (0, 2): "uh"}, allow_deletion=True)
    scores = score_slots(response.token_logprobs, answers)
    assert answers == {(0, 0): "you", (0, 1): "👍", (0, 2): None}
    assert [s.score for s in scores.values()] == pytest.approx([.27, .4 ** .5, .4])


def test_the_sentinel_is_kept_as_reported():
    kept = ask("you", {"content": [entry("you", -9999.0)]}).token_logprobs
    assert kept.logprobs == (-9999.0,)


@pytest.mark.parametrize("logprobs", [None, {"content": None}, {"content": []}, {}])
def test_a_reply_without_logprobs_has_none(logprobs):
    response = ask("you", logprobs)
    assert response.token_logprobs is None and response.logprob is None
    assert response.text == "you"


def test_nothing_is_kept_when_logprobs_were_not_asked_for():
    response = ask("you", {"content": [entry("you", -0.1)]}, ask_for=False)
    assert response.token_logprobs is None and response.logprob is None


def test_luna_never_reports_them():
    response = ask("you", {"content": [entry("you", -0.1)]}, model="gpt-6-luna")
    assert response.token_logprobs is None and response.logprob is None


def test_a_reply_without_text_has_none():
    response = ask(None, {"content": [entry("you", -0.1)]}, finish="tool_calls")
    assert response.token_logprobs is None and response.logprob == pytest.approx(-0.1)


def test_which_adapters_declare_it():
    assert LlmProvider.supports_token_logprobs is False
    assert OpenAIProvider("gpt-4o-mini-2024-07-18").supports_token_logprobs is True
    assert OpenAIProvider("gpt-6-luna").supports_token_logprobs is False
    assert HuggingFaceProvider.supports_logprobs is True
    assert HuggingFaceProvider.supports_token_logprobs is False
    assert AnthropicProvider.supports_token_logprobs is False


def test_a_response_built_as_before_has_none():
    assert LlmResponse("text", -0.5, 3, 2).token_logprobs is None
