"""
From the tokens of a token-mode reply to one score per slot.

Standard library only: replies and their tokens are written out here, with a
probability per token, and expected scores are worked out by hand or by a
separate computation. That real servers report tokens in this form is not
shown by these tests.
"""

from __future__ import annotations

import json
import math
import random
import unicodedata

import pytest

from mlnorm.backends.llm import slot_scores
from mlnorm.backends.llm.parsing import _parse_token_slot_response, src_b64
from mlnorm.backends.llm.slot_scores import (
    LITERAL_NOT_LOCATED, LOGPROB_NOT_REPORTED, NO_CONTENT_TOKEN,
    SHARED_WITH_OTHER_VALUE, TOKEN_TEXT_MISMATCH, UNAVAILABLE_REASONS,
    SlotScore, TokenLogprobs, score_slots,
)

A = (0, 0)


def spelled(*parts, content=None):
    """
    A reply given as its tokens: ``(text or bytes, probability)``, or a bare
    text for a certain token (probability 1).
    """
    tokens = []
    for part in parts:
        piece, p = part if isinstance(part, tuple) else (part, 1.0)
        raw = piece if isinstance(piece, bytes) else piece.encode("utf-8")
        tokens.append((raw, math.log(p)))
    if content is None:
        content = b"".join(raw for raw, _ in tokens).decode("utf-8")
    return TokenLogprobs.from_tokens(content, tokens)


def one_slot(*literal, src="u", after="}]}"):
    """A reply with one slot, whose ``out`` is spelled by the tokens in *literal*."""
    return spelled('{"items":[{"sid":0,"id":0,"src":%s,"out":' % json.dumps(src, ensure_ascii=False),
                   *literal, after)


def one_slot_logprobs(*pieces, before=0.0):
    """
    The same with raw log-probabilities: *pieces* follow the opening quote. The
    token of that quote starts after the src value, or it would hold both.
    """
    pieces = [(b'{"items":[{"sid":0,"id":0,"src":"u', before), (b'","out":"', 0.0), *pieces]
    return TokenLogprobs.from_tokens(b"".join(raw for raw, _ in pieces).decode(), pieces)


def accepted(tokens, sources, src_field="src"):
    """The answers the real parser accepts from the reply, as the adapter passes it on."""
    return _parse_token_slot_response(tokens.content.strip(), sources, allow_deletion=True,
                                      src_field=src_field)


def scored(tokens, sources, src_field="src"):
    return score_slots(tokens, accepted(tokens, sources, src_field), src_field=src_field)


# ---------------------------------------------------------------------------
# The formula and what counts as a content token
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("literal, after, covering, content, score", [
    pytest.param(['"', ("you", .3), ('"', .9)], "}]}", 3, 1, 0.27, id="quotes in tokens of their own"),
    pytest.param([('"you"}', .27)], "]}", 1, 1, 0.27, id="the whole literal in one token"),
    pytest.param(['"', ("want", .8), (" to", .5), ('"}', .9)], "]}", 4, 2, 0.60, id="expansion"),
    pytest.param([('","', .3)], "}]}", 1, 1, 0.30, id="a comma with both quotes in one token"),
    pytest.param([('"\\"', .9), ("hi", .8), ('\\"', .9), '"'], "}]}", 4, 3, 0.8653, id="escapes"),
    pytest.param([("null", .4)], "}]}", 1, 1, 0.40, id="deletion in one token"),
    pytest.param([("nu", .5), ("ll", .8)], "}]}", 2, 2, 0.6325, id="deletion in two tokens"),
    pytest.param(['"', ("want", .8), (" ", .5), ("to", .5), '"'], "}]}", 5, 3, 0.5848,
                 id="a space inside is content"),
])
def test_worked_examples(literal, after, covering, content, score):
    result = scored(one_slot(*literal, after=after), {A: "u"})[A]
    assert result.reason is None
    assert (result.covering_tokens, result.content_tokens) == (covering, content)
    assert result.score == pytest.approx(score, abs=5e-5)
    assert result.score == math.exp(result.logprob_sum / result.content_tokens)


def test_the_uncertain_closing_quote_lowers_the_score_and_is_not_counted():
    sure = scored(one_slot('"', ("want", .8), '"'), {A: "u"})[A]
    unsure = scored(one_slot('"', ("want", .8), ('"', .5)), {A: "u"})[A]
    assert (sure.score, unsure.score) == (pytest.approx(.8), pytest.approx(.4))
    assert sure.content_tokens == unsure.content_tokens == 1


def test_the_length_of_an_answer_alone_does_not_lower_its_score():
    for n in (1, 2, 5, 40):
        result = scored(one_slot('"', *[("ab", .9)] * n, '"'), {A: "u"})[A]
        assert result.content_tokens == n and result.score == pytest.approx(.9)


def test_what_a_score_was_made_of_is_kept():
    tokens = one_slot('"', ("wa", .5), ("nt", .8), ('"}', .9), after="]}")
    result = scored(tokens, {A: "u"})[A]
    start, end = result.span
    assert tokens.content.encode()[start:end] == b'"want"'
    assert result.first_token == 1
    assert result.logprobs == tuple(math.log(p) for p in (1, .5, .8, .9))
    assert result.logprob_sum == pytest.approx(sum(result.logprobs))


# ---------------------------------------------------------------------------
# Where an answer is
# ---------------------------------------------------------------------------

EMOJI = "👍🏽".encode("utf-8")
NFD = unicodedata.normalize("NFD", "không")


@pytest.mark.parametrize("literal, answer, score", [
    pytest.param([(' "</', .5), ('x', .8), ('>"', .9)], "</x>", .36 ** (1 / 3), id="tokens across the quotes"),
    pytest.param([' "', (EMOJI[:3], .5), (EMOJI[3:], .8), '"'], "👍🏽", .4 ** .5, id="a character cut in two"),
    pytest.param(['"', ("\\u0111", .5), ("\\u01b0\\u1ee3", .8), ("c", .9), '"'], "được", .36 ** (1 / 3),
                 id="ASCII escapes"),
    pytest.param(['"', ("\\u01", .5), ("11i", .8), '"'], "đi", .4 ** .5, id="an escape cut in two"),
    pytest.param(['"', ("\\ud83d", .5), ("\\udc4d", .8), '"'], "👍", .4 ** .5, id="a surrogate pair"),
    pytest.param(['"', (NFD, .5), '"'], "không", .5, id="NFD, normalized by the parser"),
    pytest.param(['"', (" you", .5), (" ", .8), '"'], "you", .4 ** .5, id="spaces trimmed by the parser"),
    pytest.param(['"', ('\\"\\"', .5), '"'], '""', .5, id="two quotes as the answer"),
    pytest.param(['"', ("null", .5), '"'], "null", .5, id="the word null"),
    pytest.param(['"', ("u", .5), '"'], "u", .5, id="copy"),
    pytest.param(['"', ("}]},{", .5), '"'], "}]},{", .5, id="JSON punctuation in the answer"),
    pytest.param(['"', ('\\"out\\": ', .5), ("1", .8), '"'], '"out": 1', .4 ** .5, id="an answer like a member"),
    pytest.param(["\n  ", ("null", .5), "\n "], None, .5, id="deletion with space around it"),
])
def test_hard_literals(literal, answer, score):
    tokens = one_slot(*literal)
    assert accepted(tokens, {A: "u"}) == {A: answer}
    assert scored(tokens, {A: "u"})[A].score == pytest.approx(score)


def test_the_same_word_elsewhere_is_never_taken_for_the_answer():
    tokens = spelled(
        '{"items":[{"sid":0,"id":0,"src":"', ("you", .1), '","out":"', ("you", .2), '"},',
        '{"sid":0,"id":1,"src":"', ("u", .3), '","out":"', ("you", .4), '"},',
        '{"sid":1,"id":0,"src":"', ("out", .5), '","out":"', ("you", .6), '"}]}')
    result = scored(tokens, {(0, 0): "you", (0, 1): "u", (1, 0): "out"})
    assert {a: round(s.score, 6) for a, s in result.items()} == {(0, 0): .2, (0, 1): .4, (1, 0): .6}


def test_items_and_keys_in_any_order():
    tokens = spelled(
        '{ "items" : [ {"out": "', ("b", .2), '", "id": ', '1, "src": "y", "sid": 7},\n {"src": "x',
        '", "out": "', ("a", .4), '", "sid": ', '7, "id": 0} ] }')
    result = scored(tokens, {(7, 0): "x", (7, 1): "y"})
    assert list(result) == [(7, 1), (7, 0)]                      # as the parser lists them
    assert result[7, 0].score == pytest.approx(.4) and result[7, 1].score == pytest.approx(.2)


@pytest.mark.parametrize("before, after", [
    ("```json\n", "\n```"), ("```\n", "```"), ("\n\n ```json \n", "\n```\n"), ("\n ", " \n"),
    ("\u00a0", "\u3000"),
])
def test_text_the_parser_takes_off_moves_the_positions(before, after):
    tokens = spelled(before, '{"items":[{"sid":0,"id":0,"src":"ư', '","out":"', ("you", .3), '"}]}', after)
    result = scored(tokens, {A: "ư"})[A]
    assert result.score == pytest.approx(.3)
    assert tokens.content.encode()[slice(*result.span)] == b'"you"'


def test_a_base64_recovery_reply():
    src = '"hi" 👍'
    tokens = spelled('{"items":[{"sid":0,"id":0,"src_b64":"%s' % src_b64(src), '","out":"', ("hi", .3), '"}]}')
    assert scored(tokens, {A: src}, "src_b64")[A].score == pytest.approx(.3)
    answers = accepted(tokens, {A: src}, "src_b64")
    assert score_slots(tokens, answers)[A].reason == LITERAL_NOT_LOCATED


def test_tokens_after_the_reply_and_tokens_without_text_change_nothing():
    tokens = [(b'{"items":[{"sid":0,"id":0,"src":"u', 0.0), (b'","out":"', 0.0), (b"yo", math.log(.5)),
              (b"", -5.0), (b"u", math.log(.8)), (b'"}]}', 0.0), (b"<|im_end|>", -3.0), (b"", -9999.0)]
    content = b"".join(raw for raw, _ in tokens[:6]).decode()
    result = scored(TokenLogprobs.from_tokens(content, tokens), {A: "u"})[A]
    assert result.score == pytest.approx(.4 ** .5) and result.covering_tokens == 4


# ---------------------------------------------------------------------------
# No score, and why
# ---------------------------------------------------------------------------

def assert_unavailable(result, reason):
    assert result.reason == reason and reason in UNAVAILABLE_REASONS
    assert result.score is None and result.logprob_sum is None


def test_tokens_that_do_not_spell_the_reply_leave_every_slot_without_a_score():
    content = '{"items":[{"sid":0,"id":0,"src":"u","out":"you"},{"sid":0,"id":1,"src":"r","out":null}]}'
    for tokens in ([(content[1:].encode(), -.1)], [(content[:-1].encode(), -.1)],
                   [(content.replace("you", "yuo").encode(), -.1)], [(None, -.1)], []):
        kept = TokenLogprobs.from_tokens(content, tokens)
        result = scored(kept, {(0, 0): "u", (0, 1): "r"})
        assert list(result) == [(0, 0), (0, 1)]
        for slot in result.values():
            assert_unavailable(slot, TOKEN_TEXT_MISMATCH)
            assert slot == SlotScore(reason=TOKEN_TEXT_MISMATCH)


def test_a_lone_surrogate_in_the_content_has_no_bytes_to_compare():
    kept = TokenLogprobs.from_tokens("\ud83d", [(b"\xed\xa0\xbd", -.1)])
    assert kept.problem == TOKEN_TEXT_MISMATCH


@pytest.mark.parametrize("answers", [
    {A: "other"}, {A: None}, {(0, 1): "you"}, {(1, 0): "you"},
])
def test_an_answer_that_is_not_at_its_address(answers):
    result = score_slots(one_slot('"', ("you", .3), '"'), answers)
    assert list(result) == list(answers)
    for slot in result.values():
        assert_unavailable(slot, LITERAL_NOT_LOCATED)


def test_a_deletion_is_not_the_word_null():
    assert_unavailable(score_slots(one_slot('"null"'), {A: None})[A], LITERAL_NOT_LOCATED)
    assert_unavailable(score_slots(one_slot("null"), {A: "null"})[A], LITERAL_NOT_LOCATED)


@pytest.mark.parametrize("content", [
    "", "you", "[]", "{}", '{"items":', '{"items":[', '{"items":[{"sid":0', '{"items":[1]}', '{"items":{}}',
    '{"items":[{"sid":0,"id":0,"src":"u"}]}', '{"items":[{"sid":0,"id":0,"src":"u","out":"you","x":1}]}',
    '{"items":[{"sid":true,"id":0,"src":"u","out":"you"}]}', '{"items":[{[]:0}]}',
    '{"items":[{"sid":0,"id":0,"src":"u","out":"you","out":"you"}]}',
    '{"items":[{"sid":0,"id":0,"src":"u","out":"you"},{"sid":0,"id":0,"src":"u","out":"you"}]}',
    '{"items":' + "[" * 100_000,
])
def test_text_the_parser_would_refuse_gives_a_reason_not_an_error(content):
    kept = TokenLogprobs.from_tokens(content, [(content.encode(), -.1)])
    assert_unavailable(score_slots(kept, {A: "you"})[A], LITERAL_NOT_LOCATED)


@pytest.mark.parametrize("value, tokens", [
    ("src", ['{"items":[{"sid":0,"id":0,"src":"', ('u","out":"y', .5), 'ou"}]}']),
    ("id", ['{"items":[{"sid":0,"src":"u","id":', ('0,"out":"you"', .5), '}]}']),
    ("sid", ['{"items":[{"id":0,"src":"u","out":"yo', ('u","sid":0', .5), '}]}']),
])
def test_a_token_that_also_holds_another_value_of_the_item(value, tokens):
    assert_unavailable(scored(spelled(*tokens), {A: "u"})[A], SHARED_WITH_OTHER_VALUE)


@pytest.mark.parametrize("shared", ['b"},{"out":"c', '"},{"out":"'])
def test_a_token_over_two_answers_belongs_to_neither(shared):
    before, after = ("a", "d") if shared.startswith("b") else ("ab", "cd")
    tokens = spelled('{"items":[{"sid":0,"id":0,"src":"x', '","out":"', before, (shared, .5), after, '","sid":',
                     '0,"id":1,"src":"y"},{"sid":0,"id":2,"src":"z', '","out":"', ("e", .7), '"}]}')
    result = scored(tokens, {(0, 0): "x", (0, 1): "y", (0, 2): "z"})
    assert_unavailable(result[0, 0], SHARED_WITH_OTHER_VALUE)
    assert_unavailable(result[0, 1], SHARED_WITH_OTHER_VALUE)
    assert result[0, 2].score == pytest.approx(.7)                       # the others keep theirs


def test_punctuation_and_key_names_next_to_an_answer_are_not_another_value():
    tokens = spelled('{"items":[{"sid":0,"id":0,"src":"u', ('","out":"you"},{"', .5),
                     'sid":0,"id":1,"src":"r","out":null}]}')
    assert scored(tokens, {(0, 0): "u", (0, 1): "r"})[0, 0].score == pytest.approx(.5)


@pytest.mark.parametrize("logprob", [
    -9999.0, -10000.0, float("nan"), float("-inf"), float("inf"), 0.01, None, "-0.1", True,
    pytest.param(-10 ** 400, id="too large for a float"),
])
@pytest.mark.parametrize("where", ["content", "closing quote"])
def test_a_covering_token_without_a_usable_logprob(logprob, where):
    middle, last = (logprob, -.1) if where == "content" else (-.1, logprob)
    kept = one_slot_logprobs((b"you", middle), (b'"', last), (b"}]}", -.1))
    assert_unavailable(scored(kept, {A: "u"})[A], LOGPROB_NOT_REPORTED)


def test_an_unusable_logprob_elsewhere_does_not_matter():
    kept = one_slot_logprobs((b"you", math.log(.3)), (b'"', 0.0), (b"}]}", float("nan")), before=-9999.0)
    assert scored(kept, {A: "u"})[A].score == pytest.approx(.3)


def test_rounding_just_above_zero_never_gives_a_score_above_one():
    result = scored(one_slot_logprobs((b"you", 5e-7), (b'"}]}', 1e-7)), {A: "u"})[A]
    assert result.score == 1.0 and result.logprobs == (0.0, 5e-7, 1e-7)


def test_a_very_unlikely_answer_has_a_score():
    result = scored(one_slot_logprobs((b"you", -9998.0), (b'"}]}', 0.0)), {A: "u"})[A]
    assert result.score == 0.0 and result.reason is None                 # 0.0 is a score here


@pytest.mark.parametrize("literal", [['"', '"'], ['""'], ['""}']])
def test_without_a_content_token_nothing_is_divided(literal):
    # The parser refuses an empty answer; this is only what the function does if asked.
    result = score_slots(one_slot(*literal, after="]}" if "}" in literal[-1] else "}]}"), {A: ""})[A]
    assert_unavailable(result, NO_CONTENT_TOKEN)
    assert result.content_tokens == 0 and result.covering_tokens == len(literal)


def test_the_version_names_the_formula():
    assert slot_scores.TOKEN_SLOT_SCORE_VERSION == "token-slots-score/1"


# ---------------------------------------------------------------------------
# Any reply, cut anywhere, against a separate computation
# ---------------------------------------------------------------------------

WORDS = ["you", "want to", "không", NFD, "เธอ", "すごい", "👍🏽", '"hi"', "a\\b", ",", '","', "</x>", "}{",
         "out", '"out": "x"', "null", "\t", "é\u200d", "0", "```"]


def random_reply(rng):
    """
    The text of a reply, written piece by piece, with what each byte belongs to:
    ``(value, is_content)``, or None for punctuation, space and key names.
    """
    text, owner = bytearray(), []

    def add(piece, value=None, content=False):
        raw = piece.encode("utf-8")
        text.extend(raw)
        owner.extend([(value, content) if value is not None else None] * len(raw))

    def space():
        add(rng.choice(["", "", "", " ", "\n", "  "]))

    def string(value, name, quotes_belong):
        # json.dumps with ASCII escapes for some values, UTF-8 for the others.
        inner = json.dumps(value, ensure_ascii=rng.random() < .4)[1:-1]
        add('"', name if quotes_belong else None)
        add(inner, name, True)
        add('"', name if quotes_belong else None)

    fenced = rng.random() < .2
    add(rng.choice(["", "", "\n "]))
    if fenced:
        add("```json\n")
    add('{"items":[')
    addresses = [(sid, i) for sid in range(rng.randint(1, 3)) for i in range(rng.randint(1, 4))]
    rng.shuffle(addresses)
    sources, answers = {}, {}
    for n, address in enumerate(addresses):
        sources[address] = rng.choice(WORDS)
        out = rng.choice([None, *(w for w in WORDS if w.strip())])
        answers[address] = None if out is None else unicodedata.normalize("NFC", out.strip())
        add("," if n else "")
        space()
        add("{")
        for k, key in enumerate(rng.sample(["sid", "id", "src", "out"], 4)):
            add("," if k else "")
            space()
            add(f'"{key}":')
            space()
            if key == "src":
                string(sources[address], ("src", address), False)
            elif key != "out":
                add(str(address[key == "id"]), (key, address), True)
            elif out is None:
                add("null", ("out", address), True)
            else:
                string(out, ("out", address), True)
            space()
        add("}")
    add("]}")
    if fenced:
        add("\n```")
    return bytes(text), owner, sources, answers


def random_tokens(rng, text):
    """Cut *text* anywhere, inside characters and escapes too."""
    longest, pos, tokens = rng.choice([1, 3, 6, 12]), 0, []
    while pos < len(text):
        size = rng.randint(0 if rng.random() < .05 else 1, longest)
        logprob = -9999.0 if rng.random() < .01 else -rng.random()
        tokens.append((text[pos:pos + size], logprob))
        pos += size
    return tokens


def expected_scores(owner, tokens, answers):
    """The same rules applied byte by byte: which values does each token hold?"""
    held, pos = [], 0
    for raw, logprob in tokens:
        held.append(({o for o in owner[pos:pos + len(raw)] if o}, logprob))
        pos += len(raw)
    result = {}
    for address in answers:
        mine = ("out", address)
        covering = [(marks, lp) for marks, lp in held if any(value == mine for value, _ in marks)]
        if any(value != mine for marks, _ in covering for value, _ in marks):
            result[address] = SHARED_WITH_OTHER_VALUE
        elif any(lp == -9999.0 for _, lp in covering):
            result[address] = LOGPROB_NOT_REPORTED
        else:
            product = 1.0
            for _, lp in covering:
                product *= math.exp(lp)
            result[address] = product ** (1 / sum((mine, True) in marks for marks, _ in covering))
    return result


@pytest.mark.parametrize("seed", range(8))
def test_random_replies_cut_at_random(seed):
    rng = random.Random(seed)
    seen = {"scored": 0, SHARED_WITH_OTHER_VALUE: 0, LOGPROB_NOT_REPORTED: 0}
    for _ in range(150):
        text, owner, sources, answers = random_reply(rng)
        tokens = random_tokens(rng, text)
        kept = TokenLogprobs.from_tokens(text.decode("utf-8"), tokens + [(b"<|im_end|>", -.1)])
        assert accepted(kept, sources) == answers
        result = score_slots(kept, answers)
        expected = expected_scores(owner, tokens, answers)
        assert list(result) == list(answers)
        for address, slot in result.items():
            if isinstance(expected[address], str):
                assert_unavailable(slot, expected[address])
                seen[expected[address]] += 1
            else:
                assert slot.reason is None and 0 <= slot.score <= 1
                assert slot.score == pytest.approx(expected[address], rel=1e-9)
                seen["scored"] += 1
    assert all(seen.values()), seen                                      # every outcome was exercised
