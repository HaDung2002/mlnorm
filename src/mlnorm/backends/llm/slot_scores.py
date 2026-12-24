"""
Per-slot scores of a token-mode reply, from the log-probabilities of its tokens.

A reply answers many slots at once: ``{"items": [{"sid", "id", "src", "out"}]}``.
This module finds which model tokens produced the ``out`` value of each slot
and turns their log-probabilities into one score per slot. It is pure: no
provider, configuration, cache or request is involved.

**The score** (:data:`TOKEN_SLOT_SCORE_VERSION`) is a log-probability score
normalized by the number of content tokens::

    score = exp(S / n)

``S`` is the sum of the log-probabilities of every token that covers at least
one byte of the JSON literal of ``out`` — the string *with* its quotes, or
``null`` (a deletion). ``n`` is the number of those tokens that hold content: at
least one byte between the quotes (escapes and spaces included), or, for
``null``, any of its four bytes. A token is counted once, also when it holds a
quote as well as content. Quotes are part of the sum because the closing one is
the model's decision to stop; they are not counted, because a tokenizer that
gives them tokens of their own would otherwise raise the score.

It belongs to the tokens that cover the literal, which can also hold the
punctuation next to it (``"},``). It is not the probability that the
normalization is correct, not a calibrated confidence, and not an ordinary mean
(``S`` and ``n`` are taken over different sets of tokens). Nor does it always
account for everything the model generated there: a token that a server reports
without text covers no byte, so its log-probability is not in ``S``. Another
tokenizer can cut the same reply differently and give another score.

**No estimate.** Where the tokens do not show which log-probabilities belong to
a slot, the slot has no score and a reason (:data:`UNAVAILABLE_REASONS`). Text
is never tokenized again here to guess where a token ended.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import partial
from itertools import accumulate
from typing import Callable, Iterable, Mapping, Optional

from mlnorm.backends.llm.parsing import _OUTER_FENCE_RE, SlotAddress, _is_int

#: Names the formula and the counting rules above. A change to either needs a
#: new version: scores of different versions are not comparable.
TOKEN_SLOT_SCORE_VERSION = "token-slots-score/1"

#: The tokens of the reply do not spell its text, so no position in it is
#: known. Concerns every slot of the reply.
TOKEN_TEXT_MISMATCH = "token_text_mismatch"
#: The value found at the slot's address is not the answer the parser accepted.
LITERAL_NOT_LOCATED = "literal_not_located"
#: A token that covers the literal also holds (part of) a ``sid``, ``id`` or
#: ``src`` value or of another slot's ``out``: its log-probability is not this
#: slot's alone.
SHARED_WITH_OTHER_VALUE = "shared_with_other_value"
#: A token that covers the literal has no usable log-probability.
LOGPROB_NOT_REPORTED = "logprob_not_reported"
#: No token holds content, so there is nothing to divide by.
NO_CONTENT_TOKEN = "no_content_token"

#: Every reason, in the order they are checked: a slot gets the first that applies.
UNAVAILABLE_REASONS = (
    TOKEN_TEXT_MISMATCH, LITERAL_NOT_LOCATED, SHARED_WITH_OTHER_VALUE,
    LOGPROB_NOT_REPORTED, NO_CONTENT_TOKEN,
)

#: What the OpenAI API reports for a token outside the 20 most likely ones: a
#: stand-in for "very unlikely", not a log-probability.
_NOT_IN_TOP = -9999.0

#: A log-probability is at most 0. Up to this much above is rounding and counts
#: as 0; anything more is not a log-probability.
_ROUNDING = 1e-6


@dataclass(frozen=True)
class TokenLogprobs:
    """
    The tokens of one reply, as far as their positions in its text are certain.

    ``content`` is the message text exactly as received, before anything is
    stripped from it. ``lengths`` holds the number of UTF-8 bytes of each token
    and ``logprobs`` its log-probability as reported (``None`` where it is not
    a finite number). The tokens, in order, spell ``content``; tokens after its
    end (an end-of-turn token) may follow. The bytes of a token are therefore a
    slice of ``content`` and are not kept a second time.

    When the tokens do not spell ``content``, ``problem`` says so and both
    tuples are empty: no position could be trusted.
    """
    content: str
    lengths: tuple[int, ...] = ()
    logprobs: tuple[Optional[float], ...] = ()
    problem: Optional[str] = None

    @classmethod
    def from_tokens(
        cls, content: str, tokens: Iterable[tuple[Optional[bytes], object]],
    ) -> "TokenLogprobs":
        """
        Check ``(bytes, logprob)`` pairs against *content*. Never raises.

        ``None`` for the bytes means that the server did not report the text of
        the token in a usable form.
        """
        pieces: list[bytes] = []
        logprobs: list[Optional[float]] = []
        for piece, logprob in tokens:
            if piece is None:
                return cls(content, problem=TOKEN_TEXT_MISMATCH)
            pieces.append(piece)
            logprobs.append(_reported(logprob))
        try:
            expected = content.encode("utf-8")
        except UnicodeEncodeError:               # a lone surrogate has no bytes
            return cls(content, problem=TOKEN_TEXT_MISMATCH)
        if not b"".join(pieces).startswith(expected):
            return cls(content, problem=TOKEN_TEXT_MISMATCH)
        return cls(content, tuple(map(len, pieces)), tuple(logprobs))


def _reported(logprob: object) -> Optional[float]:
    """*logprob* as a finite float, or ``None``."""
    if isinstance(logprob, bool) or not isinstance(logprob, (int, float)):
        return None
    try:
        value = float(logprob)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


@dataclass(frozen=True)
class SlotScore:
    """
    The score of one slot, or the reason it has none, with what it was made of.

    ``score`` is ``exp(logprob_sum / content_tokens)``, from 0 to 1. Exactly one
    of ``score`` and ``reason`` is set; ``logprob_sum`` is set with ``score``.
    ``span`` is the literal's place in the UTF-8 bytes of the reply's content,
    ``first_token`` the index of the first token that covers it, and
    ``logprobs`` the values of all that do, as reported. These are empty when
    the literal was not found.
    """
    score: Optional[float] = None
    reason: Optional[str] = None
    logprob_sum: Optional[float] = None
    content_tokens: int = 0
    logprobs: tuple[Optional[float], ...] = ()
    first_token: Optional[int] = None
    span: Optional[tuple[int, int]] = None

    @property
    def covering_tokens(self) -> int:
        """How many tokens cover the literal, those holding only a quote included."""
        return len(self.logprobs)


def score_slots(
    tokens: TokenLogprobs,
    answers: Mapping[SlotAddress, Optional[str]],
    *,
    src_field: str = "src",
) -> dict[SlotAddress, SlotScore]:
    """
    Score every slot in *answers*, what the parser accepted from this reply.

    *src_field* is the item field that carries the source, as given to the
    parser. The result has exactly the addresses of *answers*, in that order.
    Never raises for a reply the parser accepted: a slot that cannot be scored
    says why.
    """
    if tokens.problem is not None:
        return {address: SlotScore(reason=tokens.problem) for address in answers}
    try:
        outs, others = _locate(tokens.content, src_field)
    except (ValueError, IndexError, TypeError, RecursionError):
        return {address: SlotScore(reason=LITERAL_NOT_LOCATED) for address in answers}

    # ends[i] is where token i ends; it starts where the token before it ends.
    ends = list(accumulate(tokens.lengths))
    starts = [0, *ends[:-1]]
    to_byte = [0, *accumulate(len(ch.encode("utf-8")) for ch in tokens.content)]

    def span(chars: tuple[int, int]) -> tuple[int, int]:
        return to_byte[chars[0]], to_byte[chars[1]]

    # Which values each token touches. An "out" counts with its quotes, since
    # those are scored; of the others only the content matters, their quotes
    # being punctuation that is the same whatever the model answers.
    touching = [0] * len(ends)
    for chars in [*(out.chars for out in outs), *others]:
        for i in _covering(starts, ends, *span(chars)):
            touching[i] += 1

    found: dict[SlotAddress, list[_Out]] = {}
    for out in outs:
        found.setdefault(out.address, []).append(out)

    scores: dict[SlotAddress, SlotScore] = {}
    for address, answer in answers.items():
        here = found.get(address, [])
        if len(here) != 1 or not _same_answer(here[0].value, answer):
            scores[address] = SlotScore(reason=LITERAL_NOT_LOCATED)
            continue
        start, end = span(here[0].chars)
        covering = _covering(starts, ends, start, end)
        quotes = 0 if answer is None else 1
        content = _covering(starts, ends, start + quotes, end - quotes)
        logprobs = tuple(tokens.logprobs[i] for i in covering)
        reason = total = score = None
        if any(touching[i] > 1 for i in covering):
            reason = SHARED_WITH_OTHER_VALUE
        elif any(lp is None or not _NOT_IN_TOP < lp <= _ROUNDING for lp in logprobs):
            reason = LOGPROB_NOT_REPORTED
        elif not content:
            reason = NO_CONTENT_TOKEN
        else:
            total = math.fsum(min(lp, 0.0) for lp in logprobs)
            score = math.exp(total / len(content))
        scores[address] = SlotScore(
            score=score, reason=reason, logprob_sum=total, content_tokens=len(content),
            logprobs=logprobs, first_token=covering[0], span=(start, end),
        )
    return scores


def _covering(starts: list[int], ends: list[int], start: int, end: int) -> list[int]:
    """The tokens with at least one byte in ``[start, end)``; none if it is empty."""
    if start >= end:
        return []
    # A token without text can lie inside the range; it covers no byte.
    return [i for i in range(bisect_right(ends, start), bisect_left(starts, end))
            if starts[i] < ends[i]]


def _same_answer(value: object, answer: Optional[str]) -> bool:
    """Whether the decoded literal *value* gives *answer* under the parser's rules."""
    if isinstance(value, str) and isinstance(answer, str):
        return unicodedata.normalize("NFC", value.strip()) == answer
    return value is None and answer is None


# ---------------------------------------------------------------------------
# Where the values are
# ---------------------------------------------------------------------------
#
# json.loads gives values without positions, and a position cannot be found by
# searching for the text: the same word can be the src of the slot, the answer
# to another one, or part of a longer string. So the structure is walked again,
# with the standard library reading every key and value.

@dataclass(frozen=True)
class _Out:
    address: SlotAddress
    value: object
    chars: tuple[int, int]           # of the literal, quotes included


#: ``(value, where it ends)`` of the JSON value at a position.
_Reader = Callable[[str, int], tuple[object, int]]

_read_value: _Reader = json.JSONDecoder().raw_decode
_JSON_SPACE = re.compile(r"[ \t\n\r]*")


def _locate(content: str, src_field: str) -> tuple[list[_Out], list[tuple[int, int]]]:
    """
    Every ``out`` literal in *content*, and the character ranges of the ``sid``,
    ``id`` and source values (of a string, what is between its quotes).

    Raises ValueError, IndexError or TypeError for text that is not such a reply.
    """
    # As the adapter and the parser do: trim, then take off one code fence.
    text = content.strip()
    base = len(content) - len(content.lstrip())
    fence = _OUTER_FENCE_RE.match(text)
    if fence:
        text, base = fence.group(1), base + fence.start(1)

    outs: list[_Out] = []
    others: list[tuple[int, int]] = []
    reply, _ = _read_object(text, _skip_space(text, 0),
                            partial(_read_array, read=_read_object))
    if [key for key, *_ in reply] != ["items"]:
        raise ValueError("not an object with only 'items'")
    for item in reply[0][1]:
        fields = {key: (value, base + start, base + end) for key, value, start, end in item}
        if len(fields) != len(item) or set(fields) != {"sid", "id", src_field, "out"}:
            raise ValueError("unexpected item fields")
        sid, slot = fields["sid"][0], fields["id"][0]
        if not (_is_int(sid) and _is_int(slot)):
            raise ValueError("an address is not a pair of integers")
        for key, (value, start, end) in fields.items():
            if key == "out":
                outs.append(_Out((sid, slot), value, (start, end)))
            else:
                quotes = 1 if isinstance(value, str) else 0
                others.append((start + quotes, end - quotes))
    return outs, others


def _skip_space(text: str, pos: int) -> int:
    return _JSON_SPACE.match(text, pos).end()


def _after(text: str, pos: int, mark: str) -> int:
    """The position of what follows *mark*, which must be next."""
    pos = _skip_space(text, pos)
    if text[pos] != mark:
        raise ValueError(f"expected {mark!r} at {pos}")
    return _skip_space(text, pos + 1)


def _read_object(text: str, pos: int, read: _Reader = _read_value) -> tuple[list, int]:
    """The members of an object as ``(key, value, start, end)``, values read by *read*."""
    members: list[tuple[object, object, int, int]] = []
    pos = _after(text, pos, "{")
    while text[pos] != "}":
        if members:
            pos = _after(text, pos, ",")
        key, pos = _read_value(text, pos)
        start = _after(text, pos, ":")
        value, end = read(text, start)
        members.append((key, value, start, end))
        pos = _skip_space(text, end)
    return members, pos + 1


def _read_array(text: str, pos: int, read: _Reader) -> tuple[list, int]:
    values: list[object] = []
    pos = _after(text, pos, "[")
    while text[pos] != "]":
        if values:
            pos = _after(text, pos, ",")
        value, end = read(text, pos)
        values.append(value)
        pos = _skip_space(text, end)
    return values, pos + 1
