"""
Validity of normalized output tokens, apart from normalization quality.

An output token may hold any text a backend produced — expansions, other
scripts, punctuation, the empty string of a deletion — except a NUL character
(U+0000): no RAW token holds one, and a NUL makes the output unusable
downstream (``csv`` refuses to write it: "need to escape, but no escapechar
set"). A NUL is therefore an invalid prediction. It is never removed or
replaced here; the caller fails, naming the file, record and slot.

Only an actual NUL character counts. The six characters ``\\u0000`` in a
token are ordinary text.
"""

from __future__ import annotations

from typing import Iterable, Optional

NUL = "\x00"


class InvalidOutputTokenError(ValueError):
    """An output token that must not be committed, published or reused."""


def nul_slot(tokens: Iterable[object]) -> Optional[int]:
    """0-based index of the first token holding a NUL character, or None."""
    for i, token in enumerate(tokens):
        if isinstance(token, str) and NUL in token:
            return i
    return None


def check_output_tokens(tokens: Iterable[object], *, path: str, sentence_idx: object) -> None:
    """
    Raise :class:`InvalidOutputTokenError` if a token of one output record
    holds a NUL character, naming *path*, *sentence_idx* and the slot.
    """
    slot = nul_slot(tokens)
    if slot is not None:
        raise InvalidOutputTokenError(
            f"{path}: sentence_idx={sentence_idx}: slot {slot} holds a NUL "
            f"character (U+0000). A NUL is not valid output; it is not removed "
            f"or replaced automatically."
        )
