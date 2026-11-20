"""
Recognition of slots that must be copied verbatim: identifiers, emoji and
numeric forms.

A slot is judged **whole** — the RAW token as the caller gave it, before any
punctuation stripping — optionally inside a wrapper of plain punctuation such
as ``(@u)``, ``"#u"``, ``<u@u.com>`` or ``12,``. A token is never protected
just because it *contains* something that looks like an identifier or a
digit: ``d@mn``, ``amig@s``, ``t.i.``, ``gr8`` and ``h2o`` are words.

Recognition only decides whether to copy; whoever copies must emit the whole
RAW token, wrapper included.

Supported forms (anything else is not recognized):

A *word* here is a letter, digit or ``_`` followed by letters, digits,
``_``, combining marks of any script (Unicode ``Mn``/``Mc``: Thai tone marks,
Indic vowel signs, Arabic harakat, Hebrew niqqud, decomposed Latin
diacritics) and the ZWNJ/ZWJ joiners — so NFC and NFD spellings are treated
alike.

* **mention** ``@`` + a word, optionally more words joined by ``.``/``-``
  (``@kicosh``, ``@कुमार``, ``@user.name``). ``@2pm`` is indistinguishable
  from a handle and is recognized as one.
* **hashtag** ``#`` + a word (``#kızkardeşlik``, ``#ข่าว``, ``#हिन्दी``).
* **url** a scheme as RFC 3986 defines it (a letter, then letters, digits,
  ``+``, ``-``, ``.``) followed by ``//`` (``https://…``, ``git+ssh://…``,
  ``coap.tcp://…``), ``www.…`` or ``t.co/…``. Bare domains (``example.com``)
  and scheme-only URIs without ``//`` (``mailto:``, ``urn:``) are not
  recognized.
* **email** an RFC 5322 dot-atom local part — including
  ``!#$%&'*+-/=?^_`{|}~`` (``o'connor@…``, ``user%tag@…``) and non-ASCII
  letters — ``@`` a domain of two or more labels. Quoted local parts and
  IP-literal domains are not recognized.
* **emoji** one or more emoji and nothing else: pictographs, flags (regional
  indicator pairs, tag sequences), keycaps (``1️⃣``, ``#️⃣``, ``*️⃣``), with
  variation selectors, skin-tone modifiers and ZWJ joins. A token mixing
  emoji with letters or digits (``u😀``) is not emoji.
* **number** a finite grammar over ASCII digits, optionally signed
  (``+``, ``-``, ``−``):

  - integers of two or more digits (``12``); a single digit is a signed or
    decorated number only (``-2``, ``+2``, ``2%``, ``$2``) — a bare ``2`` is
    deliberately *not* protected, so it can still be normalized (``2 → to``);
  - decimals with ``.`` or ``,`` (``12.5``, ``1,5``);
  - thousands-grouped numbers with an optional decimal part, in either
    convention (``1,234.50``, ``1.234,50``);
  - an optional ``%`` suffix, or one currency symbol (Unicode ``Sc``, e.g.
    ``$``, ``€``, ``₫``) directly before or after;
  - times and dates written only with digits and one kind of separator
    (``12:30``, ``12:30:05``, ``2024-01-05``, ``05/01/2024``, ``05.01.2024``;
    likewise digit ranges and fractions such as ``1-2`` and ``1/2``).

  Ordinals (``1st``), units (``5kg``), codes mixing letters and digits
  (``A4``, ``mp3``) and non-ASCII digits are not numbers here.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

MENTION = "mention"
HASHTAG = "hashtag"
URL = "url"
EMAIL = "email"
EMOJI = "emoji"
NUMBER = "number"

#: Categories that ``protect_tokens`` covers.
IDENTIFIER_CATEGORIES = frozenset({MENTION, HASHTAG, URL, EMAIL})

# ---------------------------------------------------------------------------
# Wrapper punctuation
# ---------------------------------------------------------------------------

# Plain punctuation that may wrap a slot without being part of what it names.
# Deliberately excludes characters an identifier or number may start or end
# with: "@", "#", "+", "-", "−", "%", currency symbols, "/" (URLs, dates) and
# "*" (keycap).
_LEADING_WRAPPERS = frozenset("([{<\"'“‘«‹「『¿¡")
_TRAILING_WRAPPERS = frozenset(")]}>\"'”’»›」』.,;:!?…")


def _unwrap(token: str) -> str:
    """*token* without surrounding wrapper punctuation."""
    start, end = 0, len(token)
    while start < end and token[start] in _LEADING_WRAPPERS:
        start += 1
    while end > start and token[end - 1] in _TRAILING_WRAPPERS:
        end -= 1
    return token[start:end]


# ---------------------------------------------------------------------------
# Identifiers
# ---------------------------------------------------------------------------

# Joiners that are part of a word in Indic and Arabic-script text (Persian
# "می‌خواهم" is written with a ZWNJ inside it).
_WORD_JOINERS = frozenset("\u200c\u200d")


def _starts_word(ch: str) -> bool:
    return ch == "_" or ch.isalnum()


def _in_word(ch: str) -> bool:
    """
    A character that may continue a word: a letter, digit or ``_``, any
    combining mark (Unicode ``Mn``/``Mc`` — Thai tone marks, Indic vowel
    signs and viramas, Arabic harakat, Hebrew niqqud, decomposed Latin
    diacritics, ...), or a word-internal joiner. ``\\w`` alone matches none of
    the marks. Enclosing marks (``Me``, e.g. the keycap U+20E3) are not word
    characters.
    """
    return (
        _starts_word(ch)
        or unicodedata.category(ch) in ("Mn", "Mc")
        or ch in _WORD_JOINERS
    )


def _is_word(text: str) -> bool:
    return bool(text) and _starts_word(text[0]) and all(_in_word(c) for c in text)


def _is_mention(token: str) -> bool:
    """``@`` + a word, optionally more words joined by ``.`` or ``-``."""
    if not token.startswith("@"):
        return False
    return all(
        _is_word(part)
        for dotted in token[1:].split(".") for part in dotted.split("-")
    )


def _is_hashtag(token: str) -> bool:
    return token.startswith("#") and _is_word(token[1:])


# RFC 5322 atext, beyond letters and digits.
_ATEXT_SPECIALS = frozenset("!#$%&'*+-/=?^_`{|}~")


def _is_email(token: str) -> bool:
    """
    ``local@domain``: the local part an RFC 5322 dot-atom — atext runs
    (letters, digits, ``!#$%&'*+-/=?^_`{|}~``, and non-ASCII letters with
    their marks as RFC 6531 allows) separated by single dots — and a domain
    of at least two dot-separated labels of word characters and hyphens
    (internationalized domains included). Quoted local parts and IP-literal
    domains are not recognized.
    """
    local, at, domain = token.rpartition("@")
    if not at or not local or not domain:
        return False
    for atom in local.split("."):
        if not atom or not all(c in _ATEXT_SPECIALS or _in_word(c) for c in atom):
            return False
    labels = domain.split(".")
    return len(labels) >= 2 and all(
        label and all(c == "-" or _in_word(c) for c in label) for label in labels
    )


# RFC 3986: scheme = ALPHA *( ALPHA / DIGIT / "+" / "-" / "." ), here followed
# by "//" (git+ssh://, coap+tcp://, x-app://); plus www.… and t.co/….
_URL_RE = re.compile(
    r"(?:[A-Za-z][A-Za-z0-9+.\-]*://|www\.|t\.co/)\S+", re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

_SIGN = r"[+\-−]"
_UNSIGNED = (
    r"(?:"
    r"\d{1,3}(?:,\d{3})+(?:\.\d+)?"      # 1,234 / 1,234.50
    r"|\d{1,3}(?:\.\d{3})+(?:,\d+)?"     # 1.234 / 1.234,50
    r"|\d+[.,]\d+"                        # 12.5 / 1,5
    r"|\d+"                               # 12 / 2 (bare single digit: see below)
    r")"
)
_NUMBER_RE = re.compile(rf"(?P<sign>{_SIGN})?(?P<body>{_UNSIGNED})(?P<pct>%)?", re.ASCII)
_DIGIT_DATE_RE = re.compile(
    r"\d{1,4}(?P<sep>[:/\-.])\d{1,4}(?:(?P=sep)\d{1,4})?", re.ASCII,
)


def _is_currency(ch: str) -> bool:
    return unicodedata.category(ch) == "Sc"


def _is_number(token: str) -> bool:
    body = token
    currency = False
    if body and _is_currency(body[0]):
        body, currency = body[1:], True
    elif body and _is_currency(body[-1]):
        body, currency = body[:-1], True
    if _DIGIT_DATE_RE.fullmatch(body) and not currency:
        return True
    m = _NUMBER_RE.fullmatch(body)
    if m is None or (currency and m.group("pct")):
        return False
    # A bare single digit stays normalizable ("2" -> "to"); any sign, percent
    # or currency makes it a number.
    decorated = bool(m.group("sign") or m.group("pct") or currency)
    return decorated or len(m.group("body")) > 1


# ---------------------------------------------------------------------------
# Emoji
# ---------------------------------------------------------------------------

_VS15, _VS16, _ZWJ, _KEYCAP = "︎", "️", "‍", "⃣"
_KEYCAP_BASES = frozenset("0123456789#*")


def _is_pictograph(cp: int) -> bool:
    return (
        0x1F000 <= cp <= 0x1FAFF          # emoticons, pictographs, flags, skin tones
        or 0x2600 <= cp <= 0x27BF         # misc symbols, dingbats
        or 0x2300 <= cp <= 0x23FF         # ⌚ ⌛ ⏰ ...
        or 0x2B00 <= cp <= 0x2BFF         # ⬛ ⭐ ...
        or 0x2190 <= cp <= 0x21FF         # arrows used as emoji (↩ ↔)
        or 0x25A0 <= cp <= 0x25FF         # ▪ ▶ ◻ ...
        or 0x2934 <= cp <= 0x2935
        or cp in (0x00A9, 0x00AE, 0x203C, 0x2049, 0x2122, 0x2139, 0x24C2,
                  0x3030, 0x303D, 0x3297, 0x3299)
    )


def _is_emoji_component(ch: str) -> bool:
    cp = ord(ch)
    return ch in (_VS15, _VS16, _ZWJ) or 0xE0020 <= cp <= 0xE007F  # tag chars


def _is_emoji(token: str) -> bool:
    """One or more emoji sequences and nothing else."""
    if not token:
        return False
    i, n, seen = 0, len(token), False
    while i < n:
        ch = token[i]
        if ch in _KEYCAP_BASES:
            # Keycap: base, optional VS16, then U+20E3. A digit alone is not.
            j = i + 1
            if j < n and token[j] == _VS16:
                j += 1
            if j < n and token[j] == _KEYCAP:
                i, seen = j + 1, True
                continue
            return False
        if _is_pictograph(ord(ch)):
            i, seen = i + 1, True
            continue
        if _is_emoji_component(ch):
            i += 1
            continue
        return False
    return seen


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _classify_whole(token: str) -> Optional[str]:
    if _is_email(token):
        return EMAIL
    if _URL_RE.fullmatch(token):
        return URL
    if _is_mention(token):
        return MENTION
    if _is_hashtag(token):
        return HASHTAG
    if _is_emoji(token):
        return EMOJI
    if _is_number(token):
        return NUMBER
    return None


def protected_category(raw: str) -> Optional[str]:
    """
    The category *raw* is protected as, or ``None``.

    *raw* is the whole slot as given; it may be wrapped in plain punctuation
    (``(@u)``, ``12,``). Returns one of ``"mention"``, ``"hashtag"``,
    ``"url"``, ``"email"``, ``"emoji"``, ``"number"``.
    """
    if not raw:
        return None
    category = _classify_whole(raw)
    if category is not None:
        return category
    inner = _unwrap(raw)
    if inner and inner != raw:
        return _classify_whole(inner)
    return None


def is_identifier(raw: str) -> bool:
    """Whether *raw* is a mention, hashtag, URL or e-mail address."""
    return protected_category(raw) in IDENTIFIER_CATEGORIES
