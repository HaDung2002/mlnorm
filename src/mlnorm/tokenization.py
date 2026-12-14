"""
Stage 2 — Preprocessing and Tokenization (Front-End) (§6).

Converts a raw string into List[List[Token]] that matches the granularity
ÚFAL expects. Includes:
  - Reversible Unicode/whitespace normalization (§6.1)
  - Social-media-aware tokenization for whitespace languages (§6.3)
  - Spaceless-script segmentation for Thai/Japanese (§6.4)
  - Optional sentence segmentation (§6.5)
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

from mlnorm.models import Token, TokenKind
from mlnorm.profiles import LangProfile


# ---------------------------------------------------------------------------
# §6.1 — Reversible normalization
# ---------------------------------------------------------------------------

def normalize_unicode(text: str) -> str:
    """Apply NFC normalization and collapse exotic whitespace to regular spaces."""
    text = unicodedata.normalize("NFC", text)
    # Collapse tabs, non-breaking spaces, and other Unicode whitespace to regular spaces
    text = re.sub(r"[\t\u00a0\u2000-\u200a\u202f\u205f\u3000]", " ", text)
    # Strip trailing newline (but preserve internal newlines as spaces)
    text = text.rstrip("\n\r")
    text = re.sub(r"[\n\r]+", " ", text)
    return text


# ---------------------------------------------------------------------------
# §6.3 — Social-media-aware tokenization patterns
# ---------------------------------------------------------------------------

# Ordered by priority (longest-match, non-overlapping) per §6.3

# 1. URLs
_URL_RE = re.compile(
    r"https?://[^\s]+|www\.[^\s]+|t\.co/[^\s]+",
    re.IGNORECASE,
)

# 2. Mentions
_MENTION_RE = re.compile(r"@[\w]+", re.UNICODE)

# 3. Hashtags
_HASHTAG_RE = re.compile(r"#[\w]+", re.UNICODE)

# 4. Emoticons — curated set (§6.3)
# Matches common ASCII emoticons including multi-char ones like =)), :-D, </3, etc.
_EMOTICON_RE = re.compile(
    r"(?:"
    r"[<>]?[:;=8xX][-']?[)(\[\]dDpP/\\|@3*}{><]+"  # standard :) :( ;) =) etc.
    r"|[)(\[\]dDpP/\\|@3*}{><]+[-']?[:;=8xX][<>]?"  # reversed (: etc.
    r"|</3|<3"                                         # hearts
    r"|[=:;]-?[)(\[\]dDpP/\\|]{2,}"                  # repeated like =)) -))
    r"|xD+|XD+"                                        # xD, XDD
    r")"
)

# 5. Emoji — Unicode emoji property
# Matches emoji characters and sequences (including ZWJ sequences and skin tones)
_EMOJI_RE = re.compile(
    r"[\U0001F600-\U0001F64F"   # emoticons
    r"\U0001F300-\U0001F5FF"    # symbols & pictographs
    r"\U0001F680-\U0001F6FF"    # transport & map
    r"\U0001F700-\U0001F77F"    # alchemical
    r"\U0001F780-\U0001F7FF"    # geometric shapes extended
    r"\U0001F800-\U0001F8FF"    # supplemental arrows-C
    r"\U0001F900-\U0001F9FF"    # supplemental symbols
    r"\U0001FA00-\U0001FA6F"    # chess symbols
    r"\U0001FA70-\U0001FAFF"    # symbols extended-A
    r"\U00002702-\U000027B0"    # dingbats
    r"\U0000FE00-\U0000FE0F"    # variation selectors
    r"\U0000200D"               # ZWJ
    r"\U00002600-\U000026FF"    # misc symbols
    r"\U00002B50-\U00002B55"    # stars
    r"]+",
)

# 6. Numbers
_NUMBER_RE = re.compile(r"\d[\d.,:]*\d|\d")

# 7. Words with internal apostrophes/hyphens (§6.3 rule 7)
_WORD_APOSTROPHE_RE = re.compile(r"[A-Za-z\u00C0-\u024F]+(?:[''\-][A-Za-z\u00C0-\u024F]+)+")

# 8. Repeated-punctuation runs
_REPEATED_PUNCT_RE = re.compile(r"[!?.,:;]{2,}|\.{2,}")

# 9. Maximal letter/digit runs and single punctuation (fallback)
_WORD_RE = re.compile(r"[\w]+", re.UNICODE)
_SINGLE_PUNCT_RE = re.compile(r"[^\s]")


def _classify_match(pattern_name: str) -> TokenKind:
    """Map a pattern name to a TokenKind."""
    return {
        "url": TokenKind.URL,
        "mention": TokenKind.MENTION,
        "hashtag": TokenKind.HASHTAG,
        "emoticon": TokenKind.EMOTICON,
        "emoji": TokenKind.EMOJI,
        "number": TokenKind.NUMBER,
        "word_apos": TokenKind.WORD,
        "repeated_punct": TokenKind.PUNCT,
        "word": TokenKind.WORD,
        "punct": TokenKind.PUNCT,
    }[pattern_name]


# Priority-ordered list of (pattern_name, compiled_regex)
_PATTERNS = [
    ("url", _URL_RE),
    ("mention", _MENTION_RE),
    ("hashtag", _HASHTAG_RE),
    ("emoticon", _EMOTICON_RE),
    ("emoji", _EMOJI_RE),
    ("number", _NUMBER_RE),
    ("word_apos", _WORD_APOSTROPHE_RE),
    ("repeated_punct", _REPEATED_PUNCT_RE),
    ("word", _WORD_RE),
    ("punct", _SINGLE_PUNCT_RE),
]


def tokenize_whitespace_social(text: str) -> list[Token]:
    """
    Social-media-aware tokenizer for whitespace-delimited languages (§6.3).

    Uses priority-ordered regex patterns to produce non-overlapping tokens
    with character offsets and space_after flags.
    """
    tokens: list[Token] = []
    consumed = set()  # character positions already matched

    # Collect all matches from all patterns, prioritized
    candidates: list[tuple[int, int, str, TokenKind]] = []

    for pattern_name, regex in _PATTERNS:
        kind = _classify_match(pattern_name)
        for m in regex.finditer(text):
            start, end = m.start(), m.end()
            # Check no overlap with higher-priority matches
            if any(pos in consumed for pos in range(start, end)):
                continue
            candidates.append((start, end, m.group(), kind))
            consumed.update(range(start, end))

    # Sort by position
    candidates.sort(key=lambda x: x[0])

    # Build Token objects with space_after
    for i, (start, end, surface, kind) in enumerate(candidates):
        # Determine space_after: is there whitespace between this token's end and next token's start?
        if i + 1 < len(candidates):
            next_start = candidates[i + 1][0]
            gap = text[end:next_start]
            space_after = bool(gap and gap.strip() == "")
        else:
            # Last token: check if there's trailing whitespace
            space_after = end < len(text) and text[end:].strip() == ""

        tokens.append(Token(
            text=surface,
            start=start,
            end=end,
            kind=kind,
            space_after=space_after,
        ))

    return tokens


# ---------------------------------------------------------------------------
# §6.4 — Spaceless-script segmentation
# ---------------------------------------------------------------------------

def _tokenize_thai(text: str) -> list[Token]:
    """
    Segment Thai text using pythainlp (newmm mode) (§6.4).

    Falls back to character-by-character if pythainlp is not installed.
    """
    try:
        from pythainlp.tokenize import word_tokenize as thai_word_tokenize
    except ImportError:
        raise ImportError(
            "Thai segmentation requires 'pythainlp'. "
            "Install with: pip install mlnorm-kit[thai] or pip install pythainlp"
        )

    words = thai_word_tokenize(text, engine="newmm")

    tokens: list[Token] = []
    offset = 0
    for word in words:
        # Skip empty strings from segmenter
        if not word:
            continue
        start = text.find(word, offset)
        if start == -1:
            start = offset
        end = start + len(word)

        # Classify: spaceless scripts don't have space_after
        kind = _classify_kind_simple(word)
        tokens.append(Token(
            text=word,
            start=start,
            end=end,
            kind=kind,
            space_after=False,
        ))
        offset = end

    return tokens


def _tokenize_japanese(text: str) -> list[Token]:
    """
    Segment Japanese text using MeCab/fugashi (§6.4).

    The MLN++ Japanese training data (WRIME corpus) was segmented with
    MeCab + UniDic at the short-unit-word (SUW) level. Using fugashi
    (a MeCab wrapper) as primary ensures tokenization matches the model's
    training distribution. Falls back to SudachiPy mode A if fugashi
    is not installed, though this may over-segment OOV/slang words.
    """
    try:
        import fugashi
        tagger = fugashi.Tagger()
        parsed = tagger.parse(text)
        words = []
        for line in parsed.strip().split("\n"):
            if line == "EOS" or not line.strip():
                continue
            surface = line.split("\t")[0]
            words.append(surface)
    except ImportError:
        try:
            from sudachipy import Dictionary as SudachiDict
            tokenizer_obj = SudachiDict().create()
            from sudachipy import SplitMode
            morphemes = tokenizer_obj.tokenize(text, SplitMode.A)
            words = [m.surface() for m in morphemes]
        except ImportError:
            raise ImportError(
                "Japanese segmentation requires 'fugashi' (recommended) "
                "or 'sudachipy'. "
                "Install with: pip install mlnorm-kit[japanese] or pip install mlnorm-kit[japanese-sudachi]"
            )

    # Merge standalone long-vowel marks (ー) back into the preceding token.
    # MeCab/Sudachi split OOV informal words like きょー into きょ + ー,
    # but the MLN++ training data keeps them as single tokens (e.g. よー, ふつー).
    merged: list[str] = []
    for word in words:
        if not word:
            continue
        if word == "ー" and merged:
            merged[-1] += word
        else:
            merged.append(word)

    tokens: list[Token] = []
    offset = 0
    for word in merged:
        start = text.find(word, offset)
        if start == -1:
            start = offset
        end = start + len(word)
        kind = _classify_kind_simple(word)
        tokens.append(Token(
            text=word,
            start=start,
            end=end,
            kind=kind,
            space_after=False,
        ))
        offset = end

    return tokens


def _classify_kind_simple(word: str) -> TokenKind:
    """Classify a word into TokenKind using simple heuristics."""
    if not word.strip():
        return TokenKind.PUNCT
    if word.isdigit():
        return TokenKind.NUMBER
    if all(not c.isalnum() for c in word):
        return TokenKind.PUNCT
    return TokenKind.WORD


# ---------------------------------------------------------------------------
# §6.4 — Korean eojeol tokenizer
# ---------------------------------------------------------------------------

def _tokenize_korean(text: str) -> list[Token]:
    """
    Tokenize Korean at the eojeol (space-delimited phrase-word) level (§6.4).

    Korean delimits eojeol with spaces; do NOT run morphological segmentation.
    Uses the same social-media-aware patterns for URLs, mentions, etc.
    """
    return tokenize_whitespace_social(text)


# ---------------------------------------------------------------------------
# §6.5 — Sentence segmentation (optional)
# ---------------------------------------------------------------------------

def segment_sentences(
    tokens: list[Token],
    profile: LangProfile,
) -> list[list[Token]]:
    """
    Optionally split a token list into sentences to respect byte budget (§6.5).

    Default behavior (context_unit="whole_input") returns the entire token list
    as a single "sentence". When context_unit="sentence", splits on sentence-ending
    punctuation.
    """
    if profile.context_unit == "whole_input":
        return [tokens]

    # Simple punctuation-based sentence splitting
    sentences: list[list[Token]] = []
    current: list[Token] = []

    for token in tokens:
        current.append(token)
        if token.kind == TokenKind.PUNCT and token.text in ".!?":
            if token.space_after or token is tokens[-1]:
                sentences.append(current)
                current = []

    if current:
        sentences.append(current)

    return sentences if sentences else [tokens]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def check_tokenizer_requirements(profile: LangProfile) -> None:
    """
    Verify that this profile's tokenizer dependencies are importable (§6.4).

    Spaceless scripts need optional segmenters — Thai needs ``pythainlp``,
    Japanese needs ``fugashi`` or ``sudachipy``. Without this preflight the
    missing package only surfaces once tokenization actually runs, which for
    a file-scale job means after the input has been read and the model
    loaded.

    Raises:
        ImportError: With the ``pip install`` command needed. The message
        matches the one raised by the tokenizer itself.
    """
    if profile.tokenizer == "thai_newmm":
        try:
            from pythainlp.tokenize import word_tokenize  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "Thai segmentation requires 'pythainlp'. "
                "Install with: pip install mlnorm-kit[thai] or pip install pythainlp"
            ) from exc
    elif profile.tokenizer == "ja_sudachi":
        try:
            import fugashi  # noqa: F401
        except ImportError:
            try:
                import sudachipy  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "Japanese segmentation requires 'fugashi' (recommended) "
                    "or 'sudachipy'. "
                    "Install with: pip install mlnorm-kit[japanese] or "
                    "pip install mlnorm-kit[japanese-sudachi]"
                ) from exc


def tokenize(text: str, profile: LangProfile) -> list[list[Token]]:
    """
    Full front-end tokenization pipeline (§6).

    1. Apply reversible Unicode normalization.
    2. Tokenize according to the language profile's tokenizer.
    3. Optionally segment into sentences.

    Args:
        text: Raw input string.
        profile: Language profile driving tokenizer selection.

    Returns:
        List of sentences, each a list of Token objects with character offsets.
    """
    text = normalize_unicode(text)

    # Dispatch to the appropriate tokenizer
    if profile.tokenizer == "thai_newmm":
        tokens = _tokenize_thai(text)
    elif profile.tokenizer == "ja_sudachi":
        tokens = _tokenize_japanese(text)
    elif profile.tokenizer == "ko_eojeol":
        tokens = _tokenize_korean(text)
    elif profile.tokenizer == "whitespace_social":
        tokens = tokenize_whitespace_social(text)
    else:
        raise ValueError(f"Unknown tokenizer: {profile.tokenizer}")

    if not tokens:
        return [[]]

    # Sentence segmentation
    return segment_sentences(tokens, profile)


def tokenize_from_gold(
    raw_tokens: list[str],
    uses_spaces: bool,
) -> list[list[Token]]:
    """
    Build Token objects from a pre-tokenized gold word list (oracle mode).

    This bypasses the front-end tokenizer entirely, constructing Token objects
    with synthetic offsets derived from the word list.

    Args:
        raw_tokens: Pre-tokenized word list from the gold .norm file.
        uses_spaces: Whether to insert spaces between tokens for offset computation.

    Returns:
        A single-sentence list of Token objects.
    """
    tokens: list[Token] = []
    offset = 0
    for i, word in enumerate(raw_tokens):
        kind = _classify_kind_simple(word)
        start = offset
        end = offset + len(word)
        space_after = uses_spaces and (i < len(raw_tokens) - 1)
        tokens.append(Token(
            text=word,
            start=start,
            end=end,
            kind=kind,
            space_after=space_after,
        ))
        offset = end + (1 if space_after else 0)

    return [tokens]
