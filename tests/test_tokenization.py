"""Tests for Stage 2 — Preprocessing and Tokenization."""

import pytest
from mlnorm.tokenization import (
    normalize_unicode,
    tokenize_whitespace_social,
    tokenize_from_gold,
    tokenize,
)
from mlnorm.models import Token, TokenKind
from mlnorm.profiles import get_profile


class TestNormalizeUnicode:
    def test_nfc_normalization(self):
        # Vietnamese combining diacritics → precomposed
        decomposed = "a\u0301"  # á decomposed
        result = normalize_unicode(decomposed)
        assert result == "\u00e1"  # á precomposed

    def test_collapse_whitespace(self):
        text = "hello\tworld\u00a0foo"
        result = normalize_unicode(text)
        assert result == "hello world foo"

    def test_strip_trailing_newline(self):
        assert normalize_unicode("hello\n") == "hello"
        assert normalize_unicode("hello\r\n") == "hello"

    def test_internal_newline_to_space(self):
        assert normalize_unicode("hello\nworld") == "hello world"


class TestWhitespaceTokenizer:
    def test_basic_words(self):
        tokens = tokenize_whitespace_social("hello world")
        assert len(tokens) == 2
        assert tokens[0].text == "hello"
        assert tokens[0].kind == TokenKind.WORD
        assert tokens[0].start == 0
        assert tokens[0].end == 5
        assert tokens[0].space_after is True
        assert tokens[1].text == "world"
        assert tokens[1].start == 6
        assert tokens[1].end == 11

    def test_punctuation(self):
        tokens = tokenize_whitespace_social("hello, world!")
        texts = [t.text for t in tokens]
        assert "hello" in texts
        assert "," in texts
        assert "world" in texts
        assert "!" in texts

    def test_url(self):
        tokens = tokenize_whitespace_social("check https://example.com ok")
        kinds = {t.text: t.kind for t in tokens}
        assert kinds.get("https://example.com") == TokenKind.URL

    def test_mention(self):
        tokens = tokenize_whitespace_social("hey @user sup")
        kinds = {t.text: t.kind for t in tokens}
        assert kinds.get("@user") == TokenKind.MENTION

    def test_hashtag(self):
        tokens = tokenize_whitespace_social("trending #topic now")
        kinds = {t.text: t.kind for t in tokens}
        assert kinds.get("#topic") == TokenKind.HASHTAG

    def test_number(self):
        tokens = tokenize_whitespace_social("year 2021 ok")
        kinds = {t.text: t.kind for t in tokens}
        assert kinds.get("2021") == TokenKind.NUMBER

    def test_apostrophe_word(self):
        tokens = tokenize_whitespace_social("i'm don't")
        texts = [t.text for t in tokens]
        assert "i'm" in texts
        assert "don't" in texts

    def test_repeated_punctuation(self):
        tokens = tokenize_whitespace_social("wow... really!!!")
        texts = [t.text for t in tokens]
        assert "..." in texts
        assert "!!!" in texts

    def test_empty_string(self):
        tokens = tokenize_whitespace_social("")
        assert tokens == []

    def test_offsets_cover_text(self):
        text = "u wanna go?"
        tokens = tokenize_whitespace_social(text)
        for t in tokens:
            assert text[t.start:t.end] == t.text


class TestGoldTokenization:
    def test_basic(self):
        words = ["u", "wanna", "go", "?"]
        sentences = tokenize_from_gold(words, uses_spaces=True)
        assert len(sentences) == 1
        tokens = sentences[0]
        assert len(tokens) == 4
        assert tokens[0].text == "u"
        assert tokens[0].space_after is True
        assert tokens[-1].text == "?"
        assert tokens[-1].space_after is False

    def test_spaceless(self):
        words = ["hello", "world"]
        sentences = tokenize_from_gold(words, uses_spaces=False)
        tokens = sentences[0]
        assert all(not t.space_after for t in tokens)


class TestTokenizeDispatch:
    def test_english(self):
        profile = get_profile("en")
        sentences = tokenize("u wanna go?", profile)
        assert len(sentences) >= 1
        all_tokens = [t for s in sentences for t in s]
        texts = [t.text for t in all_tokens]
        assert "u" in texts
        assert "wanna" in texts

    def test_vietnamese(self):
        profile = get_profile("vi")
        sentences = tokenize("ko bik thì kêu 1 tiếng", profile)
        assert len(sentences) >= 1
        all_tokens = [t for s in sentences for t in s]
        assert len(all_tokens) >= 6
