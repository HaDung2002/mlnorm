"""Tests for Stage 3 — ÚFAL Input Construction."""

import pytest
from mlnorm.backends.ufal.input_construction import (
    build_sentinel_input,
    construct_inputs,
    sort_by_length,
    batch_inputs,
)
from mlnorm.models import Token, TokenKind
from mlnorm.profiles import get_profile


def _make_tokens(words: list[str]) -> list[Token]:
    """Helper to create Token objects from a word list."""
    tokens = []
    offset = 0
    for w in words:
        tokens.append(Token(
            text=w, start=offset, end=offset + len(w),
            kind=TokenKind.WORD, space_after=True,
        ))
        offset += len(w) + 1
    return tokens


class TestSentinelWrap:
    def test_basic_wrap(self):
        tokens = _make_tokens(["u", "wanna", "go", "?"])
        result = build_sentinel_input(tokens, target_index=1)
        assert result == "u <extra_id_0> wanna <extra_id_1> go ?"

    def test_first_word(self):
        tokens = _make_tokens(["u", "wanna", "go"])
        result = build_sentinel_input(tokens, target_index=0)
        assert result == "<extra_id_0> u <extra_id_1> wanna go"

    def test_last_word(self):
        tokens = _make_tokens(["u", "wanna", "go"])
        result = build_sentinel_input(tokens, target_index=2)
        assert result == "u wanna <extra_id_0> go <extra_id_1>"

    def test_preserves_casing(self):
        tokens = _make_tokens(["Hello", "World"])
        result = build_sentinel_input(tokens, target_index=0)
        assert result == "<extra_id_0> Hello <extra_id_1> World"

    def test_single_word(self):
        tokens = _make_tokens(["hello"])
        result = build_sentinel_input(tokens, target_index=0)
        assert result == "<extra_id_0> hello <extra_id_1>"


class TestConstructInputs:
    def test_all_words_are_targets(self):
        tokens = _make_tokens(["u", "wanna", "go", "?"])
        profile = get_profile("en")
        inputs = construct_inputs([tokens], profile)
        assert len(inputs) == 4  # Every word is a target at inference

    def test_sentence_and_word_ids(self):
        sent1 = _make_tokens(["hello", "world"])
        sent2 = _make_tokens(["foo"])
        profile = get_profile("en")
        inputs = construct_inputs([sent1, sent2], profile)
        assert len(inputs) == 3
        assert inputs[0].sentence_id == 0
        assert inputs[0].word_id == 0
        assert inputs[2].sentence_id == 1
        assert inputs[2].word_id == 0


class TestSortAndBatch:
    def test_sort_preserves_content(self):
        tokens = _make_tokens(["a", "longer", "x"])
        profile = get_profile("en")
        inputs = construct_inputs([tokens], profile)
        sorted_inputs, indices = sort_by_length(inputs)
        assert len(sorted_inputs) == len(inputs)

    def test_batch_sizes(self):
        tokens = _make_tokens(["a", "b", "c", "d", "e"])
        profile = get_profile("en")
        inputs = construct_inputs([tokens], profile)
        batches = batch_inputs(inputs, batch_size=2)
        assert len(batches) == 3  # 2 + 2 + 1
        assert len(batches[0]) == 2
        assert len(batches[-1]) == 1
