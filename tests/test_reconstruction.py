"""Tests for Stage 5 — Reconstruction / Detokenization."""

import pytest
from mlnorm.reconstruction import (
    classify_ops,
    reconstruct,
    reconstruct_normalized,
    detokenize_punctuation,
    apply_merge_repair,
)
from mlnorm.models import Token, TokenKind, EditOp
from mlnorm.profiles import get_profile


def _make_tokens(words: list[str], space_after: bool = True) -> list[Token]:
    """Helper to create Token objects."""
    tokens = []
    offset = 0
    for i, w in enumerate(words):
        tokens.append(Token(
            text=w, start=offset, end=offset + len(w),
            kind=TokenKind.WORD, space_after=space_after and i < len(words) - 1,
        ))
        offset += len(w) + (1 if space_after else 0)
    return tokens


class TestClassifyOps:
    def test_copy(self):
        profile = get_profile("de")  # non-lowercase language
        tokens = _make_tokens(["go"])
        result = classify_ops(tokens, ["go"], [0.9], profile)
        assert result[0].op == EditOp.COPY

    def test_substitution(self):
        profile = get_profile("en")
        tokens = _make_tokens(["u"])
        result = classify_ops(tokens, ["you"], [0.9], profile)
        assert result[0].op == EditOp.SUB

    def test_split(self):
        profile = get_profile("en")
        tokens = _make_tokens(["wanna"])
        result = classify_ops(tokens, ["want to"], [0.9], profile)
        assert result[0].op == EditOp.SPLIT

    def test_merge(self):
        profile = get_profile("de")
        tokens = _make_tokens(["pre", "order"])
        result = classify_ops(tokens, ["preorder", ""], [0.9, 0.9], profile)
        assert result[0].op == EditOp.SUB  # head gets the merged form
        assert result[1].op == EditOp.MERGE  # tail is empty

    def test_delete(self):
        profile = get_profile("de")
        tokens = _make_tokens(["hello"])
        result = classify_ops(tokens, [""], [0.0], profile)
        assert result[0].op == EditOp.DELETE

    def test_casing_change_is_sub(self):
        """If model outputs different casing, it's a SUB (not COPY)."""
        profile = get_profile("en")
        tokens = _make_tokens(["Hello"])
        result = classify_ops(tokens, ["hello"], [0.9], profile)
        assert result[0].op == EditOp.SUB


class TestReconstruct:
    """Test reconstruction traces from §11."""

    def test_english_merge(self):
        """Trace (a): "i pre order the game" → "i preorder the game" """
        profile = get_profile("en")
        tokens = _make_tokens(["i", "pre", "order", "the", "game"])
        outputs = ["i", "preorder", "", "the", "game"]
        scores = [0.9] * 5
        nts = classify_ops(tokens, outputs, scores, profile)
        text, _ = reconstruct(nts, profile)
        assert text == "i preorder the game"

    def test_english_split_with_punct(self):
        """Trace (b): "u wanna go?" → "you want to go?" """
        profile = get_profile("en")
        tokens = [
            Token("u", 0, 1, TokenKind.WORD, True),
            Token("wanna", 2, 7, TokenKind.WORD, True),
            Token("go", 8, 10, TokenKind.WORD, False),
            Token("?", 10, 11, TokenKind.PUNCT, False),
        ]
        outputs = ["you", "want to", "go", "?"]
        scores = [0.9] * 4
        nts = classify_ops(tokens, outputs, scores, profile)
        text, _ = reconstruct(nts, profile)
        assert text == "you want to go?"

    def test_vietnamese_substitutions(self):
        """Trace (c): "ko bik thì kêu 1 tiếng" → "không biết thì kêu 1 tiếng" """
        profile = get_profile("vi")
        tokens = _make_tokens(["ko", "bik", "thì", "kêu", "1", "tiếng"])
        outputs = ["không", "biết", "thì", "kêu", "1", "tiếng"]
        scores = [0.9] * 6
        nts = classify_ops(tokens, outputs, scores, profile)
        text, _ = reconstruct(nts, profile)
        assert text == "không biết thì kêu 1 tiếng"

    def test_vietnamese_diacritic_merge(self):
        """Trace (d): "x á c" → "xác" (3→1 merge) """
        profile = get_profile("vi")
        tokens = _make_tokens(["x", "á", "c"])
        outputs = ["xác", "", ""]
        scores = [0.9] * 3
        nts = classify_ops(tokens, outputs, scores, profile)
        text, _ = reconstruct(nts, profile)
        assert text == "xác"

    def test_spaceless_concatenation(self):
        """For spaceless scripts, output is concatenated without spaces."""
        profile = get_profile("th")
        tokens = _make_tokens(["อยาก", "กิน", "ข้าว"], space_after=False)
        outputs = ["อยาก", "กิน", "ข้าว"]
        scores = [0.9] * 3
        nts = classify_ops(tokens, outputs, scores, profile)
        text, _ = reconstruct(nts, profile)
        assert text == "อยากกินข้าว"

    def test_empty_input(self):
        profile = get_profile("en")
        nts = classify_ops([], [], [], profile)
        text, _ = reconstruct(nts, profile)
        assert text == ""


class TestDetokenizePunctuation:
    def test_no_space_before_period(self):
        profile = get_profile("en")
        result = detokenize_punctuation("hello .", profile)
        assert result == "hello."

    def test_no_space_before_comma(self):
        profile = get_profile("en")
        result = detokenize_punctuation("hello , world", profile)
        assert result == "hello, world"

    def test_no_space_before_question(self):
        profile = get_profile("en")
        result = detokenize_punctuation("what ?", profile)
        assert result == "what?"


class TestMergeRepair:
    def test_duplicate_detection(self):
        tokens = _make_tokens(["pre", "order"])
        profile = get_profile("en")
        nts = classify_ops(tokens, ["preorder", "order"], [0.9, 0.9], profile)
        # Before repair: tail has "order" (a copy/sub, not empty)
        assert nts[1].output == "order"

        # After repair: should detect overlap and clear duplicate
        repaired = apply_merge_repair(nts)
        assert repaired[1].output == ""
        assert repaired[1].op == EditOp.MERGE


class TestClassifyOpsDeleteVsMerge:
    """Verify that DELETE and MERGE are distinguished by adjacency."""

    def test_deletion_after_gap(self):
        """'please uh go' → 'please go': 'uh' is a DELETE, not MERGE."""
        profile = get_profile("en")
        tokens = _make_tokens(["please", "uh", "go"])
        result = classify_ops(tokens, ["please", "", "go"], [0.9, 0.0, 0.9], profile)
        assert result[0].op == EditOp.COPY
        assert result[1].op == EditOp.DELETE
        assert result[2].op == EditOp.COPY

    def test_merge_is_adjacent(self):
        """'pre order' → 'preorder': empty is adjacent → MERGE."""
        profile = get_profile("en")
        tokens = _make_tokens(["pre", "order"])
        result = classify_ops(tokens, ["preorder", ""], [0.9, 0.9], profile)
        assert result[1].op == EditOp.MERGE

    def test_three_token_merge(self):
        """'x á c' → 'xác': two consecutive empties are MERGE tails."""
        profile = get_profile("vi")
        tokens = _make_tokens(["x", "á", "c"])
        result = classify_ops(tokens, ["xác", "", ""], [0.9, 0.9, 0.9], profile)
        assert result[1].op == EditOp.MERGE
        assert result[2].op == EditOp.MERGE

    def test_delete_then_merge(self):
        """'uh pre order' → 'preorder': 'uh' is DELETE, 'order' is MERGE."""
        profile = get_profile("en")
        tokens = _make_tokens(["uh", "pre", "order"])
        result = classify_ops(tokens, ["", "preorder", ""], [0.0, 0.9, 0.9], profile)
        assert result[0].op == EditOp.DELETE
        assert result[1].op == EditOp.SUB
        assert result[2].op == EditOp.MERGE

    def test_delete_between_words(self):
        """'hello um world' → 'hello world': 'um' is DELETE not MERGE."""
        profile = get_profile("en")
        tokens = _make_tokens(["hello", "um", "world"])
        result = classify_ops(tokens, ["hello", "", "world"], [0.9, 0.0, 0.9], profile)
        assert result[0].op == EditOp.COPY
        assert result[1].op == EditOp.DELETE
        assert result[2].op == EditOp.COPY


class TestCursorAlignment:
    """Verify cursor-based alignment produces correct offsets."""

    def test_simple_alignment_offsets(self):
        """Each token's output position should match its location in the output string."""
        profile = get_profile("en")
        tokens = _make_tokens(["u", "wanna", "go"])
        nts = classify_ops(tokens, ["you", "want to", "go"], [0.9] * 3, profile)
        text, alignment = reconstruct(nts, profile, return_alignment=True)
        # "you want to go"
        assert text == "you want to go"
        assert len(alignment) == 3
        # "you" at 0:3
        assert alignment[0].out_start == 0
        assert alignment[0].out_end == 3
        assert text[0:3] == "you"
        # "want to" at 4:11
        assert alignment[1].out_start == 4
        assert alignment[1].out_end == 11
        assert text[4:11] == "want to"
        # "go" at 12:14
        assert alignment[2].out_start == 12
        assert alignment[2].out_end == 14
        assert text[12:14] == "go"

    def test_alignment_with_no_space(self):
        """Tokens without space_after should produce adjacent output offsets."""
        profile = get_profile("en")
        tokens = [
            Token("go", 0, 2, TokenKind.WORD, False),
            Token("!", 2, 3, TokenKind.PUNCT, False),
        ]
        nts = classify_ops(tokens, ["go", "!"], [0.9, 0.9], profile)
        text, alignment = reconstruct(nts, profile, return_alignment=True)
        assert text == "go!"
        assert alignment[0].out_start == 0
        assert alignment[0].out_end == 2
        assert alignment[1].out_start == 2
        assert alignment[1].out_end == 3

    def test_alignment_with_merge(self):
        """Merged tokens should have source span covering all merge sources."""
        profile = get_profile("en")
        tokens = _make_tokens(["pre", "order"])
        nts = classify_ops(tokens, ["preorder", ""], [0.9, 0.9], profile)
        text, alignment = reconstruct(nts, profile, return_alignment=True)
        assert text == "preorder"
        assert len(alignment) == 1  # only the head produces output
        # Source span covers both "pre" and "order"
        assert alignment[0].src_start == 0
        assert alignment[0].src_end == tokens[1].end

    def test_alignment_spaceless(self):
        """Spaceless scripts: no spaces between tokens."""
        profile = get_profile("th")
        tokens = _make_tokens(["อยาก", "กิน"], space_after=False)
        nts = classify_ops(tokens, ["อยาก", "กิน"], [0.9, 0.9], profile)
        text, alignment = reconstruct(nts, profile, return_alignment=True)
        assert text == "อยากกิน"
        assert alignment[0].out_start == 0
        assert alignment[0].out_end == len("อยาก")
        assert alignment[1].out_start == len("อยาก")
        assert alignment[1].out_end == len("อยากกิน")

    def test_no_alignment_when_not_requested(self):
        profile = get_profile("en")
        tokens = _make_tokens(["hello"])
        nts = classify_ops(tokens, ["hello"], [0.9], profile)
        _, alignment = reconstruct(nts, profile, return_alignment=False)
        assert alignment == []


class TestDetokenizePunctInPipeline:
    def test_detokenize_punct_in_reconstruct_normalized(self):
        """detokenize_punct=True should fix spacing around punctuation."""
        profile = get_profile("en")
        tokens = [
            Token("hello", 0, 5, TokenKind.WORD, True),
            Token(".", 6, 7, TokenKind.PUNCT, False),
        ]
        result = reconstruct_normalized(
            tokens, ["hello", "."], [0.9, 0.9], profile,
            detokenize_punct=True,
        )
        assert result.text == "hello."

    def test_detokenize_punct_off_preserves_spacing(self):
        """detokenize_punct=False (default) preserves original spacing."""
        profile = get_profile("en")
        tokens = [
            Token("hello", 0, 5, TokenKind.WORD, True),
            Token(".", 6, 7, TokenKind.PUNCT, False),
        ]
        result = reconstruct_normalized(
            tokens, ["hello", "."], [0.9, 0.9], profile,
            detokenize_punct=False,
        )
        # space_after=True on "hello" means a space is inserted before "."
        assert result.text == "hello ."


class TestMergeRepairOverlapRatio:
    def test_short_overlap_below_threshold(self):
        """When overlap is small relative to head, threshold should filter it out."""
        profile = get_profile("en")
        # head="preprocessing", tail="g" — overlap is 1/14 ≈ 0.07, below default 0.5
        tokens = _make_tokens(["preprocessing", "g"])
        nts = classify_ops(tokens, ["preprocessing", "g"], [0.9, 0.9], profile)
        repaired = apply_merge_repair(nts, threshold=0.5)
        # Should NOT be repaired — overlap ratio too small
        assert repaired[1].output == "g"
        assert repaired[1].op != EditOp.MERGE


class TestReconstructNormalized:
    def test_full_pipeline(self):
        profile = get_profile("en")
        tokens = _make_tokens(["u", "wanna", "go"])
        result = reconstruct_normalized(
            tokens, ["you", "want to", "go"], [0.9, 0.9, 0.9],
            profile, return_alignment=True,
        )
        assert result.text == "you want to go"
        assert result.lang == "en"
        assert len(result.tokens) == 3
        assert len(result.alignment) == 3


class TestProvenance:
    """Tests for provenance fields threading through reconstruction."""

    def test_backend_round_trips_through_classify_ops(self):
        profile = get_profile("en")
        tokens = _make_tokens(["u", "go"])
        backends = ["cascade:mfr", "ufal"]
        sources = ["model", "safety_rule"]
        result = classify_ops(
            tokens, ["you", "go"], [0.9, 0.9], profile,
            backends=backends, candidate_sources=sources,
        )
        assert result[0].backend == "cascade:mfr"
        assert result[0].candidate_source == "model"
        assert result[1].backend == "ufal"
        assert result[1].candidate_source == "safety_rule"

    def test_backend_round_trips_through_reconstruct_normalized(self):
        profile = get_profile("en")
        tokens = _make_tokens(["u", "wanna", "go"])
        backends = ["cascade:mfr", "cascade:ufal", "cascade:mfr"]
        sources = ["model", "model", "safety_rule"]
        result = reconstruct_normalized(
            tokens, ["you", "want to", "go"], [0.9, 0.9, 0.9],
            profile,
            backends=backends,
            candidate_sources=sources,
        )
        assert result.tokens[0].backend == "cascade:mfr"
        assert result.tokens[1].backend == "cascade:ufal"
        assert result.tokens[2].backend == "cascade:mfr"
        assert result.tokens[2].candidate_source == "safety_rule"

    def test_provenance_defaults_empty_when_not_provided(self):
        profile = get_profile("en")
        tokens = _make_tokens(["hello"])
        result = classify_ops(tokens, ["hello"], [0.9], profile)
        assert result[0].backend == ""
        assert result[0].candidate_source == ""

    def test_provenance_summary_counts_backends(self):
        from mlnorm.models import NormalizationResult, NormalizedToken, EditOp
        result = NormalizationResult(
            text="you want to go",
            lang="en",
            tokens=[
                NormalizedToken([], "u", "you", EditOp.SUB, 0.9, backend="cascade:mfr"),
                NormalizedToken([], "wanna", "want to", EditOp.SPLIT, 0.9, backend="cascade:ufal"),
                NormalizedToken([], "go", "go", EditOp.COPY, 0.9, backend="cascade:mfr"),
            ],
        )
        summary = result.provenance_summary()
        assert summary == {"cascade:mfr": 2, "cascade:ufal": 1}

    def test_provenance_summary_empty_backends_excluded(self):
        from mlnorm.models import NormalizationResult, NormalizedToken, EditOp
        result = NormalizationResult(
            text="hello",
            lang="en",
            tokens=[
                NormalizedToken([], "hello", "hello", EditOp.COPY, 0.9),
            ],
        )
        summary = result.provenance_summary()
        assert summary == {}

    def test_merge_repair_preserves_provenance(self):
        profile = get_profile("en")
        tokens = _make_tokens(["preorder", "order"])
        nts = classify_ops(
            tokens, ["preorder", "order"], [0.9, 0.8], profile,
            backends=["ufal", "ufal"],
            candidate_sources=["model", "model"],
        )
        repaired = apply_merge_repair(nts, threshold=0.5)
        # "order" gets merged (output="") but provenance should be preserved
        assert repaired[1].backend == "ufal"
        assert repaired[1].candidate_source == "model"

    def test_abstained_round_trips_through_reconstruction(self):
        profile = get_profile("en")
        tokens = _make_tokens(["u", "go"])
        result = reconstruct_normalized(
            tokens, ["u", "go"], [0.5, 0.9], profile,
            backends=["ufal", "ufal"],
            candidate_sources=["abstention", "model"],
            abstained=[True, False],
        )
        assert result.tokens[0].abstained is True
        assert result.tokens[0].candidate_source == "abstention"
        assert result.tokens[1].abstained is False
        assert result.tokens[1].candidate_source == "model"
