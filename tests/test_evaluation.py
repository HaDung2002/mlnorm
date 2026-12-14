"""Tests for the evaluation harness (§12)."""

import json
import logging
import tempfile

import pytest
from mlnorm.evaluation import (
    ShapeMismatchError,
    compute_token_metrics,
    compute_string_metrics,
    _edit_distance,
    _chrf_score,
    classify_outcome,
    compare_predictions,
    comparison_summary,
    export_comparison_jsonl,
    save_norm_file,
    load_norm_file,
    aggregate_token_metrics,
    evaluate_end_to_end,
    validate_raw_identity,
    has_sacrebleu,
    corpus_chrf,
    chrf_signature,
    OUTCOME_CORRECT_COPY,
    OUTCOME_CORRECT_NORM,
    OUTCOME_OVER_NORM,
    OUTCOME_MISSED_NORM,
    OUTCOME_WRONG_NORM,
    STATUS_REGRESSION,
    STATUS_IMPROVEMENT,
    STATUS_CHANGED_WRONG,
    STATUS_STABLE_ERROR,
)


class TestTokenMetrics:
    def test_perfect_predictions(self):
        raw = [["u", "go"]]
        gold = [["you", "go"]]
        pred = [["you", "go"]]
        m = compute_token_metrics(raw, gold, pred)
        assert m.accuracy == 1.0
        assert m.true_positive == 1
        assert m.true_negative == 1
        assert m.false_positive == 0
        assert m.false_negative == 0

    def test_all_wrong(self):
        raw = [["u", "go"]]
        gold = [["you", "go"]]
        pred = [["u", "went"]]  # missed normalization, over-normalized
        m = compute_token_metrics(raw, gold, pred)
        assert m.false_negative == 1  # "u" should be "you" but predicted "u"
        assert m.false_positive == 1  # "go" was correct but changed to "went"

    def test_leave_as_is_baseline(self):
        raw = [["the", "cat"]]
        gold = [["the", "cat"]]
        pred = [["the", "cat"]]
        m = compute_token_metrics(raw, gold, pred)
        assert m.lai == 1.0
        assert m.accuracy == 1.0

    def test_err_calculation(self):
        raw = [["u", "go", "now"]]
        gold = [["you", "go", "now"]]
        pred = [["you", "go", "now"]]
        m = compute_token_metrics(raw, gold, pred)
        # LAI = 2/3, Accuracy = 3/3 = 1.0
        # ERR = (1.0 - 2/3) / (1 - 2/3) = (1/3) / (1/3) = 1.0
        assert abs(m.err - 1.0) < 1e-6

    def test_precision_recall(self):
        raw = [["u", "im", "good"]]
        gold = [["you", "i'm", "good"]]
        pred = [["you", "im", "well"]]
        m = compute_token_metrics(raw, gold, pred)
        # TP=1 (u→you correct), FN=1 (im→i'm missed), FP=1 (good→well wrong)
        assert m.true_positive == 1
        assert m.false_negative == 1
        assert m.false_positive == 1
        assert m.precision == 0.5  # 1/(1+1)
        assert m.recall == 0.5  # 1/(1+1)


class TestEditDistance:
    def test_same(self):
        assert _edit_distance("hello", "hello") == 0

    def test_insertion(self):
        assert _edit_distance("helo", "hello") == 1

    def test_deletion(self):
        assert _edit_distance("hello", "helo") == 1

    def test_substitution(self):
        assert _edit_distance("hello", "hallo") == 1

    def test_empty(self):
        assert _edit_distance("", "abc") == 3
        assert _edit_distance("abc", "") == 3


class TestChrF:
    def test_identical(self):
        score = _chrf_score("hello", "hello")
        assert score == 1.0

    def test_empty(self):
        # SacreBLEU returns 0.0 for empty strings; built-in returns 1.0
        assert _chrf_score("hello", "") == 0.0
        assert _chrf_score("", "hello") == 0.0

    def test_partial_match(self):
        score = _chrf_score("hello", "hallo")
        assert 0.0 < score < 1.0


class TestStringMetrics:
    def test_exact_match(self):
        m = compute_string_metrics(["hello world"], ["hello world"])
        assert m.exact_match_rate == 1.0
        assert m.avg_cer == 0.0

    def test_no_match(self):
        m = compute_string_metrics(["hello"], ["world"])
        assert m.exact_match_rate == 0.0
        assert m.avg_cer > 0.0

    def test_mixed(self):
        m = compute_string_metrics(
            ["hello", "world", "foo"],
            ["hello", "world", "bar"],
        )
        assert abs(m.exact_match_rate - 2 / 3) < 1e-6

    def test_corpus_cer(self):
        m = compute_string_metrics(["hello", "world"], ["hallo", "world"])
        assert m.corpus_cer >= 0.0
        assert m.total_ref_chars == 10
        assert m.total_edit_distance == 1

    def test_corpus_chrf(self):
        m = compute_string_metrics(["hello"], ["hello"])
        assert m.corpus_chrf == 1.0

    def test_summary_has_corpus_keys(self):
        m = compute_string_metrics(["hello"], ["hello"])
        s = m.summary()
        assert "CorpusCER" in s
        # The chrF label names the backend that computed it.
        label = "ChrF2" if has_sacrebleu() else "ChrF(builtin)"
        assert f"Corpus{label}" in s
        assert f"Avg{label}" in s


# ---------------------------------------------------------------------------
# Shape mismatch (fail-fast)
# ---------------------------------------------------------------------------

class TestShapeMismatch:
    def test_sentence_count_mismatch_raises(self):
        with pytest.raises(ShapeMismatchError, match="Sentence count"):
            compute_token_metrics(
                [["a"]], [["a"]], [["a"], ["b"]],
            )

    def test_raw_gold_sentence_mismatch_raises(self):
        with pytest.raises(ShapeMismatchError, match="Sentence count"):
            compute_token_metrics(
                [["a"]], [["a"], ["b"]], [["a"]],
            )

    def test_token_count_mismatch_raises(self):
        with pytest.raises(ShapeMismatchError, match="Sentence 0 token count"):
            compute_token_metrics(
                [["a", "b"]], [["a", "b"]], [["a"]],
            )

    def test_raw_gold_token_mismatch_raises(self):
        with pytest.raises(ShapeMismatchError, match="Sentence 0 token count"):
            compute_token_metrics(
                [["a"]], [["a", "b"]], [["a", "b"]],
            )

    def test_string_metrics_mismatch_raises(self):
        with pytest.raises(ShapeMismatchError, match="String count"):
            compute_string_metrics(["a", "b"], ["a"])

    def test_save_norm_file_sentence_mismatch_raises(self):
        with pytest.raises(ShapeMismatchError, match="sentence count"):
            save_norm_file("/dev/null", [["a"]], [["a"], ["b"]])

    def test_save_norm_file_token_mismatch_raises(self):
        with pytest.raises(ShapeMismatchError, match="sentence 0 token count"):
            save_norm_file("/dev/null", [["a", "b"]], [["a"]])


# ---------------------------------------------------------------------------
# Strict load_norm_file
# ---------------------------------------------------------------------------

class TestLoadNormFileStrict:
    def test_strict_raises_on_missing_column(self, tmp_path):
        norm_file = tmp_path / "test.norm"
        # Line without tab = no output column
        norm_file.write_text("hello\n\n", encoding="utf-8")
        with pytest.raises(ShapeMismatchError, match="no output column"):
            load_norm_file(str(norm_file), load_outputs=True, strict=True)

    def test_non_strict_copies_raw(self, tmp_path):
        norm_file = tmp_path / "test.norm"
        norm_file.write_text("hello\n\n", encoding="utf-8")
        inputs, outputs = load_norm_file(
            str(norm_file), load_outputs=True, strict=False,
        )
        assert outputs[0] == ["hello"]  # fallback copy

    def test_strict_ok_with_valid_file(self, tmp_path):
        norm_file = tmp_path / "test.norm"
        norm_file.write_text("hello\tworld\n\n", encoding="utf-8")
        inputs, outputs = load_norm_file(
            str(norm_file), load_outputs=True, strict=True,
        )
        assert outputs[0] == ["world"]


# ---------------------------------------------------------------------------
# Gold validation before scoring
# ---------------------------------------------------------------------------

class TestRequireGoldForScoring:
    """A file with no supervision must not be usable as ground truth.

    The failure this prevents is not a crash but a flattering number: with an
    all-empty gold file, leave-as-is accuracy is 0, so a system that deletes
    every token scores accuracy 1.0, ERR 1.0 and F1 1.0, and its deletions are
    bucketed as correct normalizations.
    """

    def test_masked_gold_is_rejected(self, tmp_path):
        from mlnorm.evaluation import GoldValidationError, require_gold_for_scoring

        gold = tmp_path / "masked.norm"
        gold.write_text("Hallo\t\nWelt\t\n\nDas\t\n", encoding="utf-8")
        with pytest.raises(GoldValidationError, match="no usable gold label"):
            require_gold_for_scoring(str(gold))

    def test_missing_target_column_is_rejected(self, tmp_path):
        from mlnorm.evaluation import GoldValidationError, require_gold_for_scoring

        gold = tmp_path / "onecol.norm"
        gold.write_text("Hallo\nWelt\n\n", encoding="utf-8")
        with pytest.raises(GoldValidationError):
            require_gold_for_scoring(str(gold))

    def test_empty_file_is_rejected(self, tmp_path):
        from mlnorm.evaluation import GoldValidationError, require_gold_for_scoring

        gold = tmp_path / "empty.norm"
        gold.write_text("", encoding="utf-8")
        with pytest.raises(GoldValidationError):
            require_gold_for_scoring(str(gold))

    def test_legitimate_empty_targets_are_preserved(self, tmp_path):
        """An empty target is a real merge-tail/deletion annotation.

        Rejecting these would discard exactly the labels a deletion study needs.
        """
        from mlnorm.evaluation import require_gold_for_scoring

        gold = tmp_path / "real.norm"
        gold.write_text("Hallo\thallo\nWelt\t\n\nDas\tdas\n", encoding="utf-8")
        report = require_gold_for_scoring(str(gold))
        assert report.gold_status.value == "gold"
        assert report.n_empty_target == 1
        assert report.n_gold == 2

    def test_high_empty_ratio_warns_but_is_accepted(self, tmp_path, caplog):
        """Ambiguous files are surfaced, not silently blocked or silently used."""
        from mlnorm.evaluation import require_gold_for_scoring

        gold = tmp_path / "mostly_empty.norm"
        gold.write_text("a\t\nb\t\nc\t\nd\tD\n\n", encoding="utf-8")
        with caplog.at_level(logging.WARNING):
            report = require_gold_for_scoring(str(gold))
        assert report.gold_status.value == "gold"
        assert "empty" in caplog.text.lower()

    def test_all_empty_predictions_are_not_this_function_s_business(self, tmp_path):
        """Predictions are never passed through the gold guard.

        A system that deletes every token must stay scorable: that output is
        the measurement, not invalid input. This test pins the asymmetry by
        scoring such a prediction against a valid gold file.
        """
        from mlnorm.evaluation import (
            compute_token_metrics, require_gold_for_scoring,
        )

        gold_file = tmp_path / "real.norm"
        gold_file.write_text("Hallo\thallo\nWelt\tWelt\n\n", encoding="utf-8")
        require_gold_for_scoring(str(gold_file))          # must not raise

        raw = [["Hallo", "Welt"]]
        gold = [["hallo", "Welt"]]
        pred = [["", ""]]                                  # deletes everything
        metrics = compute_token_metrics(raw, gold, pred)
        assert metrics.total == 2
        assert metrics.correct == 0


# ---------------------------------------------------------------------------
# ERR returns None instead of -inf
# ---------------------------------------------------------------------------

class TestERRUndefined:
    def test_err_none_when_no_changes(self):
        m = compute_token_metrics(
            [["the", "cat"]], [["the", "cat"]], [["the", "cat"]],
        )
        assert m.lai == 1.0
        assert m.err is None

    def test_err_defined_when_changes_exist(self):
        m = compute_token_metrics(
            [["u", "go"]], [["you", "go"]], [["you", "go"]],
        )
        assert m.err is not None
        assert abs(m.err - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# Error buckets
# ---------------------------------------------------------------------------

class TestClassifyOutcome:
    def test_correct_copy(self):
        assert classify_outcome("the", "the", "the") == OUTCOME_CORRECT_COPY

    def test_correct_normalization(self):
        assert classify_outcome("u", "you", "you") == OUTCOME_CORRECT_NORM

    def test_over_normalization(self):
        assert classify_outcome("go", "go", "went") == OUTCOME_OVER_NORM

    def test_missed_normalization(self):
        assert classify_outcome("u", "you", "u") == OUTCOME_MISSED_NORM

    def test_wrong_normalization(self):
        assert classify_outcome("u", "you", "your") == OUTCOME_WRONG_NORM


class TestErrorBuckets:
    def test_buckets_populated(self):
        raw = [["u", "go", "ok"]]
        gold = [["you", "go", "okay"]]
        pred = [["you", "went", "ok"]]
        m = compute_token_metrics(raw, gold, pred)
        assert m.correct_normalization == 1  # u -> you (correct)
        assert m.over_normalization == 1     # go -> went (over-normalized)
        assert m.missed_normalization == 1   # ok -> ok (missed ok->okay)

    def test_bucket_sum_equals_total(self):
        raw = [["u", "go", "im", "ok"]]
        gold = [["you", "go", "i'm", "ok"]]
        pred = [["you", "went", "im", "ok"]]
        m = compute_token_metrics(raw, gold, pred)
        bucket_total = (m.correct_copy + m.correct_normalization
                        + m.over_normalization + m.missed_normalization
                        + m.wrong_normalization)
        assert bucket_total == m.total

    def test_return_outcomes(self):
        raw = [["u", "go"]]
        gold = [["you", "go"]]
        pred = [["you", "go"]]
        m = compute_token_metrics(raw, gold, pred, return_outcomes=True)
        assert len(m.outcomes) == 2
        assert m.outcomes[0].bucket == OUTCOME_CORRECT_NORM
        assert m.outcomes[1].bucket == OUTCOME_CORRECT_COPY

    def test_outcomes_not_populated_by_default(self):
        raw = [["u"]]
        gold = [["you"]]
        pred = [["you"]]
        m = compute_token_metrics(raw, gold, pred)
        assert len(m.outcomes) == 0


# ---------------------------------------------------------------------------
# Regression comparison
# ---------------------------------------------------------------------------

class TestCompareAndRegression:
    def test_compare_regression(self):
        raw = [["u", "go"]]
        gold = [["you", "go"]]
        baseline = [["you", "go"]]  # perfect
        candidate = [["u", "go"]]   # missed "u" -> regression
        records = compare_predictions(raw, gold, baseline, candidate)
        assert len(records) == 1
        assert records[0].status == STATUS_REGRESSION
        assert records[0].bucket == OUTCOME_MISSED_NORM

    def test_compare_improvement(self):
        raw = [["u"]]
        gold = [["you"]]
        baseline = [["u"]]    # missed
        candidate = [["you"]]  # correct
        records = compare_predictions(raw, gold, baseline, candidate)
        assert len(records) == 1
        assert records[0].status == STATUS_IMPROVEMENT

    def test_compare_changed_wrong(self):
        raw = [["u"]]
        gold = [["you"]]
        baseline = [["your"]]   # wrong
        candidate = [["yuo"]]   # still wrong, different
        records = compare_predictions(raw, gold, baseline, candidate)
        assert len(records) == 1
        assert records[0].status == STATUS_CHANGED_WRONG

    def test_compare_stable_error(self):
        raw = [["u"]]
        gold = [["you"]]
        baseline = [["u"]]   # missed
        candidate = [["u"]]  # still missed
        records = compare_predictions(raw, gold, baseline, candidate)
        assert len(records) == 1
        assert records[0].status == STATUS_STABLE_ERROR

    def test_compare_both_correct_excluded(self):
        raw = [["u"]]
        gold = [["you"]]
        baseline = [["you"]]
        candidate = [["you"]]
        records = compare_predictions(raw, gold, baseline, candidate)
        assert len(records) == 0

    def test_compare_shape_mismatch_raises(self):
        with pytest.raises(ShapeMismatchError):
            compare_predictions(
                [["u"]], [["you"]], [["you"]], [["you"], ["ok"]],
            )

    def test_comparison_summary(self):
        raw = [["u", "go", "ok"]]
        gold = [["you", "go", "ok"]]
        baseline = [["you", "go", "ok"]]  # perfect
        candidate = [["u", "went", "ok"]]  # regression on "u" and "go"
        records = compare_predictions(raw, gold, baseline, candidate)
        summary = comparison_summary(records)
        assert summary[STATUS_REGRESSION] == 2

    def test_export_jsonl(self, tmp_path):
        raw = [["u"]]
        gold = [["you"]]
        baseline = [["you"]]
        candidate = [["u"]]
        records = compare_predictions(raw, gold, baseline, candidate)

        path = str(tmp_path / "regression.jsonl")
        export_comparison_jsonl(records, path, lang="en")

        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        assert len(lines) == 1
        d = json.loads(lines[0])
        assert d["status"] == STATUS_REGRESSION
        assert d["lang"] == "en"
        assert d["raw"] == "u"
        assert d["gold"] == "you"


# ---------------------------------------------------------------------------
# SacreBLEU integration
# ---------------------------------------------------------------------------

class TestSacreBLEU:
    def test_has_sacrebleu_matches_the_installed_package(self):
        import importlib.util
        assert has_sacrebleu() is (importlib.util.find_spec("sacrebleu") is not None)

    def test_chrf_score_uses_sacrebleu(self):
        score = _chrf_score("hello world", "hello world")
        assert score == 1.0

    def test_chrf_score_partial(self):
        score = _chrf_score("hello world", "hello earth")
        assert 0.0 < score < 1.0

    def test_corpus_chrf_identical(self):
        score = corpus_chrf(["hello", "world"], ["hello", "world"])
        assert score == 1.0

    def test_corpus_chrf_partial(self):
        score = corpus_chrf(["hello"], ["hallo"])
        assert 0.0 < score < 1.0


# ---------------------------------------------------------------------------
# Per-language aggregation
# ---------------------------------------------------------------------------

class TestAggregation:
    def test_micro_sums_statistics(self):
        m_en = compute_token_metrics(
            [["u", "go"]], [["you", "go"]], [["you", "go"]],
        )
        m_vi = compute_token_metrics(
            [["ko", "dc"]], [["không", "được"]], [["không", "dc"]],
        )
        result = aggregate_token_metrics({"en": m_en, "vi": m_vi})
        micro = result["micro"]
        assert micro.total == 4
        assert micro.correct == 3  # en: 2/2, vi: 1/2

    def test_macro_averages_per_language(self):
        m_en = compute_token_metrics(
            [["u", "go"]], [["you", "go"]], [["you", "go"]],
        )
        m_vi = compute_token_metrics(
            [["ko"]], [["không"]], [["ko"]],
        )
        result = aggregate_token_metrics({"en": m_en, "vi": m_vi})
        macro = result["macro"]
        # en accuracy = 1.0, vi accuracy = 0.0 -> macro = 0.5
        assert abs(macro["Accuracy"] - 0.5) < 1e-6

    def test_macro_err_excludes_undefined(self):
        # All-copy language: ERR undefined
        m_copy = compute_token_metrics(
            [["the"]], [["the"]], [["the"]],
        )
        m_norm = compute_token_metrics(
            [["u"]], [["you"]], [["you"]],
        )
        assert m_copy.err is None
        result = aggregate_token_metrics({"copy_lang": m_copy, "en": m_norm})
        macro = result["macro"]
        # Only en has defined ERR (1.0), copy_lang excluded
        assert macro["ERR"] is not None
        assert abs(macro["ERR"] - 1.0) < 1e-6
        assert result["n_err_defined"] == 1

    def test_empty_aggregation(self):
        result = aggregate_token_metrics({})
        assert result["n_languages"] == 0
        assert result["n_err_defined"] == 0


# ---------------------------------------------------------------------------
# Fix #1: Raw identity validation
# ---------------------------------------------------------------------------

class TestRawIdentityValidation:
    def test_matching_raw_passes(self):
        validate_raw_identity([["u", "go"]], [["u", "go"]])

    def test_sentence_count_mismatch_raises(self):
        with pytest.raises(ShapeMismatchError, match="sentence count"):
            validate_raw_identity([["u"]], [["u"], ["x"]])

    def test_token_count_mismatch_raises(self):
        with pytest.raises(ShapeMismatchError, match="token count"):
            validate_raw_identity([["u", "go"]], [["u"]])

    def test_token_value_mismatch_raises(self):
        with pytest.raises(ShapeMismatchError, match="Raw column mismatch"):
            validate_raw_identity([["u", "go"]], [["u", "went"]])


# ---------------------------------------------------------------------------
# Fix #2: SacreBLEU fallback labeling / signature
# ---------------------------------------------------------------------------

class TestSacreBLEULabeling:
    def test_summary_uses_chrf2_label_when_sacrebleu(self):
        if not has_sacrebleu():
            pytest.skip("needs sacrebleu: pip install 'mlnorm-kit[eval]' (also in [dev])")
        m = compute_string_metrics(["hello"], ["hello"])
        s = m.summary()
        assert "AvgChrF2" in s
        assert "CorpusChrF2" in s
        # No "(builtin)" label when sacrebleu is available
        assert "ChrF(builtin)" not in str(s)

    def test_chrf_signature_returns_string(self):
        sig = chrf_signature()
        assert isinstance(sig, str)
        assert len(sig) > 0


# ---------------------------------------------------------------------------
# Fix #3: Empty corpus / empty-reference edge cases
# ---------------------------------------------------------------------------

class TestEmptyCorpusEdgeCases:
    def test_corpus_chrf_empty_lists(self):
        score = corpus_chrf([], [])
        assert score == 0.0

    def test_corpus_cer_empty_reference(self):
        m = compute_string_metrics([""], ["x"])
        assert m.corpus_cer is None

    def test_corpus_cer_valid(self):
        m = compute_string_metrics(["hello"], ["hallo"])
        assert m.corpus_cer is not None
        assert m.corpus_cer >= 0.0


# ---------------------------------------------------------------------------
# Fix #5: Aggregation schema consistency
# ---------------------------------------------------------------------------

class TestAggregationSchemaConsistency:
    def test_empty_has_n_err_defined(self):
        result = aggregate_token_metrics({})
        assert "n_err_defined" in result
        assert result["n_err_defined"] == 0

    def test_nonempty_has_both_keys(self):
        m = compute_token_metrics([["u"]], [["you"]], [["you"]])
        result = aggregate_token_metrics({"en": m})
        assert "n_languages" in result
        assert "n_err_defined" in result
        assert result["n_languages"] == 1

    def test_schema_keys_identical_empty_vs_nonempty(self):
        empty = aggregate_token_metrics({})
        m = compute_token_metrics([["u"]], [["you"]], [["you"]])
        nonempty = aggregate_token_metrics({"en": m})
        assert set(empty.keys()) == set(nonempty.keys())


# ---------------------------------------------------------------------------
# Fix #6: evaluate_end_to_end all-or-none
# ---------------------------------------------------------------------------

class TestEvaluateEndToEndAllOrNone:
    def test_string_only_ok(self):
        result = evaluate_end_to_end(["hello"], ["hello"])
        assert "string_metrics" in result
        assert "token_metrics" not in result

    def test_all_three_token_lists_ok(self):
        result = evaluate_end_to_end(
            ["you go"], ["you go"],
            raw_token_lists=[["u", "go"]],
            gold_token_lists=[["you", "go"]],
            pred_token_lists=[["you", "go"]],
        )
        assert "string_metrics" in result
        assert "token_metrics" in result

    def test_partial_token_lists_raises(self):
        with pytest.raises(ValueError, match="missing.*pred_token_lists"):
            evaluate_end_to_end(
                ["hello"], ["hello"],
                raw_token_lists=[["u"]],
                gold_token_lists=[["you"]],
            )

    def test_only_raw_raises(self):
        with pytest.raises(ValueError, match="missing"):
            evaluate_end_to_end(
                ["hello"], ["hello"],
                raw_token_lists=[["u"]],
            )

    def test_only_pred_raises(self):
        with pytest.raises(ValueError, match="missing"):
            evaluate_end_to_end(
                ["hello"], ["hello"],
                pred_token_lists=[["you"]],
            )
