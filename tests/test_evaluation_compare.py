"""Tests for Phase 5 — backend comparison table and CLI compare command."""

from __future__ import annotations

import pytest

from mlnorm.evaluation import (
    TokenMetrics,
    StringMetrics,
    format_comparison_table,
    format_metrics,
)


# ---------------------------------------------------------------------------
# Test format_comparison_table
# ---------------------------------------------------------------------------

class TestFormatComparisonTable:
    def test_single_backend(self):
        m = TokenMetrics(total=100, correct=90, changed=20,
                         true_positive=15, true_negative=75,
                         false_positive=5, false_negative=5)
        table = format_comparison_table({"ufal": m})
        assert "ufal" in table
        assert "Backend" in table
        assert "ERR" in table

    def test_multiple_backends(self):
        m1 = TokenMetrics(total=100, correct=90, changed=20,
                          true_positive=15, true_negative=75,
                          false_positive=5, false_negative=5)
        m2 = TokenMetrics(total=100, correct=80, changed=20,
                          true_positive=10, true_negative=70,
                          false_positive=10, false_negative=10)
        table = format_comparison_table({"ufal": m1, "mfr": m2})
        assert "ufal" in table
        assert "mfr" in table
        lines = table.split("\n")
        # Header, separator, 2 data rows = 4 lines + title
        assert len(lines) >= 5

    def test_string_metrics(self):
        m1 = StringMetrics(total=50, exact_match=40, total_cer=5.0, total_chrf=45.0)
        m2 = StringMetrics(total=50, exact_match=30, total_cer=10.0, total_chrf=35.0)
        table = format_comparison_table({"ufal": m1, "llm": m2},
                                        title="String Comparison")
        assert "String Comparison" in table
        assert "ExactMatch" in table
        assert "ufal" in table
        assert "llm" in table

    def test_empty_results(self):
        assert format_comparison_table({}) == ""

    def test_custom_title(self):
        m = TokenMetrics(total=10, correct=10, changed=0,
                         true_positive=0, true_negative=10,
                         false_positive=0, false_negative=0)
        table = format_comparison_table({"test": m}, title="Custom Title")
        assert "Custom Title" in table

    def test_alignment_of_columns(self):
        """Verify separator line has dashes under each column."""
        m = TokenMetrics(total=100, correct=90, changed=20,
                         true_positive=15, true_negative=75,
                         false_positive=5, false_negative=5)
        table = format_comparison_table({"ufal": m, "mfr": m})
        lines = table.split("\n")
        # Find the separator line (contains only spaces and dashes)
        sep_lines = [l for l in lines if l.strip() and set(l.strip()) <= {"-", " "}]
        assert len(sep_lines) == 1


# ---------------------------------------------------------------------------
# Test format_metrics with --backend label
# ---------------------------------------------------------------------------

class TestFormatMetricsWithLabel:
    def test_title_includes_label(self):
        m = TokenMetrics(total=10, correct=9, changed=2,
                         true_positive=1, true_negative=8,
                         false_positive=1, false_negative=0)
        output = format_metrics(m, title="Oracle-Mode Token Metrics (ufal)")
        assert "(ufal)" in output


# ---------------------------------------------------------------------------
# Test CLI compare command
# ---------------------------------------------------------------------------

class TestCompareCLI:
    def _write_norm_file(self, path, sentences):
        """Write a .norm file from a list of lists of (raw, norm) pairs."""
        with open(str(path), "w", encoding="utf-8") as f:
            for sent in sentences:
                for raw, norm in sent:
                    f.write(f"{raw}\t{norm}\n")
                f.write("\n")

    def test_compare_oracle(self, tmp_path):
        from mlnorm.cli import main

        gold_path = tmp_path / "gold.norm"
        pred_a_path = tmp_path / "pred_ufal.norm"
        pred_b_path = tmp_path / "pred_mfr.norm"

        data = [
            [("u", "you"), ("ok", "ok"), ("2", "to")],
        ]
        self._write_norm_file(gold_path, data)

        # pred_a: perfect
        self._write_norm_file(pred_a_path, data)
        # pred_b: misses "u"
        self._write_norm_file(pred_b_path, [
            [("u", "u"), ("ok", "ok"), ("2", "to")],
        ])

        output_path = tmp_path / "comparison.txt"
        main([
            "compare",
            "--gold", str(gold_path),
            "--pred", f"ufal:{pred_a_path}", f"mfr:{pred_b_path}",
            "--mode", "oracle",
            "--output", str(output_path),
        ])

        assert output_path.exists()
        content = output_path.read_text(encoding="utf-8")
        assert "ufal" in content
        assert "mfr" in content
        assert "ERR" in content

    def test_compare_string_mode(self, tmp_path):
        from mlnorm.cli import main

        gold_path = tmp_path / "gold.norm"
        pred_path = tmp_path / "pred.norm"

        data = [[("hello", "hello"), ("world", "world")]]
        self._write_norm_file(gold_path, data)
        self._write_norm_file(pred_path, data)

        main([
            "compare",
            "--gold", str(gold_path),
            "--pred", str(pred_path),
            "--mode", "string",
        ])

    def test_compare_unlabeled_pred(self, tmp_path):
        """When no label: prefix, filename (without extension) is used as label."""
        from mlnorm.cli import main

        gold_path = tmp_path / "gold.norm"
        pred_path = tmp_path / "pred_ufal.norm"

        data = [[("hi", "hi")]]
        self._write_norm_file(gold_path, data)
        self._write_norm_file(pred_path, data)

        main([
            "compare",
            "--gold", str(gold_path),
            "--pred", str(pred_path),
            "--mode", "oracle",
        ])

    def test_evaluate_with_backend_label(self, tmp_path):
        from mlnorm.cli import main

        gold_path = tmp_path / "gold.norm"
        pred_path = tmp_path / "pred.norm"

        data = [[("hi", "hi")]]
        self._write_norm_file(gold_path, data)
        self._write_norm_file(pred_path, data)

        # Should not raise; just verifying --backend flag works
        main([
            "evaluate",
            "--gold", str(gold_path),
            "--pred", str(pred_path),
            "--backend", "ufal",
        ])
