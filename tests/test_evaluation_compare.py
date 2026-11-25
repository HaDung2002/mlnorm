"""Tests for Phase 5 — backend comparison table and CLI compare command."""

from __future__ import annotations

import json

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



# ---------------------------------------------------------------------------
# compare --json: one machine-readable document, unrounded, in label order
# ---------------------------------------------------------------------------

def _write_norm(path, sentences):
    path.write_text("".join("".join(f"{r}\t{n}\n" for r, n in sent) + "\n"
                            for sent in sentences), encoding="utf-8")
    return path


def _strict_json(text):
    """Parse one JSON document; NaN, Infinity or a second document is an error."""
    def no_constant(name):
        raise AssertionError(f"non-standard JSON constant {name}")
    assert text.endswith("\n") and text.count("\n") == 1, repr(text)
    return json.loads(text, parse_constant=no_constant)


# Three tokens need normalization: the predictions get 1, 2 and 0 of them, so
# their ERR is exactly 1/3, 2/3 and 0 (the text table shows 0.3333 / 0.6667).
_GOLD = [[("u", "you"), ("r", "are"), ("gr8", "great"), ("ok", "ok")]]
_PREDS = {
    "third": [[("u", "you"), ("r", "r"), ("gr8", "gr8"), ("ok", "ok")]],
    "two_thirds": [[("u", "you"), ("r", "are"), ("gr8", "gr8"), ("ok", "ok")]],
    "copy": [[("u", "u"), ("r", "r"), ("gr8", "gr8"), ("ok", "ok")]],
}


class TestCompareJson:
    @pytest.fixture
    def files(self, tmp_path):
        out = {"gold": _write_norm(tmp_path / "gold.norm", _GOLD)}
        for name, rows in _PREDS.items():
            out[name] = _write_norm(tmp_path / f"pred_{name}.norm", rows)
        return out

    def _argv(self, files, *extra, preds=None):
        preds = preds or [f"ufal:{files['third']}", f"mfr:{files['two_thirds']}",
                          str(files["copy"])]
        return ["compare", "--gold", str(files["gold"]), "--pred", *preds, *extra]

    def test_oracle_report_keeps_labels_order_and_exact_values(self, files, capsys):
        from mlnorm.cli import main
        from mlnorm.evaluation import evaluate_oracle, load_norm_file
        main(self._argv(files, "--json"))
        out = capsys.readouterr().out
        report = _strict_json(out)
        assert report["mode"] == "oracle"
        assert [r["label"] for r in report["results"]] == ["ufal", "mfr", "pred_copy"]
        assert [r["metrics"]["ERR"] for r in report["results"]] == [1 / 3, 2 / 3, 0.0]
        assert "0.3333333333333333" in out and "0.6666666666666666" in out
        raw, gold = load_norm_file(str(files["gold"]), load_outputs=True)
        for entry, name in zip(report["results"], ("third", "two_thirds", "copy")):
            _, pred = load_norm_file(str(files[name]), load_outputs=True)
            assert entry == {"label": entry["label"],
                             "metrics": evaluate_oracle(raw, gold, pred).summary()}

    def test_output_holds_the_same_report(self, files, tmp_path, capsys):
        from mlnorm.cli import main
        target = tmp_path / "reports" / "cmp.json"
        main(self._argv(files, "--json", "--output", str(target)))
        captured = capsys.readouterr()
        assert target.read_text(encoding="utf-8") == captured.out
        assert _strict_json(captured.out)["results"][1]["metrics"]["ERR"] == 2 / 3
        assert "Saved to:" in captured.err and "Saved to:" not in captured.out

    def test_regressions_are_still_written_as_jsonl(self, files, tmp_path, capsys):
        """The same JSONL file as without --json; its summary moves to stderr."""
        from mlnorm.cli import main
        preds = [f"base:{files['third']}", f"cand:{files['two_thirds']}"]
        text_run, json_run = tmp_path / "text.jsonl", tmp_path / "json.jsonl"
        main(self._argv(files, "--regressions-out", str(text_run), preds=preds))
        capsys.readouterr()
        main(self._argv(files, "--json", "--regressions-out", str(json_run), preds=preds))
        captured = capsys.readouterr()
        report = _strict_json(captured.out)
        assert [r["label"] for r in report["results"]] == ["base", "cand"]
        assert json_run.read_text(encoding="utf-8") == text_run.read_text(encoding="utf-8")
        records = [json.loads(line) for line in json_run.read_text(encoding="utf-8").splitlines()]
        assert records and all(isinstance(r, dict) for r in records)
        assert "Regression analysis (base vs cand)" in captured.err

    def test_regressions_still_need_two_predictions_and_no_report_is_printed(
            self, files, tmp_path, capsys):
        from mlnorm.cli import main
        regressions, target = tmp_path / "reg.jsonl", tmp_path / "cmp.json"
        with pytest.raises(SystemExit) as exc:
            main(self._argv(files, "--json", "--regressions-out", str(regressions),
                            "--output", str(target)))
        captured = capsys.readouterr()
        assert exc.value.code == 1 and captured.out == ""
        assert "requires exactly 2 --pred files" in captured.err
        assert not regressions.exists() and not target.exists()

    def test_string_mode_keeps_its_own_metrics(self, tmp_path, capsys):
        from mlnorm.cli import main
        from mlnorm.evaluation import compute_string_metrics
        gold = _write_norm(tmp_path / "gold.norm", [[("u", "you")], [("r", "are")], [("gr8", "great")]])
        a = _write_norm(tmp_path / "a.norm", [[("u", "you")], [("r", "r")], [("gr8", "gr8")]])
        b = _write_norm(tmp_path / "b.norm", [[("u", "you")], [("r", "are")], [("gr8", "gr8")]])
        main(["compare", "--gold", str(gold), "--pred", f"one:{a}", f"two:{b}",
              "--mode", "string", "--json"])
        report = _strict_json(capsys.readouterr().out)
        gold_s = ["you", "are", "great"]
        assert report == {"mode": "string", "results": [
            {"label": "one", "metrics": compute_string_metrics(gold_s, ["you", "r", "gr8"]).summary()},
            {"label": "two", "metrics": compute_string_metrics(gold_s, ["you", "are", "gr8"]).summary()},
        ]}
        assert [r["metrics"]["ExactMatch"] for r in report["results"]] == [1 / 3, 2 / 3]

    def test_text_table_and_output_file_are_unchanged_without_json(self, files, tmp_path, capsys):
        from mlnorm.cli import main
        from mlnorm.evaluation import evaluate_oracle, load_norm_file
        target = tmp_path / "cmp.txt"
        main(self._argv(files, "--output", str(target)))
        raw, gold = load_norm_file(str(files["gold"]), load_outputs=True)
        results = {}
        for label, name in (("ufal", "third"), ("mfr", "two_thirds"), ("pred_copy", "copy")):
            _, pred = load_norm_file(str(files[name]), load_outputs=True)
            results[label] = evaluate_oracle(raw, gold, pred)
        table = format_comparison_table(results, title="Backend Comparison (Oracle ERR)")
        assert capsys.readouterr().out == table + "\n" + f"\nSaved to: {target}\n"
        assert target.read_text(encoding="utf-8") == table + "\n"
        assert "0.3333" in table and "0.3333333" not in table

    def test_bad_input_prints_no_report(self, files, tmp_path, capsys):
        from mlnorm.cli import main
        from mlnorm.evaluation import ShapeMismatchError
        other = _write_norm(tmp_path / "other.norm", [[("x", "x")]])
        with pytest.raises(ShapeMismatchError):
            main(self._argv(files, "--json", preds=[f"ufal:{files['third']}", f"other:{other}"]))
        assert capsys.readouterr().out == ""


class TestCompareOutputCollision:
    """--output and --regressions-out must not name one file: the second write
    would replace the first while the run reports success."""

    @pytest.fixture
    def files(self, tmp_path):
        out = {"gold": _write_norm(tmp_path / "gold.norm", _GOLD)}
        for name in ("third", "two_thirds"):
            out[name] = _write_norm(tmp_path / f"pred_{name}.norm", _PREDS[name])
        return out

    def _argv(self, files, output, regressions, *extra):
        return ["compare", "--gold", str(files["gold"]),
                "--pred", f"base:{files['third']}", f"cand:{files['two_thirds']}",
                "--output", output, "--regressions-out", regressions, *extra]

    @staticmethod
    def _same_file_by(kind, tmp_path, monkeypatch):
        """Two names for one destination; the file holds a sentinel when it exists."""
        target = tmp_path / "report.out"
        if kind == "same-name":
            return str(target), str(target), target
        if kind == "relative-and-absolute":
            monkeypatch.chdir(tmp_path)
            return "report.out", str(target), target
        if kind == "symlink":
            link = tmp_path / "link.out"
            link.symlink_to(target)
            return str(target), str(link), target
        if kind == "hard-link":
            target.write_text("SENTINEL\n", encoding="utf-8")
            other = tmp_path / "hard.out"
            other.hardlink_to(target)
            return str(target), str(other), target
        raise AssertionError(kind)

    @pytest.mark.parametrize("as_json", [True, False], ids=["json", "text"])
    @pytest.mark.parametrize("kind", ["same-name", "relative-and-absolute", "symlink", "hard-link"])
    def test_one_file_for_both_is_refused_before_anything_is_written(
            self, files, tmp_path, monkeypatch, capsys, kind, as_json):
        from mlnorm.cli import main
        output, regressions, target = self._same_file_by(kind, tmp_path, monkeypatch)
        if not target.exists():
            target.write_text("SENTINEL\n", encoding="utf-8")
        with pytest.raises(SystemExit) as exc:
            main(self._argv(files, output, regressions, *(["--json"] if as_json else [])))
        captured = capsys.readouterr()
        assert exc.value.code == 2
        assert "--output and --regressions-out name the same file" in captured.err
        assert captured.out == ""
        assert target.read_text(encoding="utf-8") == "SENTINEL\n"

    def test_string_mode_writes_no_regressions_so_it_is_not_refused(self, files, tmp_path, capsys):
        from mlnorm.cli import main
        target = tmp_path / "report.json"
        main(self._argv(files, str(target), str(target), "--mode", "string", "--json"))
        assert _strict_json(capsys.readouterr().out)["mode"] == "string"
        assert target.read_text(encoding="utf-8").startswith('{"mode": "string"')

    def test_distinct_files_are_both_written(self, files, tmp_path, capsys):
        from mlnorm.cli import main
        report, regressions = tmp_path / "report.json", tmp_path / "reg.jsonl"
        main(self._argv(files, str(report), str(regressions), "--json"))
        out = capsys.readouterr().out
        assert report.read_text(encoding="utf-8") == out
        assert all(json.loads(line)["raw"] for line in
                   regressions.read_text(encoding="utf-8").splitlines())


def _snapshot(root):
    """Every entry under *root* with its content (None for a dangling link)."""
    return {p.relative_to(root).as_posix(): (p.read_bytes() if p.exists() else None)
            for p in sorted(root.rglob("*"))}


class TestCompareInputCollision:
    """A file compare writes must not be one of its inputs (GOLD or a prediction)."""

    @pytest.fixture
    def files(self, tmp_path):
        out = {"gold": _write_norm(tmp_path / "gold.norm", _GOLD)}
        for name in ("third", "two_thirds"):
            out[name] = _write_norm(tmp_path / f"pred_{name}.norm", _PREDS[name])
        return out

    # (option written, input it lands on, how the conflicting input is named)
    _CASES = [
        ("--output", "gold", "--gold"),
        ("--output", "third", "--pred base:"),
        ("--output", "two_thirds", "--pred cand:"),
        ("--regressions-out", "gold", "--gold"),
        ("--regressions-out", "two_thirds", "--pred cand:"),
    ]

    @pytest.mark.parametrize("as_json", [True, False], ids=["json", "text"])
    @pytest.mark.parametrize("option, onto, named", _CASES,
                             ids=[f"{c[0][2:]}-onto-{c[1]}" for c in _CASES])
    def test_writing_onto_an_input_is_refused_and_every_file_is_kept(
            self, files, tmp_path, capsys, option, onto, named, as_json):
        from mlnorm.cli import main
        argv = ["compare", "--gold", str(files["gold"]),
                "--pred", f"base:{files['third']}", f"cand:{files['two_thirds']}",
                option, str(files[onto])]
        if option == "--regressions-out":
            argv += ["--output", str(tmp_path / "report.out")]
        before = _snapshot(tmp_path)
        with pytest.raises(SystemExit) as exc:
            main(argv + (["--json"] if as_json else []))
        captured = capsys.readouterr()
        assert exc.value.code == 2
        assert f"{option} and {named}" in captured.err
        assert "name the same file" in captured.err
        assert captured.out == ""
        assert _snapshot(tmp_path) == before

    def test_an_unlabeled_prediction_is_named_by_its_argument(self, files, tmp_path, capsys):
        from mlnorm.cli import main
        before = _snapshot(tmp_path)
        with pytest.raises(SystemExit) as exc:
            main(["compare", "--gold", str(files["gold"]), "--pred", str(files["third"]),
                  "--output", str(files["third"]), "--json"])
        assert exc.value.code == 2
        assert f"--output and --pred {files['third']} name the same file" in capsys.readouterr().err
        assert _snapshot(tmp_path) == before

    def test_string_mode_checks_output_but_writes_no_regressions(self, files, tmp_path, capsys):
        from mlnorm.cli import main
        gold_before = files["gold"].read_bytes()
        argv = ["compare", "--gold", str(files["gold"]),
                "--pred", f"base:{files['third']}", f"cand:{files['two_thirds']}",
                "--mode", "string", "--json"]
        main(argv + ["--regressions-out", str(files["gold"])])       # not written: allowed
        assert _strict_json(capsys.readouterr().out)["mode"] == "string"
        assert files["gold"].read_bytes() == gold_before
        with pytest.raises(SystemExit) as exc:
            main(argv + ["--output", str(files["gold"])])            # written: refused
        assert exc.value.code == 2 and files["gold"].read_bytes() == gold_before
        assert "--output and --gold name the same file" in capsys.readouterr().err
