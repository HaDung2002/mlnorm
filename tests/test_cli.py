"""
Tests for mlnorm.cli — argument parsing and subcommand dispatch.

We test argument parsing directly (no filesystem I/O) and use mocks
for the heavy normalizer and backend objects.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest

from mlnorm import cli
from mlnorm import normalizer as nz_module
from mlnorm.cli.commands import normalize as _cmd_normalize
from mlnorm.cli.commands import evaluate as _cmd_evaluate
from mlnorm.cli.commands import normalize_dataset as _cmd_dataset
from mlnorm.cli.commands import mfr_build as _cmd_mfr
from mlnorm.cli.commands import normalize_tokens as _cmd_tokens
from mlnorm.cli.normalizer_config import (
    FeatureSet,
    NormalizerConfig,
    add_normalizer_arguments,
    build_normalizer,
    load_normalizer_config,
    validate_config,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse(argv: list[str]) -> argparse.Namespace:
    """Parse argv via the CLI's internal parser without running the command."""
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")

    norm_parser = subparsers.add_parser("normalize")
    _cmd_normalize._add_normalize_args(norm_parser)

    eval_parser = subparsers.add_parser("evaluate")
    _cmd_evaluate._add_evaluate_args(eval_parser)

    cmp_parser = subparsers.add_parser("compare")
    _cmd_evaluate._add_compare_args(cmp_parser)

    ds_parser = subparsers.add_parser("normalize-dataset")
    _cmd_dataset._add_normalize_dataset_args(ds_parser)

    mfr_parser = subparsers.add_parser("mfr-build")
    _cmd_mfr._add_mfr_build_args(mfr_parser)

    tok_parser = subparsers.add_parser("normalize-tokens")
    _cmd_tokens._add_normalize_tokens_args(tok_parser)

    _cmd_normalize._add_normalize_args(parser, required=False)
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Argument parsing — normalize
# ---------------------------------------------------------------------------

class TestNormalizeArgs:
    def test_required_args_parsed(self):
        args = _parse(["normalize", "--lang", "en", "--backend", "ufal", "--input", "in.txt"])
        assert args.lang == "en"
        assert args.input == "in.txt"

    def test_output_defaults_to_none(self):
        args = _parse(["normalize", "--lang", "en", "--backend", "ufal", "--input", "in.txt"])
        assert args.output is None

    def test_format_default_text(self):
        args = _parse(["normalize", "--lang", "en", "--backend", "ufal", "--input", "in.txt"])
        assert args.format == "text"

    def test_format_jsonl(self):
        args = _parse(["normalize", "--lang", "vi", "--backend", "ufal", "--input", "in.txt",
                       "--format", "jsonl"])
        assert args.format == "jsonl"

    def test_alignment_flag(self):
        args = _parse(["normalize", "--lang", "en", "--backend", "ufal", "--input", "in.txt",
                       "--alignment"])
        assert args.alignment is True

    def test_bias_parsed_as_float(self):
        args = _parse(["normalize", "--lang", "en", "--backend", "ufal", "--input", "in.txt",
                       "--bias", "0.8"])
        assert args.bias == pytest.approx(0.8)

    def test_batch_size_default_none(self):
        """batch_size defaults to None (Normalizer applies its own default)."""
        args = _parse(["normalize", "--lang", "en", "--backend", "ufal", "--input", "in.txt"])
        assert args.batch_size is None

    @pytest.mark.parametrize("argv", [
        ["normalize", "--lang", "en", "--input", "in.txt"],
        ["normalize-tokens", "--lang", "en", "--input", "in.jsonl",
         "--output", "out.jsonl"],
        ["normalize-dataset", "--lang", "en", "--input-dir", "d",
         "--output-dir", "o", "--file-format", "text"],
    ], ids=["normalize", "normalize-tokens", "normalize-dataset"])
    def test_backend_is_required(self, argv, capsys):
        """No default backend: the parser stops before anything runs."""
        with pytest.raises(SystemExit) as exc:
            _parse(argv)
        assert exc.value.code == 2
        assert "--backend" in capsys.readouterr().err

    @pytest.mark.parametrize("command", ["normalize", "normalize-tokens",
                                         "normalize-dataset"])
    def test_lang_is_required(self, command, capsys):
        with pytest.raises(SystemExit) as exc:
            _parse([command, "--backend", "mfr"])
        assert exc.value.code == 2
        assert "--lang" in capsys.readouterr().err

    def test_unknown_backend_rejected_by_parser(self, capsys):
        with pytest.raises(SystemExit) as exc:
            _parse(["normalize", "--lang", "en", "--input", "in.txt",
                    "--backend", "nope"])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "--backend" in err and "unknown backend 'nope'" in err
        assert "mfr" in err   # names the registered choices

    @pytest.mark.parametrize("lang", ["", "   "], ids=["empty", "blank"])
    @pytest.mark.parametrize("argv", [
        ["normalize", "--input", "in.txt"],
        ["normalize-tokens", "--input", "in.jsonl", "--output", "out.jsonl"],
        ["normalize-dataset", "--input-dir", "d", "--output-dir", "o",
         "--file-format", "text"],
    ], ids=["normalize", "normalize-tokens", "normalize-dataset"])
    def test_empty_lang_rejected_by_parser(self, argv, lang, capsys):
        with pytest.raises(SystemExit) as exc:
            _parse([*argv, "--lang", lang, "--backend", "mfr"])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "argument --lang" in err and "Traceback" not in err

    def test_backend_llm(self):
        args = _parse(["normalize", "--lang", "en", "--input", "in.txt",
                       "--backend", "llm"])
        assert args.backend == "llm"

    def test_batch_lines_default(self):
        args = _parse(["normalize", "--lang", "en", "--backend", "ufal", "--input", "in.txt"])
        assert args.batch_lines == 64

    def test_batch_lines_override(self):
        args = _parse(["normalize", "--lang", "en", "--backend", "ufal", "--input", "in.txt",
                       "--batch-lines", "8"])
        assert args.batch_lines == 8

    def test_document_flag(self):
        args = _parse(["normalize", "--lang", "en", "--backend", "ufal", "--input", "in.txt",
                       "--document"])
        assert args.document is True

    def test_document_defaults_false(self):
        args = _parse(["normalize", "--lang", "en", "--backend", "ufal", "--input", "in.txt"])
        assert args.document is False


class TestBackendNameLookup:
    """
    The parser looks a backend name up the way make_backend() does: built-in
    backends first, third-party entry points only when the name is not there.
    """

    @pytest.fixture
    def plugin_loads(self, monkeypatch):
        """One fake ``mlnorm.backends`` entry point; returns the names loaded."""
        import importlib.metadata
        from mlnorm import backend as backend_mod

        backend_mod._load_builtin_backends()
        monkeypatch.setattr(backend_mod, "_REGISTRY", dict(backend_mod._REGISTRY))
        monkeypatch.setattr(backend_mod, "_plugins_loaded", False)
        loaded: list[str] = []

        class FakeEntryPoint:
            name = "fake-plugin"

            def load(self):
                loaded.append(self.name)
                backend_mod.register_backend(self.name)(MagicMock)

        def entry_points(*args, **kwargs):
            return [FakeEntryPoint()] if kwargs.get("group") == "mlnorm.backends" else []

        monkeypatch.setattr(importlib.metadata, "entry_points", entry_points)
        return loaded

    def test_builtin_backend_does_not_load_plugins(self, plugin_loads):
        args = _parse(["normalize", "--lang", "en", "--backend", "mfr",
                       "--input", "in.txt"])
        validate_config(load_normalizer_config(args))
        assert args.backend == "mfr"
        assert plugin_loads == []

    def test_plugin_backend_is_found_on_a_miss(self, plugin_loads):
        args = _parse(["normalize", "--lang", "en", "--backend", "fake-plugin",
                       "--input", "in.txt"])
        validate_config(load_normalizer_config(args))
        assert args.backend == "fake-plugin"
        assert plugin_loads == ["fake-plugin"]


class TestNormalizeCommandBatching:
    """The normalize command must fuse lines into batched backend calls."""

    def _run(self, tmp_path, lines, argv_extra=()):
        import json as _json

        table = {"u": ["you", 9, 10], "wanna": ["want to", 8, 10]}
        table_dir = tmp_path / "tbl"
        table_dir.mkdir()
        (table_dir / "mfr_en.json").write_text(_json.dumps(table), encoding="utf-8")
        cfg = tmp_path / "backend.json"
        cfg.write_text(_json.dumps({"table_dir": str(table_dir)}), encoding="utf-8")

        src = tmp_path / "in.txt"
        src.write_text("\n".join(lines) + "\n", encoding="utf-8")
        dst = tmp_path / "out.txt"

        from mlnorm.backends.mfr import MfrBackend
        calls: list[int] = []
        original = MfrBackend.predict

        def counting(self, sentences, lang, options, context=None):
            calls.append(len(sentences))
            return original(self, sentences, lang, options, context)

        argv = ["mlnorm", "normalize", "--lang", "en",
                "--input", str(src), "--output", str(dst),
                "--backend", "mfr", "--backend-config", str(cfg),
                *argv_extra]
        with patch.object(MfrBackend, "predict", counting), \
                patch.object(sys, "argv", argv):
            cli.main()

        return calls, dst.read_text(encoding="utf-8").splitlines()

    def test_lines_share_one_backend_call(self, tmp_path):
        calls, out = self._run(tmp_path, ["u wanna go", "hello world", "u ok"])
        assert calls == [3]
        assert out == ["you want to go", "hello world", "you ok"]

    def test_blank_lines_preserved_in_place(self, tmp_path):
        calls, out = self._run(tmp_path, ["u ok", "", "hello"])
        assert calls == [2]  # blank line never reaches the backend
        assert out == ["you ok", "", "hello"]

    def test_batch_lines_controls_chunking(self, tmp_path):
        calls, out = self._run(
            tmp_path, ["u ok", "u ok", "u ok", "u ok", "u ok"],
            argv_extra=["--batch-lines", "2"],
        )
        assert calls == [2, 2, 1]
        assert out == ["you ok"] * 5

    def test_document_mode_uses_a_session(self, tmp_path):
        """
        --document must not restart the document at every chunk.

        The command opens one DocumentSession and reuses it, so history and
        sentence numbering survive --batch-lines boundaries.
        """
        from mlnorm.normalizer import DocumentSession

        created: list[DocumentSession] = []
        real_session = nz_module.Normalizer.document_session

        def spy(self, **kwargs):
            session = real_session(self, **kwargs)
            created.append(session)
            return session

        with patch.object(nz_module.Normalizer, "document_session", spy):
            calls, out = self._run(
                tmp_path, ["u ok", "u ok", "u ok"],
                argv_extra=["--document", "--batch-lines", "2"],
            )

        assert len(created) == 1                 # one session for the file
        assert created[0].sentences_seen == 3    # numbering continued
        assert calls == [2, 1]
        assert out == ["you ok"] * 3


class TestNormalizeShorthand:
    """``mlnorm --input …`` without a subcommand follows the same rule."""

    def test_blank_lang_is_an_argument_error(self, tmp_path, capsys):
        argv = ["mlnorm", "--lang", "  ", "--backend", "mfr",
                "--input", str(tmp_path / "in.txt")]
        with patch.object(sys, "argv", argv):
            with pytest.raises(SystemExit) as exc:
                cli.main()
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "argument --lang" in err and "Traceback" not in err

    @pytest.mark.parametrize("given, missing", [
        (["--lang", "en"], "--backend"),
        (["--backend", "mfr"], "--lang"),
        ([], "--lang, --backend"),
    ])
    def test_missing_choice_exits_before_reading(self, tmp_path, capsys,
                                                 given, missing):
        src = tmp_path / "in.txt"            # never created: checked first
        argv = ["mlnorm", *given, "--input", str(src)]
        with patch.object(sys, "argv", argv):
            with pytest.raises(SystemExit) as exc:
                cli.main()
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert f"required for normalize: {missing}" in err
        assert "Traceback" not in err

    def test_explicit_choices_run_and_manifest_records_backend(self, tmp_path):
        import json as _json
        from mlnorm.resource_registry import reset_manifest

        table_dir = tmp_path / "tbl"
        table_dir.mkdir()
        (table_dir / "mfr_en.json").write_text(
            _json.dumps({"u": ["you", 9, 10]}), encoding="utf-8")
        cfg = tmp_path / "backend.json"
        cfg.write_text(_json.dumps({"table_dir": str(table_dir)}), encoding="utf-8")
        src, dst = tmp_path / "in.txt", tmp_path / "out.txt"
        src.write_text("u ok\n", encoding="utf-8")
        manifest = tmp_path / "manifest.json"
        argv = ["mlnorm", "--lang", "en", "--backend", "mfr",
                "--backend-config", str(cfg), "--input", str(src),
                "--output", str(dst), "--manifest", str(manifest)]
        reset_manifest()
        try:
            with patch.object(sys, "argv", argv):
                cli.main()
        finally:
            reset_manifest()
        assert dst.read_text(encoding="utf-8").splitlines() == ["you ok"]
        recorded = _json.loads(manifest.read_text(encoding="utf-8"))
        assert recorded["backend_config"]["backend"] == "mfr"


class TestCommandPreflight:
    """Every command that builds a Normalizer preflights its dependencies."""

    def _args(self, lang):
        return _parse(["normalize", "--lang", lang, "--backend", "mfr",
                       "--input", "in.txt"])

    def test_missing_tokenizer_reported_by_build(self):
        config = load_normalizer_config(self._args("th"))
        config = dataclasses.replace(config, backend="mfr")
        with patch.dict(sys.modules, {"pythainlp.tokenize": None}):
            with pytest.raises(ImportError, match=r"mlnorm-kit\[thai\]"):
                build_normalizer(config)

    def test_preflight_can_be_skipped(self):
        config = load_normalizer_config(self._args("th"))
        config = dataclasses.replace(config, backend="mfr")
        with patch.dict(sys.modules, {"pythainlp.tokenize": None}):
            nz = build_normalizer(config, preflight=False)
        assert nz is not None

    @staticmethod
    def _sdk_importable(monkeypatch):
        """Let the preflight import the openai SDK, installed or not: an empty
        module, undone after the test, with no client to build."""
        monkeypatch.setitem(sys.modules, "openai", ModuleType("openai"))

    @staticmethod
    def _llm_config(tmp_path, **cfg):
        import json as _json
        path = tmp_path / "llm.yaml"
        path.write_text(_json.dumps({"endpoint": "http://localhost:9/v1",
                                     "cache": "none", "on_reject": "copy", **cfg}),
                        encoding="utf-8")
        return str(path)

    @pytest.mark.parametrize("cfg, needs", [
        ({"model": "m", "context_window_tokens": 4096, "max_output_tokens": 512},
         "provider"),
        ({"provider": "openai", "model": "m"}, "context_window_tokens"),
    ], ids=["no-provider", "no-limits"])
    def test_normalize_reports_an_unusable_llm_config(self, tmp_path, monkeypatch,
                                                       capsys, cfg, needs):
        self._sdk_importable(monkeypatch)
        argv = ["mlnorm", "normalize", "--lang", "en", "--backend", "llm",
                "--backend-config", self._llm_config(tmp_path, **cfg),
                "--input", str(tmp_path / "never-read.txt")]
        with patch.object(sys, "argv", argv):
            with pytest.raises(SystemExit) as exc:
                cli.main()
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert needs in err and "Traceback" not in err

    def test_token_level_dataset_checks_token_mode_needs(self, tmp_path, monkeypatch,
                                                         capsys):
        """--token-level goes through normalize_tokens(), so a ``mode: string``
        config is checked for what token mode needs."""
        self._sdk_importable(monkeypatch)
        data = tmp_path / "in"
        data.mkdir()
        (data / "a.conllu").write_text("# text = u\n1\tu\t_\t_\t_\t_\t_\t_\t_\t_\n\n",
                                       encoding="utf-8")
        cfg = self._llm_config(tmp_path, provider="openai", model="m", mode="string")
        base = ["mlnorm", "normalize-dataset", "--lang", "en", "--backend", "llm",
                "--backend-config", cfg, "--input-dir", str(data),
                "--output-dir", str(tmp_path / "out"), "--file-format", "conllu"]
        with patch.object(sys, "argv", base + ["--token-level"]):
            with pytest.raises(SystemExit) as exc:
                cli.main()
        assert exc.value.code == 2
        assert "context_window_tokens" in capsys.readouterr().err
        assert not (tmp_path / "out").exists()

    @pytest.mark.parametrize("command", ["normalize", "normalize-tokens", "normalize-dataset"])
    def test_an_endpoint_carrying_credentials_is_refused_without_repeating_it(
            self, tmp_path, capsys, command):
        pytest.importorskip("yaml", reason="needs PyYAML: pip install 'mlnorm-kit[yaml]'")
        secret = "SECRET-VALUE-NOT-TO-BE-SHOWN"
        cfg = self._llm_config(
            tmp_path, provider="openai", model="m", context_window_tokens=4096,
            max_output_tokens=512,
            endpoint=f"https://user:{secret}@api.example.com/v1?key={secret}")
        data = tmp_path / "in"
        data.mkdir()
        (data / "a.conllu").write_text("# text = u\n1\tu\t_\t_\t_\t_\t_\t_\t_\t_\n\n",
                                       encoding="utf-8")
        out = tmp_path / "out"
        argv = ["mlnorm", command, "--lang", "en", "--backend", "llm", "--backend-config", cfg]
        argv += {
            "normalize": ["--input", str(tmp_path / "never-read.txt"), "--output", str(out)],
            "normalize-tokens": ["--input", str(tmp_path / "never-read.jsonl"),
                                 "--output", str(out), "--manifest", str(tmp_path / "m.json")],
            "normalize-dataset": ["--input-dir", str(data), "--output-dir", str(out),
                                  "--file-format", "conllu"],
        }[command]
        with patch.object(sys, "argv", argv):
            with pytest.raises(SystemExit) as exc:
                cli.main()
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "contains credentials" in err and "Traceback" not in err
        assert secret not in err and "api.example.com" not in err
        assert not out.exists() and not (tmp_path / "m.json").exists()

    @pytest.mark.parametrize("command", ["normalize", "normalize-tokens", "normalize-dataset"])
    @pytest.mark.parametrize("endpoint", [None, "null", "''"], ids=["omitted", "null", "empty"])
    def test_local_without_an_endpoint_is_refused_before_any_input(
            self, tmp_path, capsys, command, endpoint):
        """L5: provider 'local' has no default endpoint; every LLM command says so first."""
        pytest.importorskip("yaml", reason="needs PyYAML: pip install 'mlnorm-kit[yaml]'")
        cfg = tmp_path / "llm.yaml"
        cfg.write_text("provider: local\nmodel: m\ncontext_window_tokens: 4096\n"
                       "max_output_tokens: 512\n"
                       + ("" if endpoint is None else f"endpoint: {endpoint}\n"),
                       encoding="utf-8")
        data = tmp_path / "in"
        data.mkdir()
        (data / "a.conllu").write_text("# text = u\n1\tu\t_\t_\t_\t_\t_\t_\t_\t_\n\n",
                                       encoding="utf-8")
        out = tmp_path / "out"
        argv = ["mlnorm", command, "--lang", "en", "--backend", "llm", "--backend-config", str(cfg)]
        argv += {
            "normalize": ["--input", str(tmp_path / "never-read.txt"), "--output", str(out)],
            "normalize-tokens": ["--input", str(tmp_path / "never-read.jsonl"),
                                 "--output", str(out), "--manifest", str(tmp_path / "m.json")],
            "normalize-dataset": ["--input-dir", str(data), "--output-dir", str(out),
                                  "--file-format", "conllu"],
        }[command]
        with patch.object(sys, "argv", argv):
            with pytest.raises(SystemExit) as exc:
                cli.main()
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "provider 'local' needs an explicit endpoint" in err and "Traceback" not in err
        assert not out.exists() and not (tmp_path / "m.json").exists()

    def test_normalize_command_exits_cleanly(self, tmp_path, capsys):
        src = tmp_path / "in.txt"
        src.write_text("สวัสดี\n", encoding="utf-8")
        argv = ["mlnorm", "normalize", "--lang", "th",
                "--input", str(src), "--backend", "mfr"]
        with patch.dict(sys.modules, {"pythainlp.tokenize": None}), \
                patch.object(sys, "argv", argv):
            with pytest.raises(SystemExit) as exc:
                cli.main()
        assert exc.value.code == 2
        assert "mlnorm-kit[thai]" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Argument parsing — evaluate
# ---------------------------------------------------------------------------

class TestEvaluateArgs:
    def test_required_gold_and_pred(self):
        args = _parse(["evaluate", "--gold", "gold.norm", "--pred", "pred.norm"])
        assert args.gold == "gold.norm"
        assert args.pred == "pred.norm"

    def test_mode_default_oracle(self):
        args = _parse(["evaluate", "--gold", "g.norm", "--pred", "p.norm"])
        assert args.mode == "oracle"

    def test_json_flag(self):
        assert _parse(["evaluate", "--gold", "g.norm", "--pred", "p.norm"]).json is False
        assert _parse(["evaluate", "--gold", "g.norm", "--pred", "p.norm", "--json"]).json is True


# ---------------------------------------------------------------------------
# Argument parsing — compare
# ---------------------------------------------------------------------------

class TestCompareArgs:
    def test_multiple_pred_paths(self):
        args = _parse([
            "compare", "--gold", "gold.norm",
            "--pred", "ufal:pred1.norm", "mfr:pred2.norm",
        ])
        assert len(args.pred) == 2
        assert "ufal:pred1.norm" in args.pred

    def test_json_flag(self):
        assert _parse(["compare", "--gold", "g.norm", "--pred", "p.norm"]).json is False
        assert _parse(["compare", "--gold", "g.norm", "--pred", "p.norm", "--json"]).json is True


# ---------------------------------------------------------------------------
# Argument parsing — normalize-tokens
# ---------------------------------------------------------------------------

class TestNormalizeTokensArgs:
    def test_required_args(self):
        args = _parse([
            "normalize-tokens", "--lang", "vi", "--backend", "ufal",
            "--input", "in.jsonl", "--output", "out.jsonl",
        ])
        assert args.lang == "vi"
        assert args.input == "in.jsonl"
        assert args.output == "out.jsonl"

    def test_split_sentences_flag(self):
        args = _parse([
            "normalize-tokens", "--lang", "vi", "--backend", "ufal",
            "--input", "in.jsonl", "--output", "out.jsonl",
            "--split-sentences",
        ])
        assert args.split_sentences is True

    def test_split_sentences_default_false(self):
        args = _parse([
            "normalize-tokens", "--lang", "vi", "--backend", "ufal",
            "--input", "in.jsonl", "--output", "out.jsonl",
        ])
        assert args.split_sentences is False

    def test_backend_option(self):
        args = _parse([
            "normalize-tokens", "--lang", "vi",
            "--input", "in.jsonl", "--output", "out.jsonl",
            "--backend", "llm",
        ])
        assert args.backend == "llm"

    def test_batch_size_option(self):
        args = _parse([
            "normalize-tokens", "--lang", "vi", "--backend", "ufal",
            "--input", "in.jsonl", "--output", "out.jsonl",
            "--batch-size", "16",
        ])
        assert args.batch_size == 16


# ---------------------------------------------------------------------------
# Argument parsing — normalize-dataset
# ---------------------------------------------------------------------------

class TestNormalizeDatasetArgs:
    def test_required_args(self):
        args = _parse([
            "normalize-dataset", "--lang", "en", "--backend", "ufal",
            "--input-dir", "data/raw", "--output-dir", "data/norm",
            "--file-format", "conllu",
        ])
        assert args.lang == "en"
        assert args.input_dir == "data/raw"
        assert args.output_dir == "data/norm"
        assert args.file_format == "conllu"

    def test_file_format_choices(self):
        for fmt in ("conllu", "csv", "vlsp-txt", "text"):
            args = _parse([
                "normalize-dataset", "--lang", "en", "--backend", "ufal",
                "--input-dir", "d", "--output-dir", "o",
                "--file-format", fmt,
            ])
            assert args.file_format == fmt

    def test_invalid_file_format_raises(self):
        with pytest.raises(SystemExit):
            _parse([
                "normalize-dataset", "--lang", "en", "--backend", "ufal",
                "--input-dir", "d", "--output-dir", "o",
                "--file-format", "xml",
            ])


# ---------------------------------------------------------------------------
# main() dispatch
# ---------------------------------------------------------------------------

class TestMainDispatch:
    def test_evaluate_dispatched(self):
        with patch.object(_cmd_evaluate, "_run_evaluate") as mock_run:
            cli.main(["evaluate", "--gold", "g.norm", "--pred", "p.norm"])
            mock_run.assert_called_once()

    def test_compare_dispatched(self):
        with patch.object(_cmd_evaluate, "_run_compare") as mock_run:
            cli.main([
                "compare", "--gold", "g.norm",
                "--pred", "ufal:p.norm",
            ])
            mock_run.assert_called_once()

    def test_normalize_tokens_dispatched(self):
        with patch.object(_cmd_tokens, "_run_normalize_tokens") as mock_run:
            cli.main([
                "normalize-tokens", "--lang", "vi", "--backend", "ufal",
                "--input", "in.jsonl", "--output", "out.jsonl",
            ])
            mock_run.assert_called_once()

    def test_mfr_build_dispatched(self):
        with patch.object(_cmd_mfr, "_run_mfr_build") as mock_run:
            cli.main(["mfr-build"])
            mock_run.assert_called_once()


# ---------------------------------------------------------------------------
# Shared normalizer config — NormalizerConfig
# ---------------------------------------------------------------------------

class TestNormalizerConfig:
    def test_all_fields_default_none(self):
        cfg = NormalizerConfig()
        for field in dataclasses.fields(cfg):
            assert getattr(cfg, field.name) is None

    def test_explicit_values(self):
        cfg = NormalizerConfig(lang="en", bias=0.5, batch_size=16)
        assert cfg.lang == "en"
        assert cfg.bias == 0.5
        assert cfg.batch_size == 16
        assert cfg.device is None  # unset


# ---------------------------------------------------------------------------
# Shared normalizer config — FeatureSet arg registration
# ---------------------------------------------------------------------------

class TestFeatureSetArgs:
    """Verify that FeatureSet controls which args are registered."""

    @staticmethod
    def _make_parser(feature_set: FeatureSet) -> argparse.ArgumentParser:
        p = argparse.ArgumentParser()
        add_normalizer_arguments(p, feature_set, required=False)
        return p

    def _has_flag(self, parser: argparse.ArgumentParser, flag: str) -> bool:
        for action in parser._actions:
            if flag in action.option_strings:
                return True
        return False

    def test_normalize_has_all_flags(self):
        p = self._make_parser(FeatureSet.NORMALIZE)
        for flag in ("--merge-repair", "--dict-validation", "--abstain-below",
                      "--abstain-margin"):
            assert self._has_flag(p, flag), f"missing {flag}"

    def test_manifest_not_in_shared_config(self):
        """--manifest is a command-specific flag, not part of FeatureSet."""
        p = self._make_parser(FeatureSet.NORMALIZE)
        assert not self._has_flag(p, "--manifest")

    def test_normalize_dataset_has_abstention(self):
        """Fix: normalize-dataset now gains --abstain-below/--abstain-margin."""
        p = self._make_parser(FeatureSet.NORMALIZE_DATASET)
        assert self._has_flag(p, "--abstain-below")
        assert self._has_flag(p, "--abstain-margin")

    def test_normalize_dataset_has_no_manifest(self):
        p = self._make_parser(FeatureSet.NORMALIZE_DATASET)
        assert not self._has_flag(p, "--manifest")

    def test_normalize_tokens_no_merge_repair(self):
        """normalize-tokens intentionally excludes --merge-repair."""
        p = self._make_parser(FeatureSet.NORMALIZE_TOKENS)
        assert not self._has_flag(p, "--merge-repair")

    def test_normalize_tokens_has_dict_validation(self):
        """Fix: normalize-tokens now gains --dict-validation."""
        p = self._make_parser(FeatureSet.NORMALIZE_TOKENS)
        assert self._has_flag(p, "--dict-validation")

    def test_normalize_tokens_has_abstention(self):
        """Fix: normalize-tokens now gains --abstain-below/--abstain-margin."""
        p = self._make_parser(FeatureSet.NORMALIZE_TOKENS)
        assert self._has_flag(p, "--abstain-below")
        assert self._has_flag(p, "--abstain-margin")

    def test_core_args_always_present(self):
        """Core args are in every feature set."""
        for fs in (FeatureSet.NORMALIZE, FeatureSet.NORMALIZE_DATASET,
                   FeatureSet.NORMALIZE_TOKENS):
            p = self._make_parser(fs)
            for flag in ("--lang", "--bias", "--casing", "--batch-size",
                         "--device", "--model-path", "--enhance",
                         "--backend", "--backend-config"):
                assert self._has_flag(p, flag), f"{fs}: missing {flag}"

    def test_argparse_defaults_are_none(self):
        """All normalizer args default to None to avoid overriding YAML."""
        p = self._make_parser(FeatureSet.NORMALIZE)
        args = p.parse_args([])
        assert args.batch_size is None
        assert args.backend is None
        assert args.bias is None
        assert args.lambda_freq is None
        assert args.oov_penalty is None


# ---------------------------------------------------------------------------
# Shared normalizer config — load + build
# ---------------------------------------------------------------------------

class TestLoadNormalizerConfig:
    def test_load_from_namespace(self):
        ns = argparse.Namespace(
            lang="vi", bias=0.8, casing="restore", batch_size=16,
            device="cuda", model_path=None, merge_repair=True,
            enhance=True, backend="ufal", backend_config=None,
            dict_validation=None, dict_path=None, freq_path=None,
            lambda_freq=None, oov_penalty=None,
            abstain_below=0.3, abstain_margin=None,
        )
        cfg = load_normalizer_config(ns)
        assert cfg.lang == "vi"
        assert cfg.bias == 0.8
        assert cfg.batch_size == 16
        assert cfg.merge_repair is True
        assert cfg.abstain_below == 0.3

    def test_missing_attrs_default_to_none(self):
        """Args not in the namespace (omitted by feature_set) → None."""
        ns = argparse.Namespace(lang="en")
        cfg = load_normalizer_config(ns)
        assert cfg.merge_repair is None
        assert cfg.dict_validation is None
        assert cfg.abstain_below is None


class TestBuildNormalizer:
    def test_build_passes_the_explicit_choices(self):
        """Minimal config: lang and backend are passed as given, the rest
        is left to Normalizer's own defaults."""
        cfg = NormalizerConfig(lang="en", backend="mfr")
        with patch("mlnorm.normalizer.Normalizer") as MockNz:
            build_normalizer(cfg)
            MockNz.assert_called_once()
            kwargs = MockNz.call_args[1]
            assert kwargs["lang"] == "en"
            assert kwargs["backend"] == "mfr"
            assert "batch_size" not in kwargs  # None → omitted

    @pytest.mark.parametrize("missing", ["lang", "backend"])
    def test_build_without_a_choice_is_rejected(self, missing):
        """No fallback to lang='auto' or backend='ufal' in the builder."""
        cfg = dataclasses.replace(NormalizerConfig(lang="en", backend="mfr"),
                                  **{missing: None})
        with patch("mlnorm.normalizer.Normalizer") as MockNz:
            with pytest.raises(ValueError, match=f"--{missing} is required"):
                build_normalizer(cfg)
            MockNz.assert_not_called()

    def test_build_passes_explicit_values(self):
        cfg = NormalizerConfig(
            lang="vi", bias=0.5, batch_size=16, backend="mfr",
            merge_repair=True, abstain_below=0.3,
        )
        with patch("mlnorm.normalizer.Normalizer") as MockNz:
            build_normalizer(cfg)
            kwargs = MockNz.call_args[1]
            assert kwargs["bias"] == 0.5
            assert kwargs["batch_size"] == 16
            assert kwargs["backend"] == "mfr"
            assert kwargs["merge_repair"] is True
            assert kwargs["abstain_below"] == 0.3

    def test_dict_validation_implies_enhance(self):
        cfg = NormalizerConfig(lang="en", backend="ufal", dict_validation=True)
        with patch("mlnorm.normalizer.Normalizer") as MockNz:
            build_normalizer(cfg)
            kwargs = MockNz.call_args[1]
            assert kwargs["enhance"] is True

    def test_dict_validation_injects_defaults(self):
        cfg = NormalizerConfig(lang="en", backend="ufal", dict_validation=True)
        with patch("mlnorm.normalizer.Normalizer") as MockNz:
            build_normalizer(cfg)
            kwargs = MockNz.call_args[1]
            bc = kwargs["backend_config"]
            assert bc["lambda_freq"] == 0.5
            assert bc["oov_penalty"] == -5.0

    def test_model_path_creates_model_map(self):
        cfg = NormalizerConfig(lang="en", backend="ufal", model_path="/tmp/model")
        with patch("mlnorm.normalizer.Normalizer") as MockNz:
            build_normalizer(cfg)
            kwargs = MockNz.call_args[1]
            assert kwargs["model_map"] == {"en": "/tmp/model"}


# ---------------------------------------------------------------------------
# Secret management — _load_secrets_env removed
# ---------------------------------------------------------------------------

class TestSecretManagementRemoval:
    def test_load_secrets_env_not_in_config_module(self):
        """_load_secrets_env has been removed from the config module."""
        from mlnorm.backends.llm import config as llm_config
        assert not hasattr(llm_config, "_load_secrets_env")

    def test_load_secrets_env_not_in_package_init(self):
        """_load_secrets_env is no longer exported from the llm package."""
        import mlnorm.backends.llm as llm_pkg
        assert "_load_secrets_env" not in llm_pkg.__all__
        assert not hasattr(llm_pkg, "_load_secrets_env")

    def test_backend_init_no_secrets_call(self):
        """LlmBackend.__init__ no longer calls _load_secrets_env."""
        import inspect
        from mlnorm.backends.llm.backend import LlmBackend
        source = inspect.getsource(LlmBackend.__init__)
        assert "_load_secrets_env" not in source


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

class TestConfigValidation:
    """Tests for validate_config() — fixes 1, 4, 6."""

    def test_batch_size_zero_rejected(self):
        cfg = NormalizerConfig(lang="en", backend="ufal", batch_size=0)
        with pytest.raises(ValueError, match="batch-size must be >= 1"):
            validate_config(cfg)

    def test_batch_size_negative_rejected(self):
        cfg = NormalizerConfig(lang="en", backend="ufal", batch_size=-1)
        with pytest.raises(ValueError, match="batch-size must be >= 1"):
            validate_config(cfg)

    def test_batch_size_positive_ok(self):
        cfg = NormalizerConfig(lang="en", backend="ufal", batch_size=16)
        validate_config(cfg)  # should not raise

    def test_model_path_with_lang_auto_rejected(self):
        cfg = NormalizerConfig(lang="auto", backend="ufal", model_path="/tmp/model")
        with pytest.raises(ValueError, match="--model-path requires an explicit --lang"):
            validate_config(cfg)

    def test_model_path_with_lang_none_rejected(self):
        # A missing language is rejected before the model-path rule applies.
        cfg = NormalizerConfig(lang=None, backend="ufal", model_path="/tmp/model")
        with pytest.raises(ValueError, match="--lang is required"):
            validate_config(cfg)

    @pytest.mark.parametrize("field", ["lang", "backend"])
    def test_blank_choice_rejected(self, field):
        cfg = dataclasses.replace(NormalizerConfig(lang="en", backend="mfr"),
                                  **{field: "   "})
        with pytest.raises(ValueError, match=f"--{field} is required"):
            validate_config(cfg)

    def test_unregistered_backend_rejected(self):
        cfg = NormalizerConfig(lang="en", backend="nope")
        with pytest.raises(ValueError, match="--backend 'nope' is not a registered"):
            validate_config(cfg)

    def test_model_path_with_explicit_lang_ok(self):
        cfg = NormalizerConfig(lang="en", backend="ufal", model_path="/tmp/model")
        validate_config(cfg)  # should not raise

    def test_dict_validation_with_mfr_backend_rejected(self):
        cfg = NormalizerConfig(lang="en", backend="mfr", dict_validation=True)
        with pytest.raises(ValueError, match="only supported by the ufal"):
            validate_config(cfg)

    def test_dict_validation_with_llm_backend_rejected(self):
        cfg = NormalizerConfig(lang="en", backend="llm", dict_validation=True)
        with pytest.raises(ValueError, match="only supported by the ufal"):
            validate_config(cfg)

    def test_dict_validation_with_ufal_backend_ok(self):
        cfg = NormalizerConfig(lang="en", backend="ufal", dict_validation=True)
        validate_config(cfg)  # should not raise

    def test_dict_validation_without_backend_rejected(self):
        """No backend is no longer read as ufal, even for a UFAL-only flag."""
        cfg = NormalizerConfig(lang="en", dict_validation=True)
        with pytest.raises(ValueError, match="--backend is required"):
            validate_config(cfg)

    def test_orphaned_dict_path_warns(self):
        cfg = NormalizerConfig(lang="en", backend="ufal", dict_path="/tmp/dict.jsonl")
        import logging
        with patch.object(logging.getLogger("mlnorm.cli.normalizer_config"),
                          "warning") as mock_warn:
            validate_config(cfg)
            mock_warn.assert_called_once()
            assert "--dict-path" in mock_warn.call_args[0][1]

    def test_orphaned_lambda_freq_warns(self):
        cfg = NormalizerConfig(lang="en", backend="ufal", lambda_freq=0.8)
        import logging
        with patch.object(logging.getLogger("mlnorm.cli.normalizer_config"),
                          "warning") as mock_warn:
            validate_config(cfg)
            mock_warn.assert_called_once()
            assert "--lambda-freq" in mock_warn.call_args[0][1]

    def test_no_warning_when_dict_validation_set(self):
        cfg = NormalizerConfig(lang="en", backend="ufal", dict_validation=True,
                               dict_path="/tmp/dict.jsonl", lambda_freq=0.8)
        import logging
        with patch.object(logging.getLogger("mlnorm.cli.normalizer_config"),
                          "warning") as mock_warn:
            validate_config(cfg)
            mock_warn.assert_not_called()


class TestYamlValidation:
    """Tests for YAML mapping validation — fix 3."""

    def test_yaml_list_rejected(self, tmp_path):
        yaml_file = tmp_path / "bad.yaml"
        yaml_file.write_text("- item1\n- item2\n")
        cfg = NormalizerConfig(
            lang="en", backend="ufal", backend_config_path=str(yaml_file),
        )
        with pytest.raises(ValueError, match="must contain a YAML mapping"):
            build_normalizer(cfg)

    def test_yaml_scalar_rejected(self, tmp_path):
        yaml_file = tmp_path / "bad.yaml"
        yaml_file.write_text("just a string\n")
        cfg = NormalizerConfig(
            lang="en", backend="ufal", backend_config_path=str(yaml_file),
        )
        with pytest.raises(ValueError, match="must contain a YAML mapping"):
            build_normalizer(cfg)

    def test_yaml_mapping_ok(self, tmp_path):
        yaml_file = tmp_path / "good.yaml"
        yaml_file.write_text("key: value\n")
        cfg = NormalizerConfig(lang="en", backend="ufal", backend_config_path=str(yaml_file))
        with patch("mlnorm.normalizer.Normalizer") as MockNz:
            build_normalizer(cfg)
            kwargs = MockNz.call_args[1]
            assert kwargs["backend_config"] == {"key": "value"}

    def test_yaml_empty_file_ok(self, tmp_path):
        """Empty YAML → None, which is fine (no backend_config passed)."""
        yaml_file = tmp_path / "empty.yaml"
        yaml_file.write_text("")
        cfg = NormalizerConfig(lang="en", backend="ufal", backend_config_path=str(yaml_file))
        with patch("mlnorm.normalizer.Normalizer") as MockNz:
            build_normalizer(cfg)
            kwargs = MockNz.call_args[1]
            assert "backend_config" not in kwargs


class TestManifestIsCommandSpecific:
    """Fix 7: --manifest belongs to the normalize command, not NormalizerConfig."""

    def test_manifest_not_in_normalizer_config(self):
        field_names = {f.name for f in dataclasses.fields(NormalizerConfig)}
        assert "manifest" not in field_names

    def test_normalize_command_has_manifest(self):
        """The normalize command itself registers --manifest."""
        p = argparse.ArgumentParser()
        _cmd_normalize._add_normalize_args(p, required=False)
        flags = set()
        for action in p._actions:
            flags.update(action.option_strings)
        assert "--manifest" in flags


# ---------------------------------------------------------------------------
# evaluate / compare refuse ungrounded gold
# ---------------------------------------------------------------------------

class TestGoldGuardCLI:
    """`mlnorm evaluate` and `mlnorm compare` must refuse masked ground truth.

    Before this guard, scoring an all-empty prediction against an all-empty
    gold file printed Accuracy 1.0000, ERR 1.0000 and F1 1.0000 — the best
    possible result for the worst possible system.
    """

    @staticmethod
    def _files(tmp_path):
        masked = tmp_path / "masked.norm"
        masked.write_text("Hallo\t\nWelt\t\n\nDas\t\n", encoding="utf-8")
        real = tmp_path / "real.norm"
        real.write_text("Hallo\thallo\nWelt\t\n\nDas\tdas\n", encoding="utf-8")
        deleting = tmp_path / "deleting.norm"
        deleting.write_text("Hallo\t\nWelt\t\n\nDas\t\n", encoding="utf-8")
        good = tmp_path / "good.norm"
        good.write_text("Hallo\thallo\nWelt\t\n\nDas\tdas\n", encoding="utf-8")
        return masked, real, deleting, good

    @pytest.mark.parametrize("mode", ["oracle", "string"])
    def test_evaluate_rejects_masked_gold(self, tmp_path, capsys, mode):
        masked, _, deleting, _ = self._files(tmp_path)
        argv = ["mlnorm", "evaluate", "--gold", str(masked),
                "--pred", str(deleting), "--mode", mode]
        with patch.object(sys, "argv", argv), pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "no usable gold label" in err
        # The number that would have been printed must not appear.
        assert "Accuracy" not in err

    def test_compare_rejects_masked_gold(self, tmp_path, capsys):
        masked, _, deleting, good = self._files(tmp_path)
        argv = ["mlnorm", "compare", "--gold", str(masked),
                "--pred", str(deleting), "--pred", str(good)]
        with patch.object(sys, "argv", argv), pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 2
        assert "no usable gold label" in capsys.readouterr().err

    def test_evaluate_scores_an_all_empty_prediction(self, tmp_path, capsys):
        """The deleting system must still be measurable against real gold."""
        _, real, deleting, _ = self._files(tmp_path)
        argv = ["mlnorm", "evaluate", "--gold", str(real),
                "--pred", str(deleting), "--mode", "oracle"]
        with patch.object(sys, "argv", argv):
            cli.main()
        out = capsys.readouterr().out
        assert "Accuracy" in out
        assert "Accuracy: 1.0000" not in out

    def test_evaluate_keeps_legitimate_empty_targets(self, tmp_path, capsys):
        _, real, _, good = self._files(tmp_path)
        argv = ["mlnorm", "evaluate", "--gold", str(real),
                "--pred", str(good), "--mode", "oracle", "--buckets"]
        with patch.object(sys, "argv", argv):
            cli.main()
        out = capsys.readouterr().out
        assert "Accuracy: 1.0000" in out      # good.norm == real.norm targets
        assert "Error Buckets" in out

    def test_missing_gold_file_is_a_usage_error(self, tmp_path, capsys):
        _, _, deleting, _ = self._files(tmp_path)
        argv = ["mlnorm", "evaluate", "--gold", str(tmp_path / "nope.norm"),
                "--pred", str(deleting)]
        with patch.object(sys, "argv", argv), pytest.raises(SystemExit) as exc:
            cli.main()
        assert exc.value.code == 2
        assert "not found" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Configuration and resource errors: short messages, before the input is read
# ---------------------------------------------------------------------------

def _run_cli(argv):
    try:
        cli.main(argv)
    except SystemExit as exc:
        return exc.code
    return 0


class TestCliConfigurationErrors:
    SECRET = "sk-THIS-MUST-NOT-BE-PRINTED"

    def test_missing_backend_config_file(self, tmp_path, capsys):
        code = _run_cli(["normalize", "--lang", "en", "--backend", "mfr",
                         "--backend-config", str(tmp_path / "none.yaml"),
                         "--input", str(tmp_path / "never-read.txt")])
        err = capsys.readouterr().err
        assert code == 2 and "--backend-config" in err and "cannot be read" in err
        assert "Traceback" not in err

    def test_invalid_yaml_is_reported_by_position_without_its_text(self, tmp_path, capsys):
        path = tmp_path / "llm.yaml"
        path.write_text(f"api_key: {self.SECRET}\nmodel: [unclosed\n", encoding="utf-8")
        code = _run_cli(["normalize", "--lang", "en", "--backend", "llm",
                         "--backend-config", str(path),
                         "--input", str(tmp_path / "never-read.txt")])
        err = capsys.readouterr().err
        assert code == 2 and "is not valid YAML at line" in err
        assert self.SECRET not in err and "Traceback" not in err

    def test_yaml_error_carries_no_chained_parser_exception(self, tmp_path):
        path = tmp_path / "llm.yaml"
        path.write_text(f"api_key: {self.SECRET}\nmodel: [unclosed\n", encoding="utf-8")
        cfg = NormalizerConfig(lang="en", backend="llm", backend_config_path=str(path))
        with pytest.raises(ValueError) as exc:
            build_normalizer(cfg)
        assert self.SECRET not in str(exc.value)
        assert exc.value.__cause__ is None and exc.value.__suppress_context__

    def test_unknown_language_is_refused_before_reading_tokenized_input(
            self, tmp_path, capsys):
        code = _run_cli(["normalize-tokens", "--lang", "xx", "--backend", "mfr",
                         "--input", str(tmp_path / "never-read.jsonl"),
                         "--output", str(tmp_path / "out.jsonl")])
        err = capsys.readouterr().err
        assert code == 2 and "Unsupported language 'xx'" in err
        assert not (tmp_path / "out.jsonl").exists()

    def test_language_the_backend_does_not_support_is_a_preflight_error(self):
        class EnglishOnly:
            name = "english-only"
            capabilities = type("Caps", (), {"languages": frozenset({"en"})})()

            def supports(self, lang):
                return lang in self.capabilities.languages

            def check_requirements(self):
                pass

        nz = nz_module.Normalizer(lang="vi", backend="mfr")
        nz._backend = EnglishOnly()
        with pytest.raises(ValueError, match="does not support language 'vi'"):
            nz.check_requirements(input_is_tokenized=True)
        nz.check_requirements(lang="en", input_is_tokenized=True)

    @pytest.mark.parametrize("command", ["normalize", "normalize-dataset"])
    def test_missing_dictionary_is_reported_when_first_needed(
            self, tmp_path, monkeypatch, capsys, command):
        monkeypatch.setenv("MLNORM_NETWORK_POLICY", "offline")
        monkeypatch.setenv("MLNORM_RESOURCES_DIR", str(tmp_path / "empty-resources"))
        if command == "normalize":
            (tmp_path / "in.txt").write_text("u ok\n", encoding="utf-8")
            io = ["--input", str(tmp_path / "in.txt")]
        else:
            (tmp_path / "in").mkdir()
            (tmp_path / "in" / "a.txt").write_text("u ok\n", encoding="utf-8")
            io = ["--input-dir", str(tmp_path / "in"), "--output-dir",
                  str(tmp_path / "out"), "--file-format", "text"]
        code = _run_cli([command, "--lang", "en", "--backend", "mfr", *io])
        err = capsys.readouterr().err
        assert code == 1 and "No MFR table or NormDict found for language 'en'" in err
        assert "Traceback" not in err

    def test_blank_input_needs_no_dictionary(self, tmp_path, monkeypatch, capsys):
        # Resources load when the backend first needs them: never, here.
        monkeypatch.setenv("MLNORM_NETWORK_POLICY", "offline")
        monkeypatch.setenv("MLNORM_RESOURCES_DIR", str(tmp_path / "empty-resources"))
        (tmp_path / "in.txt").write_text("\n\n", encoding="utf-8")
        out = tmp_path / "out.txt"
        code = _run_cli(["normalize", "--lang", "en", "--backend", "mfr",
                         "--input", str(tmp_path / "in.txt"), "--output", str(out)])
        assert code == 0 and out.read_text(encoding="utf-8") == "\n\n"

    def test_cascade_does_not_load_a_stage_it_does_not_reach(self, tmp_path, capsys):
        pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[ufal]'")
        import json as _json
        table_dir = tmp_path / "tbl"
        table_dir.mkdir()
        (table_dir / "mfr_en.json").write_text(_json.dumps({"u": ["you", 9, 10]}),
                                               encoding="utf-8")
        cfg = tmp_path / "cascade.json"
        cfg.write_text(_json.dumps({"stages": [
            {"name": "mfr", "min_confidence": 0.5, "table_dir": str(table_dir)},
            # Never reached for "u": its missing checkpoint must not matter.
            {"name": "ufal", "model_map": {"en": str(tmp_path / "missing-ckpt")}},
        ]}), encoding="utf-8")
        (tmp_path / "in.txt").write_text("u\n", encoding="utf-8")
        out = tmp_path / "out.txt"
        code = _run_cli(["normalize", "--lang", "en", "--backend", "cascade",
                         "--backend-config", str(cfg), "--input",
                         str(tmp_path / "in.txt"), "--output", str(out)])
        assert code == 0, capsys.readouterr().err
        assert out.read_text(encoding="utf-8") == "you\n"

    @pytest.mark.parametrize("command", ["normalize", "dict-build"])
    def test_yaml_error_never_quotes_the_file(self, tmp_path, capsys, command):
        # An undefined alias is named in the parser's own message.
        path = tmp_path / "cfg.yaml"
        path.write_text(f"model: *{self.SECRET.replace('-', '_')}\n", encoding="utf-8")
        if command == "normalize":
            argv = ["normalize", "--lang", "en", "--backend", "llm",
                    "--backend-config", str(path), "--input", str(tmp_path / "x.txt")]
        else:
            argv = ["dict-build", "--lang", "en", "--config", str(path)]
        code = _run_cli(argv)
        err = capsys.readouterr().err
        assert code == 2 and "is not valid YAML at line 1" in err
        assert self.SECRET.replace("-", "_") not in err and "Traceback" not in err

    @pytest.mark.parametrize("content, says", [
        ("[]\n", "must contain a YAML mapping (got list)"),
        ("", "must contain a YAML mapping (got NoneType)"),
        ("sources: [multilexnorm]\n", "'sources' must be a mapping"),
        ("sources:\n  multilexnorm: true\n", "'sources.multilexnorm' must be a mapping"),
    ], ids=["list-root", "empty", "sources-list", "source-not-mapping"])
    def test_dict_build_config_shape_is_checked_first(self, tmp_path, capsys,
                                                      content, says):
        path = tmp_path / "build.yaml"
        path.write_text(content, encoding="utf-8")
        code = _run_cli(["dict-build", "--lang", "en", "--config", str(path)])
        err = capsys.readouterr().err
        assert code == 2 and says in err and "Traceback" not in err

    @pytest.mark.parametrize("token_level", [True, False], ids=["token-level", "raw-text"])
    def test_tokenized_conllu_needs_no_segmenter(self, tmp_path, capsys, token_level):
        import json as _json
        table_dir = tmp_path / "tbl"
        table_dir.mkdir()
        (table_dir / "mfr_th.json").write_text(_json.dumps({"ครับ": ["ครับ", 1, 1]}),
                                               encoding="utf-8")
        cfg = tmp_path / "mfr.json"
        cfg.write_text(_json.dumps({"table_dir": str(table_dir)}), encoding="utf-8")
        data = tmp_path / "in"
        data.mkdir()
        (data / "a.conllu").write_text(
            "# text = สวัสดี ครับ\n1\tสวัสดี\t_\t_\t_\t_\t_\t_\t_\t_\n"
            "2\tครับ\t_\t_\t_\t_\t_\t_\t_\t_\n\n", encoding="utf-8")
        argv = ["normalize-dataset", "--lang", "th", "--backend", "mfr",
                "--backend-config", str(cfg), "--input-dir", str(data),
                "--output-dir", str(tmp_path / "out"), "--file-format", "conllu"]
        if token_level:
            argv.append("--token-level")
        with patch.dict(sys.modules, {"pythainlp": None, "pythainlp.tokenize": None}):
            code = _run_cli(argv)
        err = capsys.readouterr().err
        if token_level:      # pre-tokenized FORMs: no segmenter is ever run
            assert code == 0 and (tmp_path / "out" / "a.conllu").exists()
        else:                # raw text still needs it, and says which extra
            assert code == 2 and "mlnorm-kit[thai]" in err


def test_trace_help_points_at_the_package_not_a_checkout_script():
    import mlnorm.llm_trace as llm_trace
    parser = argparse.ArgumentParser()
    _cmd_tokens._add_normalize_tokens_args(parser)
    [action] = [a for a in parser._actions if "--llm-trace-dir" in a.option_strings]
    assert "scripts/" not in action.help
    assert "mlnorm.llm_trace.load_trace()" in action.help
    assert callable(llm_trace.load_trace)


class TestYamlDependencyForBackendConfig:
    """T11: the CLI reads LLM settings only from YAML, so the LLM extras carry
    PyYAML, and a missing PyYAML names the extra the user needs anyway."""

    @pytest.mark.parametrize("backend, names, not_names", [
        ("llm", "mlnorm-kit[llm]", "mlnorm-kit[yaml]"),
        ("mfr", "mlnorm-kit[yaml]", "mlnorm-kit[llm]"),
    ])
    def test_missing_pyyaml_names_the_extra_for_the_backend(
            self, tmp_path, capsys, backend, names, not_names):
        cfg = tmp_path / "backend.yaml"
        cfg.write_text("provider: openai\nmodel: m\n", encoding="utf-8")
        with patch.dict(sys.modules, {"yaml": None}):
            code = _run_cli(["normalize", "--lang", "en", "--backend", backend,
                             "--backend-config", str(cfg),
                             "--input", str(tmp_path / "never-read.txt")])
        err = capsys.readouterr().err
        assert code == 2 and "--backend-config requires pyyaml" in err.lower()
        assert names in err and not_names not in err and "Traceback" not in err
        assert "llm-huggingface" not in err      # an extra 0.1 does not support

    def test_dict_build_config_without_pyyaml_names_the_yaml_extra(
            self, tmp_path, capsys):
        cfg = tmp_path / "sources.yaml"
        cfg.write_text("sources: {}\n", encoding="utf-8")
        with patch.dict(sys.modules, {"yaml": None}):
            code = _run_cli(["dict-build", "--lang", "en", "--config", str(cfg),
                             "--output", str(tmp_path / "en.normdict.json")])
        err = capsys.readouterr().err
        assert code == 2 and "--config requires pyyaml" in err.lower()
        assert "mlnorm-kit[yaml]" in err and "Traceback" not in err
        assert not (tmp_path / "en.normdict.json").exists()

    def test_llm_extras_declare_pyyaml_with_the_yaml_extra_range(self):
        from pathlib import Path
        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        if not pyproject.is_file():
            pytest.skip("needs the source tree's pyproject.toml")
        try:
            import tomllib
        except ImportError:          # Python < 3.11
            tomllib = pytest.importorskip("tomli", reason="needs tomli on Python < 3.11")
        extras = tomllib.loads(pyproject.read_text(encoding="utf-8"))[
            "project"]["optional-dependencies"]

        def pyyaml(extra):
            return [r.replace(" ", "").lower() for r in extras[extra]
                    if r.replace(" ", "").lower().startswith("pyyaml")]

        assert len(pyyaml("yaml")) == 1
        for extra in ("llm", "llm-huggingface"):
            assert pyyaml(extra) == pyyaml("yaml"), extra



# ---------------------------------------------------------------------------
# evaluate --json: one machine-readable document, unrounded
# ---------------------------------------------------------------------------

def _write_norm(path, sentences):
    """A .norm file from sentences of (raw, norm) pairs."""
    path.write_text("".join("".join(f"{r}\t{n}\n" for r, n in sent) + "\n"
                            for sent in sentences), encoding="utf-8")
    return path


# Three tokens need normalization; the prediction gets one: ERR is exactly 1/3,
# which the text output rounds to 0.3333.
_GOLD = [[("u", "you"), ("r", "are"), ("gr8", "great"), ("ok", "ok")]]
_THIRD = [[("u", "you"), ("r", "r"), ("gr8", "gr8"), ("ok", "ok")]]


def _strict_json(text):
    """Parse one JSON document; NaN, Infinity or a second document is an error."""
    def no_constant(name):
        raise AssertionError(f"non-standard JSON constant {name}")
    assert text.endswith("\n") and text.count("\n") == 1, repr(text)
    return json.loads(text, parse_constant=no_constant)


class TestEvaluateJson:
    def _files(self, tmp_path, gold=_GOLD, pred=_THIRD):
        return (_write_norm(tmp_path / "gold.norm", gold),
                _write_norm(tmp_path / "pred.norm", pred))

    def test_oracle_report_is_one_document_with_the_unrounded_metrics(self, tmp_path, capsys):
        from mlnorm.evaluation import evaluate_oracle, load_norm_file
        gold, pred = self._files(tmp_path)
        cli.main(["evaluate", "--gold", str(gold), "--pred", str(pred),
                  "--backend", "ufal", "--json"])
        out = capsys.readouterr().out
        report = _strict_json(out)
        raw, gold_rows = load_norm_file(str(gold), load_outputs=True)
        _, pred_rows = load_norm_file(str(pred), load_outputs=True)
        expected = evaluate_oracle(raw, gold_rows, pred_rows).summary()
        assert report == {"mode": "oracle",
                          "results": [{"label": "ufal", "metrics": expected}]}
        assert report["results"][0]["metrics"]["ERR"] == 1 / 3
        assert "0.3333333333333333" in out

    def test_label_defaults_to_pred(self, tmp_path, capsys):
        gold, pred = self._files(tmp_path)
        cli.main(["evaluate", "--gold", str(gold), "--pred", str(pred), "--json"])
        assert _strict_json(capsys.readouterr().out)["results"][0]["label"] == "pred"

    def test_buckets_go_into_the_result_not_onto_stdout_as_a_table(self, tmp_path, capsys):
        gold, pred = self._files(tmp_path)
        cli.main(["evaluate", "--gold", str(gold), "--pred", str(pred),
                  "--json", "--buckets"])
        out = capsys.readouterr().out
        assert "Error Buckets" not in out
        assert _strict_json(out)["results"][0]["buckets"] == {
            "correct_copy": 1, "correct_normalization": 1, "over_normalization": 0,
            "missed_normalization": 2, "wrong_normalization": 0}

    def test_output_and_manifest_are_still_written(self, tmp_path, capsys):
        gold, pred = self._files(tmp_path)
        aligned, manifest = tmp_path / "out" / "aligned.txt", tmp_path / "m.json"
        cli.main(["evaluate", "--gold", str(gold), "--pred", str(pred), "--json",
                  "--output", str(aligned), "--manifest", str(manifest)])
        captured = capsys.readouterr()
        assert _strict_json(captured.out)["results"][0]["metrics"]["ERR"] == 1 / 3
        lines = aligned.read_text(encoding="utf-8").splitlines()
        assert [l.split(":")[0] for l in lines[:3]] == ["INPT", "GOLD", "PRED"]
        assert json.loads(manifest.read_text(encoding="utf-8"))["backend_config"]["mode"] == "oracle"
        assert "Run manifest saved to" in captured.err

    def test_string_mode_keeps_its_own_metrics(self, tmp_path, capsys):
        from mlnorm.evaluation import compute_string_metrics
        gold, pred = self._files(
            tmp_path, gold=[[("u", "you")], [("r", "are")], [("gr8", "great")]],
            pred=[[("u", "you")], [("r", "r")], [("gr8", "gr8")]])
        cli.main(["evaluate", "--gold", str(gold), "--pred", str(pred),
                  "--mode", "string", "--json", "--buckets"])
        report = _strict_json(capsys.readouterr().out)
        expected = compute_string_metrics(["you", "are", "great"], ["you", "r", "gr8"]).summary()
        assert report == {"mode": "string",
                          "results": [{"label": "pred", "metrics": expected}]}
        assert report["results"][0]["metrics"]["ExactMatch"] == 1 / 3

    def test_an_undefined_err_is_null(self, tmp_path, capsys):
        same = [[("ok", "ok"), ("fine", "fine")]]
        gold, pred = self._files(tmp_path, gold=same, pred=same)
        cli.main(["evaluate", "--gold", str(gold), "--pred", str(pred), "--json"])
        out = capsys.readouterr().out
        assert '"ERR": null' in out
        assert _strict_json(out)["results"][0]["metrics"]["ERR"] is None

    def test_text_output_is_unchanged_without_json(self, tmp_path, capsys):
        from mlnorm.evaluation import evaluate_oracle, format_metrics, load_norm_file
        gold, pred = self._files(tmp_path)
        cli.main(["evaluate", "--gold", str(gold), "--pred", str(pred), "--backend", "ufal"])
        raw, gold_rows = load_norm_file(str(gold), load_outputs=True)
        _, pred_rows = load_norm_file(str(pred), load_outputs=True)
        expected = format_metrics(evaluate_oracle(raw, gold_rows, pred_rows),
                                  title="Oracle-Mode Token Metrics (ufal)")
        out = capsys.readouterr().out
        assert out == expected + "\n" and "ERR: 0.3333" in out

    def test_bad_input_prints_no_report(self, tmp_path, capsys):
        from mlnorm.evaluation import ShapeMismatchError
        gold = _write_norm(tmp_path / "gold.norm", _GOLD)
        other = _write_norm(tmp_path / "other.norm", [[("x", "x")]])
        with pytest.raises(ShapeMismatchError):
            cli.main(["evaluate", "--gold", str(gold), "--pred", str(other), "--json"])
        assert capsys.readouterr().out == ""
        masked = tmp_path / "masked.norm"
        masked.write_text("u\t\nr\t\n\n", encoding="utf-8")
        with pytest.raises(SystemExit) as exc:
            cli.main(["evaluate", "--gold", str(masked), "--pred", str(other), "--json"])
        assert exc.value.code == 2 and capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# evaluate: a file it writes must not be another file of the same run
# ---------------------------------------------------------------------------

def _snapshot(root):
    """Every entry under *root* with its content (None for a dangling link)."""
    return {p.relative_to(root).as_posix(): (p.read_bytes() if p.exists() else None)
            for p in sorted(root.rglob("*"))}


class TestEvaluateOutputCollision:
    @pytest.fixture
    def files(self, tmp_path):
        return {"gold": _write_norm(tmp_path / "gold.norm", _GOLD),
                "pred": _write_norm(tmp_path / "pred.norm", _THIRD),
                "same": tmp_path / "same.out"}

    def _argv(self, files, written, mode, as_json):
        paths = {"--output": None, "--manifest": None}
        a, b = written
        target = files["same"] if b in paths else files[b.lstrip("-")]
        if b in paths and not target.exists():
            target.write_text("SENTINEL\n", encoding="utf-8")
        paths[a] = target
        if b in paths:
            paths[b] = target
        argv = ["evaluate", "--gold", str(files["gold"]), "--pred", str(files["pred"]),
                "--mode", mode]
        for option, path in paths.items():
            if path is not None:
                argv += [option, str(path)]
        return argv + (["--json"] if as_json else [])

    @pytest.mark.parametrize("as_json", [True, False], ids=["json", "text"])
    @pytest.mark.parametrize("written", [("--output", "--manifest"), ("--output", "--gold"),
                                         ("--output", "--pred"), ("--manifest", "--gold"),
                                         ("--manifest", "--pred")],
                             ids=lambda w: f"{w[0][2:]}-{w[1][2:]}")
    def test_an_overlap_is_refused_and_every_file_is_kept(
            self, files, tmp_path, capsys, written, as_json):
        argv = self._argv(files, written, "oracle", as_json)
        before = _snapshot(tmp_path)
        with pytest.raises(SystemExit) as exc:
            cli.main(argv)
        captured = capsys.readouterr()
        assert exc.value.code == 2
        assert f"{written[0]} and {written[1]} name the same file" in captured.err
        assert captured.out == ""
        assert _snapshot(tmp_path) == before

    def test_a_hard_link_to_the_prediction_is_the_prediction(self, files, tmp_path, capsys):
        link = tmp_path / "aligned.txt"
        link.hardlink_to(files["pred"])
        before = _snapshot(tmp_path)
        with pytest.raises(SystemExit) as exc:
            cli.main(["evaluate", "--gold", str(files["gold"]), "--pred", str(files["pred"]),
                      "--output", str(link), "--json"])
        assert exc.value.code == 2
        assert "--output and --pred name the same file" in capsys.readouterr().err
        assert _snapshot(tmp_path) == before

    def test_string_mode_writes_no_aligned_file_so_output_is_not_checked(
            self, files, tmp_path, capsys):
        """--output is not written in string mode; --manifest is, and is checked."""
        gold_before = files["gold"].read_bytes()
        cli.main(["evaluate", "--gold", str(files["gold"]), "--pred", str(files["pred"]),
                  "--mode", "string", "--output", str(files["gold"]), "--json"])
        assert _strict_json(capsys.readouterr().out)["mode"] == "string"
        assert files["gold"].read_bytes() == gold_before
        with pytest.raises(SystemExit) as exc:
            cli.main(["evaluate", "--gold", str(files["gold"]), "--pred", str(files["pred"]),
                      "--mode", "string", "--manifest", str(files["gold"]), "--json"])
        assert exc.value.code == 2 and files["gold"].read_bytes() == gold_before
        assert "--manifest and --gold name the same file" in capsys.readouterr().err


class TestHelpStatesSupportLevel:
    """Help says what 0.1 supports: an experimental choice is marked
    "Experimental", an unsupported one "Not supported in 0.1". Checked per
    option rather than as a snapshot of the whole help text."""

    @staticmethod
    def _help(parser: argparse.ArgumentParser, flag: str) -> str:
        [action] = [a for a in parser._actions if flag in a.option_strings]
        return action.help

    @pytest.fixture
    def shared(self) -> argparse.ArgumentParser:
        p = argparse.ArgumentParser()
        add_normalizer_arguments(p, FeatureSet.NORMALIZE, required=False)
        return p

    @pytest.mark.parametrize("flag, label", [
        ("--lang", "Experimental: auto"),
        ("--backend", "Experimental: cascade"),
        ("--casing", "Experimental: restore"),
        ("--enhance", "Experimental:"),
        ("--merge-repair", "Experimental:"),
    ])
    def test_experimental_choices_are_marked(self, shared, flag, label):
        assert label in self._help(shared, flag)

    def test_backend_help_lists_cascade_only_as_experimental(self, shared):
        supported, experimental = self._help(shared, "--backend").split("Experimental:")
        assert all(name in supported for name in ("mfr", "ufal", "llm"))
        assert "cascade" not in supported and "cascade" in experimental

    @pytest.mark.parametrize("flag", [
        "--dict-validation", "--dict-path", "--freq-path", "--lambda-freq",
        "--oov-penalty",
    ])
    def test_dict_validation_options_are_not_supported(self, shared, flag):
        text = self._help(shared, flag)
        assert text.startswith("Not supported in 0.1")
        # Nothing suggests the files are found (or fetched) automatically.
        assert "auto-detect" not in text

    def test_backend_config_help_does_not_offer_the_unsupported_extra(self, shared):
        assert "llm-huggingface" not in self._help(shared, "--backend-config")

    def test_document_is_not_supported(self):
        p = argparse.ArgumentParser()
        _cmd_normalize._add_normalize_args(p, required=False)
        assert self._help(p, "--document").startswith("Not supported in 0.1")

    def test_vlsp_txt_is_experimental(self):
        p = argparse.ArgumentParser()
        _cmd_dataset._add_normalize_dataset_args(p)
        assert "Experimental: vlsp-txt" in self._help(p, "--file-format")

    def test_llm_huggingface_download_says_it_is_not_supported(self, monkeypatch, capsys):
        # Past the network-policy gate, so the backend branch is reached; it
        # downloads nothing either way.
        monkeypatch.setenv("MLNORM_NETWORK_POLICY", "auto")
        assert _run_cli(["download", "--backend", "llm-huggingface"]) == 1
        err = capsys.readouterr().err
        assert "not supported" in err and "Nothing was downloaded" in err
        assert "transformers-cli" not in err

    def test_usage_examples_in_the_cli_docstring_parse(self):
        import importlib
        import shlex
        doc = importlib.import_module("mlnorm.cli.main").__doc__
        examples = [line.strip() for line in doc.splitlines()
                    if line.strip().startswith("mlnorm ")]
        assert examples
        for line in examples:
            _parse(shlex.split(line)[1:])     # argparse exits on a bad example
