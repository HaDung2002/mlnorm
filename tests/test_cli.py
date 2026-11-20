"""
Tests for mlnorm.cli — argument parsing and subcommand dispatch.

We test argument parsing directly (no filesystem I/O) and use mocks
for the heavy normalizer and backend objects.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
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
        args = _parse(["normalize", "--lang", "en", "--input", "in.txt"])
        assert args.lang == "en"
        assert args.input == "in.txt"

    def test_output_defaults_to_none(self):
        args = _parse(["normalize", "--lang", "en", "--input", "in.txt"])
        assert args.output is None

    def test_format_default_text(self):
        args = _parse(["normalize", "--lang", "en", "--input", "in.txt"])
        assert args.format == "text"

    def test_format_jsonl(self):
        args = _parse(["normalize", "--lang", "vi", "--input", "in.txt",
                       "--format", "jsonl"])
        assert args.format == "jsonl"

    def test_alignment_flag(self):
        args = _parse(["normalize", "--lang", "en", "--input", "in.txt",
                       "--alignment"])
        assert args.alignment is True

    def test_bias_parsed_as_float(self):
        args = _parse(["normalize", "--lang", "en", "--input", "in.txt",
                       "--bias", "0.8"])
        assert args.bias == pytest.approx(0.8)

    def test_batch_size_default_none(self):
        """batch_size defaults to None (Normalizer applies its own default)."""
        args = _parse(["normalize", "--lang", "en", "--input", "in.txt"])
        assert args.batch_size is None

    def test_backend_default_none(self):
        """backend defaults to None (Normalizer applies its own default)."""
        args = _parse(["normalize", "--lang", "en", "--input", "in.txt"])
        assert args.backend is None

    def test_backend_llm(self):
        args = _parse(["normalize", "--lang", "en", "--input", "in.txt",
                       "--backend", "llm"])
        assert args.backend == "llm"

    def test_batch_lines_default(self):
        args = _parse(["normalize", "--lang", "en", "--input", "in.txt"])
        assert args.batch_lines == 64

    def test_batch_lines_override(self):
        args = _parse(["normalize", "--lang", "en", "--input", "in.txt",
                       "--batch-lines", "8"])
        assert args.batch_lines == 8

    def test_document_flag(self):
        args = _parse(["normalize", "--lang", "en", "--input", "in.txt",
                       "--document"])
        assert args.document is True

    def test_document_defaults_false(self):
        args = _parse(["normalize", "--lang", "en", "--input", "in.txt"])
        assert args.document is False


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


class TestCommandPreflight:
    """Every command that builds a Normalizer preflights its dependencies."""

    def _args(self, lang):
        return _parse(["normalize", "--lang", lang, "--input", "in.txt"])

    def test_missing_tokenizer_reported_by_build(self):
        config = load_normalizer_config(self._args("th"))
        config = dataclasses.replace(config, backend="mfr")
        with patch.dict(sys.modules, {"pythainlp.tokenize": None}):
            with pytest.raises(ImportError, match=r"mlnorm\[thai\]"):
                build_normalizer(config)

    def test_preflight_can_be_skipped(self):
        config = load_normalizer_config(self._args("th"))
        config = dataclasses.replace(config, backend="mfr")
        with patch.dict(sys.modules, {"pythainlp.tokenize": None}):
            nz = build_normalizer(config, preflight=False)
        assert nz is not None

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
        assert "mlnorm[thai]" in capsys.readouterr().err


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


# ---------------------------------------------------------------------------
# Argument parsing — normalize-tokens
# ---------------------------------------------------------------------------

class TestNormalizeTokensArgs:
    def test_required_args(self):
        args = _parse([
            "normalize-tokens", "--lang", "vi",
            "--input", "in.jsonl", "--output", "out.jsonl",
        ])
        assert args.lang == "vi"
        assert args.input == "in.jsonl"
        assert args.output == "out.jsonl"

    def test_split_sentences_flag(self):
        args = _parse([
            "normalize-tokens", "--lang", "vi",
            "--input", "in.jsonl", "--output", "out.jsonl",
            "--split-sentences",
        ])
        assert args.split_sentences is True

    def test_split_sentences_default_false(self):
        args = _parse([
            "normalize-tokens", "--lang", "vi",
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
            "normalize-tokens", "--lang", "vi",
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
            "normalize-dataset", "--lang", "en",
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
                "normalize-dataset", "--lang", "en",
                "--input-dir", "d", "--output-dir", "o",
                "--file-format", fmt,
            ])
            assert args.file_format == fmt

    def test_invalid_file_format_raises(self):
        with pytest.raises(SystemExit):
            _parse([
                "normalize-dataset", "--lang", "en",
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
                "normalize-tokens", "--lang", "vi",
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
        add_normalizer_arguments(p, feature_set, required_lang=False)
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
    def test_build_with_defaults(self):
        """build_normalizer with minimal config produces a Normalizer."""
        cfg = NormalizerConfig(lang="en")
        with patch("mlnorm.normalizer.Normalizer") as MockNz:
            build_normalizer(cfg)
            MockNz.assert_called_once()
            kwargs = MockNz.call_args[1]
            assert kwargs["lang"] == "en"
            assert "batch_size" not in kwargs  # None → omitted
            assert "backend" not in kwargs     # None → omitted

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
        cfg = NormalizerConfig(lang="en", dict_validation=True)
        with patch("mlnorm.normalizer.Normalizer") as MockNz:
            build_normalizer(cfg)
            kwargs = MockNz.call_args[1]
            assert kwargs["enhance"] is True

    def test_dict_validation_injects_defaults(self):
        cfg = NormalizerConfig(lang="en", dict_validation=True)
        with patch("mlnorm.normalizer.Normalizer") as MockNz:
            build_normalizer(cfg)
            kwargs = MockNz.call_args[1]
            bc = kwargs["backend_config"]
            assert bc["lambda_freq"] == 0.5
            assert bc["oov_penalty"] == -5.0

    def test_model_path_creates_model_map(self):
        cfg = NormalizerConfig(lang="en", model_path="/tmp/model")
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
        cfg = NormalizerConfig(lang="en", batch_size=0)
        with pytest.raises(ValueError, match="batch-size must be >= 1"):
            validate_config(cfg)

    def test_batch_size_negative_rejected(self):
        cfg = NormalizerConfig(lang="en", batch_size=-1)
        with pytest.raises(ValueError, match="batch-size must be >= 1"):
            validate_config(cfg)

    def test_batch_size_positive_ok(self):
        cfg = NormalizerConfig(lang="en", batch_size=16)
        validate_config(cfg)  # should not raise

    def test_model_path_with_lang_auto_rejected(self):
        cfg = NormalizerConfig(lang="auto", model_path="/tmp/model")
        with pytest.raises(ValueError, match="--model-path requires an explicit --lang"):
            validate_config(cfg)

    def test_model_path_with_lang_none_rejected(self):
        cfg = NormalizerConfig(lang=None, model_path="/tmp/model")
        with pytest.raises(ValueError, match="--model-path requires an explicit --lang"):
            validate_config(cfg)

    def test_model_path_with_explicit_lang_ok(self):
        cfg = NormalizerConfig(lang="en", model_path="/tmp/model")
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

    def test_dict_validation_with_default_backend_ok(self):
        """Default backend (None → ufal) allows dict_validation."""
        cfg = NormalizerConfig(lang="en", dict_validation=True)
        validate_config(cfg)  # should not raise

    def test_orphaned_dict_path_warns(self):
        cfg = NormalizerConfig(lang="en", dict_path="/tmp/dict.jsonl")
        import logging
        with patch.object(logging.getLogger("mlnorm.cli.normalizer_config"),
                          "warning") as mock_warn:
            validate_config(cfg)
            mock_warn.assert_called_once()
            assert "--dict-path" in mock_warn.call_args[0][1]

    def test_orphaned_lambda_freq_warns(self):
        cfg = NormalizerConfig(lang="en", lambda_freq=0.8)
        import logging
        with patch.object(logging.getLogger("mlnorm.cli.normalizer_config"),
                          "warning") as mock_warn:
            validate_config(cfg)
            mock_warn.assert_called_once()
            assert "--lambda-freq" in mock_warn.call_args[0][1]

    def test_no_warning_when_dict_validation_set(self):
        cfg = NormalizerConfig(lang="en", dict_validation=True,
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
            lang="en", backend_config_path=str(yaml_file),
        )
        with pytest.raises(ValueError, match="must contain a YAML mapping"):
            build_normalizer(cfg)

    def test_yaml_scalar_rejected(self, tmp_path):
        yaml_file = tmp_path / "bad.yaml"
        yaml_file.write_text("just a string\n")
        cfg = NormalizerConfig(
            lang="en", backend_config_path=str(yaml_file),
        )
        with pytest.raises(ValueError, match="must contain a YAML mapping"):
            build_normalizer(cfg)

    def test_yaml_mapping_ok(self, tmp_path):
        yaml_file = tmp_path / "good.yaml"
        yaml_file.write_text("key: value\n")
        cfg = NormalizerConfig(lang="en", backend_config_path=str(yaml_file))
        with patch("mlnorm.normalizer.Normalizer") as MockNz:
            build_normalizer(cfg)
            kwargs = MockNz.call_args[1]
            assert kwargs["backend_config"] == {"key": "value"}

    def test_yaml_empty_file_ok(self, tmp_path):
        """Empty YAML → None, which is fine (no backend_config passed)."""
        yaml_file = tmp_path / "empty.yaml"
        yaml_file.write_text("")
        cfg = NormalizerConfig(lang="en", backend_config_path=str(yaml_file))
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
