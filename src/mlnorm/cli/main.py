"""
Command-line interface for mlnorm.

Usage:
    mlnorm normalize --lang en --backend mfr --backend-config mfr.yaml --input posts.txt --output norm.txt
    mlnorm normalize --lang de --backend ufal --input posts.txt --format jsonl --alignment
    mlnorm normalize-tokens --lang en --backend mfr --backend-config mfr.yaml --input in.tokens.jsonl --output out.tokens.jsonl
    mlnorm evaluate --gold gold.norm --pred pred.norm
    mlnorm compare --gold gold.norm --pred ufal:pred_ufal.norm mfr:pred_mfr.norm
    mlnorm normalize-dataset --lang vi --backend mfr --backend-config mfr.yaml --input-dir data/raw --output-dir data/norm --file-format conllu
"""

from __future__ import annotations

import argparse
import logging
from typing import Optional

import mlnorm.cli.commands.normalize as _cmd_normalize
import mlnorm.cli.commands.evaluate as _cmd_evaluate
import mlnorm.cli.commands.normalize_dataset as _cmd_dataset
import mlnorm.cli.commands.mfr_build as _cmd_mfr
import mlnorm.cli.commands.dict_build as _cmd_dict
import mlnorm.cli.commands.dict_verify as _cmd_dict_verify
import mlnorm.cli.commands.normalize_tokens as _cmd_tokens
import mlnorm.cli.commands.download as _cmd_download
import mlnorm.cli.commands.resources as _cmd_resources

# Command registry: maps subcommand name → (module, setup_fn, run_fn).
# Dispatch and test patching both go through the module attribute, so
# ``patch.object(_cmd_evaluate, "_run_evaluate")`` intercepts calls.
_COMMANDS: dict[str, tuple] = {
    "normalize":         (_cmd_normalize, "_add_normalize_args", "_run_normalize"),
    "evaluate":          (_cmd_evaluate,  "_add_evaluate_args",  "_run_evaluate"),
    "compare":           (_cmd_evaluate,  "_add_compare_args",   "_run_compare"),
    "normalize-dataset": (_cmd_dataset,   "_add_normalize_dataset_args", "_run_normalize_dataset"),
    "mfr-build":         (_cmd_mfr,       "_add_mfr_build_args",   "_run_mfr_build"),
    "dict-build":        (_cmd_dict,      "_add_dict_build_args",  "_run_dict_build"),
    "dict-verify":       (_cmd_dict_verify, "_add_dict_verify_args", "_run_dict_verify"),
    "normalize-tokens":  (_cmd_tokens,    "_add_normalize_tokens_args", "_run_normalize_tokens"),
    "download":          (_cmd_download,  "_add_download_args",    "_run_download"),
    "resources":         (_cmd_resources, "_add_resources_args",   "_run_resources"),
}


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="mlnorm",
        description="Multilingual Lexical Normalization Toolkit",
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Register all subcommands
    for cmd_name, (mod, setup_attr, _) in _COMMANDS.items():
        if cmd_name == "normalize":
            continue  # added separately as both subcommand and default
        sub = subparsers.add_parser(cmd_name, help=mod.__doc__ or "")
        getattr(mod, setup_attr)(sub)

    # normalize is both a subcommand and the default (no subcommand)
    norm_mod, norm_setup, _ = _COMMANDS["normalize"]
    norm_parser = subparsers.add_parser("normalize", help="Normalize text")
    getattr(norm_mod, norm_setup)(norm_parser)
    getattr(norm_mod, norm_setup)(parser, required=False)

    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # Dispatch: look up the command's module and call its run function.
    cmd_name = args.command or "normalize"
    mod, _, run_attr = _COMMANDS[cmd_name]
    getattr(mod, run_attr)(args)
