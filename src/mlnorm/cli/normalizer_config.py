"""Shared normalizer configuration schema and factory (issue #12).

Eliminates argument-declaration and Normalizer-construction duplication
across the ``normalize``, ``normalize-dataset``, and ``normalize-tokens``
CLI commands.

Three public APIs:

    add_normalizer_arguments(parser, feature_set)
        Register shared argparse arguments for a given feature set.

    load_normalizer_config(args) -> NormalizerConfig
        Convert an argparse.Namespace into a typed config dataclass.

    build_normalizer(config) -> Normalizer
        Construct a Normalizer from the config (handles YAML loading,
        model_map, dict-validation injection, enhance auto-enable).
"""

from __future__ import annotations

import math

import argparse
import enum
import dataclasses
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# Backends that support the dict_validation family of options.
_DICT_VALIDATION_BACKENDS = frozenset({"ufal"})


# ---------------------------------------------------------------------------
# Feature sets
# ---------------------------------------------------------------------------

class FeatureSet(enum.Flag):
    """Controls which normalizer arguments are exposed per CLI command."""

    CORE = enum.auto()
    MERGE_REPAIR = enum.auto()
    DICT_VALIDATION = enum.auto()
    ABSTENTION = enum.auto()

    # Pre-defined sets for each command
    NORMALIZE = CORE | MERGE_REPAIR | DICT_VALIDATION | ABSTENTION
    NORMALIZE_DATASET = CORE | MERGE_REPAIR | DICT_VALIDATION | ABSTENTION
    NORMALIZE_TOKENS = CORE | DICT_VALIDATION | ABSTENTION


# ---------------------------------------------------------------------------
# Config dataclass
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class NormalizerConfig:
    """Typed normalizer configuration.

    All fields default to ``None`` so that "unset" is distinguishable
    from "user-specified", preventing CLI defaults from silently
    overriding YAML config values.
    """

    lang: Optional[str] = None
    bias: Optional[float] = None
    casing: Optional[str] = None
    batch_size: Optional[int] = None
    device: Optional[str] = None
    model_path: Optional[str] = None
    merge_repair: Optional[bool] = None
    enhance: Optional[bool] = None
    backend: Optional[str] = None
    backend_config_path: Optional[str] = None
    # Dictionary validation
    dict_validation: Optional[bool] = None
    dict_path: Optional[str] = None
    freq_path: Optional[str] = None
    lambda_freq: Optional[float] = None
    oov_penalty: Optional[float] = None
    # Abstention
    abstain_below: Optional[float] = None
    abstain_margin: Optional[float] = None


# ---------------------------------------------------------------------------
# Argument registration
# ---------------------------------------------------------------------------

def _registered_backends() -> list[str]:
    """Every registered name, plugins included: for error messages only."""
    from mlnorm.backend import list_backends
    return list_backends()


def _is_backend(name: str) -> bool:
    """Built-in names first, plugins only on a miss (as make_backend)."""
    from mlnorm.backend import has_backend
    return has_backend(name)


def _is_blank(value) -> bool:
    return not isinstance(value, str) or not value.strip()


def _lang_code(value: str) -> str:
    """argparse ``type`` for ``--lang``: a non-blank language code."""
    if _is_blank(value):
        raise argparse.ArgumentTypeError(
            "needs a language code (e.g. en) or auto, not an empty value"
        )
    return value


def _backend_name(value: str) -> str:
    """argparse ``type`` for ``--backend``: a registered backend name."""
    if not _is_backend(value):
        raise argparse.ArgumentTypeError(
            f"unknown backend {value!r}; choose one of: "
            f"{', '.join(_registered_backends())}"
        )
    return value


def add_normalizer_arguments(
    parser: argparse.ArgumentParser,
    feature_set: FeatureSet = FeatureSet.NORMALIZE,
    *,
    required: bool = True,
) -> None:
    """Register normalizer arguments on *parser* according to *feature_set*.

    ``--lang`` and ``--backend`` are required unless *required* is false
    (the root parser's shorthand, whose handler checks them itself).
    All other defaults are ``None`` so that ``load_normalizer_config`` can
    distinguish "not provided" from "explicitly set".
    """
    # -- Core arguments (always present) --
    # Help states the support level of each choice in this release:
    # "Experimental" (available, not settled) or "Not supported in 0.1"
    # (kept in the code, outside the supported scope).
    parser.add_argument("--lang", type=_lang_code, required=required,
                        help="Language code, e.g. en or vi (required). "
                             "Experimental: auto detects the language "
                             "(needs the auto extra)")
    parser.add_argument("--bias", type=float, default=None,
                        help="Conservativeness bias")
    parser.add_argument("--casing", type=str,
                        choices=["faithful", "restore"], default=None,
                        help="Output casing: faithful (no extra casing "
                             "restoration). Experimental: restore")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Batch size for model inference (default: 32)")
    parser.add_argument("--device", type=str, default=None,
                        help="Torch device (cpu, cuda)")
    parser.add_argument("--model-path", type=str, default=None,
                        help="UFAL checkpoint for --lang: a Hugging Face "
                             "repo id or a local directory, used instead of "
                             "the profile's checkpoint (e.g. "
                             "hadung1802/ufal-vi)")
    parser.add_argument("--enhance", action="store_true", default=None,
                        help="Experimental: apply rule-based cleanup after "
                             "postprocessing")
    parser.add_argument("--backend", type=_backend_name, required=required,
                        default=None,
                        help="Normalization backend: mfr, ufal or llm "
                             "(required). Experimental: cascade")
    parser.add_argument("--backend-config", type=str, default=None,
                        help="Path to backend config YAML file (needs PyYAML: "
                             "the llm extra installs it, for other backends "
                             "the yaml extra)")

    # -- Merge repair --
    if FeatureSet.MERGE_REPAIR in feature_set:
        parser.add_argument("--merge-repair", action="store_true",
                            default=None,
                            help="Experimental: enable the merge-repair "
                                 "heuristic")

    # -- Dictionary validation --
    if FeatureSet.DICT_VALIDATION in feature_set:
        parser.add_argument("--dict-validation", action="store_true",
                            default=None,
                            help="Not supported in 0.1: dictionary "
                                 "validation of UFAL output (turns on "
                                 "--enhance)")
        parser.add_argument("--dict-path", type=str, default=None,
                            help="Not supported in 0.1: dictionary JSONL "
                                 "file for --dict-validation")
        parser.add_argument("--freq-path", type=str, default=None,
                            help="Not supported in 0.1: word-frequency file "
                                 "(*-words.txt) for --dict-validation")
        parser.add_argument("--lambda-freq", type=float, default=None,
                            help="Not supported in 0.1: dictionary reranking "
                                 "weight for --dict-validation (default: 0.5)")
        parser.add_argument("--oov-penalty", type=float, default=None,
                            help="Not supported in 0.1: out-of-vocabulary "
                                 "penalty for --dict-validation "
                                 "(default: -5.0)")

    # -- Abstention --
    if FeatureSet.ABSTENTION in feature_set:
        parser.add_argument("--abstain-below", type=float, default=None,
                            help="Abstention threshold: revert to original "
                                 "if score < value")
        parser.add_argument("--abstain-margin", type=float, default=None,
                            help="Abstention margin: revert if top-copy "
                                 "margin < value")


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_normalizer_config(args: argparse.Namespace) -> NormalizerConfig:
    """Build a ``NormalizerConfig`` from parsed CLI arguments.

    Uses ``getattr`` with ``None`` fallback so that arguments omitted by
    ``feature_set`` don't cause errors.
    """
    return NormalizerConfig(
        lang=getattr(args, "lang", None),
        bias=getattr(args, "bias", None),
        casing=getattr(args, "casing", None),
        batch_size=getattr(args, "batch_size", None),
        device=getattr(args, "device", None),
        model_path=getattr(args, "model_path", None),
        merge_repair=getattr(args, "merge_repair", None),
        enhance=getattr(args, "enhance", None),
        backend=getattr(args, "backend", None),
        backend_config_path=getattr(args, "backend_config", None),
        dict_validation=getattr(args, "dict_validation", None),
        dict_path=getattr(args, "dict_path", None),
        freq_path=getattr(args, "freq_path", None),
        lambda_freq=getattr(args, "lambda_freq", None),
        oov_penalty=getattr(args, "oov_penalty", None),
        abstain_below=getattr(args, "abstain_below", None),
        abstain_margin=getattr(args, "abstain_margin", None),
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

_DICT_DEFAULTS = {
    "lambda_freq": 0.5,
    "oov_penalty": -5.0,
}

# Dict-related flags that are meaningless without --dict-validation.
_DICT_RELATED_FLAGS = ("dict_path", "freq_path", "lambda_freq", "oov_penalty")


def validate_config(config: NormalizerConfig) -> None:
    """Validate a ``NormalizerConfig``, raising on invalid combinations.

    Checks:
    - ``lang`` and ``backend`` are set, and ``backend`` is registered.
    - ``batch_size`` must be >= 1 when set.
    - ``bias`` must be finite and > 0.
    - ``--model-path`` requires an explicit ``--lang`` (not ``auto``).
    - ``--dict-validation`` is only supported by the ``ufal`` backend.
    - Dict-related flags without ``--dict-validation`` emit a warning.
    """
    # Both are the caller's choice; neither is defaulted.
    if _is_blank(config.lang):
        raise ValueError(
            "--lang is required: a language code (e.g. en) or auto"
        )
    if _is_blank(config.backend):
        raise ValueError(
            "--backend is required: one of "
            f"{', '.join(_registered_backends())}"
        )
    if not _is_backend(config.backend):
        raise ValueError(
            f"--backend {config.backend!r} is not a registered backend; "
            f"choose one of: {', '.join(_registered_backends())}"
        )

    # Range: batch_size
    if config.batch_size is not None and config.batch_size < 1:
        raise ValueError(
            f"--batch-size must be >= 1, got {config.batch_size}"
        )

    # Range: bias. It reaches the postprocessor as math.log(bias), so zero or
    # negative raises there and NaN/inf silently reorders the beam list. Fail
    # here, where the message can name the option.
    if config.bias is not None:
        bias = config.bias
        if not math.isfinite(bias) or bias <= 0:
            raise ValueError(
                f"--bias must be a finite number greater than 0, got {bias}. "
                f"It is applied as log(bias) to the identity candidate's "
                f"score, so 0 or a negative value has no meaning."
            )

    # model-path + lang=auto is a dead combination
    if config.model_path and config.lang == "auto":
        raise ValueError(
            "--model-path requires an explicit --lang (not 'auto'). "
            "The model map is keyed by language code, so 'auto' would "
            "create a key that is never looked up after language detection."
        )

    # dict-validation backend compatibility
    if config.dict_validation and config.backend not in _DICT_VALIDATION_BACKENDS:
        raise ValueError(
            f"--dict-validation is only supported by the "
            f"{', '.join(sorted(_DICT_VALIDATION_BACKENDS))} backend(s), "
            f"but --backend is '{config.backend}'"
        )

    # Orphaned dict flags without --dict-validation
    if not config.dict_validation:
        orphaned = [
            f"--{f.replace('_', '-')}"
            for f in _DICT_RELATED_FLAGS
            if getattr(config, f) is not None
        ]
        if orphaned:
            logger.warning(
                "%s ignored without --dict-validation",
                ", ".join(orphaned),
            )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_YAML_INSTALL = "pip install mlnorm-kit[yaml]"
# The llm extra declares PyYAML itself (the CLI configures LLM only through
# --backend-config), so an LLM user is pointed at the extra they need anyway
# rather than at a second one. (llm-huggingface also carries PyYAML, but its
# provider is not supported in 0.1, so it is not suggested.)
_YAML_INSTALL_LLM = "pip install mlnorm-kit[llm]"


def load_yaml_file(path: str, flag: str, *, install: str = _YAML_INSTALL):
    """
    Read the YAML file given with *flag*, reporting a problem by *flag*.

    Args:
        install: The install command named when PyYAML is missing.

    Raises:
        ImportError: PyYAML is not installed (names the extra).
        ValueError: The file cannot be read, is not UTF-8, or is not valid
            YAML. The message names only the flag, the path and the line and
            column of a syntax error — never the parser's own description,
            which can quote the file (an alias or tag name, a character) and
            the file may hold a credential. The YAML exception is not chained
            for the same reason.
    """
    try:
        import yaml
    except ImportError:
        raise ImportError(
            f"{flag} requires PyYAML. Install it with: {install}"
        ) from None
    try:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
    except OSError as exc:
        raise ValueError(
            f"{flag} '{path}' cannot be read: {exc.strerror or exc}"
        ) from None
    except UnicodeDecodeError:
        raise ValueError(f"{flag} '{path}' is not UTF-8 text") from None
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(
            f"{flag} '{path}' is not valid YAML{yaml_error_position(exc)} (the "
            f"parser's details are not shown: they can quote the file, which "
            f"may hold a credential)"
        ) from None


def yaml_error_position(exc) -> str:
    """
    Where a YAML syntax error is (`` at line L, column C``), or ``""``.

    Only the position: the parser's own description can quote the file.
    """
    mark = getattr(exc, "problem_mark", None)
    if mark is None:
        return ""
    return f" at line {mark.line + 1}, column {mark.column + 1}"


def build_normalizer(
    config: NormalizerConfig,
    *,
    preflight: bool = True,
    input_is_tokenized: bool = False,
    force_token_mode: bool = False,
):
    """Construct a ``Normalizer`` from *config*.

    Handles YAML loading, model_map construction, dict-validation
    injection into ``backend_config``, and the ``dict_validation``
    implies ``enhance`` rule.  Does NOT handle input/output I/O.

    Args:
        config: Parsed CLI configuration.
        force_token_mode: Forwarded to ``check_requirements()``. Set it for
            commands that always use the token-slot protocol, so the backend
            checks what that protocol needs (LLM: the model's token limits)
            even when its config says ``mode: string``.
        input_is_tokenized: Forwarded to ``check_requirements()``. Set it for
            commands whose input is already tokenized, so the preflight does
            not demand a segmenter the run will never call.
        preflight: Run ``Normalizer.check_requirements()`` before returning,
            so every command fails immediately with the exact ``pip
            install`` command instead of crashing once it has read its
            input and started work. Set False for callers that only want
            the object (e.g. tests, or code that will not run inference).

    Returns a ``mlnorm.normalizer.Normalizer`` instance.

    Raises:
        ValueError: From ``validate_config()``, naming the option at fault
            (e.g. a missing ``--lang`` or ``--backend``).
        ImportError: From the preflight check, naming the missing extra.
        ValueError: Also from the preflight check, for a backend
            configuration the run cannot use (e.g. LLM without ``provider``
            or ``model``, or token mode without the model's limits).
    """
    from mlnorm.normalizer import Normalizer

    # Validate before building
    validate_config(config)

    # Model map
    model_map = None
    if config.model_path and config.lang:
        model_map = {config.lang: config.model_path}

    # Load backend config YAML
    backend_config = None
    if config.backend_config_path:
        backend_config = load_yaml_file(
            config.backend_config_path, "--backend-config",
            install=(_YAML_INSTALL_LLM if config.backend == "llm"
                     else _YAML_INSTALL),
        )

        # Validate YAML root is a mapping
        if backend_config is not None and not isinstance(backend_config, dict):
            raise ValueError(
                f"--backend-config '{config.backend_config_path}' must "
                f"contain a YAML mapping (got {type(backend_config).__name__})"
            )

    # Inject dict-validation flags into backend_config
    if config.dict_validation:
        backend_config = backend_config or {}
        backend_config["dict_validation"] = True
        if config.dict_path:
            backend_config["dict_path"] = config.dict_path
        if config.freq_path:
            backend_config["freq_path"] = config.freq_path
        backend_config["lambda_freq"] = (
            config.lambda_freq if config.lambda_freq is not None
            else _DICT_DEFAULTS["lambda_freq"]
        )
        backend_config["oov_penalty"] = (
            config.oov_penalty if config.oov_penalty is not None
            else _DICT_DEFAULTS["oov_penalty"]
        )

    # dict_validation implies enhance
    enhance = config.enhance or False
    if config.dict_validation and not enhance:
        enhance = True

    # lang and backend are always passed (validate_config made sure they are
    # set); the other options only when given, so Normalizer defaults apply.
    kwargs: dict = {
        "lang": config.lang,
        "backend": config.backend,
        "enhance": enhance,
    }
    if config.bias is not None:
        kwargs["bias"] = config.bias
    if config.casing is not None:
        kwargs["casing"] = config.casing
    if config.batch_size is not None:
        kwargs["batch_size"] = config.batch_size
    if config.device is not None:
        kwargs["device"] = config.device
    if model_map is not None:
        kwargs["model_map"] = model_map
    if config.merge_repair is not None:
        kwargs["merge_repair"] = config.merge_repair
    if backend_config is not None:
        kwargs["backend_config"] = backend_config
    if config.abstain_below is not None:
        kwargs["abstain_below"] = config.abstain_below
    if config.abstain_margin is not None:
        kwargs["abstain_margin"] = config.abstain_margin

    normalizer = Normalizer(**kwargs)

    if preflight:
        normalizer.check_requirements(input_is_tokenized=input_is_tokenized,
                                      force_token_mode=force_token_mode)

    return normalizer


def resource_error(exc: BaseException):
    """
    The message to print for a resource a backend could not load when it
    first needed it — a dictionary or checkpoint that is missing, or a
    dictionary its policy refuses, or a UFAL checkpoint without a usable
    declared convention — or None for any other exception, including one of
    these types raised outside mlnorm, which the command reports through
    :mod:`mlnorm.cli.errors` or lets propagate. Loading stays lazy: a resource
    is only needed (and only reported) once the backend is asked to use it.
    """
    from mlnorm.backends.ufal.conventions import UfalConventionError
    from mlnorm.cli.errors import raised_outside_mlnorm
    from mlnorm.dict_provenance import ContaminatedArtifactError
    if not isinstance(exc, (FileNotFoundError, ContaminatedArtifactError, UfalConventionError)):
        return None
    # Only one mlnorm raised: a missing dictionary or checkpoint is found, and
    # worded, by mlnorm (an OS error while it opens a file included). The same
    # type raised elsewhere — a provider SDK's FileNotFoundError, say — is not
    # a resource mlnorm looked for, and its text may quote a credential: None,
    # so the command reports it like any other foreign error.
    if raised_outside_mlnorm(exc):
        return None
    return str(exc)
