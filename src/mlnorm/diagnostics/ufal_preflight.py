"""Shared UFAL preflight: effective config, cache, tokenizer and encoded length.

Both the German smoke test and the full-corpus validation workflow need the
same answers before any weights are loaded — which configuration will actually
be used, whether the pinned checkpoint is really in the cache, and whether any
input encodes past the declared ceiling. Keeping one implementation means the
smoke path cannot quietly diverge from the path that scores the corpus.

Nothing here loads model weights or calls ``generate``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional


class PreflightError(RuntimeError):
    """A preflight check failed.

    Raised rather than asserted: ``python -O`` strips ``assert``, and a
    preflight whose checks can be switched off is worse than none.
    """


@dataclass
class EffectiveConfig:
    """The configuration that will actually be used, after YAML and CLI merge."""

    lang: str
    model: str
    revision: Optional[str]
    whitespace: str
    target_format: str
    sentinel_id_0_model: Optional[int]
    strip_punct: bool
    max_encoded_length: Optional[int]
    batch_size: int
    device: str
    bias: float
    casing: str
    enhance: bool
    backend_config: dict = field(default_factory=dict)
    #: Where the convention came from: package, explicit or override — the
    #: same answer the runtime gives for this configuration.
    convention_source: Optional[str] = None

    def to_dict(self) -> dict:
        data = {k: v for k, v in self.__dict__.items()}
        return data


def resolve_effective_config(
    *,
    lang: str,
    backend_config: Optional[dict] = None,
    strip_punct: bool = False,
    batch_size: Optional[int] = None,
    device: Optional[str] = None,
    bias: Optional[float] = None,
    casing: Optional[str] = None,
    enhance: Optional[bool] = None,
    dict_validation: Optional[Any] = None,
) -> EffectiveConfig:
    """Merge YAML and CLI the way ``Normalizer._ensure_backend`` does.

    That method builds ``cfg = dict(backend_config)`` and then calls
    ``cfg.setdefault(...)`` for each constructor argument, so **a key present in
    the YAML wins over the CLI flag**. Reading the CLI value alone would
    describe a different run than the one that executes.

    ``dict_validation`` implies ``enhance``, mirroring the CLI's own rule.

    The checkpoint, revision and convention come from the runtime's own
    resolver (:func:`mlnorm.backends.ufal.conventions.resolve_checkpoint`), so
    this report and the run agree — including refusing a checkpoint without a
    usable declaration.
    """
    from mlnorm.backends.ufal.conventions import UfalConventionError, resolve_checkpoint
    from mlnorm.profiles import get_profile

    cfg = dict(backend_config or {})
    cli_enhance = bool(enhance) or bool(dict_validation)

    effective_enhance = bool(cfg.get("enhance", cli_enhance))
    effective_batch = cfg.get("batch_size", batch_size if batch_size else 32)
    effective_device = cfg.get("device", device) or "cpu"

    if not isinstance(effective_batch, int) or effective_batch < 1:
        raise PreflightError(
            f"effective batch_size is {effective_batch!r}; expected an integer >= 1"
        )

    base = get_profile(lang)
    effective_bias = base.bias if bias is None else bias
    effective_casing = casing or base.casing
    profile = get_profile(lang, bias=effective_bias, casing=effective_casing)

    try:
        resolved = resolve_checkpoint(
            lang, profile.model,
            model_map=cfg.get("model_map"),
            compatibility_map=cfg.get("compatibility_map"),
            allow_convention_override=cfg.get("allow_convention_override", False),
        )
    except (UfalConventionError, FileNotFoundError) as exc:
        raise PreflightError(str(exc)) from None
    return EffectiveConfig(
        lang=lang,
        model=resolved.model,
        revision=resolved.revision,
        whitespace=resolved.convention.whitespace,
        target_format=resolved.convention.target_format,
        sentinel_id_0_model=resolved.convention.sentinel_id_0_model,
        convention_source=resolved.convention_source,
        strip_punct=bool(strip_punct),
        max_encoded_length=cfg.get("max_encoded_length"),
        batch_size=effective_batch,
        device=effective_device,
        bias=effective_bias,
        casing=effective_casing,
        enhance=effective_enhance,
        backend_config=cfg,
    )


def reject_unsupported(config: EffectiveConfig) -> None:
    """Refuse configurations this preflight does not model.

    Silently proceeding with an unmodelled feature would produce a clean-looking
    report about a different pipeline than the one that runs.
    """
    if config.enhance:
        raise PreflightError(
            "effective enhance=True: dictionary validation and confidence "
            "triage change predictions and are not modelled here. Disable it, "
            "or extend the preflight before relying on this report."
        )
    if config.lang == "auto":
        raise PreflightError("lang='auto' is not supported; declare the language.")


def resolve_and_check_revision(config: EffectiveConfig, expected: Optional[str] = None) -> str:
    """Resolve the registry pin and, when given, require it to match.

    A registry that has moved since the reference run is a stop: loading a
    different checkpoint under the same name produces numbers that look
    comparable and are not.
    """
    from mlnorm.resource_registry import resolve_revision

    # resolve_effective_config() already resolved the revision the way the
    # runtime does; recompute only for a config built some other way.
    revision = config.revision or resolve_revision(
        config.model, resource_id=f"ufal.model.{config.lang}")
    if not revision:
        raise PreflightError(f"{config.model} has no pinned revision")
    if expected and revision != expected:
        raise PreflightError(
            f"registry now pins {revision} for {config.model}, but the protocol "
            f"declares {expected}. Re-pin deliberately rather than scoring a "
            f"different checkpoint under the same name."
        )
    config.revision = revision
    return revision


def check_cache(config: EffectiveConfig) -> dict:
    """Confirm the checkpoint is genuinely usable offline.

    ``config.json`` alone proves nothing about weights, so the weight file (or
    the shard index) is resolved too.
    """
    from huggingface_hub import hf_hub_download

    found: dict[str, str] = {}
    for filename in ("config.json", "tokenizer_config.json"):
        try:
            found[filename] = hf_hub_download(
                config.model, filename, revision=config.revision,
                local_files_only=True)
        except Exception:
            found[filename] = ""

    weights = ""
    for filename in ("model.safetensors", "pytorch_model.bin",
                     "model.safetensors.index.json", "pytorch_model.bin.index.json"):
        try:
            weights = hf_hub_download(
                config.model, filename, revision=config.revision,
                local_files_only=True)
            found[filename] = weights
            break
        except Exception:
            continue
    if not weights:
        raise PreflightError(
            f"no weights for {config.model}@{config.revision} in the local "
            f"cache. A cached config.json does not make the checkpoint usable; "
            f"download it as a separate, deliberate step."
        )
    if not found.get("config.json"):
        raise PreflightError(
            f"config.json for {config.model}@{config.revision} is not cached")
    return found


def load_tokenizer(config: EffectiveConfig):
    """Load the tokenizer through the registry's own path, without weights."""
    from mlnorm.backends.ufal.inference import ModelRegistry

    registry = ModelRegistry(
        device="cpu",
        compatibility_map=config.backend_config.get("compatibility_map"),
        allow_convention_override=config.backend_config.get(
            "allow_convention_override", False),
    )
    tokenizer, source = registry._get_or_load_tokenizer(config.model, config.revision)
    sentinel_0 = tokenizer.convert_tokens_to_ids("<extra_id_0>")
    sentinel_1 = tokenizer.convert_tokens_to_ids("<extra_id_1>")
    return tokenizer, {
        "tokenizer_source": source,
        "sentinel_id_0_tokenizer": sentinel_0,
        "sentinel_id_1_tokenizer": sentinel_1,
        "sentinel_id_0_model_declared": config.sentinel_id_0_model,
        "needs_sentinel_remap": (
            config.sentinel_id_0_model is not None
            and sentinel_0 != config.sentinel_id_0_model
        ),
    }


def iter_encoded_batches(
    records: list[dict],
    config: EffectiveConfig,
    tokenizer,
) -> Iterator[dict]:
    """Yield one report per model batch, reproducing the real batching.

    The length that matters is the **padded batch** length, because that is what
    the encoder allocates attention over and what ``_run_batch`` checks. A per-
    context maximum would understate it, and a per-sentence token count would
    miss it entirely.
    """
    from mlnorm.backends.ufal.input_construction import (
        batch_inputs, construct_inputs, sort_by_length,
    )
    from mlnorm.models import Token, TokenKind
    from mlnorm.normalizer import _split_punct
    from mlnorm.profiles import get_profile

    profile = get_profile(config.lang, bias=config.bias, casing=config.casing)

    for record in records:
        raw_tokens = record["tokens"]
        cores = [
            _split_punct(t)[1] if config.strip_punct else t for t in raw_tokens
        ]
        tokens = [
            Token(text=c, kind=TokenKind.WORD, start=0, end=len(c), space_after=True)
            for c in cores
        ]
        if not tokens:
            continue
        model_inputs = construct_inputs(
            [tokens], profile, whitespace=config.whitespace)
        ordered, _ = sort_by_length(model_inputs)
        for batch in batch_inputs(ordered, config.batch_size):
            encoded = tokenizer(
                [mi.input_str for mi in batch],
                padding=True, truncation=False, pad_to_multiple_of=8,
                return_attention_mask=True, return_tensors="pt",
            )
            padded = int(encoded.input_ids.shape[1])
            lengths = [int(n) for n in encoded.attention_mask.sum(dim=1).tolist()]
            yield {
                "sentence_idx": record["sentence_idx"],
                "slots": [mi.word_id for mi in batch],
                "unpadded_lengths": lengths,
                "max_unpadded": max(lengths),
                "padded_length": padded,
            }
