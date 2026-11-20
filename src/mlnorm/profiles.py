"""
Language profiles and registry (§5, §13).

Each supported language has a LangProfile that drives per-stage dispatch:
tokenizer selection, lowercasing, beam count, postprocessor, model checkpoint, etc.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class LangProfile:
    """
    Per-language configuration consumed by all pipeline stages (§13).

    Attributes:
        lang: ISO language code (e.g. "en", "vi", "ja").
        script: Writing system ("latin", "jpan", "hangul", "thai", "latin+diacritics").
        uses_spaces: Whether the script delimits words with whitespace.
        tokenizer: Tokenizer identifier ("whitespace_social", "thai_newmm", "ja_sudachi", "ko_eojeol").
        lowercase: Whether ÚFAL lowercases input for this language.
        beams: Number of inference beams.
        postprocess: Postprocessor type ("alnum" or "none").
        bias: Postprocessor bias for the identity (copy) candidate.
              Applied as an additive adjustment in log-space: ``score += log(bias)``.
              bias > 1.0 → more conservative (favors keeping the original).
              bias < 1.0 → more aggressive (favors normalization).
              UFAL default is 1.0 (no rebalancing).
        model: Model checkpoint identifier (HuggingFace repo name, local path, or None if not yet available).
        encoder_max_length: Maximum byte budget for encoder input.
        decoder_max_length: Maximum byte budget for decoder output.
        casing: Casing mode ("faithful" or "restore").
        context_unit: Context unit for inference ("whole_input" or "sentence").
    """
    lang: str
    script: str
    uses_spaces: bool
    tokenizer: str
    lowercase: bool
    beams: int
    postprocess: str
    bias: float
    model: Optional[str]
    encoder_max_length: int
    decoder_max_length: int
    casing: str = "faithful"
    context_unit: str = "whole_input"


# --- Per-language profile registry (§3, §13) ---
#
# ORIG checkpoints (12 languages): published on HuggingFace Hub at
#   https://huggingface.co/ufal/byt5-small-multilexnorm2021-{lang}
#
# MLN++ checkpoints (5 languages: id, ja, ko, th, vi): published on
#   HuggingFace Hub at https://huggingface.co/hadung1802/ufal-{lang}
#
# NOTE on reproducibility: The UFAL-1 submission was produced with
# transformers ~4.8 (2021). Beam search behavior has changed in newer
# versions, so the same model weights + parameters may not exactly
# reproduce the published ERR/F1 scores. All profile settings match
# UFAL's original configs (bias=1.0, beams=16, etc.).

# HuggingFace repo name pattern for the 12 ORIG languages.
_HF_ORIG_PREFIX = "ufal/byt5-small-multilexnorm2021"
# _HF_ORIG_PREFIX = "hadung1802/ufal"

# HuggingFace namespace for the 5 MLN++ languages (id, ja, ko, th, vi).
# Override with the MLNORM_HF_NAMESPACE environment variable when hosting
# your own fine-tuned checkpoints under a different HuggingFace account.
_HF_MLNPP_NAMESPACE = os.environ.get("MLNORM_HF_NAMESPACE", "hadung1802")

_PROFILES: dict[str, LangProfile] = {
    "en": LangProfile(
        lang="en", script="latin", uses_spaces=True,
        tokenizer="whitespace_social", lowercase=True, beams=16,
        postprocess="alnum", bias=1.0, model=f"{_HF_ORIG_PREFIX}-en",
        encoder_max_length=200, decoder_max_length=32,
    ),
    "es": LangProfile(
        lang="es", script="latin", uses_spaces=True,
        tokenizer="whitespace_social", lowercase=True, beams=16,
        postprocess="alnum", bias=1.0, model=f"{_HF_ORIG_PREFIX}-es",
        encoder_max_length=200, decoder_max_length=32,
    ),
    "hr": LangProfile(
        lang="hr", script="latin", uses_spaces=True,
        tokenizer="whitespace_social", lowercase=True, beams=16,
        postprocess="alnum", bias=1.0, model=f"{_HF_ORIG_PREFIX}-hr",
        encoder_max_length=200, decoder_max_length=32,
    ),
    "da": LangProfile(
        lang="da", script="latin", uses_spaces=True,
        tokenizer="whitespace_social", lowercase=False, beams=16,
        postprocess="none", bias=1.0, model=f"{_HF_ORIG_PREFIX}-da",
        encoder_max_length=320, decoder_max_length=32,
    ),
    "de": LangProfile(
        lang="de", script="latin", uses_spaces=True,
        tokenizer="whitespace_social", lowercase=False, beams=16,
        postprocess="alnum", bias=1.0, model=f"{_HF_ORIG_PREFIX}-de",
        encoder_max_length=200, decoder_max_length=32,
    ),
    "it": LangProfile(
        lang="it", script="latin", uses_spaces=True,
        tokenizer="whitespace_social", lowercase=False, beams=16,
        postprocess="alnum", bias=1.0, model=f"{_HF_ORIG_PREFIX}-it",
        encoder_max_length=200, decoder_max_length=32,
    ),
    "nl": LangProfile(
        lang="nl", script="latin", uses_spaces=True,
        tokenizer="whitespace_social", lowercase=False, beams=16,
        postprocess="alnum", bias=1.0, model=f"{_HF_ORIG_PREFIX}-nl",
        encoder_max_length=200, decoder_max_length=32,
    ),
    "sl": LangProfile(
        lang="sl", script="latin", uses_spaces=True,
        tokenizer="whitespace_social", lowercase=True, beams=16,
        postprocess="alnum", bias=1.0, model=f"{_HF_ORIG_PREFIX}-sl",
        encoder_max_length=200, decoder_max_length=32,
    ),
    "sr": LangProfile(
        lang="sr", script="latin", uses_spaces=True,
        tokenizer="whitespace_social", lowercase=True, beams=16,
        postprocess="alnum", bias=1.0, model=f"{_HF_ORIG_PREFIX}-sr",
        encoder_max_length=200, decoder_max_length=32,
    ),
    "tr": LangProfile(
        lang="tr", script="latin", uses_spaces=True,
        tokenizer="whitespace_social", lowercase=False, beams=2,
        postprocess="alnum", bias=1.0, model=f"{_HF_ORIG_PREFIX}-tr",
        encoder_max_length=296, decoder_max_length=32,
    ),
    "iden": LangProfile(
        lang="iden", script="latin", uses_spaces=True,
        tokenizer="whitespace_social", lowercase=True, beams=16,
        postprocess="alnum", bias=1.0, model=f"{_HF_ORIG_PREFIX}-iden",
        encoder_max_length=200, decoder_max_length=32,
    ),
    "trde": LangProfile(
        lang="trde", script="latin", uses_spaces=True,
        tokenizer="whitespace_social", lowercase=True, beams=2,
        postprocess="alnum", bias=1.0, model=f"{_HF_ORIG_PREFIX}-trde",
        encoder_max_length=200, decoder_max_length=32,
    ),
    # --- MLN++ languages (published on HuggingFace at hadung1802/ufal-*) ---
    "id": LangProfile(
        lang="id", script="latin", uses_spaces=True,
        tokenizer="whitespace_social", lowercase=False, beams=16,
        postprocess="alnum", bias=1.0, model=f"{_HF_MLNPP_NAMESPACE}/ufal-id",
        encoder_max_length=200, decoder_max_length=32,
    ),
    "vi": LangProfile(
        lang="vi", script="latin+diacritics", uses_spaces=True,
        tokenizer="whitespace_social", lowercase=False, beams=16,
        postprocess="alnum", bias=1.0, model=f"{_HF_MLNPP_NAMESPACE}/ufal-vi",
        encoder_max_length=256, decoder_max_length=32,
    ),
    "ja": LangProfile(
        lang="ja", script="jpan", uses_spaces=False,
        tokenizer="ja_sudachi", lowercase=False, beams=16,
        postprocess="alnum", bias=1.0, model=f"{_HF_MLNPP_NAMESPACE}/ufal-ja",
        encoder_max_length=384, decoder_max_length=48,
    ),
    "ko": LangProfile(
        lang="ko", script="hangul", uses_spaces=True,
        tokenizer="ko_eojeol", lowercase=False, beams=16,
        postprocess="alnum", bias=1.0, model=f"{_HF_MLNPP_NAMESPACE}/ufal-ko",
        encoder_max_length=384, decoder_max_length=32,
    ),
    "th": LangProfile(
        lang="th", script="thai", uses_spaces=False,
        tokenizer="thai_newmm", lowercase=False, beams=16,
        postprocess="alnum", bias=1.0, model=f"{_HF_MLNPP_NAMESPACE}/ufal-th",
        encoder_max_length=384, decoder_max_length=48,
    ),
}

SUPPORTED_LANGUAGES = list(_PROFILES.keys())


def get_profile(
    lang: str,
    *,
    bias: Optional[float] = None,
    casing: Optional[str] = None,
    context_unit: Optional[str] = None,
) -> LangProfile:
    """
    Retrieve the LangProfile for a language code, optionally overriding defaults.

    Args:
        lang: Language code (e.g. "en", "vi").
        bias: Override the default conservativeness bias.
        casing: Override casing mode ("faithful" or "restore").
        context_unit: Override context unit ("whole_input" or "sentence").

    Returns:
        A LangProfile instance.

    Raises:
        ValueError: If the language code is not supported.
    """
    if lang not in _PROFILES:
        raise ValueError(
            f"Unsupported language '{lang}'. "
            f"Supported: {', '.join(SUPPORTED_LANGUAGES)}"
        )
    profile = _PROFILES[lang]

    # Apply overrides by reconstructing the frozen dataclass
    overrides = {}
    if bias is not None:
        overrides["bias"] = bias
    if casing is not None:
        if casing not in ("faithful", "restore"):
            raise ValueError(f"casing must be 'faithful' or 'restore', got '{casing}'")
        overrides["casing"] = casing
    if context_unit is not None:
        if context_unit not in ("whole_input", "sentence"):
            raise ValueError(
                f"context_unit must be 'whole_input' or 'sentence', got '{context_unit}'"
            )
        overrides["context_unit"] = context_unit

    if overrides:
        from dataclasses import asdict
        d = asdict(profile)
        d.update(overrides)
        return LangProfile(**d)

    return profile
