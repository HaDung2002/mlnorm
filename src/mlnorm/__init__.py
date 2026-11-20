"""
mlnorm — Multilingual Lexical Normalization Toolkit

An end-to-end raw-string → normalized-string toolkit for social-media lexical
normalization across 17 language varieties, built on top of the ÚFAL ByT5 system.

Primary API::

    from mlnorm import Normalizer

    nz = Normalizer(lang="en", backend="ufal")
    result = nz.normalize("u wanna go?")
    print(result.text)  # "you want to go?"

Advanced functionality is available through dedicated namespaces:

* ``mlnorm.runners`` — filesystem orchestration (normalize_dataset, etc.)
* ``mlnorm.backend`` — backend ABC, registry, contract types
* ``mlnorm.backends`` — built-in backend implementations
* ``mlnorm.dataset_io`` — dataset readers/writers
* ``mlnorm.evaluation`` — metrics and comparison
* ``mlnorm.profiles`` — per-language configuration
* ``mlnorm.models`` — data structures (Token, NormalizationResult, etc.)
"""

from mlnorm.normalizer import Normalizer
from mlnorm.models import NormalizationResult
from mlnorm.profiles import get_profile, SUPPORTED_LANGUAGES
from mlnorm.runners import (
    normalize_dataset,
    normalize_tokens_file,
    normalize_tokens_dir,
)

__version__ = "0.1.0"

__all__ = [
    # Primary API
    "Normalizer",
    "NormalizationResult",
    # Language profiles (commonly needed alongside Normalizer)
    "get_profile",
    "SUPPORTED_LANGUAGES",
    # Filesystem runners (commonly used with Normalizer)
    "normalize_dataset",
    "normalize_tokens_file",
    "normalize_tokens_dir",
]
