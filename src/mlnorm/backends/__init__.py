"""
Built-in backend implementations.

Importing this package registers whichever backends have their
dependencies satisfied. Missing optional packages (e.g. ``torch`` for
UFAL, ``openai`` for LLM) are silently skipped — the backend simply
won't appear in the registry.

Lightweight backends (``mfr``, ``cascade``) are always available.
"""

from mlnorm.backends.mfr import MfrBackend
from mlnorm.backends.cascade import CascadeBackend

__all__ = ["MfrBackend", "CascadeBackend"]

try:
    from mlnorm.backends.ufal import UfalBackend
    __all__ = [*__all__, "UfalBackend"]
except ImportError:
    pass

try:
    from mlnorm.backends.llm import LlmBackend
    __all__ = [*__all__, "LlmBackend"]
except ImportError:
    pass
