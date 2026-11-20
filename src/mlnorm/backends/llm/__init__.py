"""
mlnorm.backends.llm — LLM normalization backend package.

Public surface (backward-compatible with the old flat ``backends/llm.py``):
"""

from mlnorm.backends.llm.backend import LlmBackend
from mlnorm.backends.llm.bridge import _bridge_to_tokens, _rejoin_tokens
from mlnorm.backends.llm.config import LlmConfig
from mlnorm.backends.llm.guards import _edit_ratio
from mlnorm.backends.llm.parsing import _postprocess

__all__ = [
    "LlmBackend",
    "LlmConfig",
    "_bridge_to_tokens",
    "_rejoin_tokens",
    "_edit_ratio",
    "_postprocess",
]
