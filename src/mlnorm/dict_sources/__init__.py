"""
Dictionary source adapters for building NormDict instances.

Each adapter reads a specific data format and yields ``RawEntry`` objects.

Phase 1 (shipped):
  - MultiLexNormSource: reads .norm files (train/dev/test splits)
  - WortschatzFreqSource: reads Wortschatz word frequency lists
  - UserLexiconSource: reads user-curated TSV/JSON lexicons

Phase 2 (shipped):
  - HunspellVocabSource: reads Hunspell .dic word lists (vocabulary)
  - LlmGeneratedSource: reads LLM-generated JSONL dictionaries
"""

from mlnorm.dict_sources.base import DictSource, RawEntry
from mlnorm.dict_sources.multilexnorm import MultiLexNormSource
from mlnorm.dict_sources.wortschatz import WortschatzFreqSource
from mlnorm.dict_sources.user_lexicon import UserLexiconSource
from mlnorm.dict_sources.hunspell_vocab import HunspellVocabSource
from mlnorm.dict_sources.llm_generated import LlmGeneratedSource

__all__ = [
    "DictSource",
    "RawEntry",
    "MultiLexNormSource",
    "WortschatzFreqSource",
    "UserLexiconSource",
    "HunspellVocabSource",
    "LlmGeneratedSource",
]
