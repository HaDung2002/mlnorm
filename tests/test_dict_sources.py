"""Tests for dictionary source adapters."""

import json

import pytest

from mlnorm.dict_sources.base import RawEntry
from mlnorm.dict_sources.multilexnorm import MultiLexNormSource
from mlnorm.dict_sources.wortschatz import WortschatzFreqSource
from mlnorm.dict_sources.user_lexicon import UserLexiconSource
from mlnorm.dict_sources.hunspell_vocab import HunspellVocabSource
from mlnorm.dict_sources.llm_generated import LlmGeneratedSource
from mlnorm.dictionary import NormDict


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_norm_file(path, sentences):
    """Write a .norm file from a list of lists of (raw, norm) pairs."""
    with open(path, "w", encoding="utf-8") as f:
        for sent in sentences:
            for raw, norm in sent:
                f.write(f"{raw}\t{norm}\n")
            f.write("\n")


def _write_wortschatz_words(path, entries):
    """Write a Wortschatz *-words.txt file. entries = [(id, word, freq), ...]"""
    with open(path, "w", encoding="utf-8") as f:
        for wid, word, freq in entries:
            f.write(f"{wid}\t{word}\t{freq}\n")


# ---------------------------------------------------------------------------
# MultiLexNormSource
# ---------------------------------------------------------------------------

class TestMultiLexNormSource:
    def test_iter_entries_from_explicit_paths(self, tmp_path):
        p = tmp_path / "train.norm"
        _write_norm_file(str(p), [
            [("u", "you"), ("ok", "ok")],
            [("gonna", "going to")],
        ])
        source = MultiLexNormSource(paths={"en": [str(p)]})
        entries = list(source.iter_entries("en"))
        assert len(entries) == 3
        assert entries[0] == RawEntry("u", "you", 1.0)
        assert entries[2] == RawEntry("gonna", "going to", 1.0)

    def test_iter_entries_from_data_dir(self, tmp_path):
        en_dir = tmp_path / "en"
        en_dir.mkdir()
        _write_norm_file(str(en_dir / "train.norm"), [
            [("u", "you")],
        ])
        _write_norm_file(str(en_dir / "dev.norm"), [
            [("im", "I'm")],
        ])
        source = MultiLexNormSource(data_dir=str(tmp_path))
        entries = list(source.iter_entries("en"))
        assert len(entries) == 2

    def test_splits_filter(self, tmp_path):
        en_dir = tmp_path / "en"
        en_dir.mkdir()
        _write_norm_file(str(en_dir / "train.norm"), [
            [("u", "you")],
        ])
        _write_norm_file(str(en_dir / "test.norm"), [
            [("im", "I'm")],
        ])
        # Only include train split
        source = MultiLexNormSource(data_dir=str(tmp_path), splits=["train"])
        entries = list(source.iter_entries("en"))
        assert len(entries) == 1
        assert entries[0].raw == "u"

    def test_available_languages(self, tmp_path):
        for lang in ["en", "vi"]:
            d = tmp_path / lang
            d.mkdir()
            _write_norm_file(str(d / "train.norm"), [[("a", "b")]])
        source = MultiLexNormSource(data_dir=str(tmp_path))
        langs = source.available_languages()
        assert "en" in langs
        assert "vi" in langs

    def test_no_files_yields_nothing(self, tmp_path):
        source = MultiLexNormSource(paths={"en": [str(tmp_path / "nonexistent.norm")]})
        entries = list(source.iter_entries("en"))
        assert entries == []

    def test_merge_encoding(self, tmp_path):
        """Merge tails (empty norm) are yielded correctly."""
        p = tmp_path / "train.norm"
        p.write_text("gon\tgonna\nna\t\n\n", encoding="utf-8")
        source = MultiLexNormSource(paths={"en": [str(p)]})
        entries = list(source.iter_entries("en"))
        assert entries[0] == RawEntry("gon", "gonna", 1.0)
        assert entries[1].raw == "na"
        assert entries[1].norm == ""  # merge tail

    def test_default_splits_exclude_test(self, tmp_path):
        """Auto-discovery defaults to train+dev, excluding test."""
        en_dir = tmp_path / "en"
        en_dir.mkdir()
        _write_norm_file(str(en_dir / "train.norm"), [
            [("u", "you")],
        ])
        _write_norm_file(str(en_dir / "dev.norm"), [
            [("im", "I'm")],
        ])
        _write_norm_file(str(en_dir / "test.norm"), [
            [("gonna", "going to")],
        ])
        # Default: only train + dev
        source = MultiLexNormSource(data_dir=str(tmp_path))
        entries = list(source.iter_entries("en"))
        raws = {e.raw for e in entries}
        assert "u" in raws
        assert "im" in raws
        assert "gonna" not in raws  # test excluded by default

    def test_explicit_splits_include_test(self, tmp_path):
        """Passing splits=["train","dev","test"] includes test."""
        en_dir = tmp_path / "en"
        en_dir.mkdir()
        _write_norm_file(str(en_dir / "train.norm"), [
            [("u", "you")],
        ])
        _write_norm_file(str(en_dir / "test.norm"), [
            [("gonna", "going to")],
        ])
        source = MultiLexNormSource(
            data_dir=str(tmp_path), splits=["train", "dev", "test"],
        )
        entries = list(source.iter_entries("en"))
        raws = {e.raw for e in entries}
        assert "u" in raws
        assert "gonna" in raws  # test included explicitly

    def test_masked_file_auto_skipped(self, tmp_path):
        """Files where ALL norms are empty are auto-detected and skipped."""
        en_dir = tmp_path / "en"
        en_dir.mkdir()
        # train.norm: real labels
        _write_norm_file(str(en_dir / "train.norm"), [
            [("u", "you")],
        ])
        # test.norm: masked (all empty norms, like MultiLexNorm test sets)
        (en_dir / "test.norm").write_text(
            "gonna\t\nim\t\nhello\t\n\n",
            encoding="utf-8",
        )
        # Even with test in splits, masked file is skipped
        source = MultiLexNormSource(
            data_dir=str(tmp_path), splits=["train", "test"],
        )
        entries = list(source.iter_entries("en"))
        raws = {e.raw for e in entries}
        assert "u" in raws
        assert "gonna" not in raws  # masked file skipped
        assert "im" not in raws

    def test_explicit_paths_bypass_masked_detection(self, tmp_path):
        """Explicit paths still go through masked detection for safety."""
        masked = tmp_path / "masked.norm"
        masked.write_text("a\t\nb\t\n\n", encoding="utf-8")
        source = MultiLexNormSource(paths={"en": [str(masked)]})
        entries = list(source.iter_entries("en"))
        assert entries == []  # masked file detected and skipped


# ---------------------------------------------------------------------------
# WortschatzFreqSource
# ---------------------------------------------------------------------------

class TestWortschatzFreqSource:
    def test_iter_entries(self, tmp_path):
        en_dir = tmp_path / "en"
        en_dir.mkdir()
        _write_wortschatz_words(str(en_dir / "eng_news-words.txt"), [
            (1, "the", 5000000),
            (2, "hello", 1000),
            (3, ".", 3000000),  # punctuation-only, should be skipped
        ])
        source = WortschatzFreqSource(wortschatz_dir=str(tmp_path))
        entries = list(source.iter_entries("en"))
        # "." is skipped (no alphanumeric)
        assert len(entries) == 2
        assert entries[0] == RawEntry("the", "the", 5000000.0)
        assert entries[1] == RawEntry("hello", "hello", 1000.0)

    def test_min_freq_filter(self, tmp_path):
        en_dir = tmp_path / "en"
        en_dir.mkdir()
        _write_wortschatz_words(str(en_dir / "eng_news-words.txt"), [
            (1, "the", 5000000),
            (2, "hapax", 1),
        ])
        source = WortschatzFreqSource(wortschatz_dir=str(tmp_path), min_freq=2)
        entries = list(source.iter_entries("en"))
        assert len(entries) == 1
        assert entries[0].raw == "the"

    def test_available_languages(self, tmp_path):
        for lang in ["en", "vi"]:
            d = tmp_path / lang
            d.mkdir()
            _write_wortschatz_words(str(d / f"{lang}-words.txt"), [(1, "a", 10)])
        source = WortschatzFreqSource(wortschatz_dir=str(tmp_path))
        langs = source.available_languages()
        assert set(langs) == {"en", "vi"}

    def test_explicit_paths(self, tmp_path):
        f = tmp_path / "custom_words.txt"
        _write_wortschatz_words(str(f), [(1, "hello", 100)])
        source = WortschatzFreqSource(paths={"en": str(f)})
        entries = list(source.iter_entries("en"))
        assert len(entries) == 1

    def test_merge_into_normdict_as_vocab(self, tmp_path):
        """WortschatzFreqSource should populate vocab, not entries."""
        en_dir = tmp_path / "en"
        en_dir.mkdir()
        _write_wortschatz_words(str(en_dir / "eng_news-words.txt"), [
            (1, "hello", 500),
            (2, "world", 300),
        ])
        source = WortschatzFreqSource(wortschatz_dir=str(tmp_path))
        nd = NormDict("en")
        nd.merge_vocab_source(source)

        assert nd.is_known("hello")
        assert nd.is_known("world")
        assert len(nd.entries) == 0  # no normalization entries


# ---------------------------------------------------------------------------
# UserLexiconSource
# ---------------------------------------------------------------------------

class TestUserLexiconSource:
    def test_tsv_format(self, tmp_path):
        f = tmp_path / "slang.tsv"
        f.write_text(
            "# Custom slang dictionary\n"
            "u\tyou\n"
            "gonna\tgoing to\n"
            "\n"
            "im\tI'm\n",
            encoding="utf-8",
        )
        source = UserLexiconSource(paths={"en": str(f)})
        entries = list(source.iter_entries("en"))
        assert len(entries) == 3
        assert entries[0] == RawEntry("u", "you", 1.0)
        assert entries[1] == RawEntry("gonna", "going to", 1.0)

    def test_json_object_format(self, tmp_path):
        f = tmp_path / "slang.json"
        data = {"u": "you", "gonna": "going to"}
        f.write_text(json.dumps(data), encoding="utf-8")
        source = UserLexiconSource(paths={"en": str(f)})
        entries = list(source.iter_entries("en"))
        assert len(entries) == 2

    def test_json_array_format(self, tmp_path):
        f = tmp_path / "slang.json"
        data = [
            {"raw": "u", "norm": "you"},
            {"raw": "gonna", "norm": "going to"},
        ]
        f.write_text(json.dumps(data), encoding="utf-8")
        source = UserLexiconSource(paths={"en": str(f)})
        entries = list(source.iter_entries("en"))
        assert len(entries) == 2
        assert entries[0] == RawEntry("u", "you", 1.0)

    def test_comments_skipped_in_tsv(self, tmp_path):
        f = tmp_path / "lex.tsv"
        f.write_text("# comment\nu\tyou\n# another\n", encoding="utf-8")
        source = UserLexiconSource(paths={"en": str(f)})
        entries = list(source.iter_entries("en"))
        assert len(entries) == 1

    def test_tier_is_1(self):
        source = UserLexiconSource(paths={"en": "fake.tsv"})
        assert source.tier == 1

    def test_multiple_files_per_lang(self, tmp_path):
        f1 = tmp_path / "a.tsv"
        f2 = tmp_path / "b.tsv"
        f1.write_text("u\tyou\n", encoding="utf-8")
        f2.write_text("im\tI'm\n", encoding="utf-8")
        source = UserLexiconSource(paths={"en": [str(f1), str(f2)]})
        entries = list(source.iter_entries("en"))
        assert len(entries) == 2

    def test_available_languages(self):
        source = UserLexiconSource(paths={"en": "a.tsv", "vi": "b.tsv"})
        assert sorted(source.available_languages()) == ["en", "vi"]

    def test_missing_file_skipped(self, tmp_path):
        source = UserLexiconSource(paths={"en": str(tmp_path / "missing.tsv")})
        entries = list(source.iter_entries("en"))
        assert entries == []


# ---------------------------------------------------------------------------
# HunspellVocabSource
# ---------------------------------------------------------------------------

class TestHunspellVocabSource:
    def _write_dic(self, path, words, header=True):
        """Write a Hunspell .dic file."""
        with open(path, "w", encoding="utf-8") as f:
            if header:
                f.write(f"{len(words)}\n")
            for w in words:
                f.write(f"{w}\n")

    def test_basic_dic_parsing(self, tmp_path):
        en_dir = tmp_path / "en"
        en_dir.mkdir()
        self._write_dic(str(en_dir / "en.dic"), ["hello", "world", "test"])
        source = HunspellVocabSource(hunspell_dir=str(tmp_path))
        entries = list(source.iter_entries("en"))
        assert len(entries) == 3
        assert entries[0] == RawEntry("hello", "hello", 1.0)

    def test_strips_affix_flags(self, tmp_path):
        en_dir = tmp_path / "en"
        en_dir.mkdir()
        self._write_dic(str(en_dir / "en.dic"), [
            "hello/MS",
            "world/D",
            "running/GS",
        ])
        source = HunspellVocabSource(hunspell_dir=str(tmp_path))
        entries = list(source.iter_entries("en"))
        words = [e.raw for e in entries]
        assert "hello" in words
        assert "world" in words
        assert "running" in words
        # No flags in output
        assert all("/" not in e.raw for e in entries)

    def test_skips_punctuation_only(self, tmp_path):
        en_dir = tmp_path / "en"
        en_dir.mkdir()
        self._write_dic(str(en_dir / "en.dic"), ["hello", "...", "---", "ok"])
        source = HunspellVocabSource(hunspell_dir=str(tmp_path))
        entries = list(source.iter_entries("en"))
        words = [e.raw for e in entries]
        assert "hello" in words
        assert "ok" in words
        assert "..." not in words
        assert "---" not in words

    def test_deduplicates_case(self, tmp_path):
        en_dir = tmp_path / "en"
        en_dir.mkdir()
        self._write_dic(str(en_dir / "en.dic"), ["Hello", "hello", "HELLO"])
        source = HunspellVocabSource(hunspell_dir=str(tmp_path))
        entries = list(source.iter_entries("en"))
        assert len(entries) == 1

    def test_available_languages(self, tmp_path):
        for lang in ["en", "de"]:
            d = tmp_path / lang
            d.mkdir()
            self._write_dic(str(d / f"{lang}.dic"), ["test"])
        source = HunspellVocabSource(hunspell_dir=str(tmp_path))
        assert sorted(source.available_languages()) == ["de", "en"]

    def test_explicit_paths(self, tmp_path):
        f = tmp_path / "custom.dic"
        self._write_dic(str(f), ["word1", "word2"])
        source = HunspellVocabSource(paths={"en": str(f)})
        entries = list(source.iter_entries("en"))
        assert len(entries) == 2

    def test_missing_file_skipped(self, tmp_path):
        source = HunspellVocabSource(paths={"en": str(tmp_path / "missing.dic")})
        entries = list(source.iter_entries("en"))
        assert entries == []

    def test_merge_into_normdict_as_vocab(self, tmp_path):
        """HunspellVocabSource should populate vocab, not entries."""
        en_dir = tmp_path / "en"
        en_dir.mkdir()
        self._write_dic(str(en_dir / "en.dic"), ["hello", "world"])
        source = HunspellVocabSource(hunspell_dir=str(tmp_path))
        nd = NormDict("en")
        nd.merge_vocab_source(source)

        assert nd.is_known("hello")
        assert nd.is_known("world")
        assert len(nd.entries) == 0  # no normalization entries

    def test_no_header_line(self, tmp_path):
        """Handle .dic files without the word-count header."""
        en_dir = tmp_path / "en"
        en_dir.mkdir()
        # Write without header
        self._write_dic(str(en_dir / "en.dic"), ["hello", "world"], header=False)
        source = HunspellVocabSource(hunspell_dir=str(tmp_path))
        entries = list(source.iter_entries("en"))
        # "hello" and "world" should both be found
        words = [e.raw for e in entries]
        assert "hello" in words
        assert "world" in words


# ---------------------------------------------------------------------------
# LlmGeneratedSource
# ---------------------------------------------------------------------------

class TestLlmGeneratedSource:
    def test_vocabulary_format(self, tmp_path):
        """Reads JSONL with word/meanings format as vocabulary entries."""
        f = tmp_path / "vi.jsonl"
        lines = [
            json.dumps({"word_id": 1, "word": "và", "meanings": [{"definition": "and", "example": "A và B"}]}),
            json.dumps({"word_id": 2, "word": "của", "meanings": [{"definition": "of", "example": "sách của tôi"}]}),
        ]
        f.write_text("\n".join(lines) + "\n", encoding="utf-8")

        source = LlmGeneratedSource(paths={"vi": str(f)})
        entries = list(source.iter_entries("vi"))
        assert len(entries) == 2
        assert entries[0] == RawEntry("và", "và", 1.0)
        assert entries[1] == RawEntry("của", "của", 1.0)

    def test_normalization_format(self, tmp_path):
        """Reads JSONL with raw/norm format as normalization pairs."""
        f = tmp_path / "en.jsonl"
        lines = [
            json.dumps({"raw": "u", "norm": "you", "confidence": 0.95}),
            json.dumps({"raw": "gonna", "norm": "going to"}),
        ]
        f.write_text("\n".join(lines) + "\n", encoding="utf-8")

        source = LlmGeneratedSource(paths={"en": str(f)})
        entries = list(source.iter_entries("en"))
        assert len(entries) == 2
        assert entries[0] == RawEntry("u", "you", 0.95)
        assert entries[1] == RawEntry("gonna", "going to", 1.0)

    def test_mixed_format(self, tmp_path):
        """Auto-detects format per-entry, supporting mixed files."""
        f = tmp_path / "en.jsonl"
        lines = [
            json.dumps({"word_id": 1, "word": "hello"}),
            json.dumps({"raw": "u", "norm": "you"}),
        ]
        f.write_text("\n".join(lines) + "\n", encoding="utf-8")

        source = LlmGeneratedSource(paths={"en": str(f)})
        entries = list(source.iter_entries("en"))
        assert len(entries) == 2
        assert entries[0].raw == "hello"
        assert entries[0].norm == "hello"
        assert entries[1].raw == "u"
        assert entries[1].norm == "you"

    def test_skips_malformed_lines(self, tmp_path):
        f = tmp_path / "en.jsonl"
        f.write_text(
            '{"word": "hello"}\n'
            'not valid json\n'
            '{"word": "world"}\n',
            encoding="utf-8",
        )
        source = LlmGeneratedSource(paths={"en": str(f)})
        entries = list(source.iter_entries("en"))
        assert len(entries) == 2

    def test_skips_empty_words(self, tmp_path):
        f = tmp_path / "en.jsonl"
        lines = [
            json.dumps({"word": ""}),
            json.dumps({"word": "hello"}),
            json.dumps({"raw": "", "norm": "you"}),
        ]
        f.write_text("\n".join(lines) + "\n", encoding="utf-8")
        source = LlmGeneratedSource(paths={"en": str(f)})
        entries = list(source.iter_entries("en"))
        assert len(entries) == 1
        assert entries[0].raw == "hello"

    def test_auto_discover_from_dir(self, tmp_path):
        f = tmp_path / "vi.jsonl"
        f.write_text(
            json.dumps({"word": "xin"}) + "\n",
            encoding="utf-8",
        )
        source = LlmGeneratedSource(dict_dir=str(tmp_path))
        assert "vi" in source.available_languages()
        entries = list(source.iter_entries("vi"))
        assert len(entries) == 1

    def test_missing_file_skipped(self, tmp_path):
        source = LlmGeneratedSource(paths={"en": str(tmp_path / "missing.jsonl")})
        entries = list(source.iter_entries("en"))
        assert entries == []

    def test_tier_is_4(self):
        source = LlmGeneratedSource(paths={"en": "fake.jsonl"})
        assert source.tier == 4

    def test_merge_vocab_into_normdict(self, tmp_path):
        """Vocabulary-format JSONL merged via merge_vocab_source."""
        f = tmp_path / "vi.jsonl"
        lines = [
            json.dumps({"word_id": 1, "word": "xin"}),
            json.dumps({"word_id": 2, "word": "chào"}),
        ]
        f.write_text("\n".join(lines) + "\n", encoding="utf-8")

        source = LlmGeneratedSource(paths={"vi": str(f)})
        nd = NormDict("vi")
        nd.merge_vocab_source(source)

        assert nd.is_known("xin")
        assert nd.is_known("chào")
        assert len(nd.entries) == 0


# ---------------------------------------------------------------------------
# Integration: source → NormDict
# ---------------------------------------------------------------------------

class TestSourceIntegration:
    def test_multilexnorm_merge_into_normdict(self, tmp_path):
        """Full flow: .norm file → MultiLexNormSource → NormDict."""
        p = tmp_path / "train.norm"
        _write_norm_file(str(p), [
            [("u", "you"), ("u", "you"), ("u", "ur")],
            [("gonna", "going to")],
        ])
        source = MultiLexNormSource(paths={"en": [str(p)]})
        nd = NormDict("en")
        nd.merge_source(source)

        assert nd.entries["u"].norm == "you"  # most frequent
        assert nd.entries["u"].count == 2
        assert nd.entries["u"].total == 3
        assert nd.entries["gonna"].norm == "going to"

    def test_user_lexicon_overrides_lower_tier(self, tmp_path):
        """Curated (tier 1) entries override benchmark (tier 2)."""
        norm_file = tmp_path / "train.norm"
        _write_norm_file(str(norm_file), [
            [("u", "you")],
        ])
        lex_file = tmp_path / "custom.tsv"
        lex_file.write_text("u\tyour\n", encoding="utf-8")

        nd = NormDict("en")
        # Merge benchmark first (tier 2)
        mlnorm_src = MultiLexNormSource(paths={"en": [str(norm_file)]})
        nd.merge_source(mlnorm_src, conflict="tier_priority")
        # Then curated (tier 1) overrides
        user_src = UserLexiconSource(paths={"en": str(lex_file)})
        nd.merge_source(user_src, conflict="tier_priority")

        assert nd.entries["u"].norm == "your"
        assert nd.entries["u"].tier == 1

    def test_llm_normalization_pairs_not_discarded(self, tmp_path):
        """LLM-generated normalization pairs must create dict entries,
        not be silently discarded as vocabulary-only."""
        f = tmp_path / "en.jsonl"
        lines = [
            json.dumps({"raw": "u", "norm": "you", "confidence": 0.9}),
            json.dumps({"raw": "gonna", "norm": "going to", "confidence": 0.8}),
        ]
        f.write_text("\n".join(lines) + "\n", encoding="utf-8")

        from mlnorm.dict_build import build_dict
        source = LlmGeneratedSource(paths={"en": str(f)})
        nd = build_dict("en", [source])

        # Normalization pairs must appear as entries, not just vocab
        assert "u" in nd.entries
        assert nd.entries["u"].norm == "you"
        assert nd.entries["u"].count == pytest.approx(0.9)
        assert "gonna" in nd.entries
        assert nd.entries["gonna"].norm == "going to"


# ---------------------------------------------------------------------------
# Explicit inputs never reach the resource manager
# ---------------------------------------------------------------------------

def _hunspell_file(path, words):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{len(words)}\n" + "".join(f"{w}\n" for w in words), encoding="utf-8")


def _wortschatz_file(path, words):
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_wortschatz_words(str(path), [(i, w, 10) for i, w in enumerate(words, 1)])


def _llm_file(path, words):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"word": w}) + "\n" for w in words), encoding="utf-8")


#: class, directory keyword, file writer, a language's file inside a directory,
#: resource id of the installed default
SOURCES = {
    "hunspell": (HunspellVocabSource, "hunspell_dir", _hunspell_file,
                 lambda d, lang: d / lang / f"{lang}.dic", "hunspell"),
    "wortschatz": (WortschatzFreqSource, "wortschatz_dir", _wortschatz_file,
                   lambda d, lang: d / lang / f"{lang}_news-words.txt", "wortschatz"),
    "llm_generated": (LlmGeneratedSource, "dict_dir", _llm_file,
                      lambda d, lang: d / f"{lang}.jsonl", "dict"),
}


@pytest.fixture
def no_resource_lookup(monkeypatch):
    """Any resource-manager lookup fails the test, even under network policy auto."""
    monkeypatch.setenv("MLNORM_NETWORK_POLICY", "auto")
    calls = []

    def refuse(name, **kwargs):
        calls.append(name)
        raise AssertionError(f"implicit resource lookup: {name!r}")
    monkeypatch.setattr("mlnorm.resource_manager.get_resource_dir", refuse)
    return calls


@pytest.mark.parametrize("name", sorted(SOURCES))
class TestExplicitInputs:
    def test_paths_alone_use_only_those_files(self, tmp_path, no_resource_lookup, name):
        cls, _, write, _, _ = SOURCES[name]
        f = tmp_path / "custom" / "words.txt"
        write(f, ["alpha", "beta"])
        source = cls(paths={"en": str(f)})
        assert source.available_languages() == ["en"]
        assert [e.raw for e in source.iter_entries("en")] == ["alpha", "beta"]
        assert list(source.iter_entries("de")) == []          # no fallback for others
        assert no_resource_lookup == []

    def test_directory_supplies_the_other_languages(self, tmp_path, no_resource_lookup, name):
        cls, dir_kw, write, in_dir, _ = SOURCES[name]
        root = tmp_path / "root"
        write(in_dir(root, "en"), ["from_dir"])
        write(in_dir(root, "de"), ["hallo"])
        explicit = tmp_path / "explicit.txt"
        write(explicit, ["from_paths"])
        source = cls(**{dir_kw: str(root)}, paths={"en": str(explicit)})
        assert source.available_languages() == ["de", "en"]
        assert [e.raw for e in source.iter_entries("en")] == ["from_paths"]
        assert [e.raw for e in source.iter_entries("de")] == ["hallo"]
        assert no_resource_lookup == []

    def test_a_named_language_never_falls_back_to_the_directory(self, tmp_path, no_resource_lookup, name):
        cls, dir_kw, write, in_dir, _ = SOURCES[name]
        root = tmp_path / "root"
        write(in_dir(root, "en"), ["from_dir"])
        write(in_dir(root, "de"), ["hallo"])
        named = tmp_path / "named-but-empty.txt"
        write(named, [])                                       # exists, holds no word
        source = cls(**{dir_kw: str(root)}, paths={"en": str(named)})
        assert list(source.iter_entries("en")) == []            # not the directory's en file
        assert [e.raw for e in source.iter_entries("de")] == ["hallo"]
        assert no_resource_lookup == []

    def test_empty_paths_are_an_explicit_empty_list(self, no_resource_lookup, name):
        source = SOURCES[name][0](paths={})
        assert source.available_languages() == []
        assert list(source.iter_entries("en")) == []
        assert no_resource_lookup == []

    def test_empty_directory_string_is_an_error(self, no_resource_lookup, name):
        cls, dir_kw = SOURCES[name][:2]
        with pytest.raises(ValueError, match=dir_kw):
            cls(**{dir_kw: ""})
        assert no_resource_lookup == []

    def test_installed_resource_only_without_inputs(self, tmp_path, monkeypatch, name):
        cls, _, write, in_dir, resource = SOURCES[name]
        installed = tmp_path / "installed"
        write(in_dir(installed, "en"), ["installed"])
        calls = []

        def fake(requested, **kwargs):
            calls.append(requested)
            return installed
        monkeypatch.setattr("mlnorm.resource_manager.get_resource_dir", fake)
        source = cls()
        assert calls == [resource]
        assert source.available_languages() == ["en"]
        assert [e.raw for e in source.iter_entries("en")] == ["installed"]


def test_llm_empty_file_list_for_a_named_language_is_respected(tmp_path, no_resource_lookup):
    _llm_file(tmp_path / "en.jsonl", ["from_dir"])
    _llm_file(tmp_path / "de.jsonl", ["hallo"])
    source = LlmGeneratedSource(dict_dir=str(tmp_path), paths={"en": []})
    assert list(source.iter_entries("en")) == []                 # en is named: no fallback
    assert [e.raw for e in source.iter_entries("de")] == ["hallo"]
    assert no_resource_lookup == []
