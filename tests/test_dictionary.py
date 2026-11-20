"""Tests for the unified dictionary module (NormDict, DictEntry)."""

import json
import math

import pytest

from mlnorm.dictionary import DictEntry, MergeStats, NormDict


# ---------------------------------------------------------------------------
# DictEntry
# ---------------------------------------------------------------------------

class TestDictEntry:
    def test_basic_creation(self):
        e = DictEntry(norm="you", count=10, total=12, tier=2)
        assert e.norm == "you"
        assert e.count == 10
        assert e.total == 12
        assert e.tier == 2
        assert e.sources == []
        assert e.alternatives == {}

    def test_with_sources_and_alternatives(self):
        e = DictEntry(
            norm="you", count=10, total=15, tier=2,
            sources=["multilexnorm"], alternatives={"ur": 3, "ya": 2},
        )
        assert e.sources == ["multilexnorm"]
        assert e.alternatives == {"ur": 3, "ya": 2}


# ---------------------------------------------------------------------------
# NormDict — core API
# ---------------------------------------------------------------------------

class TestNormDictLookup:
    def test_lookup_existing(self):
        nd = NormDict("en")
        nd.entries["u"] = DictEntry("you", 10, 12, 2)
        entry = nd.lookup("u")
        assert entry is not None
        assert entry.norm == "you"

    def test_lookup_missing(self):
        nd = NormDict("en")
        assert nd.lookup("xyz") is None

    def test_is_known_from_known_words(self):
        nd = NormDict("en")
        nd.known_words.add("hello")
        assert nd.is_known("hello") is True
        assert nd.is_known("Hello") is True  # case-insensitive
        assert nd.is_known("xyz") is False

    def test_is_known_from_word_freqs(self):
        nd = NormDict("en")
        nd.word_freqs["world"] = 100
        assert nd.is_known("world") is True

    def test_is_known_low_freq_not_known(self):
        nd = NormDict("en")
        nd.word_freqs["hapax"] = 1  # below min_freq=2
        assert nd.is_known("hapax") is False

    def test_freq_score_known_word(self):
        nd = NormDict("en")
        nd.word_freqs["the"] = 1000000
        nd._max_log_freq = math.log1p(1000000)
        score = nd.freq_score("the")
        assert 0.9 < score <= 1.0

    def test_freq_score_oov(self):
        nd = NormDict("en")
        nd._max_log_freq = math.log1p(1000)
        assert nd.freq_score("xyzzy") == -5.0

    def test_freq_score_dict_only(self):
        nd = NormDict("en")
        nd.known_words.add("rare")
        nd._max_log_freq = math.log1p(1000)
        assert nd.freq_score("rare") == 0.0


# ---------------------------------------------------------------------------
# NormDict — add_entry and conflict resolution
# ---------------------------------------------------------------------------

class TestNormDictAddEntry:
    def test_add_new_entry(self):
        nd = NormDict("en")
        nd.add_entry("u", "you", source="mlnorm", tier=2)
        assert "u" in nd.entries
        assert nd.entries["u"].norm == "you"
        assert nd.entries["u"].sources == ["mlnorm"]

    def test_add_same_norm_increments_count(self):
        nd = NormDict("en")
        nd.add_entry("u", "you", source="mlnorm", tier=2)
        nd.add_entry("u", "you", source="other", tier=2)
        assert nd.entries["u"].count == 2
        assert nd.entries["u"].total == 2

    def test_conflict_weighted_higher_count_wins(self):
        nd = NormDict("en")
        # First norm: "you" with count 1
        nd.add_entry("u", "you", weight=1, tier=2, conflict="weighted")
        # Second norm: "your" with count 3 (same tier, higher count wins)
        for _ in range(3):
            nd.add_entry("u", "your", weight=1, tier=2, conflict="weighted")
        assert nd.entries["u"].norm == "your"
        assert "you" in nd.entries["u"].alternatives

    def test_conflict_tier_priority_higher_tier_wins(self):
        nd = NormDict("en")
        nd.add_entry("u", "you", tier=3, conflict="tier_priority")
        nd.add_entry("u", "your", tier=1, conflict="tier_priority")
        # tier 1 (curated) beats tier 3 (mined)
        assert nd.entries["u"].norm == "your"
        assert nd.entries["u"].tier == 1
        assert "you" in nd.entries["u"].alternatives

    def test_conflict_tier_priority_lower_tier_becomes_alternative(self):
        nd = NormDict("en")
        nd.add_entry("u", "you", tier=1, conflict="tier_priority")
        nd.add_entry("u", "ur", tier=3, conflict="tier_priority")
        # tier 1 stays, tier 3 becomes alternative
        assert nd.entries["u"].norm == "you"
        assert "ur" in nd.entries["u"].alternatives

    def test_conflict_weighted_higher_tier_wins_despite_count(self):
        nd = NormDict("en")
        nd.add_entry("u", "you", weight=1, tier=3, conflict="weighted")
        nd.add_entry("u", "your", weight=1, tier=1, conflict="weighted")
        # tier 1 wins even with same count
        assert nd.entries["u"].norm == "your"


# ---------------------------------------------------------------------------
# NormDict — add_vocab
# ---------------------------------------------------------------------------

class TestNormDictAddVocab:
    def test_add_vocab_word(self):
        nd = NormDict("en")
        nd.add_vocab("hello", freq=500)
        assert nd.is_known("hello")
        assert nd.is_known("Hello")  # lowercase variant
        assert nd.word_freqs["hello"] == 500
        assert "hello" not in nd.entries  # no normalization entry

    def test_add_vocab_max_freq_updates(self):
        nd = NormDict("en")
        nd.add_vocab("the", freq=1000000)
        assert nd._max_log_freq == math.log1p(1000000)

    def test_add_vocab_keeps_higher_freq(self):
        nd = NormDict("en")
        nd.add_vocab("the", freq=100)
        nd.add_vocab("the", freq=500)
        assert nd.word_freqs["the"] == 500


# ---------------------------------------------------------------------------
# NormDict — save / load round-trip
# ---------------------------------------------------------------------------

class TestNormDictPersistence:
    def test_save_load_roundtrip(self, tmp_path):
        nd = NormDict("en")
        nd.add_entry("u", "you", source="test", tier=2, weight=10)
        nd.add_entry("gonna", "going to", source="test", tier=2, weight=5)
        nd.add_vocab("hello", freq=1000)
        nd.add_vocab("world", freq=500)

        path = str(tmp_path / "en.normdict.json")
        nd.save(path)

        loaded = NormDict.load(path)
        assert loaded.lang == "en"
        assert len(loaded.entries) == 2
        assert loaded.entries["u"].norm == "you"
        assert loaded.entries["gonna"].norm == "going to"
        assert loaded.is_known("hello")
        assert loaded.is_known("world")

    def test_save_creates_directories(self, tmp_path):
        nd = NormDict("en")
        nd.add_entry("hi", "hello", tier=2)
        path = str(tmp_path / "sub" / "dir" / "en.normdict.json")
        nd.save(path)
        assert NormDict.load(path).entries["hi"].norm == "hello"

    def test_load_preserves_alternatives(self, tmp_path):
        nd = NormDict("en")
        nd.entries["u"] = DictEntry(
            "you", 10, 15, 2,
            sources=["test"], alternatives={"ur": 3, "ya": 2},
        )
        path = str(tmp_path / "en.normdict.json")
        nd.save(path)

        loaded = NormDict.load(path)
        assert loaded.entries["u"].alternatives == {"ur": 3, "ya": 2}

    def test_meta_fields(self, tmp_path):
        nd = NormDict("vi")
        nd.sources_merged = ["multilexnorm", "wortschatz"]
        nd.add_entry("ko", "không", tier=2)
        path = str(tmp_path / "vi.normdict.json")
        nd.save(path)

        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        assert data["_meta"]["lang"] == "vi"
        assert data["_meta"]["sources"] == ["multilexnorm", "wortschatz"]
        assert data["_meta"]["entry_count"] == 1

    def test_vocab_deduplication_in_save(self, tmp_path):
        """Vocab words that are also norm targets should not appear in _vocab."""
        nd = NormDict("en")
        nd.add_entry("u", "you", tier=2)
        nd.add_vocab("you", freq=1000)  # "you" is already a norm target
        nd.add_vocab("hello", freq=500)

        path = str(tmp_path / "en.normdict.json")
        nd.save(path)

        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        # "you" should NOT be in _vocab (already covered by entries)
        assert "you" not in data["_vocab"]
        assert "hello" in data["_vocab"]

    def test_norm_targets_become_known_on_load(self, tmp_path):
        """Loading a NormDict should mark norm targets as known words."""
        nd = NormDict("en")
        nd.add_entry("u", "you", tier=2)
        path = str(tmp_path / "en.normdict.json")
        nd.save(path)

        loaded = NormDict.load(path)
        assert loaded.is_known("you")


# ---------------------------------------------------------------------------
# NormDict — MfrTable round-trip
# ---------------------------------------------------------------------------

class TestNormDictMfrTable:
    def test_to_mfr_table_excludes_identity_by_default(self):
        nd = NormDict("en")
        nd.entries["u"] = DictEntry("you", 47, 50, 2)
        nd.entries["gonna"] = DictEntry("going to", 12, 15, 2)
        nd.entries["hello"] = DictEntry("hello", 100, 100, 2)  # identity

        table = nd.to_mfr_table()
        assert table["u"] == ("you", 47, 50)
        assert table["gonna"] == ("going to", 12, 15)
        assert "hello" not in table  # identity excluded

    def test_to_mfr_table_include_identity(self):
        nd = NormDict("en")
        nd.entries["u"] = DictEntry("you", 47, 50, 2)
        nd.entries["hello"] = DictEntry("hello", 100, 100, 2)

        table = nd.to_mfr_table(include_identity=True)
        assert "u" in table
        assert "hello" in table  # identity included when requested

    def test_from_mfr_table(self):
        table = {
            "u": ("you", 47, 50),
            "gonna": ("going to", 12, 15),
        }
        nd = NormDict.from_mfr_table(table, "en", source="test")
        assert nd.lang == "en"
        assert nd.entries["u"].norm == "you"
        assert nd.entries["u"].count == 47
        assert nd.entries["u"].total == 50
        assert nd.entries["gonna"].norm == "going to"

    def test_roundtrip_mfr_to_normdict_to_mfr(self):
        """from_mfr_table → to_mfr_table strips identity entries."""
        original = {
            "u": ("you", 47, 50),
            "gonna": ("going to", 12, 15),
            "hello": ("hello", 100, 100),
        }
        nd = NormDict.from_mfr_table(original, "en")
        roundtripped = nd.to_mfr_table()
        # Identity entry "hello" is stripped
        assert "u" in roundtripped
        assert "gonna" in roundtripped
        assert "hello" not in roundtripped

    def test_roundtrip_mfr_to_normdict_to_mfr_include_identity(self):
        """from_mfr_table → to_mfr_table(include_identity=True) is lossless."""
        original = {
            "u": ("you", 47, 50),
            "gonna": ("going to", 12, 15),
            "hello": ("hello", 100, 100),
        }
        nd = NormDict.from_mfr_table(original, "en")
        roundtripped = nd.to_mfr_table(include_identity=True)
        assert roundtripped == original

    def test_roundtrip_through_file(self, tmp_path):
        """MfrTable → NormDict → save → load → MfrTable is lossless for non-identity."""
        original = {
            "u": ("you", 47, 50),
            "gonna": ("going to", 12, 15),
            "im": ("I'm", 30, 32),
        }
        nd = NormDict.from_mfr_table(original, "en")
        path = str(tmp_path / "en.normdict.json")
        nd.save(path)

        loaded = NormDict.load(path)
        roundtripped = loaded.to_mfr_table()
        assert roundtripped == original  # all non-identity, so identical


# ---------------------------------------------------------------------------
# NormDict — summary and repr
# ---------------------------------------------------------------------------

class TestNormDictRepr:
    def test_repr(self):
        nd = NormDict("en")
        nd.entries["u"] = DictEntry("you", 10, 12, 2)
        nd.known_words.add("hello")
        r = repr(nd)
        assert "en" in r
        assert "1" in r  # 1 entry

    def test_summary(self):
        nd = NormDict("en")
        nd.entries["u"] = DictEntry("you", 10, 12, 2)
        nd.entries["hello"] = DictEntry("hello", 50, 50, 2)  # identity
        nd.sources_merged = ["test"]
        s = nd.summary()
        assert "1 norm" in s
        assert "1 identity" in s


# ---------------------------------------------------------------------------
# Float weight support (fix for int truncation bug)
# ---------------------------------------------------------------------------

class TestFloatWeight:
    def test_fractional_weight_preserved(self):
        """Weight < 1.0 must not be truncated to 0."""
        nd = NormDict("en")
        nd.add_entry("u", "you", weight=0.8, source="llm", tier=4)
        assert nd.entries["u"].count == 0.8
        assert nd.entries["u"].total == 0.8

    def test_fractional_weight_accumulates(self):
        nd = NormDict("en")
        nd.add_entry("u", "you", weight=0.5, tier=4)
        nd.add_entry("u", "you", weight=0.3, tier=4)
        assert abs(nd.entries["u"].count - 0.8) < 1e-9
        assert abs(nd.entries["u"].total - 0.8) < 1e-9

    def test_mfr_confidence_with_fractional_weight(self):
        """cb/ct must not cause ZeroDivisionError with fractional weights."""
        nd = NormDict("en")
        nd.add_entry("u", "you", weight=0.8, tier=4)
        table = nd.to_mfr_table()
        best, cb, ct = table["u"]
        assert best == "you"
        assert cb / ct == pytest.approx(1.0)

    def test_float_weight_roundtrip(self, tmp_path):
        """Float weights survive save/load cycle."""
        nd = NormDict("en")
        nd.add_entry("u", "you", weight=0.95, tier=4, source="llm")
        path = str(tmp_path / "en.normdict.json")
        nd.save(path)

        loaded = NormDict.load(path)
        assert loaded.entries["u"].count == pytest.approx(0.95)
        assert loaded.entries["u"].total == pytest.approx(0.95)

    def test_alternatives_float(self):
        """Alternative counts should also be float."""
        nd = NormDict("en")
        nd.add_entry("u", "you", weight=0.8, tier=4, conflict="weighted")
        nd.add_entry("u", "ya", weight=0.3, tier=4, conflict="weighted")
        assert nd.entries["u"].alternatives["ya"] == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# Version validation on load
# ---------------------------------------------------------------------------

class TestVersionValidation:
    def test_load_rejects_future_version(self, tmp_path):
        """Loading a file with a higher version must raise ValueError."""
        path = str(tmp_path / "future.normdict.json")
        data = {
            "_meta": {"lang": "en", "version": 999},
            "entries": {},
            "_vocab": {},
        }
        with open(path, "w") as f:
            json.dump(data, f)

        with pytest.raises(ValueError, match="version 999"):
            NormDict.load(path)

    def test_load_accepts_current_version(self, tmp_path):
        """Loading a file with the current version should succeed."""
        nd = NormDict("en")
        nd.add_entry("u", "you", tier=2)
        path = str(tmp_path / "en.normdict.json")
        nd.save(path)
        loaded = NormDict.load(path)
        assert loaded.entries["u"].norm == "you"

    def test_load_accepts_older_version(self, tmp_path):
        """Loading a file with an older version should succeed with warning."""
        path = str(tmp_path / "old.normdict.json")
        data = {
            "_meta": {"lang": "en", "version": 1},
            "entries": {"u": {"norm": "you", "count": 10, "total": 12}},
            "_vocab": {},
        }
        with open(path, "w") as f:
            json.dump(data, f)

        loaded = NormDict.load(path)
        assert loaded.entries["u"].norm == "you"

    def test_load_accepts_no_version(self, tmp_path):
        """Loading a file without a version field should succeed."""
        path = str(tmp_path / "noversion.normdict.json")
        data = {
            "_meta": {"lang": "en"},
            "entries": {"u": {"norm": "you", "count": 10, "total": 12}},
            "_vocab": {},
        }
        with open(path, "w") as f:
            json.dump(data, f)

        loaded = NormDict.load(path)
        assert loaded.entries["u"].norm == "you"


# ---------------------------------------------------------------------------
# MergeStats.updated tracking
# ---------------------------------------------------------------------------

class TestMergeStatsUpdated:
    def test_updated_counts_existing_entries(self):
        """stats.updated should count entries that existed before the merge."""
        from mlnorm.dict_sources.base import DictSource, RawEntry

        class FakeSource(DictSource):
            name = "fake"
            tier = 2
            def iter_entries(self, lang):
                yield RawEntry("u", "you", weight=1.0)
                yield RawEntry("gonna", "going to", weight=1.0)
            def available_languages(self):
                return ["en"]

        nd = NormDict("en")
        nd.add_entry("u", "you", weight=5, tier=2, source="prior")

        stats = nd.merge_source(FakeSource())
        # "u" existed and was updated by fake; "gonna" is new
        assert stats.added == 1      # only "gonna" is new
        assert stats.updated == 1    # "u" was updated
