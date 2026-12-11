"""Tests for MfrBackend — table building, save/load, and predict (Phase 2)."""

import json
import os
import tempfile

import pytest

from mlnorm.backend import PredictOptions, _REGISTRY
from mlnorm.backends.mfr import (
    MfrBackend,
    build_mfr_table,
    iter_norm_pairs,
    load_mfr_table,
    save_mfr_table,
)
from mlnorm.models import Token, TokenKind


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_token(text, start=0, end=None):
    return Token(
        text=text,
        kind=TokenKind.WORD,
        start=start,
        end=end if end is not None else start + len(text),
        space_after=True,
    )


def _write_norm_file(path, sentences):
    """Write a .norm file from a list of lists of (raw, norm) pairs."""
    with open(path, "w", encoding="utf-8") as f:
        for sent in sentences:
            for raw, norm in sent:
                f.write(f"{raw}\t{norm}\n")
            f.write("\n")


# ---------------------------------------------------------------------------
# Test iter_norm_pairs
# ---------------------------------------------------------------------------

class TestIterNormPairs:
    def test_basic(self, tmp_path):
        p = tmp_path / "train.norm"
        _write_norm_file(str(p), [
            [("u", "you"), ("ok", "ok")],
            [("gonna", "going to"), ("go", "go")],
        ])
        pairs = list(iter_norm_pairs(str(p)))
        assert pairs == [("u", "you"), ("ok", "ok"), ("gonna", "going to"), ("go", "go")]

    def test_handles_missing_norm_column(self, tmp_path):
        """Lines with no tab → norm defaults to raw (identity)."""
        p = tmp_path / "train.norm"
        p.write_text("hello\n\n", encoding="utf-8")
        pairs = list(iter_norm_pairs(str(p)))
        assert pairs == [("hello", "hello")]

    def test_merge_encoding(self, tmp_path):
        """Merge tails have empty string as norm."""
        p = tmp_path / "train.norm"
        _write_norm_file(str(p), [
            [("gon", "gonna"), ("na", "")],
        ])
        pairs = list(iter_norm_pairs(str(p)))
        assert pairs == [("gon", "gonna"), ("na", "")]


# ---------------------------------------------------------------------------
# Test build_mfr_table
# ---------------------------------------------------------------------------

class TestBuildMfrTable:
    def test_most_frequent_wins(self, tmp_path):
        p = tmp_path / "train.norm"
        _write_norm_file(str(p), [
            [("u", "you")],
            [("u", "you")],
            [("u", "u")],
        ])
        table = build_mfr_table(str(p))
        best, cb, ct = table["u"]
        assert best == "you"
        assert cb == 2
        assert ct == 3

    def test_identity_token(self, tmp_path):
        p = tmp_path / "train.norm"
        _write_norm_file(str(p), [
            [("hello", "hello"), ("hello", "hello")],
        ])
        table = build_mfr_table(str(p))
        best, cb, ct = table["hello"]
        assert best == "hello"
        assert cb == 2
        assert ct == 2

    def test_split_encoding(self, tmp_path):
        """Split: gonna → 'going to' (space-joined in norm column)."""
        p = tmp_path / "train.norm"
        _write_norm_file(str(p), [
            [("gonna", "going to")],
        ])
        table = build_mfr_table(str(p))
        best, cb, ct = table["gonna"]
        assert best == "going to"

    def test_merge_tail_empty(self, tmp_path):
        """Merge tail: na → '' (empty string)."""
        p = tmp_path / "train.norm"
        _write_norm_file(str(p), [
            [("gon", "gonna"), ("na", "")],
        ])
        table = build_mfr_table(str(p))
        best, _, _ = table["na"]
        assert best == ""

    def test_empty_file(self, tmp_path):
        p = tmp_path / "train.norm"
        p.write_text("", encoding="utf-8")
        table = build_mfr_table(str(p))
        assert table == {}

    def test_tie_breaking(self, tmp_path):
        """When two norms tie, Counter.most_common picks one deterministically."""
        p = tmp_path / "train.norm"
        _write_norm_file(str(p), [
            [("x", "a")],
            [("x", "b")],
        ])
        table = build_mfr_table(str(p))
        best, cb, ct = table["x"]
        assert best in ("a", "b")
        assert cb == 1
        assert ct == 2


# ---------------------------------------------------------------------------
# Test save/load round-trip
# ---------------------------------------------------------------------------

class TestSaveLoadTable:
    def test_round_trip(self, tmp_path):
        table = {
            "u": ("you", 10, 12),
            "gonna": ("going to", 5, 5),
            "na": ("", 3, 4),
            "hello": ("hello", 20, 20),
        }
        path = str(tmp_path / "mfr_en.json")
        save_mfr_table(table, path)
        loaded = load_mfr_table(path)
        assert loaded == table

    def test_json_structure(self, tmp_path):
        table = {"u": ("you", 10, 12)}
        path = str(tmp_path / "mfr_en.json")
        save_mfr_table(table, path)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        assert data == {"u": ["you", 10, 12]}

    def test_unicode_round_trip(self, tmp_path):
        """Non-ASCII tokens survive save/load."""
        table = {"đến": ("đến", 5, 5), "cafe": ("cà phê", 3, 4)}
        path = str(tmp_path / "mfr_vi.json")
        save_mfr_table(table, path)
        loaded = load_mfr_table(path)
        assert loaded == table


# ---------------------------------------------------------------------------
# Test MfrBackend attributes & registration
# ---------------------------------------------------------------------------

class TestMfrBackendAttributes:
    def test_name(self):
        b = MfrBackend()
        assert b.name == "mfr"

    def test_capabilities(self):
        b = MfrBackend()
        cap = b.capabilities
        assert cap.granularity == "token"
        assert cap.provides_scores is True
        assert cap.provides_candidates is False
        assert cap.supports_context is False
        assert cap.requires_network is False
        assert cap.deterministic is True
        assert cap.languages is None

    def test_registered(self):
        assert "mfr" in _REGISTRY
        assert _REGISTRY["mfr"] is MfrBackend

    def test_supports_all_languages(self):
        b = MfrBackend()
        assert b.supports("en")
        assert b.supports("vi")
        assert b.supports("xx")


# ---------------------------------------------------------------------------
# Test MfrBackend.predict
# ---------------------------------------------------------------------------

class TestMfrBackendPredict:
    def _build_backend(self, tmp_path, table):
        path = str(tmp_path / "mfr_en.json")
        save_mfr_table(table, path)
        return MfrBackend(table_paths={"en": path})

    def test_seen_token_returns_best(self, tmp_path):
        b = self._build_backend(tmp_path, {"u": ("you", 10, 12)})
        sentences = [[_make_token("u")]]
        result = b.predict(sentences, "en", PredictOptions())

        assert len(result) == 1
        assert len(result[0]) == 1
        pred = result[0][0]
        assert pred.output == "you"
        assert pred.score == pytest.approx(10 / 12)
        assert pred.candidates[0].source == "lookup"
        assert pred.backend == "mfr"

    def test_unseen_token_returns_copy(self, tmp_path):
        b = self._build_backend(tmp_path, {"u": ("you", 10, 12)})
        sentences = [[_make_token("xyz")]]
        result = b.predict(sentences, "en", PredictOptions())

        pred = result[0][0]
        assert pred.output == "xyz"
        assert pred.score == 0.0
        assert pred.candidates[0].source == "copy"

    def test_identity_token(self, tmp_path):
        b = self._build_backend(tmp_path, {"hello": ("hello", 20, 20)})
        sentences = [[_make_token("hello")]]
        result = b.predict(sentences, "en", PredictOptions())

        pred = result[0][0]
        assert pred.output == "hello"
        assert pred.score == pytest.approx(1.0)
        assert pred.candidates[0].source == "lookup"

    def test_split_output(self, tmp_path):
        b = self._build_backend(tmp_path, {"gonna": ("going to", 5, 5)})
        sentences = [[_make_token("gonna")]]
        result = b.predict(sentences, "en", PredictOptions())

        assert result[0][0].output == "going to"

    def test_merge_tail_empty_output(self, tmp_path):
        b = self._build_backend(tmp_path, {"na": ("", 3, 4)})
        sentences = [[_make_token("na")]]
        result = b.predict(sentences, "en", PredictOptions())

        assert result[0][0].output == ""

    def test_multiple_sentences(self, tmp_path):
        table = {"u": ("you", 10, 12), "ok": ("okay", 5, 8)}
        b = self._build_backend(tmp_path, table)
        sentences = [
            [_make_token("u", 0, 1)],
            [_make_token("ok", 0, 2), _make_token("xyz", 3, 6)],
        ]
        result = b.predict(sentences, "en", PredictOptions())

        assert len(result) == 2
        assert result[0][0].output == "you"
        assert result[1][0].output == "okay"
        assert result[1][1].output == "xyz"  # unseen → copy

    def test_token_index_alignment(self, tmp_path):
        table = {"a": ("A", 1, 1), "b": ("B", 1, 1), "c": ("C", 1, 1)}
        b = self._build_backend(tmp_path, table)
        sentences = [[_make_token("a", 0), _make_token("b", 2), _make_token("c", 4)]]
        result = b.predict(sentences, "en", PredictOptions())

        for i, pred in enumerate(result[0]):
            assert pred.token_index == i

    def test_empty_sentences(self, tmp_path):
        b = self._build_backend(tmp_path, {"x": ("y", 1, 1)})
        result = b.predict([], "en", PredictOptions())
        assert result == []

    def test_empty_sentence(self, tmp_path):
        b = self._build_backend(tmp_path, {"x": ("y", 1, 1)})
        result = b.predict([[]], "en", PredictOptions())
        assert len(result) == 1
        assert result[0] == []


# ---------------------------------------------------------------------------
# Test MfrBackend table resolution
# ---------------------------------------------------------------------------

class TestMfrBackendTableResolution:
    def test_table_dir_convention(self, tmp_path):
        table = {"hi": ("hi", 1, 1)}
        save_mfr_table(table, str(tmp_path / "mfr_en.json"))
        b = MfrBackend(table_dir=str(tmp_path))
        result = b.predict([[_make_token("hi")]], "en", PredictOptions())
        assert result[0][0].output == "hi"

    def test_table_paths_takes_precedence(self, tmp_path):
        table1 = {"hi": ("hello", 1, 1)}
        table2 = {"hi": ("hey", 1, 1)}
        path1 = str(tmp_path / "mfr_en.json")
        path2 = str(tmp_path / "custom.json")
        save_mfr_table(table1, path1)
        save_mfr_table(table2, path2)

        b = MfrBackend(table_dir=str(tmp_path), table_paths={"en": path2})
        result = b.predict([[_make_token("hi")]], "en", PredictOptions())
        assert result[0][0].output == "hey"  # custom path wins

    def test_missing_table_raises(self):
        b = MfrBackend()
        with pytest.raises(FileNotFoundError, match="No MFR table or NormDict found"):
            b.predict([[_make_token("hi")]], "xx_nonexistent", PredictOptions())

    def test_load_idempotent(self, tmp_path):
        table = {"hi": ("hi", 1, 1)}
        save_mfr_table(table, str(tmp_path / "mfr_en.json"))
        b = MfrBackend(table_dir=str(tmp_path))
        b.load("en")
        b.load("en")  # second call is a no-op
        assert len(b._tables) == 1

    def test_unload(self, tmp_path):
        table = {"hi": ("hi", 1, 1)}
        save_mfr_table(table, str(tmp_path / "mfr_en.json"))
        b = MfrBackend(table_dir=str(tmp_path))
        b.load("en")
        assert "en" in b._tables
        b.unload("en")
        assert "en" not in b._tables


# ---------------------------------------------------------------------------
# Test MfrBackend with NormDict (vocabulary-aware confidence)
# ---------------------------------------------------------------------------

class TestMfrBackendNormDict:
    def _build_normdict_backend(self, tmp_path, entries, vocab_words=None):
        """Build an MfrBackend backed by a NormDict file."""
        from mlnorm.dictionary import DictEntry, NormDict

        nd = NormDict("en")
        for raw, (norm, count, total) in entries.items():
            nd.entries[raw] = DictEntry(norm, count, total, tier=2)
        for word in (vocab_words or []):
            nd.add_vocab(word, freq=1000)

        path = str(tmp_path / "en.normdict.json")
        nd.save(path)
        return MfrBackend(normdict_paths={"en": path})

    def test_normdict_strips_identity_entries(self, tmp_path):
        """Identity entries are not in the MFR table when loaded from NormDict."""
        b = self._build_normdict_backend(tmp_path, {
            "u": ("you", 10, 12),
            "hello": ("hello", 50, 50),  # identity
        })
        b.load("en")
        assert "u" in b._tables["en"]
        assert "hello" not in b._tables["en"]  # identity stripped

    def test_known_word_gets_high_confidence(self, tmp_path):
        """Token recognized by NormDict vocabulary returns score 1.0."""
        b = self._build_normdict_backend(
            tmp_path,
            entries={"u": ("you", 10, 12)},
            vocab_words=["hello", "world"],
        )
        sentences = [[_make_token("hello")]]
        result = b.predict(sentences, "en", PredictOptions())

        pred = result[0][0]
        assert pred.output == "hello"
        assert pred.score == 1.0
        assert pred.candidates[0].source == "known"

    def test_unknown_word_gets_zero_confidence(self, tmp_path):
        """Token NOT in table or vocabulary returns score 0.0."""
        b = self._build_normdict_backend(
            tmp_path,
            entries={"u": ("you", 10, 12)},
            vocab_words=["hello"],
        )
        sentences = [[_make_token("xyzzy")]]
        result = b.predict(sentences, "en", PredictOptions())

        pred = result[0][0]
        assert pred.output == "xyzzy"
        assert pred.score == 0.0
        assert pred.candidates[0].source == "copy"

    def test_table_entry_takes_precedence_over_vocab(self, tmp_path):
        """A normalization entry in the MFR table takes precedence over vocab."""
        b = self._build_normdict_backend(
            tmp_path,
            entries={"u": ("you", 10, 12)},
            vocab_words=["u"],  # also in vocab
        )
        sentences = [[_make_token("u")]]
        result = b.predict(sentences, "en", PredictOptions())

        pred = result[0][0]
        assert pred.output == "you"  # normalization, not copy
        assert pred.candidates[0].source == "lookup"

    def test_norm_targets_known_via_vocabulary(self, tmp_path):
        """Norm targets (e.g. 'you') become known words via NormDict load."""
        b = self._build_normdict_backend(
            tmp_path,
            entries={"u": ("you", 10, 12)},
        )
        # "you" is a norm target → should be marked as known
        sentences = [[_make_token("you")]]
        result = b.predict(sentences, "en", PredictOptions())

        pred = result[0][0]
        assert pred.output == "you"
        assert pred.score == 1.0
        assert pred.candidates[0].source == "known"

    def test_unload_clears_normdict(self, tmp_path):
        """Unloading a language clears both table and NormDict reference."""
        b = self._build_normdict_backend(
            tmp_path,
            entries={"u": ("you", 10, 12)},
            vocab_words=["hello"],
        )
        b.load("en")
        assert "en" in b._tables
        assert "en" in b._normdicts
        b.unload("en")
        assert "en" not in b._tables
        assert "en" not in b._normdicts


# ---------------------------------------------------------------------------
# Test mfr-build CLI (integration)
# ---------------------------------------------------------------------------

class TestMfrBuildCLI:
    def test_mfr_build_command(self, tmp_path):
        from mlnorm.cli import main

        norm_file = tmp_path / "train.norm"
        _write_norm_file(str(norm_file), [
            [("u", "you"), ("ok", "ok")],
            [("u", "you"), ("gonna", "going to")],
        ])
        output_file = tmp_path / "mfr_en.json"

        main([
            "mfr-build",
            "--lang", "en",
            "--train", str(norm_file),
            "--output", str(output_file),
        ])

        assert output_file.exists()
        table = load_mfr_table(str(output_file))
        assert table["u"] == ("you", 2, 2)
        assert table["ok"] == ("ok", 1, 1)
        assert table["gonna"] == ("going to", 1, 1)


# ---------------------------------------------------------------------------
# copy_score semantics
# ---------------------------------------------------------------------------

class TestMfrCopyScore:
    """
    MFR only knows the identity's frequency when the identity *is* the most
    frequent form. Reporting 0.0 otherwise would silently turn
    ``abstain_margin`` into an absolute threshold.
    """

    def _predict(self, table, token_text):
        import json
        import tempfile
        import os
        from mlnorm.backend import PredictOptions
        from mlnorm.backends.mfr import MfrBackend
        from mlnorm.models import Token, TokenKind

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "mfr_en.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(table, f)
            backend = MfrBackend(table_paths={"en": path})
            tok = Token(text=token_text, start=0, end=len(token_text),
                        kind=TokenKind.WORD, space_after=False)
            return backend.predict([[tok]], "en", PredictOptions())[0][0]

    def test_copy_score_unknown_when_best_differs(self):
        pred = self._predict({"u": ["you", 9, 10]}, "u")
        assert pred.output == "you"
        assert pred.copy_score is None

    def test_copy_score_known_when_identity_is_best(self):
        pred = self._predict({"ok": ["ok", 8, 10]}, "ok")
        assert pred.output == "ok"
        assert pred.copy_score == 0.8

    def test_copy_score_zero_for_unseen_token(self):
        pred = self._predict({}, "zzz")
        assert pred.output == "zzz"
        assert pred.copy_score == 0.0

    def test_margin_abstention_inactive_without_copy_score(self):
        """A margin setting cannot silently flip MFR's decision."""
        from mlnorm.backend import PredictOptions, apply_abstention

        pred = self._predict({"u": ["you", 9, 10]}, "u")
        opt = PredictOptions(abstain_margin=0.95)
        result = apply_abstention(pred, "u", opt)
        assert result.output == "you"
        assert result.abstained is False


# ---------------------------------------------------------------------------
# Messages: what to do next, with commands that work from a package install
# ---------------------------------------------------------------------------

class TestMissingDictionaryMessage:
    def test_the_suggested_build_command_works_with_an_empty_cache(
            self, tmp_path, monkeypatch, capsys):
        import re
        import shlex
        from mlnorm.cli import main

        monkeypatch.setenv("MLNORM_NETWORK_POLICY", "offline")
        monkeypatch.setenv("MLNORM_RESOURCES_DIR", str(tmp_path / "empty-resources"))
        monkeypatch.chdir(tmp_path)
        with pytest.raises(FileNotFoundError) as exc:
            MfrBackend().predict([[_make_token("u")]], "en", PredictOptions())
        message = str(exc.value)
        assert "normdict_paths" in message and "--sources multilexnorm" in message
        # This release provides no managed dictionaries: none is offered.
        assert "mlnorm download" not in message and "later release" in message

        # Run the suggested command as written, on a self-written .norm file.
        command = re.search(r"(mlnorm dict-build .*?\.normdict\.json)", message).group(1)
        (tmp_path / "train.norm").write_text("u\tyou\n\n", encoding="utf-8")
        argv = shlex.split(command.replace("/path/to/train.norm", "train.norm"))[1:]
        main(argv)
        built = tmp_path / "en.normdict.json"
        assert built.is_file()
        pred = MfrBackend(normdict_paths={"en": str(built)}).predict(
            [[_make_token("u")]], "en", PredictOptions())[0][0]
        assert pred.output == "you"


def test_policy_error_names_the_cli_build_not_a_checkout_script(tmp_path):
    from mlnorm.dict_build import build_dict
    from mlnorm.dict_provenance import ContaminatedArtifactError
    from mlnorm.dict_sources.multilexnorm import MultiLexNormSource

    norm = tmp_path / "train.norm"
    norm.write_text("u\tyou\n\n", encoding="utf-8")
    nd = build_dict("en", [MultiLexNormSource(paths={"en": [str(norm)]},
                                              observation_policy="independent")])
    path = tmp_path / "en.normdict.json"
    nd.save(str(path))
    backend = MfrBackend(normdict_paths={"en": str(path)},
                         require_observation_policy="context_free_v1")
    with pytest.raises(ContaminatedArtifactError) as exc:
        backend.load("en")
    assert "mlnorm dict-build --observation-policy context_free_v1" in str(exc.value)
    assert "scripts/" not in str(exc.value)


class TestInstalledDictionary:
    """An explicit dictionary wins; an installed one is found offline."""

    @staticmethod
    def _normdict(path, target):
        from mlnorm.dict_build import build_dict
        from mlnorm.dict_sources.multilexnorm import MultiLexNormSource
        norm = path.parent / f"{path.stem}.norm"
        path.parent.mkdir(parents=True, exist_ok=True)
        norm.write_text(f"u\t{target}\n\n", encoding="utf-8")
        build_dict("en", [MultiLexNormSource(paths={"en": [str(norm)]})]).save(str(path))
        return path

    def _install(self, tmp_path, monkeypatch, target="you"):
        monkeypatch.setenv("MLNORM_NETWORK_POLICY", "offline")
        resources = tmp_path / "resources"
        self._normdict(resources / "normdict" / "en.normdict.json", target)
        monkeypatch.setenv("MLNORM_RESOURCES_DIR", str(resources))

    def test_installed_dictionary_is_found_offline(self, tmp_path, monkeypatch):
        self._install(tmp_path, monkeypatch)
        pred = MfrBackend().predict([[_make_token("u")]], "en", PredictOptions())[0][0]
        assert pred.output == "you"

    def test_explicit_dictionary_wins_over_the_installed_one(self, tmp_path, monkeypatch):
        self._install(tmp_path, monkeypatch, target="you")
        mine = self._normdict(tmp_path / "mine" / "en.normdict.json", "ya")
        backend = MfrBackend(normdict_paths={"en": str(mine)})
        assert backend.predict([[_make_token("u")]], "en", PredictOptions())[0][0].output == "ya"
