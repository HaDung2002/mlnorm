"""
Regression tests for the pre-tokenized (``.tokens.jsonl``) normalization path.

Each class maps to a finding from the MFR token-normalization audit. The theme
running through them: a run that produced nothing, or that silently changed the
shape of its input, must not look like a successful run.
"""

import json
import os

import pytest

from mlnorm.normalizer import Normalizer
from mlnorm.runners import (
    DEFAULT_BATCH_SENTENCES,
    DEFAULT_BATCH_TOKENS,
    ORDER_SENTENCE_IDX,
    FileReport,
    TokenJsonlError,
    normalize_tokens_dir,
    normalize_tokens_file,
)

# A tiny in-repo dictionary directory keeps these tests independent of the
# bundled resources while still exercising real lookup.
_MAPPINGS = {"u": "you", "wanna": "want to", "gone": ""}


@pytest.fixture
def nz(tmp_path):
    from mlnorm.dictionary import NormDict

    nd = NormDict("en")
    for raw, norm in _MAPPINGS.items():
        nd.add_entry(raw, norm, source="test")
    nd.add_vocab("hello", freq=100)
    d = tmp_path / "dicts"
    d.mkdir()
    nd.save(str(d / "en.normdict.json"))
    return Normalizer(lang="en", backend="mfr",
                      backend_config={"normdict_dir": str(d)})


def _write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return str(path)


def _read(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


# ---------------------------------------------------------------------------
# F02 — a missing input is not a successful run
# ---------------------------------------------------------------------------

class TestMissingInput:
    def test_missing_file_raises(self, nz, tmp_path):
        with pytest.raises(FileNotFoundError):
            normalize_tokens_file(
                nz, str(tmp_path / "nope.jsonl"), str(tmp_path / "o.jsonl"),
                lang="en",
            )

    def test_missing_dir_raises(self, nz, tmp_path):
        with pytest.raises(FileNotFoundError):
            normalize_tokens_dir(
                nz, str(tmp_path / "nope"), str(tmp_path / "out"), lang="en",
            )

    def test_no_match_is_an_error_by_default(self, nz, tmp_path):
        (tmp_path / "in").mkdir()
        with pytest.raises(FileNotFoundError):
            normalize_tokens_dir(
                nz, str(tmp_path / "in"), str(tmp_path / "out"), lang="en",
            )

    def test_no_match_can_be_downgraded(self, nz, tmp_path):
        (tmp_path / "in").mkdir()
        n = normalize_tokens_dir(
            nz, str(tmp_path / "in"), str(tmp_path / "out"), lang="en",
            on_no_match="warn",
        )
        assert n == 0

    def test_missing_dir_distinguishable_from_empty_dir(self, nz, tmp_path):
        """Both used to return 0; they are different situations."""
        (tmp_path / "empty").mkdir()
        with pytest.raises(FileNotFoundError) as absent:
            normalize_tokens_dir(nz, str(tmp_path / "gone"),
                                 str(tmp_path / "o1"), lang="en")
        with pytest.raises(FileNotFoundError) as nomatch:
            normalize_tokens_dir(nz, str(tmp_path / "empty"),
                                 str(tmp_path / "o2"), lang="en")
        assert "directory not found" in str(absent.value)
        assert "No files matching" in str(nomatch.value)


# ---------------------------------------------------------------------------
# F05 — bounded memory, and batching must not change predictions
# ---------------------------------------------------------------------------

class TestBatching:
    def _corpus(self, tmp_path, n=120):
        return _write(tmp_path / "in.jsonl", [
            {"sentence_idx": i, "tokens": ["u", "wanna", "hello", "zzz", "gone"]}
            for i in range(n)
        ])

    @pytest.mark.parametrize(
        "bs,bt", [(DEFAULT_BATCH_SENTENCES, DEFAULT_BATCH_TOKENS),
                  (1, 10**9), (7, 13), (10**9, 10**9)],
    )
    def test_output_is_batch_size_invariant(self, nz, tmp_path, bs, bt):
        src = self._corpus(tmp_path)
        ref = tmp_path / "ref.jsonl"
        normalize_tokens_file(nz, src, str(ref), lang="en")
        out = tmp_path / f"out-{bs}-{bt}.jsonl"
        normalize_tokens_file(nz, src, str(out), lang="en",
                              batch_sentences=bs, batch_tokens=bt)
        assert open(out, "rb").read() == open(ref, "rb").read()

    def test_no_record_is_dropped_at_a_batch_edge(self, nz, tmp_path):
        src = self._corpus(tmp_path, n=101)
        out = tmp_path / "out.jsonl"
        n = normalize_tokens_file(nz, src, str(out), lang="en",
                                  batch_sentences=10, batch_tokens=10**9)
        assert n == 101
        assert [r["sentence_idx"] for r in _read(out)] == list(range(101))

    def test_a_record_longer_than_the_batch_still_processes(self, nz, tmp_path):
        """A single record is the atomic unit; it must not be split or skipped."""
        src = _write(tmp_path / "in.jsonl",
                     [{"sentence_idx": 0, "tokens": ["u"] * 500}])
        out = tmp_path / "out.jsonl"
        normalize_tokens_file(nz, src, str(out), lang="en", batch_tokens=10)
        assert _read(out)[0]["tokens"] == ["you"] * 500

    def test_alignment_can_be_skipped(self, nz):
        out, align = nz.normalize_tokens([["u"]], lang="en",
                                         build_alignment=False)
        assert out == [["you"]]
        assert align == []

    def test_alignment_is_built_by_default(self, nz):
        _, align = nz.normalize_tokens([["u"]], lang="en")
        assert align and align[0]["tokens"]


# ---------------------------------------------------------------------------
# F06 — strip_punct is a policy, and identity tokens can be protected
# ---------------------------------------------------------------------------

class TestStripAndProtect:
    def test_strip_enables_core_lookup(self, nz):
        assert nz.normalize_tokens([["u!"]], lang="en")[0] == [["u!"]]
        assert nz.normalize_tokens(
            [["u!"]], lang="en", strip_punct=True)[0] == [["you!"]]

    @pytest.mark.parametrize(
        "token", ["@u", "#u", "http://u", "www.u", "u@u.com"],
    )
    def test_protect_tokens_preserves_identifiers(self, nz, token):
        stripped = nz.normalize_tokens(
            [[token]], lang="en", strip_punct=True)[0][0][0]
        protected = nz.normalize_tokens(
            [[token]], lang="en", strip_punct=True, protect_tokens=True,
        )[0][0][0]
        assert protected == token
        # Without protection at least the mention/hashtag cases are rewritten.
        if token in ("@u", "#u"):
            assert stripped != token

    def test_protection_does_not_disable_ordinary_stripping(self, nz):
        out, _ = nz.normalize_tokens(
            [["u!", "@u"]], lang="en", strip_punct=True, protect_tokens=True,
        )
        assert out == [["you!", "@u"]]

    def test_protection_is_off_by_default(self, nz):
        out, _ = nz.normalize_tokens([["@u"]], lang="en", strip_punct=True)
        assert out == [["@you"]]

    def test_inner_punctuation_is_never_stripped(self, nz):
        out, _ = nz.normalize_tokens(
            [["don't", "co-op"]], lang="en", strip_punct=True)
        assert out == [["don't", "co-op"]]


# ---------------------------------------------------------------------------
# F07 — the alignment must describe the tokens the caller exchanged
# ---------------------------------------------------------------------------

class TestAlignmentSemantics:
    def test_alignment_reports_original_and_final(self, nz):
        out, align = nz.normalize_tokens(
            [["u!"]], lang="en", strip_punct=True)
        entry = align[0]["tokens"][0]
        assert out[0][0] == "you!"
        assert entry["raw"] == "u!"        # as supplied
        assert entry["core"] == "u"        # what the backend saw
        assert entry["norm"] == "you!"     # as returned
        assert entry["changed"] is True

    def test_core_is_omitted_when_nothing_was_stripped(self, nz):
        _, align = nz.normalize_tokens([["u"]], lang="en", strip_punct=True)
        entry = align[0]["tokens"][0]
        assert "core" not in entry
        assert (entry["raw"], entry["norm"]) == ("u", "you")

    def test_unchanged_token_is_not_marked_changed(self, nz):
        _, align = nz.normalize_tokens(
            [["hello!"]], lang="en", strip_punct=True)
        entry = align[0]["tokens"][0]
        assert (entry["raw"], entry["norm"]) == ("hello!", "hello!")
        assert entry["changed"] is False

    def test_alignment_matches_output_without_stripping(self, nz):
        out, align = nz.normalize_tokens([["u", "zzz"]], lang="en")
        norms = [e["norm"] for e in align[0]["tokens"]]
        assert norms == out[0]

    def test_deletion_is_reported_as_empty_not_missing(self, nz):
        out, align = nz.normalize_tokens([["gone"]], lang="en")
        assert out == [[""]]
        assert align[0]["tokens"][0]["norm"] == ""


# ---------------------------------------------------------------------------
# F08 — schema and id contract
# ---------------------------------------------------------------------------

class TestSchemaValidation:
    def _run(self, nz, tmp_path, text):
        src = tmp_path / "in.jsonl"
        src.write_text(text, encoding="utf-8")
        return normalize_tokens_file(
            nz, str(src), str(tmp_path / "out.jsonl"), lang="en",
        )

    @pytest.mark.parametrize("text,needle", [
        ('{"sentence_idx":0,"tokens":"hi"}\n', "list of strings"),
        ('{"sentence_idx":0,"tokens":[1]}\n', "must be a string"),
        ('{"sentence_idx":0}\n', "no 'tokens'"),
        ('[1,2]\n', "expected a JSON object"),
        ('{nope}\n', "invalid JSON"),
        ('{"sentence_idx":"x","tokens":["u"]}\n', "must be an integer"),
        ('{"sentence_idx":true,"tokens":["u"]}\n', "must be an integer"),
    ])
    def test_bad_records_are_rejected_with_location(self, nz, tmp_path,
                                                    text, needle):
        with pytest.raises(TokenJsonlError) as exc:
            self._run(nz, tmp_path, text)
        message = str(exc.value)
        assert needle in message
        assert ":1:" in message          # names the line

    def test_string_tokens_are_not_iterated_as_characters(self, nz, tmp_path):
        """`tokens: "hi"` used to be written out as ["h", "i"]."""
        with pytest.raises(TokenJsonlError):
            self._run(nz, tmp_path, '{"sentence_idx":0,"tokens":"hi"}\n')
        assert not (tmp_path / "out.jsonl").exists()

    def test_duplicate_ids_are_rejected(self, nz, tmp_path):
        with pytest.raises(TokenJsonlError, match="duplicate sentence_idx"):
            self._run(
                nz, tmp_path,
                '{"sentence_idx":0,"tokens":["u"]}\n'
                '{"sentence_idx":0,"tokens":["u"]}\n',
            )

    def test_backwards_ids_are_rejected_not_silently_sorted(self, nz, tmp_path):
        with pytest.raises(TokenJsonlError, match="goes backwards"):
            self._run(
                nz, tmp_path,
                '{"sentence_idx":2,"tokens":["u"]}\n'
                '{"sentence_idx":0,"tokens":["u"]}\n',
            )

    def test_sorting_is_available_on_request(self, nz, tmp_path):
        src = _write(tmp_path / "in.jsonl", [
            {"sentence_idx": 2, "tokens": ["u"]},
            {"sentence_idx": 0, "tokens": ["u"]},
        ])
        out = tmp_path / "out.jsonl"
        normalize_tokens_file(nz, src, str(out), lang="en",
                              order=ORDER_SENTENCE_IDX)
        assert [r["sentence_idx"] for r in _read(out)] == [0, 2]

    def test_input_order_is_preserved_by_default(self, nz, tmp_path):
        src = _write(tmp_path / "in.jsonl", [
            {"sentence_idx": 5, "tokens": ["u"]},
            {"sentence_idx": 9, "tokens": ["u"]},
        ])
        out = tmp_path / "out.jsonl"
        normalize_tokens_file(nz, src, str(out), lang="en")
        assert [r["sentence_idx"] for r in _read(out)] == [5, 9]

    def test_synthesised_ids_do_not_collide(self, nz, tmp_path):
        src = tmp_path / "in.jsonl"
        src.write_text(
            '{"sentence_idx":0,"tokens":["u"]}\n'
            '{"tokens":["u"]}\n',
            encoding="utf-8",
        )
        out = tmp_path / "out.jsonl"
        normalize_tokens_file(nz, str(src), str(out), lang="en")
        ids = [r["sentence_idx"] for r in _read(out)]
        assert len(set(ids)) == len(ids)

    def test_other_fields_are_preserved(self, nz, tmp_path):
        src = _write(tmp_path / "in.jsonl", [
            {"sentence_idx": 0, "tokens": ["u"], "label": "pos", "id": "x1"},
        ])
        out = tmp_path / "out.jsonl"
        normalize_tokens_file(nz, src, str(out), lang="en")
        rec = _read(out)[0]
        assert rec["label"] == "pos" and rec["id"] == "x1"
        assert rec["tokens"] == ["you"]

    def test_token_slots_are_preserved(self, nz, tmp_path):
        """Deletion keeps an empty slot; a split keeps one slot."""
        src = _write(tmp_path / "in.jsonl", [
            {"sentence_idx": 0, "tokens": ["gone", "wanna", "zzz"]},
        ])
        out = tmp_path / "out.jsonl"
        normalize_tokens_file(nz, src, str(out), lang="en")
        assert _read(out)[0]["tokens"] == ["", "want to", "zzz"]


# ---------------------------------------------------------------------------
# F09 / F10 — output safety
# ---------------------------------------------------------------------------

class TestOutputSafety:
    def test_empty_input_replaces_stale_output(self, nz, tmp_path):
        src = tmp_path / "in.jsonl"
        src.write_text("", encoding="utf-8")
        dst = tmp_path / "out.jsonl"
        dst.write_text("STALE OUTPUT", encoding="utf-8")
        rep = FileReport(str(src), str(dst))
        n = normalize_tokens_file(nz, str(src), str(dst), lang="en", report=rep)
        assert n == 0
        assert dst.read_text(encoding="utf-8") == ""
        assert rep.status == "empty"

    def test_input_equal_to_output_is_refused(self, nz, tmp_path):
        src = _write(tmp_path / "a.jsonl", [{"sentence_idx": 0, "tokens": ["u"]}])
        with pytest.raises(ValueError, match="over its own input"):
            normalize_tokens_file(nz, src, src, lang="en")
        assert _read(src)[0]["tokens"] == ["u"]      # untouched

    def test_nested_output_tree_is_refused(self, nz, tmp_path):
        _write(tmp_path / "in" / "a.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["u"]}])
        with pytest.raises(ValueError, match="overlap"):
            normalize_tokens_dir(nz, str(tmp_path / "in"),
                                 str(tmp_path / "in" / "out"), lang="en")

    def test_output_tree_containing_input_is_refused(self, nz, tmp_path):
        _write(tmp_path / "root" / "in" / "a.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["u"]}])
        with pytest.raises(ValueError, match="overlap"):
            normalize_tokens_dir(nz, str(tmp_path / "root" / "in"),
                                 str(tmp_path / "root"), lang="en")

    def test_failure_leaves_no_partial_output(self, nz, tmp_path, monkeypatch):
        src = _write(tmp_path / "in.jsonl", [
            {"sentence_idx": i, "tokens": ["u"]} for i in range(10)
        ])
        dst = tmp_path / "out.jsonl"
        calls = {"n": 0}
        real = nz.normalize_tokens

        def flaky(*a, **kw):
            calls["n"] += 1
            if calls["n"] > 2:
                raise RuntimeError("backend exploded")
            return real(*a, **kw)

        monkeypatch.setattr(nz, "normalize_tokens", flaky)
        with pytest.raises(RuntimeError):
            normalize_tokens_file(nz, src, str(dst), lang="en",
                                  batch_sentences=2, batch_tokens=10**9)
        assert not dst.exists()
        # No temporary output left behind, whatever its naming scheme.
        assert not [p.name for p in tmp_path.iterdir()
                    if p.name.endswith(".tmp") or ".tmp-" in p.name]

    def test_failure_does_not_clobber_an_existing_output(self, nz, tmp_path,
                                                        monkeypatch):
        src = _write(tmp_path / "in.jsonl",
                     [{"sentence_idx": 0, "tokens": ["u"]}])
        dst = tmp_path / "out.jsonl"
        dst.write_text("PREVIOUS RUN", encoding="utf-8")
        monkeypatch.setattr(
            nz, "normalize_tokens",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        with pytest.raises(RuntimeError):
            normalize_tokens_file(nz, src, str(dst), lang="en")
        assert dst.read_text(encoding="utf-8") == "PREVIOUS RUN"

    def test_directory_mode_mirrors_layout(self, nz, tmp_path):
        _write(tmp_path / "in" / "x" / "a.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["u"]}])
        _write(tmp_path / "in" / "y" / "b.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["wanna"]}])
        n = normalize_tokens_dir(nz, str(tmp_path / "in"),
                                 str(tmp_path / "out"), lang="en")
        assert n == 2
        assert (tmp_path / "out" / "x" / "a.tokens.jsonl").is_file()
        assert (tmp_path / "out" / "y" / "b.tokens.jsonl").is_file()


# ---------------------------------------------------------------------------
# F11 — preflight must not demand a segmenter for tokenized input
# ---------------------------------------------------------------------------

class TestTokenPreflight:
    @pytest.mark.parametrize("lang, tokenizer", [("ja", "ja_sudachi"), ("th", "thai_newmm")])
    def test_tokenized_input_skips_the_tokenizer_check(self, lang, tokenizer, monkeypatch):
        from mlnorm.cli.normalizer_config import (
            NormalizerConfig, build_normalizer,
        )
        import mlnorm.tokenization as tokenization

        probed = []

        def segmenter_missing(profile):
            # The toolkit's probe on a machine without the optional
            # segmenter, whichever segmenters this machine has installed.
            probed.append(profile.tokenizer)
            raise ImportError(f"no segmenter for {profile.tokenizer}")
        monkeypatch.setattr(tokenization, "check_tokenizer_requirements", segmenter_missing)
        cfg = NormalizerConfig(lang=lang, backend="mfr")
        # Raw-text callers still need the segmenter…
        with pytest.raises(ImportError, match=tokenizer):
            build_normalizer(cfg, preflight=True)
        assert probed == [tokenizer]
        # …but normalize_tokens() never calls one.
        build_normalizer(cfg, preflight=True, input_is_tokenized=True)
        assert probed == [tokenizer]

    def test_backend_checks_still_run(self, monkeypatch):
        from mlnorm.cli.normalizer_config import (
            NormalizerConfig, build_normalizer,
        )
        import mlnorm.normalizer as nmod

        called = {"n": 0}
        orig = nmod.Normalizer._ensure_backend

        def spy(self):
            backend = orig(self)
            called["n"] += 1
            return backend

        monkeypatch.setattr(nmod.Normalizer, "_ensure_backend", spy)
        build_normalizer(NormalizerConfig(lang="en", backend="mfr"),
                         preflight=True, input_is_tokenized=True)
        assert called["n"] > 0

    def test_auto_language_does_not_preload_a_resource_named_auto(
        self, nz, tmp_path, monkeypatch,
    ):
        _write(tmp_path / "in" / "a.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["u"]}])
        seen: list = []
        monkeypatch.setattr(
            nz, "warmup", lambda lang=None: seen.append(lang),
        )
        monkeypatch.setattr(
            nz, "normalize_tokens",
            lambda sents, **kw: ([list(s) for s in sents], []),
        )
        normalize_tokens_dir(nz, str(tmp_path / "in"), str(tmp_path / "out"),
                             lang="auto")
        assert "auto" not in seen


# ---------------------------------------------------------------------------
# F12 — per-file accounting
# ---------------------------------------------------------------------------

class TestFileReport:
    def test_report_counts_tokens_and_changes(self, nz, tmp_path):
        src = _write(tmp_path / "in.jsonl", [
            {"sentence_idx": 0, "tokens": ["u", "zzz", "gone"]},
        ])
        rep = FileReport(src, str(tmp_path / "out.jsonl"))
        normalize_tokens_file(nz, src, str(tmp_path / "out.jsonl"),
                              lang="en", report=rep)
        assert rep.status == "ok"
        assert (rep.records, rep.tokens) == (1, 3)
        assert rep.changed_tokens == 2          # u→you, gone→""
        assert rep.empty_outputs == 1
        assert "records" in rep.to_dict()

    def test_reports_are_collected_per_file(self, nz, tmp_path):
        _write(tmp_path / "in" / "a.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["u"]}])
        _write(tmp_path / "in" / "b.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["zzz"]}])
        reports: list = []
        normalize_tokens_dir(nz, str(tmp_path / "in"), str(tmp_path / "out"),
                             lang="en", reports=reports)
        assert len(reports) == 2
        assert sum(r.changed_tokens for r in reports) == 1


# ---------------------------------------------------------------------------
# CLI exit codes — "nothing written" must not be success
# ---------------------------------------------------------------------------

class TestCliExitCodes:
    def _config(self, tmp_path, nz_fixture_dir):
        path = tmp_path / "bc.json"
        path.write_text(json.dumps({"normdict_dir": nz_fixture_dir}),
                        encoding="utf-8")
        return str(path)

    @pytest.fixture
    def dict_dir(self, tmp_path):
        from mlnorm.dictionary import NormDict

        nd = NormDict("en")
        for raw, norm in _MAPPINGS.items():
            nd.add_entry(raw, norm, source="test")
        d = tmp_path / "dicts"
        d.mkdir()
        nd.save(str(d / "en.normdict.json"))
        return str(d)

    def _main(self, argv):
        from mlnorm.cli import main
        try:
            main(argv)
            return 0
        except SystemExit as exc:
            return exc.code

    def test_missing_input_dir_exits_nonzero(self, tmp_path, dict_dir):
        code = self._main([
            "normalize-tokens", "--backend", "mfr", "--lang", "en",
            "--backend-config", self._config(tmp_path, dict_dir),
            "--input-dir", str(tmp_path / "nope"),
            "--output-dir", str(tmp_path / "out"),
        ])
        assert code != 0
        assert not (tmp_path / "out").exists()

    def test_empty_input_exits_nonzero(self, tmp_path, dict_dir):
        src = tmp_path / "in.jsonl"
        src.write_text("", encoding="utf-8")
        code = self._main([
            "normalize-tokens", "--backend", "mfr", "--lang", "en",
            "--backend-config", self._config(tmp_path, dict_dir),
            "--input", str(src), "--output", str(tmp_path / "out.jsonl"),
        ])
        assert code != 0

    def test_bad_schema_exits_nonzero(self, tmp_path, dict_dir):
        src = tmp_path / "in.jsonl"
        src.write_text('{"sentence_idx":0,"tokens":"hi"}\n', encoding="utf-8")
        code = self._main([
            "normalize-tokens", "--backend", "mfr", "--lang", "en",
            "--backend-config", self._config(tmp_path, dict_dir),
            "--input", str(src), "--output", str(tmp_path / "out.jsonl"),
        ])
        assert code != 0

    def test_success_exits_zero_and_writes_manifest(self, tmp_path, dict_dir):
        src = _write(tmp_path / "in" / "a.tokens.jsonl",
                     [{"sentence_idx": 0, "tokens": ["u", "hello"]}])
        manifest = tmp_path / "m.json"
        code = self._main([
            "normalize-tokens", "--backend", "mfr", "--lang", "en",
            "--backend-config", self._config(tmp_path, dict_dir),
            "--input-dir", str(tmp_path / "in"),
            "--output-dir", str(tmp_path / "out"),
            "--strip-punct", "--manifest", str(manifest),
        ])
        assert code == 0
        data = json.loads(manifest.read_text(encoding="utf-8"))
        assert data["ok"] is True
        assert data["command"]["requested"]["strip_punct"] is True
        assert data["totals"]["records"] == 1
        assert data["dictionary"]["artifact"]["path"].endswith(
            "en.normdict.json")
        assert data["dictionary"]["artifact"]["checksum"].startswith("sha256:")
        assert data["files"][0]["status"] == "ok"


# ---------------------------------------------------------------------------
# Paths that resolve to the same file must never be written
# ---------------------------------------------------------------------------

class TestSymlinkOverwriteProtection:
    """
    Comparing path *names* is not enough: a symlink gives one file two names,
    and the run then writes its output over its own input.
    """

    def _src(self, tmp_path, name="src.jsonl"):
        return _write(tmp_path / name, [{"sentence_idx": 0, "tokens": ["u"]}])

    def test_output_symlinked_to_input(self, nz, tmp_path):
        src = self._src(tmp_path)
        alias = tmp_path / "alias.jsonl"
        alias.symlink_to(src)
        with pytest.raises(ValueError, match="over its own input"):
            normalize_tokens_file(nz, src, str(alias), lang="en")
        assert _read(src)[0]["tokens"] == ["u"]

    def test_input_symlinked_to_output(self, nz, tmp_path):
        """The direction that actually rewrote the input file."""
        real = self._src(tmp_path, "real.jsonl")
        alias = tmp_path / "alias.jsonl"
        alias.symlink_to(real)
        with pytest.raises(ValueError, match="over its own input"):
            normalize_tokens_file(nz, str(alias), real, lang="en")
        assert _read(real)[0]["tokens"] == ["u"]

    def test_symlink_is_not_silently_replaced(self, nz, tmp_path):
        src = self._src(tmp_path)
        alias = tmp_path / "alias.jsonl"
        alias.symlink_to(src)
        with pytest.raises(ValueError):
            normalize_tokens_file(nz, src, str(alias), lang="en")
        assert alias.is_symlink()

    def test_dir_mode_output_file_symlinked_into_input(self, nz, tmp_path):
        """Roots look unrelated; one output file points back into the input."""
        src = _write(tmp_path / "in" / "a.tokens.jsonl",
                     [{"sentence_idx": 0, "tokens": ["u"]}])
        (tmp_path / "out").mkdir()
        (tmp_path / "out" / "a.tokens.jsonl").symlink_to(src)
        with pytest.raises(ValueError, match="over its own input"):
            normalize_tokens_dir(nz, str(tmp_path / "in"),
                                 str(tmp_path / "out"), lang="en")
        assert _read(src)[0]["tokens"] == ["u"]

    def test_dir_mode_output_root_symlinked_to_input_root(self, nz, tmp_path):
        _write(tmp_path / "in" / "a.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["u"]}])
        (tmp_path / "link").symlink_to(tmp_path / "in")
        with pytest.raises(ValueError):
            normalize_tokens_dir(nz, str(tmp_path / "in"),
                                 str(tmp_path / "link"), lang="en")

    def test_two_inputs_colliding_on_one_output(self, nz, tmp_path):
        _write(tmp_path / "in" / "a.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["u"]}])
        _write(tmp_path / "in" / "b" / "a.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["u"]}])
        (tmp_path / "out").mkdir()
        # Both relative paths land on the same resolved destination.
        (tmp_path / "out" / "b").symlink_to(tmp_path / "out")
        with pytest.raises(ValueError, match="Two inputs map to one output"):
            normalize_tokens_dir(nz, str(tmp_path / "in"),
                                 str(tmp_path / "out"), lang="en")

    def test_ordinary_distinct_paths_still_work(self, nz, tmp_path):
        src = self._src(tmp_path)
        out = tmp_path / "out.jsonl"
        assert normalize_tokens_file(nz, src, str(out), lang="en") == 1


# ---------------------------------------------------------------------------
# The manifest is a record, and must not become a weapon
# ---------------------------------------------------------------------------

class TestManifestSafety:
    @pytest.fixture
    def dict_dir(self, tmp_path):
        from mlnorm.dictionary import NormDict

        nd = NormDict("en")
        nd.add_entry("u", "you", source="test")
        d = tmp_path / "dicts"
        d.mkdir()
        nd.save(str(d / "en.normdict.json"))
        return str(d)

    def _main(self, argv):
        from mlnorm.cli import main
        try:
            main(argv)
            return 0
        except SystemExit as exc:
            return exc.code

    def _base(self, tmp_path, dict_dir):
        cfg = tmp_path / "bc.json"
        cfg.write_text(json.dumps({"normdict_dir": dict_dir}), encoding="utf-8")
        return ["normalize-tokens", "--backend", "mfr", "--lang", "en",
                "--backend-config", str(cfg)]

    def test_manifest_over_input_is_refused(self, tmp_path, dict_dir):
        src = _write(tmp_path / "a.jsonl", [{"sentence_idx": 0, "tokens": ["u"]}])
        code = self._main(self._base(tmp_path, dict_dir) + [
            "--input", src, "--output", str(tmp_path / "o.jsonl"),
            "--manifest", src,
        ])
        assert code != 0
        assert _read(src)[0]["tokens"] == ["u"]

    def test_manifest_over_output_is_refused(self, tmp_path, dict_dir):
        src = _write(tmp_path / "a.jsonl", [{"sentence_idx": 0, "tokens": ["u"]}])
        out = tmp_path / "o.jsonl"
        code = self._main(self._base(tmp_path, dict_dir) + [
            "--input", src, "--output", str(out), "--manifest", str(out),
        ])
        assert code != 0
        assert not out.exists()

    def test_manifest_collision_checked_before_the_failing_runner(
        self, tmp_path, dict_dir,
    ):
        """All three paths equal: the rejected run must not write the manifest."""
        src = _write(tmp_path / "a.jsonl", [{"sentence_idx": 0, "tokens": ["u"]}])
        code = self._main(self._base(tmp_path, dict_dir) + [
            "--input", src, "--output", src, "--manifest", src,
        ])
        assert code != 0
        assert _read(src)[0]["tokens"] == ["u"]

    def test_manifest_via_symlink_is_refused(self, tmp_path, dict_dir):
        src = _write(tmp_path / "a.jsonl", [{"sentence_idx": 0, "tokens": ["u"]}])
        alias = tmp_path / "alias.jsonl"
        alias.symlink_to(src)
        code = self._main(self._base(tmp_path, dict_dir) + [
            "--input", src, "--output", str(tmp_path / "o.jsonl"),
            "--manifest", str(alias),
        ])
        assert code != 0
        assert _read(src)[0]["tokens"] == ["u"]

    def test_manifest_inside_output_dir_is_refused(self, tmp_path, dict_dir):
        _write(tmp_path / "in" / "a.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["u"]}])
        code = self._main(self._base(tmp_path, dict_dir) + [
            "--input-dir", str(tmp_path / "in"),
            "--output-dir", str(tmp_path / "out"),
            "--manifest", str(tmp_path / "out" / "m.json"),
        ])
        assert code != 0

    def test_manifest_beside_the_output_tree_is_fine(self, tmp_path, dict_dir):
        _write(tmp_path / "in" / "a.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["u"]}])
        manifest = tmp_path / "manifests" / "m.json"
        code = self._main(self._base(tmp_path, dict_dir) + [
            "--input-dir", str(tmp_path / "in"),
            "--output-dir", str(tmp_path / "out"),
            "--manifest", str(manifest),
        ])
        assert code == 0
        assert json.loads(manifest.read_text(encoding="utf-8"))["ok"] is True


class TestManifestStatusAndContent:
    @pytest.fixture
    def dict_dir(self, tmp_path):
        from mlnorm.dictionary import NormDict

        nd = NormDict("en")
        nd.add_entry("u", "you", source="test")
        d = tmp_path / "dicts"
        d.mkdir()
        nd.save(str(d / "en.normdict.json"))
        return str(d)

    def _main(self, argv):
        from mlnorm.cli import main
        try:
            main(argv)
            return 0
        except SystemExit as exc:
            return exc.code

    def _base(self, tmp_path, dict_dir):
        cfg = tmp_path / "bc.json"
        cfg.write_text(json.dumps({"normdict_dir": dict_dir}), encoding="utf-8")
        return ["normalize-tokens", "--backend", "mfr", "--lang", "en",
                "--backend-config", str(cfg)]

    def test_empty_input_records_failure_not_success(self, tmp_path, dict_dir):
        """The manifest must not claim ok while the process exits non-zero."""
        src = tmp_path / "in.jsonl"
        src.write_text("", encoding="utf-8")
        manifest = tmp_path / "m.json"
        code = self._main(self._base(tmp_path, dict_dir) + [
            "--input", str(src), "--output", str(tmp_path / "o.jsonl"),
            "--manifest", str(manifest),
        ])
        data = json.loads(manifest.read_text(encoding="utf-8"))
        assert code != 0
        assert data["ok"] is False
        assert "no records" in data["reason"]

    def test_runner_failure_records_the_reason(self, tmp_path, dict_dir):
        manifest = tmp_path / "m.json"
        code = self._main(self._base(tmp_path, dict_dir) + [
            "--input-dir", str(tmp_path / "nope"),
            "--output-dir", str(tmp_path / "out"),
            "--manifest", str(manifest),
        ])
        data = json.loads(manifest.read_text(encoding="utf-8"))
        assert code != 0
        assert data["ok"] is False
        assert "not found" in data["reason"]

    def test_abstention_and_batching_are_recorded(self, tmp_path, dict_dir):
        src = _write(tmp_path / "a.jsonl", [{"sentence_idx": 0, "tokens": ["u"]}])
        manifest = tmp_path / "m.json"
        self._main(self._base(tmp_path, dict_dir) + [
            "--input", src, "--output", str(tmp_path / "o.jsonl"),
            "--manifest", str(manifest),
            "--abstain-below", "0.4", "--abstain-margin", "0.1",
        ])
        cmd = json.loads(manifest.read_text(encoding="utf-8"))["command"]
        assert cmd["requested"]["abstain_below"] == 0.4
        assert cmd["requested"]["abstain_margin"] == 0.1
        # Resolved, not left as None: "absent" and "default" differ.
        # Unset on the command line, defaulted at run time: the manifest must
        # keep those apart rather than showing one merged value.
        assert cmd["requested"]["batch_sentences"] is None
        assert cmd["resolved"]["batch_sentences"] == DEFAULT_BATCH_SENTENCES
        assert cmd["resolved"]["batch_tokens"] == DEFAULT_BATCH_TOKENS
        # Recorded by content, so a deleted temp config is still reproducible.
        assert cmd["requested"]["backend_config"].endswith("bc.json")
        assert cmd["resolved"]["backend_config"]["content"]["normdict_dir"]

    def test_loaded_language_is_recorded(self, tmp_path, dict_dir):
        src = _write(tmp_path / "a.jsonl", [{"sentence_idx": 0, "tokens": ["u"]}])
        manifest = tmp_path / "m.json"
        self._main(self._base(tmp_path, dict_dir) + [
            "--input", src, "--output", str(tmp_path / "o.jsonl"),
            "--manifest", str(manifest),
        ])
        d = json.loads(manifest.read_text(encoding="utf-8"))["dictionary"]
        assert d["languages_loaded"] == ["en"]
        assert d["artifacts"]["en"]["path"].endswith("en.normdict.json")
        assert d["requested_lang"] == "en"

    def test_backend_reports_loaded_languages(self, tmp_path, dict_dir):
        from mlnorm.backends.mfr import MfrBackend

        b = MfrBackend(normdict_dir=dict_dir)
        assert b.loaded_languages() == []
        b.load("en")
        assert b.loaded_languages() == ["en"]
        b.unload("en")
        assert b.loaded_languages() == []


# ---------------------------------------------------------------------------
# Protection means copy, and survives surrounding punctuation
# ---------------------------------------------------------------------------

class TestProtectionIsThorough:
    @pytest.mark.parametrize("token", [
        "@u", "(@u)", "[@u]", "@u.", "@u!",
        "#u", '"#u"', "#u!", "(#u)",
        "http://u", "https://u/x", "www.u", "u@u.com", "<u@u.com>",
    ])
    def test_wrapped_identifiers_are_protected(self, nz, token):
        out, _ = nz.normalize_tokens(
            [[token]], lang="en", strip_punct=True, protect_tokens=True)
        assert out[0][0] == token

    def test_protection_overrides_a_dictionary_mapping(self, tmp_path):
        """Protection must not depend on which dictionary is loaded."""
        from mlnorm.dictionary import NormDict

        nd = NormDict("en")
        nd.add_entry("@u", "@other", source="test")
        nd.add_entry("u", "you", source="test")
        d = tmp_path / "dicts"
        d.mkdir()
        nd.save(str(d / "en.normdict.json"))
        nz = Normalizer(lang="en", backend="mfr",
                        backend_config={"normdict_dir": str(d)})

        unprotected, _ = nz.normalize_tokens(
            [["@u"]], lang="en", strip_punct=True)
        protected, _ = nz.normalize_tokens(
            [["@u"]], lang="en", strip_punct=True, protect_tokens=True)
        assert unprotected == [["@you"]]
        assert protected == [["@u"]]

    def test_protection_works_without_stripping(self, tmp_path):
        from mlnorm.dictionary import NormDict

        nd = NormDict("en")
        nd.add_entry("@u", "@other", source="test")
        d = tmp_path / "dicts"
        d.mkdir()
        nd.save(str(d / "en.normdict.json"))
        nz = Normalizer(lang="en", backend="mfr",
                        backend_config={"normdict_dir": str(d)})
        out, _ = nz.normalize_tokens([["@u"]], lang="en", protect_tokens=True)
        assert out == [["@u"]]

    @pytest.mark.parametrize(
        "token", ["hello", "u!", "don't", "co-op", "C#", "3.14", "(hello)"],
    )
    def test_ordinary_tokens_are_not_protected(self, nz, token):
        from mlnorm.normalizer import _is_protected_token
        assert _is_protected_token(token) is False

    def test_neighbours_still_normalize(self, nz):
        out, _ = nz.normalize_tokens(
            [["(@u)", "u!", "wanna"]], lang="en",
            strip_punct=True, protect_tokens=True,
        )
        assert out == [["(@u)", "you!", "want to"]]

    def test_protection_preserves_token_count(self, nz):
        out, _ = nz.normalize_tokens(
            [["@u", "u", "#u"]], lang="en",
            strip_punct=True, protect_tokens=True,
        )
        assert len(out[0]) == 3


# ---------------------------------------------------------------------------
# Destinations must never land on a source file
# ---------------------------------------------------------------------------

class TestPlanTokenJobs:
    """
    Checking each destination only against *its own* input is not enough. A
    destination reaches a different input most easily through a symlinked
    parent directory, and the final rename then lands inside the corpus — a
    bulk run quietly rewriting its own sources is unrecoverable.
    """

    def _corpus(self, tmp_path):
        _write(tmp_path / "input" / "p" / "a.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["u"]}])
        _write(tmp_path / "input" / "q" / "a.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["wanna"]}])
        (tmp_path / "out").mkdir(exist_ok=True)
        return tmp_path / "input", tmp_path / "out"

    def _plan(self, src, dst, pattern="**/*.tokens.jsonl"):
        from mlnorm.runners import plan_token_jobs
        return plan_token_jobs(str(src), str(dst), glob_pattern=pattern)

    def test_clean_layout_plans_every_file(self, tmp_path):
        src, dst = self._corpus(tmp_path)
        jobs = self._plan(src, dst)
        assert [os.path.relpath(j.src, src) for j in jobs] == [
            os.path.join("p", "a.tokens.jsonl"),
            os.path.join("q", "a.tokens.jsonl"),
        ]

    def test_destination_reaching_another_input_is_refused(self, tmp_path):
        """out/p is a symlink into the input tree, so out/p/a.* IS input/q/a.*"""
        src, dst = self._corpus(tmp_path)
        (dst / "p").symlink_to(src / "q")
        with pytest.raises(ValueError, match="over the input"):
            self._plan(src, dst)

    def test_input_survives_a_refused_plan(self, tmp_path):
        src, dst = self._corpus(tmp_path)
        victim = src / "q" / "a.tokens.jsonl"
        before = victim.read_text(encoding="utf-8")
        (dst / "p").symlink_to(src / "q")
        with pytest.raises(ValueError):
            self._plan(src, dst)
        assert victim.read_text(encoding="utf-8") == before

    def test_destination_over_its_own_input_is_refused(self, tmp_path):
        src, dst = self._corpus(tmp_path)
        (dst / "p").symlink_to(src / "p")
        with pytest.raises(ValueError, match="its own input"):
            self._plan(src, dst)

    def test_destination_inside_the_input_tree_is_refused(self, tmp_path):
        """A destination under the input tree would be re-read next run."""
        src, dst = self._corpus(tmp_path)
        (dst / "p").symlink_to(src / "spare")
        (src / "spare").mkdir()
        with pytest.raises(ValueError, match="inside the input tree"):
            self._plan(src, dst)

    def test_hard_linked_destination_is_refused(self, tmp_path):
        """Two names for one inode resolve differently; identity catches it."""
        src, dst = self._corpus(tmp_path)
        (dst / "p").mkdir()
        os.link(src / "q" / "a.tokens.jsonl", dst / "p" / "a.tokens.jsonl")
        with pytest.raises(ValueError, match="over the input"):
            self._plan(src, dst)

    def test_two_inputs_on_one_destination_is_refused(self, tmp_path):
        src, dst = self._corpus(tmp_path)
        (dst / "p").mkdir()
        (dst / "q").symlink_to(dst / "p")
        with pytest.raises(ValueError, match="Two inputs map to one output"):
            self._plan(src, dst)

    def test_overlapping_roots_still_refused(self, tmp_path):
        src, _ = self._corpus(tmp_path)
        with pytest.raises(ValueError, match="overlap"):
            self._plan(src, src / "nested")

    def test_missing_input_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            self._plan(tmp_path / "nope", tmp_path / "out")

    def test_no_match_honours_policy(self, tmp_path):
        from mlnorm.runners import plan_token_jobs
        src, dst = self._corpus(tmp_path)
        with pytest.raises(FileNotFoundError):
            plan_token_jobs(str(src), str(dst), glob_pattern="*.missing")
        assert plan_token_jobs(
            str(src), str(dst), glob_pattern="*.missing", on_no_match="warn",
        ) == []

    def test_runner_refuses_and_writes_nothing(self, tmp_path, nz):
        src, dst = self._corpus(tmp_path)
        victim = src / "q" / "a.tokens.jsonl"
        before = victim.read_text(encoding="utf-8")
        (dst / "p").symlink_to(src / "q")
        with pytest.raises(ValueError):
            normalize_tokens_dir(nz, str(src), str(dst), lang="en")
        assert victim.read_text(encoding="utf-8") == before


class TestManifestCollisions:
    """
    The manifest is written on the success *and* the failure path, so a
    colliding path destroys data even when the run itself was rejected.
    """

    def _config(self, tmp_path, dict_dir):
        path = tmp_path / "bc.json"
        path.write_text(json.dumps({"normdict_dir": dict_dir}), encoding="utf-8")
        return str(path)

    @pytest.fixture
    def dict_dir(self, tmp_path):
        from mlnorm.dictionary import NormDict

        nd = NormDict("en")
        for raw, norm in _MAPPINGS.items():
            nd.add_entry(raw, norm, source="test")
        d = tmp_path / "dicts"
        d.mkdir()
        nd.save(str(d / "en.normdict.json"))
        return str(d)

    def _main(self, argv):
        from mlnorm.cli import main
        try:
            main(argv)
        except SystemExit as exc:
            return exc.code or 0
        return 0

    def _base(self, tmp_path, dict_dir):
        return ["normalize-tokens", "--backend", "mfr", "--lang", "en",
                "--backend-config", self._config(tmp_path, dict_dir)]

    def test_hard_linked_manifest_is_refused(self, tmp_path, dict_dir):
        src = _write(tmp_path / "in" / "a.tokens.jsonl",
                     [{"sentence_idx": 0, "tokens": ["u"]}])
        manifest = tmp_path / "m.json"
        os.link(src, manifest)
        before = open(src, encoding="utf-8").read()

        code = self._main(self._base(tmp_path, dict_dir) + [
            "--input-dir", str(tmp_path / "in"),
            "--output-dir", str(tmp_path / "out"),
            "--manifest", str(manifest),
        ])
        assert code == 2
        assert open(src, encoding="utf-8").read() == before

    def test_manifest_on_a_destination_outside_the_output_root(
        self, tmp_path, dict_dir,
    ):
        """A symlinked output subdirectory defeats a root-prefix check."""
        _write(tmp_path / "in" / "sub" / "a.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["u"]}])
        (tmp_path / "out").mkdir()
        (tmp_path / "elsewhere").mkdir()
        (tmp_path / "out" / "sub").symlink_to(tmp_path / "elsewhere")

        code = self._main(self._base(tmp_path, dict_dir) + [
            "--input-dir", str(tmp_path / "in"),
            "--output-dir", str(tmp_path / "out"),
            "--manifest", str(tmp_path / "elsewhere" / "a.tokens.jsonl"),
        ])
        assert code == 2

    def test_manifest_on_an_input_file_is_refused(self, tmp_path, dict_dir):
        src = _write(tmp_path / "in" / "a.tokens.jsonl",
                     [{"sentence_idx": 0, "tokens": ["u"]}])
        code = self._main(self._base(tmp_path, dict_dir) + [
            "--input-dir", str(tmp_path / "in"),
            "--output-dir", str(tmp_path / "out"),
            "--manifest", src,
        ])
        assert code == 2

    def test_manifest_write_replaces_the_name_not_the_inode(
        self, tmp_path, dict_dir,
    ):
        """
        Defence in depth: even a link created after the check survives, because
        the manifest is renamed into place rather than written through.
        """
        _write(tmp_path / "in" / "a.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["u"]}])
        keeper = tmp_path / "keeper.txt"
        keeper.write_text("precious", encoding="utf-8")
        manifest = tmp_path / "m.json"
        os.link(keeper, manifest)

        code = self._main(self._base(tmp_path, dict_dir) + [
            "--input-dir", str(tmp_path / "in"),
            "--output-dir", str(tmp_path / "out"),
            "--manifest", str(manifest),
        ])
        assert code == 0
        assert keeper.read_text(encoding="utf-8") == "precious"
        assert json.loads(manifest.read_text(encoding="utf-8"))["ok"] is True

    def test_safe_manifest_is_accepted(self, tmp_path, dict_dir):
        _write(tmp_path / "in" / "a.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["u"]}])
        manifest = tmp_path / "reports" / "m.json"
        code = self._main(self._base(tmp_path, dict_dir) + [
            "--input-dir", str(tmp_path / "in"),
            "--output-dir", str(tmp_path / "out"),
            "--manifest", str(manifest),
        ])
        assert code == 0
        assert json.loads(manifest.read_text(encoding="utf-8"))["ok"] is True


class TestUnexpectedFailuresAreRecorded:
    """Any failure must be recorded; a stale ok=true manifest is worse than none."""

    def _setup(self, tmp_path, dict_dir):
        _write(tmp_path / "in" / "a.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["u"]}])
        cfg = tmp_path / "bc.json"
        cfg.write_text(json.dumps({"normdict_dir": dict_dir}), encoding="utf-8")
        manifest = tmp_path / "m.json"
        manifest.write_text(json.dumps({"ok": True, "note": "stale"}),
                            encoding="utf-8")
        return [
            "normalize-tokens", "--backend", "mfr", "--lang", "en",
            "--backend-config", str(cfg),
            "--input-dir", str(tmp_path / "in"),
            "--output-dir", str(tmp_path / "out"),
            "--manifest", str(manifest),
        ], manifest

    @pytest.fixture
    def dict_dir(self, tmp_path):
        from mlnorm.dictionary import NormDict

        nd = NormDict("en")
        nd.add_entry("u", "you", source="test")
        d = tmp_path / "dicts"
        d.mkdir()
        nd.save(str(d / "en.normdict.json"))
        return str(d)

    @pytest.mark.parametrize(
        "exc", [RuntimeError("backend exploded"), OSError("disk gone"),
                KeyError("missing")],
        ids=["runtime", "oserror", "keyerror"],
    )
    def test_unexpected_exception_is_recorded(
        self, tmp_path, dict_dir, monkeypatch, exc,
    ):
        import mlnorm.runners as runners
        from mlnorm.cli import main

        argv, manifest = self._setup(tmp_path, dict_dir)

        def boom(*a, **k):
            raise exc

        monkeypatch.setattr(runners, "normalize_tokens_dir", boom)
        with pytest.raises(SystemExit) as got:
            main(argv)
        assert got.value.code == 1

        data = json.loads(manifest.read_text(encoding="utf-8"))
        assert data["ok"] is False
        assert type(exc).__name__ in data["reason"]

    def test_keyboard_interrupt_is_recorded_and_reraised(
        self, tmp_path, dict_dir, monkeypatch,
    ):
        import mlnorm.runners as runners
        from mlnorm.cli import main

        argv, manifest = self._setup(tmp_path, dict_dir)

        def interrupt(*a, **k):
            raise KeyboardInterrupt()

        monkeypatch.setattr(runners, "normalize_tokens_dir", interrupt)
        with pytest.raises(KeyboardInterrupt):
            main(argv)
        data = json.loads(manifest.read_text(encoding="utf-8"))
        assert data["ok"] is False
        assert "KeyboardInterrupt" in data["reason"]

    def test_planning_failure_is_recorded(self, tmp_path, dict_dir):
        from mlnorm.cli import main

        argv, manifest = self._setup(tmp_path, dict_dir)
        argv[argv.index("--input-dir") + 1] = str(tmp_path / "nope")
        with pytest.raises(SystemExit) as got:
            main(argv)
        assert got.value.code == 1
        data = json.loads(manifest.read_text(encoding="utf-8"))
        assert data["ok"] is False
        assert "not found" in data["reason"]


class TestManifestReproducibility:
    """The manifest must describe the run without depending on files that outlive it."""

    @pytest.fixture
    def dict_dir(self, tmp_path):
        from mlnorm.dictionary import NormDict

        nd = NormDict("en")
        nd.add_entry("u", "you", source="test")
        d = tmp_path / "dicts"
        d.mkdir()
        nd.save(str(d / "en.normdict.json"))
        return str(d)

    def _run(self, tmp_path, dict_dir, extra=()):
        from mlnorm.cli import main

        _write(tmp_path / "in" / "a.tokens.jsonl",
               [{"sentence_idx": 0, "tokens": ["u"]}])
        cfg = tmp_path / "bc.yaml"
        cfg.write_text(f"normdict_dir: {dict_dir}\n", encoding="utf-8")
        manifest = tmp_path / "m.json"
        main([
            "normalize-tokens", "--backend", "mfr", "--lang", "en",
            "--backend-config", str(cfg),
            "--input-dir", str(tmp_path / "in"),
            "--output-dir", str(tmp_path / "out"),
            "--manifest", str(manifest), *extra,
        ])
        return json.loads(manifest.read_text(encoding="utf-8")), cfg

    def test_backend_config_is_snapshotted_by_content(self, tmp_path, dict_dir):
        data, cfg = self._run(tmp_path, dict_dir)
        snap = data["command"]["resolved"]["backend_config"]
        assert snap["content"]["normdict_dir"] == dict_dir
        assert snap["checksum"].startswith("sha256:")
        # The wrapper script deletes its temp config on exit; the record must
        # still be complete afterwards.
        os.unlink(cfg)
        assert snap["content"]["normdict_dir"] == dict_dir

    def test_requested_and_resolved_are_distinguished(self, tmp_path, dict_dir):
        data, _ = self._run(tmp_path, dict_dir)
        cmd = data["command"]
        assert cmd["requested"]["batch_sentences"] is None
        assert cmd["resolved"]["batch_sentences"] == DEFAULT_BATCH_SENTENCES

    def test_profile_values_are_resolved(self, tmp_path, dict_dir):
        """bias/casing are null on the command line but concrete at inference."""
        data, _ = self._run(tmp_path, dict_dir)
        resolved = data["command"]["resolved"]
        assert resolved["bias"] is not None
        assert resolved["casing"] is not None
        assert resolved["bias_requested"] is None

    def test_explicit_values_are_preserved(self, tmp_path, dict_dir):
        data, _ = self._run(tmp_path, dict_dir, extra=["--bias", "0.25"])
        cmd = data["command"]
        assert cmd["requested"]["bias"] == 0.25
        assert cmd["resolved"]["bias"] == 0.25

    def test_auto_lang_batching_note_is_recorded(self, tmp_path, dict_dir):
        data, _ = self._run(tmp_path, dict_dir)
        assert data["command"]["resolved"][
            "batching_disabled_for_auto_lang"] is False
