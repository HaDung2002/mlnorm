"""
Tests for mlnorm.dataset_io — readers and writers for structured dataset formats.

All I/O is done with in-memory tempfiles so no actual disk fixtures are needed.
"""

from __future__ import annotations

import os
import tempfile
import textwrap

import pytest

from mlnorm.dataset_io import (
    ConlluIO,
    CsvIO,
    PlainTextIO,
    TextRecord,
    VlspTxtIO,
    get_dataset_io,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_tmp(content: str, suffix: str = ".txt") -> str:
    """Write *content* to a named temp file and return its path."""
    fd, path = tempfile.mkstemp(suffix=suffix, text=False)
    with os.fdopen(fd, "wb") as f:
        f.write(content.encode("utf-8"))
    return path


# ---------------------------------------------------------------------------
# TextRecord
# ---------------------------------------------------------------------------

class TestTextRecord:
    def test_basic_attributes(self):
        r = TextRecord("a.txt", 0, "hello world")
        assert r.file_path == "a.txt"
        assert r.index == 0
        assert r.text == "hello world"
        assert r.sentence_index is None

    def test_with_sentence_index(self):
        r = TextRecord("a.txt", 3, "tok", sentence_index=1)
        assert r.sentence_index == 1


# ---------------------------------------------------------------------------
# ConlluIO — text-level
# ---------------------------------------------------------------------------

_CONLLU_TEXT = textwrap.dedent("""\
    # sent_id = 1
    # text = hello world
    1\thello\t_\t_\t_\t_\t_\t_\t_\t_
    2\tworld\t_\t_\t_\t_\t_\t_\t_\t_

    # sent_id = 2
    # text = foo bar
    1\tfoo\t_\t_\t_\t_\t_\t_\t_\t_
    2\tbar\t_\t_\t_\t_\t_\t_\t_\t_

""")


class TestConlluIOText:
    def setup_method(self):
        self.io = ConlluIO(token_level=False)

    def test_read_extracts_text_lines(self):
        path = _write_tmp(_CONLLU_TEXT, ".conllu")
        try:
            records = self.io.read(path)
            assert len(records) == 2
            assert records[0].text == "hello world"
            assert records[1].text == "foo bar"
        finally:
            os.unlink(path)

    def test_read_assigns_sequential_indices(self):
        path = _write_tmp(_CONLLU_TEXT, ".conllu")
        try:
            records = self.io.read(path)
            assert records[0].index == 0
            assert records[1].index == 1
        finally:
            os.unlink(path)

    def test_read_sentence_index_is_none(self):
        path = _write_tmp(_CONLLU_TEXT, ".conllu")
        try:
            records = self.io.read(path)
            assert all(r.sentence_index is None for r in records)
        finally:
            os.unlink(path)

    def test_write_replaces_text_lines(self):
        src = _write_tmp(_CONLLU_TEXT, ".conllu")
        dst = src + ".out.conllu"
        try:
            records = self.io.read(src)
            records[0] = TextRecord(records[0].file_path, 0, "NORMALIZED ONE")
            records[1] = TextRecord(records[1].file_path, 1, "NORMALIZED TWO")
            self.io.write(src, dst, records)

            out_records = self.io.read(dst)
            assert out_records[0].text == "NORMALIZED ONE"
            assert out_records[1].text == "NORMALIZED TWO"
        finally:
            os.unlink(src)
            if os.path.exists(dst):
                os.unlink(dst)

    def test_write_preserves_token_rows(self):
        src = _write_tmp(_CONLLU_TEXT, ".conllu")
        dst = src + ".out.conllu"
        try:
            records = self.io.read(src)
            self.io.write(src, dst, records)
            with open(dst, "r", encoding="utf-8-sig") as f:
                content = f.read()
            assert "1\thello\t_" in content
            assert "2\tworld\t_" in content
        finally:
            os.unlink(src)
            if os.path.exists(dst):
                os.unlink(dst)

    def test_granularity_is_text(self):
        assert self.io.granularity == "text"

    def test_file_glob(self):
        assert self.io.file_glob() == "*.conllu"


# ---------------------------------------------------------------------------
# ConlluIO — token-level
# ---------------------------------------------------------------------------

class TestConlluIOToken:
    def setup_method(self):
        self.io = ConlluIO(token_level=True)

    def test_read_extracts_individual_tokens(self):
        path = _write_tmp(_CONLLU_TEXT, ".conllu")
        try:
            records = self.io.read(path)
            texts = [r.text for r in records]
            assert "hello" in texts
            assert "world" in texts
            assert "foo" in texts
            assert "bar" in texts
        finally:
            os.unlink(path)

    def test_read_assigns_sentence_index(self):
        path = _write_tmp(_CONLLU_TEXT, ".conllu")
        try:
            records = self.io.read(path)
            # First sentence tokens have sentence_index=0
            first_sent = [r for r in records if r.sentence_index == 0]
            assert len(first_sent) == 2
            second_sent = [r for r in records if r.sentence_index == 1]
            assert len(second_sent) == 2
        finally:
            os.unlink(path)

    def test_read_sequential_global_indices(self):
        path = _write_tmp(_CONLLU_TEXT, ".conllu")
        try:
            records = self.io.read(path)
            assert [r.index for r in records] == list(range(len(records)))
        finally:
            os.unlink(path)

    def test_granularity_is_token(self):
        assert self.io.granularity == "token"

    def test_write_updates_form_and_text_line(self):
        src = _write_tmp(_CONLLU_TEXT, ".conllu")
        dst = src + ".out.conllu"
        try:
            records = self.io.read(src)
            # Replace "hello" -> "HELLO"
            for r in records:
                if r.text == "hello":
                    records[r.index] = TextRecord(r.file_path, r.index, "HELLO",
                                                  sentence_index=r.sentence_index)

            self.io.write(src, dst, records)
            with open(dst, "r", encoding="utf-8-sig") as f:
                content = f.read()

            assert "HELLO" in content
            # # text line should be reconstructed
            assert "# text = HELLO world" in content
        finally:
            os.unlink(src)
            if os.path.exists(dst):
                os.unlink(dst)


# ---------------------------------------------------------------------------
# CsvIO
# ---------------------------------------------------------------------------

_CSV_CONTENT = "id,text,label\n1,hello world,pos\n2,foo bar,neg\n"


class TestCsvIO:
    def setup_method(self):
        self.io = CsvIO(text_field="text")

    def test_read_extracts_text_column(self):
        path = _write_tmp(_CSV_CONTENT, ".csv")
        try:
            records = self.io.read(path)
            assert len(records) == 2
            assert records[0].text == "hello world"
            assert records[1].text == "foo bar"
        finally:
            os.unlink(path)

    def test_read_assigns_sequential_indices(self):
        path = _write_tmp(_CSV_CONTENT, ".csv")
        try:
            records = self.io.read(path)
            assert records[0].index == 0
            assert records[1].index == 1
        finally:
            os.unlink(path)

    def test_read_missing_column_raises(self):
        path = _write_tmp("id,body\n1,hello\n", ".csv")
        try:
            with pytest.raises(ValueError, match="Column 'text' not found"):
                self.io.read(path)
        finally:
            os.unlink(path)

    def test_write_updates_text_column(self):
        src = _write_tmp(_CSV_CONTENT, ".csv")
        dst = src + ".out.csv"
        try:
            records = self.io.read(src)
            records[0] = TextRecord(records[0].file_path, 0, "NORMALIZED ONE")
            self.io.write(src, dst, records)

            out = self.io.read(dst)
            assert out[0].text == "NORMALIZED ONE"
            assert out[1].text == "foo bar"  # unchanged
        finally:
            os.unlink(src)
            if os.path.exists(dst):
                os.unlink(dst)

    def test_write_preserves_other_columns(self):
        src = _write_tmp(_CSV_CONTENT, ".csv")
        dst = src + ".out.csv"
        try:
            records = self.io.read(src)
            self.io.write(src, dst, records)
            with open(dst, "r", encoding="utf-8-sig") as f:
                content = f.read()
            assert "id" in content
            assert "label" in content
            assert "pos" in content
        finally:
            os.unlink(src)
            if os.path.exists(dst):
                os.unlink(dst)

    def test_file_glob(self):
        assert self.io.file_glob() == "*.csv"

    def test_custom_text_field(self):
        content = "id,body\n1,hello\n2,world\n"
        path = _write_tmp(content, ".csv")
        try:
            io = CsvIO(text_field="body")
            records = io.read(path)
            assert records[0].text == "hello"
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# VlspTxtIO
# ---------------------------------------------------------------------------

_VLSP_CONTENT = textwrap.dedent("""\
    #1
    hello world
    positive

    #2
    foo bar
    negative

""")


class TestVlspTxtIO:
    def setup_method(self):
        self.io = VlspTxtIO()

    def test_read_extracts_text_lines(self):
        path = _write_tmp(_VLSP_CONTENT, ".txt")
        try:
            records = self.io.read(path)
            assert len(records) == 2
            assert records[0].text == "hello world"
            assert records[1].text == "foo bar"
        finally:
            os.unlink(path)

    def test_read_assigns_sequential_indices(self):
        path = _write_tmp(_VLSP_CONTENT, ".txt")
        try:
            records = self.io.read(path)
            assert records[0].index == 0
            assert records[1].index == 1
        finally:
            os.unlink(path)

    def test_file_glob(self):
        assert self.io.file_glob() == "*.txt"

    def test_read_multi_label_block(self):
        """VLSP blocks with multiple label lines should not skip records."""
        content = textwrap.dedent("""\
            #1
            first sentence
            label_a
            label_b

            #2
            second sentence
            label_c

        """)
        path = _write_tmp(content, ".txt")
        try:
            records = self.io.read(path)
            assert len(records) == 2
            assert records[0].text == "first sentence"
            assert records[1].text == "second sentence"
        finally:
            os.unlink(path)

    def test_read_no_trailing_blank_line(self):
        """VLSP file without trailing blank should still read last record."""
        content = "#1\nonly sentence\nlabel_x"
        path = _write_tmp(content, ".txt")
        try:
            records = self.io.read(path)
            assert len(records) == 1
            assert records[0].text == "only sentence"
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# ConlluIO — SpaceAfter=No and MWT (token-level write)
# ---------------------------------------------------------------------------

class TestConlluIOSpaceAfter:
    def setup_method(self):
        self.io = ConlluIO(token_level=True)

    def test_space_after_no_respected(self):
        """SpaceAfter=No in MISC should suppress space in # text."""
        content = textwrap.dedent("""\
            # text = Hello,world
            1\tHello\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No
            2\t,\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No
            3\tworld\t_\t_\t_\t_\t_\t_\t_\t_

        """)
        src = _write_tmp(content, ".conllu")
        dst = src + ".out.conllu"
        try:
            records = self.io.read(src)
            # No changes, just round-trip
            self.io.write(src, dst, records)
            with open(dst, "r", encoding="utf-8-sig") as f:
                result = f.read()
            assert "# text = Hello,world" in result
        finally:
            os.unlink(src)
            if os.path.exists(dst):
                os.unlink(dst)

    def test_space_after_with_normalization(self):
        """Normalized FORM should respect SpaceAfter from MISC column."""
        content = textwrap.dedent("""\
            # text = helo,wrld
            1\thelo\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No
            2\t,\t_\t_\t_\t_\t_\t_\t_\t_
            3\twrld\t_\t_\t_\t_\t_\t_\t_\t_

        """)
        src = _write_tmp(content, ".conllu")
        dst = src + ".out.conllu"
        try:
            records = self.io.read(src)
            # Normalize "helo" -> "hello", "wrld" -> "world"
            for r in records:
                if r.text == "helo":
                    r.text = "hello"
                elif r.text == "wrld":
                    r.text = "world"
            self.io.write(src, dst, records)
            with open(dst, "r", encoding="utf-8-sig") as f:
                result = f.read()
            # SpaceAfter=No on token 1 means no space between "hello" and ","
            assert "# text = hello, world" in result
        finally:
            os.unlink(src)
            if os.path.exists(dst):
                os.unlink(dst)

    def test_misc_with_multiple_features(self):
        """SpaceAfter=No mixed with other MISC features."""
        content = textwrap.dedent("""\
            # text = test.
            1\ttest\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No|Typo=Yes
            2\t.\t_\t_\t_\t_\t_\t_\t_\t_

        """)
        src = _write_tmp(content, ".conllu")
        dst = src + ".out.conllu"
        try:
            records = self.io.read(src)
            self.io.write(src, dst, records)
            with open(dst, "r", encoding="utf-8-sig") as f:
                result = f.read()
            assert "# text = test." in result
        finally:
            os.unlink(src)
            if os.path.exists(dst):
                os.unlink(dst)

    def test_mwt_uses_surface_form(self):
        """Multi-word token range row FORM should be used for # text."""
        content = textwrap.dedent("""\
            # text = du magst
            1-2\tdu\t_\t_\t_\t_\t_\t_\t_\t_
            1\tde\t_\t_\t_\t_\t_\t_\t_\t_
            2\tle\t_\t_\t_\t_\t_\t_\t_\t_
            3\tmagst\t_\t_\t_\t_\t_\t_\t_\t_

        """)
        src = _write_tmp(content, ".conllu")
        dst = src + ".out.conllu"
        try:
            records = self.io.read(src)
            self.io.write(src, dst, records)
            with open(dst, "r", encoding="utf-8-sig") as f:
                result = f.read()
            # Should use MWT surface "du", not sub-tokens "de le"
            assert "# text = du magst" in result
        finally:
            os.unlink(src)
            if os.path.exists(dst):
                os.unlink(dst)

    def test_form_with_whitespace_rejected(self):
        """Normalized FORM containing whitespace is rejected (original kept)."""
        content = textwrap.dedent("""\
            # text = wanna go
            1\twanna\t_\t_\t_\t_\t_\t_\t_\t_
            2\tgo\t_\t_\t_\t_\t_\t_\t_\t_

        """)
        src = _write_tmp(content, ".conllu")
        dst = src + ".out.conllu"
        try:
            records = self.io.read(src)
            # Try to set a multi-word normalization
            for r in records:
                if r.text == "wanna":
                    r.text = "want to"  # contains whitespace!
            self.io.write(src, dst, records)
            with open(dst, "r", encoding="utf-8-sig") as f:
                result = f.read()
            # Should keep "wanna" (original) since "want to" is invalid FORM
            assert "1\twanna\t" in result
        finally:
            os.unlink(src)
            if os.path.exists(dst):
                os.unlink(dst)

    def test_form_empty_rejected(self):
        """Normalized FORM that is empty string is rejected (original kept)."""
        content = textwrap.dedent("""\
            # text = hello world
            1\thello\t_\t_\t_\t_\t_\t_\t_\t_
            2\tworld\t_\t_\t_\t_\t_\t_\t_\t_

        """)
        src = _write_tmp(content, ".conllu")
        dst = src + ".out.conllu"
        try:
            records = self.io.read(src)
            for r in records:
                if r.text == "hello":
                    r.text = ""  # empty!
            self.io.write(src, dst, records)
            with open(dst, "r", encoding="utf-8-sig") as f:
                result = f.read()
            # Should keep "hello" (original) since "" is invalid FORM
            assert "1\thello\t" in result
        finally:
            os.unlink(src)
            if os.path.exists(dst):
                os.unlink(dst)

    def test_form_with_tab_rejected(self):
        """Normalized FORM containing tab is rejected (original kept)."""
        content = textwrap.dedent("""\
            # text = hello world
            1\thello\t_\t_\t_\t_\t_\t_\t_\t_
            2\tworld\t_\t_\t_\t_\t_\t_\t_\t_

        """)
        src = _write_tmp(content, ".conllu")
        dst = src + ".out.conllu"
        try:
            records = self.io.read(src)
            for r in records:
                if r.text == "hello":
                    r.text = "hel\tlo"  # contains tab
            self.io.write(src, dst, records)
            with open(dst, "r", encoding="utf-8-sig") as f:
                result = f.read()
            assert "1\thello\t" in result
        finally:
            os.unlink(src)
            if os.path.exists(dst):
                os.unlink(dst)

    def test_form_with_unicode_whitespace_rejected(self):
        """Normalized FORM containing non-breaking space is rejected."""
        content = textwrap.dedent("""\
            # text = hello
            1\thello\t_\t_\t_\t_\t_\t_\t_\t_

        """)
        src = _write_tmp(content, ".conllu")
        dst = src + ".out.conllu"
        try:
            records = self.io.read(src)
            records[0].text = "hel\u00a0lo"  # non-breaking space
            self.io.write(src, dst, records)
            with open(dst, "r", encoding="utf-8-sig") as f:
                result = f.read()
            assert "1\thello\t" in result
        finally:
            os.unlink(src)
            if os.path.exists(dst):
                os.unlink(dst)


# ---------------------------------------------------------------------------
# ConlluIO — sent_id parsing
# ---------------------------------------------------------------------------

class TestConlluIOSentId:
    def test_token_level_reads_sent_id(self):
        """Token-level reader should capture # sent_id from CoNLL-U."""
        content = textwrap.dedent("""\
            # sent_id = train-s1
            # text = hello world
            1\thello\t_\t_\t_\t_\t_\t_\t_\t_
            2\tworld\t_\t_\t_\t_\t_\t_\t_\t_

            # sent_id = train-s2
            # text = foo
            1\tfoo\t_\t_\t_\t_\t_\t_\t_\t_

        """)
        io = ConlluIO(token_level=True)
        path = _write_tmp(content, ".conllu")
        try:
            records = io.read(path)
            assert records[0].sent_id == "train-s1"
            assert records[1].sent_id == "train-s1"
            assert records[2].sent_id == "train-s2"
        finally:
            os.unlink(path)

    def test_text_level_reads_sent_id(self):
        """Text-level reader should capture # sent_id from CoNLL-U."""
        content = textwrap.dedent("""\
            # sent_id = train-s1
            # text = hello world
            1\thello\t_\t_\t_\t_\t_\t_\t_\t_
            2\tworld\t_\t_\t_\t_\t_\t_\t_\t_

        """)
        io = ConlluIO(token_level=False)
        path = _write_tmp(content, ".conllu")
        try:
            records = io.read(path)
            assert len(records) == 1
            assert records[0].sent_id == "train-s1"
        finally:
            os.unlink(path)

    def test_sent_id_none_when_absent(self):
        """sent_id should be None when # sent_id comment is absent."""
        content = textwrap.dedent("""\
            # text = hello world
            1\thello\t_\t_\t_\t_\t_\t_\t_\t_
            2\tworld\t_\t_\t_\t_\t_\t_\t_\t_

        """)
        io = ConlluIO(token_level=True)
        path = _write_tmp(content, ".conllu")
        try:
            records = io.read(path)
            assert all(r.sent_id is None for r in records)
        finally:
            os.unlink(path)

    def test_text_record_sent_id_attribute(self):
        """TextRecord should support sent_id attribute."""
        r = TextRecord("a.txt", 0, "hello", sent_id="s1")
        assert r.sent_id == "s1"

        r2 = TextRecord("a.txt", 0, "hello")
        assert r2.sent_id is None


# ---------------------------------------------------------------------------
# PlainTextIO — UTF-8 output without a BOM
# ---------------------------------------------------------------------------

_BOM = b"\xef\xbb\xbf"


class TestPlainTextIOEncoding:
    """The text format reads UTF-8 with or without a BOM and always writes
    plain UTF-8 without one: a BOM is not part of any line, and a tool that
    reads the output as UTF-8 would otherwise see U+FEFF at its start."""

    @staticmethod
    def _round_trip(tmp_path, raw: bytes, replace: dict[int, str]) -> tuple[list, bytes]:
        """Read *raw*, replace the records in *replace*, write them back.

        Returns the records as read, ``(index, text)``, and the output bytes.
        """
        src, dst = tmp_path / "in.txt", tmp_path / "out" / "in.txt"
        src.write_bytes(raw)
        io = get_dataset_io("text")
        records = io.read(str(src))
        read = [(r.index, r.text) for r in records]
        for rec in records:
            if rec.index in replace:
                rec.text = replace[rec.index]
        io.write(str(src), str(dst), [r for r in records if r.index in replace])
        return read, dst.read_bytes()

    def test_text_format_is_plain_text_io(self):
        assert isinstance(get_dataset_io("text"), PlainTextIO)

    def test_input_without_bom_gives_output_without_bom(self, tmp_path):
        raw = "u r late\n\nwanna go?\nkeep me\n".encode("utf-8")
        read, out = self._round_trip(
            tmp_path, raw, {0: "you are late", 2: "want to go?"})
        assert read == [(0, "u r late"), (2, "wanna go?"), (3, "keep me")]
        assert not out.startswith(_BOM)
        # Line 1 is blank and line 3 had no replacement: both stay as they were.
        assert out == "you are late\n\nwant to go?\nkeep me\n".encode("utf-8")

    def test_bom_input_is_read_without_the_bom_and_written_without_one(self, tmp_path):
        raw = _BOM + "ko bik\n   \nxin chào 😀\n東京 ✨ ข่าว\n".encode("utf-8")
        read, out = self._round_trip(tmp_path, raw, {0: "không biết"})
        # The BOM is not part of the first record, and no record holds U+FEFF;
        # the whitespace-only line 1 is not a record.
        assert read == [(0, "ko bik"), (2, "xin chào 😀"), (3, "東京 ✨ ข่าว")]
        assert out[:3] != _BOM
        # Only line 0 is replaced; the whitespace-only line and the
        # unreplaced lines keep their exact Unicode content.
        assert out.decode("utf-8") == "không biết\n   \nxin chào 😀\n東京 ✨ ข่าว\n"

    def test_unreplaced_first_line_of_a_bom_input_loses_only_the_bom(self, tmp_path):
        raw = _BOM + "xin chào\nko bik\n".encode("utf-8")
        _, out = self._round_trip(tmp_path, raw, {1: "không biết"})
        assert out == "xin chào\nkhông biết\n".encode("utf-8")

