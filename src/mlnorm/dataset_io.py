"""
Dataset I/O: readers and writers for structured dataset formats.

Supported formats:
  - conllu: CoNLL-U files (.conllu) — reads/writes ``# text = ...`` lines
             and optionally individual FORM tokens (token-level granularity)
  - csv: CSV files (.csv) — reads/writes a configurable text column
  - vlsp-txt: VLSP ABSA-style files (.txt) — ``#N`` / text / labels / blank
  - text: Plain text files (.txt) — one sentence per line (default)

Granularity:
  - ``"text"`` (default): each record is a full sentence/document.
  - ``"token"``: each record is an individual token (only for formats that
    store pre-tokenized data, like CoNLL-U).  After normalization the
    ``# text`` line is reconstructed from the updated FORM column.
"""

from __future__ import annotations

import abc
import csv
import io
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def _has_whitespace(s: str) -> bool:
    """Return True if *s* contains any whitespace character."""
    return any(c.isspace() for c in s)


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

class TextRecord:
    """A single text extracted from a dataset file.

    Attributes:
        file_path: Source file.
        index: Global record index within the file (used as the key for
            write-back mapping).
        text: The extracted text content.
        sentence_index: For token-level readers, the index of the sentence
            this token belongs to.  Tokens sharing the same
            ``sentence_index`` form one sentence and should be normalized
            together so the model sees full context.  ``None`` for
            text-level readers.
        sent_id: Stable sentence identifier from the source format
            (e.g. CoNLL-U ``# sent_id = ...``).  ``None`` when the format
            does not provide one.
    """

    __slots__ = ("file_path", "index", "text", "sentence_index", "sent_id")

    def __init__(
        self,
        file_path: str,
        index: int,
        text: str,
        sentence_index: Optional[int] = None,
        sent_id: Optional[str] = None,
    ) -> None:
        self.file_path = file_path
        self.index = index
        self.text = text
        self.sentence_index = sentence_index
        self.sent_id = sent_id


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class DatasetIO(abc.ABC):
    """Read texts from, and write normalized texts back into, a dataset file."""

    @property
    def granularity(self) -> str:
        """``"text"`` (default) or ``"token"``."""
        return "text"

    @abc.abstractmethod
    def file_glob(self) -> str:
        """Glob pattern for matching files of this format (e.g. ``*.conllu``)."""

    @abc.abstractmethod
    def read(self, path: str) -> list[TextRecord]:
        """Extract all text records from *path*."""

    @abc.abstractmethod
    def write(self, src_path: str, dst_path: str, records: list[TextRecord]) -> None:
        """Write *dst_path* with the same structure as *src_path* but with
        each text replaced by the corresponding ``record.text``."""


# ---------------------------------------------------------------------------
# CoNLL-U
# ---------------------------------------------------------------------------

class ConlluIO(DatasetIO):
    """Handles Universal Dependencies ``.conllu`` files.

    Supports two granularity modes:

    - ``"text"`` (default): reads/writes ``# text = ...`` comment lines.
      Token rows are preserved verbatim.
    - ``"token"``: reads/writes individual FORM values (column 2) from
      token rows.  On write, updates both the FORM column and reconstructs
      the ``# text = ...`` line from the updated tokens.

    Args:
        token_level: If True, operate at token granularity.
    """

    def __init__(self, token_level: bool = False) -> None:
        self._token_level = token_level

    @property
    def granularity(self) -> str:
        return "token" if self._token_level else "text"

    def file_glob(self) -> str:
        return "*.conllu"

    def read(self, path: str) -> list[TextRecord]:
        if self._token_level:
            return self._read_tokens(path)
        return self._read_texts(path)

    def write(self, src_path: str, dst_path: str, records: list[TextRecord]) -> None:
        if self._token_level:
            self._write_tokens(src_path, dst_path, records)
        else:
            self._write_texts(src_path, dst_path, records)

    # -- text-level (original behaviour) --

    def _read_texts(self, path: str) -> list[TextRecord]:
        records: list[TextRecord] = []
        idx = 0
        current_sent_id: Optional[str] = None
        with open(path, "r", encoding="utf-8-sig") as f:
            for line in f:
                if line.startswith("# sent_id = "):
                    current_sent_id = line[len("# sent_id = "):].rstrip("\n")
                elif line.startswith("# text = "):
                    text = line[len("# text = "):].rstrip("\n")
                    records.append(TextRecord(
                        path, idx, text, sent_id=current_sent_id,
                    ))
                    idx += 1
                    current_sent_id = None
        return records

    def _write_texts(self, src_path: str, dst_path: str, records: list[TextRecord]) -> None:
        mapping = {r.index: r.text for r in records}
        idx = 0
        os.makedirs(os.path.dirname(dst_path) or ".", exist_ok=True)
        with open(src_path, "r", encoding="utf-8-sig") as fin, \
             open(dst_path, "w", encoding="utf-8-sig") as fout:
            for line in fin:
                if line.startswith("# text = "):
                    new_text = mapping.get(idx, line[len("# text = "):].rstrip("\n"))
                    fout.write(f"# text = {new_text}\n")
                    idx += 1
                else:
                    fout.write(line)

    # -- token-level --

    @staticmethod
    def _is_token_line(line: str) -> bool:
        """Return True if *line* is a CoNLL-U token row (not a comment or
        blank line, and not a multi-word or empty-node range like ``1-2``)."""
        if not line or line.startswith("#"):
            return False
        first_field = line.split("\t", 1)[0]
        return first_field.isdigit()

    def _read_tokens(self, path: str) -> list[TextRecord]:
        """Read individual FORM values from token rows.

        Each record carries a ``sentence_index`` so that downstream code can
        group tokens into sentences and normalize with full context.
        Also captures ``# sent_id = ...`` for stable record IDs.
        """
        records: list[TextRecord] = []
        tok_idx = 0
        sent_idx = -1
        in_sentence = False
        current_sent_id: Optional[str] = None
        with open(path, "r", encoding="utf-8-sig") as f:
            for line in f:
                line_s = line.rstrip("\n")
                if line_s.startswith("# sent_id = "):
                    current_sent_id = line_s[len("# sent_id = "):]
                elif self._is_token_line(line_s):
                    if not in_sentence:
                        sent_idx += 1
                        in_sentence = True
                    cols = line_s.split("\t")
                    form = cols[1] if len(cols) > 1 else ""
                    records.append(TextRecord(
                        path, tok_idx, form,
                        sentence_index=sent_idx,
                        sent_id=current_sent_id,
                    ))
                    tok_idx += 1
                elif line_s == "":
                    in_sentence = False
                    current_sent_id = None
        return records

    @staticmethod
    def _is_mwt_line(line: str) -> bool:
        """Return True if *line* is a multi-word-token range row (e.g. ``1-2``)."""
        if not line or line.startswith("#"):
            return False
        first_field = line.split("\t", 1)[0]
        return "-" in first_field and all(
            p.isdigit() for p in first_field.split("-", 1)
        )

    @staticmethod
    def _has_space_after(cols: list[str]) -> bool:
        """Check whether MISC column indicates SpaceAfter=No."""
        if len(cols) < 10:
            return True  # default: space after
        misc = cols[9]
        if misc == "_" or not misc:
            return True
        # MISC is pipe-separated key=value pairs
        for feat in misc.split("|"):
            if feat.strip() == "SpaceAfter=No":
                return False
        return True

    @staticmethod
    def _reconstruct_text(
        forms: list[str], space_afters: list[bool],
    ) -> str:
        """Rebuild ``# text`` from FORMs respecting SpaceAfter flags."""
        if not forms:
            return ""
        parts: list[str] = []
        for i, form in enumerate(forms):
            parts.append(form)
            if i < len(forms) - 1 and (i < len(space_afters) and space_afters[i]):
                parts.append(" ")
        return "".join(parts)

    def _write_tokens(self, src_path: str, dst_path: str, records: list[TextRecord]) -> None:
        """Write updated FORM values and reconstruct ``# text`` lines.

        Respects ``SpaceAfter=No`` in the MISC column (column 10) when
        rebuilding ``# text``.  If a normalized FORM contains whitespace
        (e.g. ``"wanna"`` → ``"want to"``), it is rejected with a warning
        and the original FORM is kept, since multi-word FORMs produce
        invalid CoNLL-U.
        """
        mapping = {r.index: r.text for r in records}
        os.makedirs(os.path.dirname(dst_path) or ".", exist_ok=True)

        with open(src_path, "r", encoding="utf-8-sig") as f:
            lines = f.readlines()

        out_lines: list[str] = []
        tok_idx = 0
        # Per-sentence collection: (form, space_after) for # text reconstruction
        sent_forms: list[str] = []
        sent_space_afters: list[bool] = []
        # For MWT surface forms: when a MWT range row is present, use its
        # FORM for the reconstructed text instead of the sub-tokens.
        mwt_form: Optional[str] = None
        mwt_space_after: Optional[bool] = None
        mwt_end: Optional[int] = None  # last token ID covered by current MWT
        text_line_pos: Optional[int] = None

        for raw_line in lines:
            line_s = raw_line.rstrip("\n")

            if line_s.startswith("# text = "):
                text_line_pos = len(out_lines)
                out_lines.append(raw_line)  # placeholder
                continue

            # Multi-word token range row (e.g. "1-2\tdu\t...")
            if self._is_mwt_line(line_s):
                cols = line_s.split("\t")
                mwt_form = cols[1] if len(cols) > 1 else ""
                mwt_space_after = self._has_space_after(cols)
                # Parse range end (e.g. "1-2" -> 2)
                first_field = cols[0]
                mwt_end = int(first_field.split("-")[1])
                out_lines.append(raw_line)
                continue

            if self._is_token_line(line_s):
                cols = line_s.split("\t")
                orig_form = cols[1] if len(cols) > 1 else ""
                new_form = mapping.get(tok_idx, orig_form)

                # FORM validation: reject invalid CoNLL-U tokens.
                # FORM must be non-empty and free of whitespace (space,
                # tab, newline, Unicode whitespace) to preserve file structure.
                if not new_form:
                    logger.warning(
                        "CoNLL-U FORM cannot be empty: %r -> '' "
                        "(keeping original).",
                        orig_form,
                    )
                    new_form = orig_form
                elif _has_whitespace(new_form):
                    logger.warning(
                        "CoNLL-U FORM cannot contain whitespace: %r -> %r "
                        "(keeping original). Use text-level mode for "
                        "split normalizations.",
                        orig_form, new_form,
                    )
                    new_form = orig_form

                if len(cols) > 1:
                    cols[1] = new_form
                out_lines.append("\t".join(cols) + "\n")

                token_id = int(cols[0])
                space_after = self._has_space_after(cols)

                # If this token is covered by a MWT, skip adding it
                # to sent_forms — the MWT surface form is used instead.
                if mwt_end is not None:
                    if token_id == mwt_end:
                        # Last sub-token of MWT: add the MWT form
                        sent_forms.append(mwt_form)
                        sent_space_afters.append(mwt_space_after)
                        mwt_form = None
                        mwt_space_after = None
                        mwt_end = None
                else:
                    sent_forms.append(new_form)
                    sent_space_afters.append(space_after)

                tok_idx += 1
                continue

            # Blank line = sentence boundary -> reconstruct # text
            if line_s == "" and sent_forms:
                if text_line_pos is not None:
                    reconstructed = self._reconstruct_text(
                        sent_forms, sent_space_afters,
                    )
                    out_lines[text_line_pos] = f"# text = {reconstructed}\n"
                sent_forms = []
                sent_space_afters = []
                text_line_pos = None
                mwt_form = None
                mwt_space_after = None
                mwt_end = None

            out_lines.append(raw_line)

        # Handle last sentence if file doesn't end with blank line
        if sent_forms and text_line_pos is not None:
            reconstructed = self._reconstruct_text(
                sent_forms, sent_space_afters,
            )
            out_lines[text_line_pos] = f"# text = {reconstructed}\n"

        with open(dst_path, "w", encoding="utf-8-sig") as f:
            f.writelines(out_lines)


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

class CsvIO(DatasetIO):
    """Handles CSV files with a configurable text column."""

    def __init__(self, text_field: str = "text") -> None:
        self._text_field = text_field

    def file_glob(self) -> str:
        return "*.csv"

    def read(self, path: str) -> list[TextRecord]:
        records: list[TextRecord] = []
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if self._text_field not in (reader.fieldnames or []):
                raise ValueError(
                    f"Column '{self._text_field}' not found in {path}. "
                    f"Available columns: {reader.fieldnames}"
                )
            for idx, row in enumerate(reader):
                text = row[self._text_field]
                if text:
                    records.append(TextRecord(path, idx, text))
        return records

    def write(self, src_path: str, dst_path: str, records: list[TextRecord]) -> None:
        mapping = {r.index: r.text for r in records}
        os.makedirs(os.path.dirname(dst_path) or ".", exist_ok=True)
        with open(src_path, "r", encoding="utf-8-sig", newline="") as fin:
            reader = csv.DictReader(fin)
            fieldnames = reader.fieldnames or []
            rows = list(reader)

        for idx, row in enumerate(rows):
            if idx in mapping:
                row[self._text_field] = mapping[idx]

        with open(dst_path, "w", encoding="utf-8-sig", newline="") as fout:
            writer = csv.DictWriter(fout, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


# ---------------------------------------------------------------------------
# VLSP-txt
# ---------------------------------------------------------------------------

class VlspTxtIO(DatasetIO):
    """Handles VLSP ABSA-style ``.txt`` files.

    Format (repeating blocks):
        #N
        <text line>
        <label line>
        <blank line>
    """

    def file_glob(self) -> str:
        return "*.txt"

    def read(self, path: str) -> list[TextRecord]:
        records: list[TextRecord] = []
        with open(path, "r", encoding="utf-8-sig") as f:
            lines = f.readlines()

        idx = 0
        i = 0
        while i < len(lines):
            line = lines[i].rstrip("\n")
            if re.match(r"^#\d+$", line):
                # Next line is the text
                if i + 1 < len(lines):
                    text = lines[i + 1].rstrip("\n")
                    records.append(TextRecord(path, idx, text))
                    idx += 1
                # Skip past this block: scan forward to the next #N or EOF
                i += 2  # skip #N and text line
                while i < len(lines):
                    if re.match(r"^#\d+$", lines[i].rstrip("\n")):
                        break
                    i += 1
            else:
                i += 1
        return records

    def write(self, src_path: str, dst_path: str, records: list[TextRecord]) -> None:
        mapping = {r.index: r.text for r in records}
        os.makedirs(os.path.dirname(dst_path) or ".", exist_ok=True)
        with open(src_path, "r", encoding="utf-8-sig") as f:
            lines = f.readlines()

        idx = 0
        i = 0
        out_lines: list[str] = []
        while i < len(lines):
            line = lines[i].rstrip("\n")
            if re.match(r"^#\d+$", line):
                out_lines.append(line + "\n")
                # Replace text line
                if i + 1 < len(lines):
                    new_text = mapping.get(idx, lines[i + 1].rstrip("\n"))
                    out_lines.append(new_text + "\n")
                    idx += 1
                    i += 2
                    # Copy label line and blank line
                    while i < len(lines) and not re.match(r"^#\d+$", lines[i].rstrip("\n")):
                        out_lines.append(lines[i])
                        i += 1
                else:
                    i += 1
            else:
                out_lines.append(lines[i])
                i += 1

        with open(dst_path, "w", encoding="utf-8-sig") as f:
            f.writelines(out_lines)


# ---------------------------------------------------------------------------
# Plain text (one line = one sentence)
# ---------------------------------------------------------------------------

class PlainTextIO(DatasetIO):
    """Plain text files — one sentence per line."""

    def file_glob(self) -> str:
        return "*.txt"

    def read(self, path: str) -> list[TextRecord]:
        records: list[TextRecord] = []
        with open(path, "r", encoding="utf-8-sig") as f:
            for idx, line in enumerate(f):
                text = line.rstrip("\n")
                if text.strip():
                    records.append(TextRecord(path, idx, text))
        return records

    def write(self, src_path: str, dst_path: str, records: list[TextRecord]) -> None:
        mapping = {r.index: r.text for r in records}
        os.makedirs(os.path.dirname(dst_path) or ".", exist_ok=True)
        # The source may start with a UTF-8 BOM (utf-8-sig drops it); the
        # output is plain UTF-8 without one, whatever the input had.
        with open(src_path, "r", encoding="utf-8-sig") as f:
            lines = f.readlines()

        with open(dst_path, "w", encoding="utf-8") as f:
            for idx, line in enumerate(lines):
                if idx in mapping:
                    f.write(mapping[idx] + "\n")
                else:
                    f.write(line)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_FORMAT_MAP: dict[str, type[DatasetIO]] = {
    "conllu": ConlluIO,
    "csv": CsvIO,
    "vlsp-txt": VlspTxtIO,
    "text": PlainTextIO,
}

SUPPORTED_FORMATS = list(_FORMAT_MAP.keys())


def get_dataset_io(
    file_format: str,
    text_field: str = "text",
    token_level: bool = False,
) -> DatasetIO:
    """Return a :class:`DatasetIO` instance for *file_format*.

    Args:
        file_format: One of :data:`SUPPORTED_FORMATS`.
        text_field: Column name for CSV format.
        token_level: If True and format supports it (``conllu``), operate
            at individual-token granularity instead of sentence level.
    """
    cls = _FORMAT_MAP.get(file_format)
    if cls is None:
        raise ValueError(
            f"Unknown file format '{file_format}'. "
            f"Supported: {SUPPORTED_FORMATS}"
        )
    if cls is CsvIO:
        return cls(text_field=text_field)
    if cls is ConlluIO:
        return cls(token_level=token_level)
    return cls()


# ---------------------------------------------------------------------------
# Directory walker
# ---------------------------------------------------------------------------

def collect_files(input_dir: str, dataset_io: DatasetIO) -> list[str]:
    """Recursively find all files matching *dataset_io.file_glob()* under
    *input_dir*, sorted by path."""
    pattern = dataset_io.file_glob()
    result: list[str] = []
    for root, _dirs, files in os.walk(input_dir):
        for fname in files:
            if Path(fname).match(pattern):
                result.append(os.path.join(root, fname))
    result.sort()
    return result
