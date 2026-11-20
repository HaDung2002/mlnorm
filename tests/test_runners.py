"""
Tests for mlnorm.runners — filesystem orchestration.

Uses a fake token-level backend so no model weights are needed.
"""

from __future__ import annotations

import json

import pytest

from mlnorm.backend import (
    Backend, BackendCapabilities, Candidate, TokenPrediction,
)
from mlnorm.normalizer import Normalizer
from mlnorm.runners import normalize_dataset, normalize_tokens_file


class _UppercasingBackend(Backend):
    """Token backend that uppercases every token and counts predict() calls."""

    name = "upper"
    capabilities = BackendCapabilities(
        granularity="token",
        provides_scores=True,
        provides_candidates=False,
        uses_sentence_context=False,
        requires_network=False,
        deterministic=True,
    )

    def __init__(self):
        self.calls: list[int] = []

    def predict(self, sentences, lang, options, context=None):
        self.calls.append(len(sentences))
        return [
            [
                TokenPrediction(
                    i, [Candidate(tok.text.upper(), 1.0, "x")], self.name,
                    copy_score=0.0,
                )
                for i, tok in enumerate(sent)
            ]
            for sent in sentences
        ]


@pytest.fixture
def nz():
    normalizer = Normalizer(lang="en", backend="ufal")
    normalizer._backend = _UppercasingBackend()
    return normalizer


class TestNormalizeDatasetTextPath:
    def _write_input(self, tmp_path, lines):
        src = tmp_path / "in"
        src.mkdir()
        (src / "a.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return src, tmp_path / "out"

    def test_records_normalized(self, nz, tmp_path):
        src, dst = self._write_input(tmp_path, ["hello world", "foo bar"])
        count = normalize_dataset(nz, str(src), str(dst), "text")
        assert count == 2
        written = (dst / "a.txt").read_text(encoding="utf-8")
        assert "HELLO WORLD" in written
        assert "FOO BAR" in written

    def test_records_are_batched_into_one_backend_call(self, nz, tmp_path):
        """The text path fuses records instead of one predict() per record."""
        src, dst = self._write_input(
            tmp_path, ["one two", "three four", "five six"],
        )
        normalize_dataset(nz, str(src), str(dst), "text")
        assert nz._backend.calls == [3]

    def test_blank_records_preserved_in_place(self, nz, tmp_path):
        src, dst = self._write_input(tmp_path, ["hello", "", "world"])
        normalize_dataset(nz, str(src), str(dst), "text")
        lines = (dst / "a.txt").read_text(encoding="utf-8").lstrip(
            "﻿"
        ).splitlines()
        assert lines == ["HELLO", "", "WORLD"]

    def test_alignment_sidecar_numbered_in_order(self, nz, tmp_path):
        src, dst = self._write_input(tmp_path, ["hello world", "foo"])
        normalize_dataset(nz, str(src), str(dst), "text", save_alignment=True)
        records = [
            json.loads(line)
            for line in (dst / "a.alignment.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
        ]
        assert [r["sentence_idx"] for r in records] == [0, 1]
        assert [t["raw"] for t in records[0]["tokens"]] == ["hello", "world"]
        assert [t["raw"] for t in records[1]["tokens"]] == ["foo"]


class TestNormalizeTokensFile:
    def test_shape_preserved(self, nz, tmp_path):
        src = tmp_path / "in.tokens.jsonl"
        src.write_text(
            json.dumps({"sentence_idx": 0, "tokens": ["hello", "world"]}) + "\n"
            + json.dumps({"sentence_idx": 1, "tokens": ["foo"]}) + "\n",
            encoding="utf-8",
        )
        dst = tmp_path / "out.tokens.jsonl"
        count = normalize_tokens_file(nz, str(src), str(dst), lang="en")
        assert count == 2

        out = [
            json.loads(line)
            for line in dst.read_text(encoding="utf-8").splitlines()
        ]
        assert out[0]["tokens"] == ["HELLO", "WORLD"]
        assert out[1]["tokens"] == ["FOO"]

    def test_single_fused_backend_call(self, nz, tmp_path):
        src = tmp_path / "in.tokens.jsonl"
        src.write_text(
            "\n".join(
                json.dumps({"sentence_idx": i, "tokens": ["a", "b"]})
                for i in range(4)
            ) + "\n",
            encoding="utf-8",
        )
        normalize_tokens_file(nz, str(src), str(tmp_path / "out.jsonl"), lang="en")
        assert nz._backend.calls == [4]


class TestAlignmentNumberingAcrossChunks:
    """
    The dataset runner processes records in bounded chunks; the alignment
    sidecar must still be numbered consecutively across them. A per-chunk
    counter produced duplicate ``sentence_idx`` values (``..., 62, 63, 0``)
    for any file larger than one chunk.
    """

    def _run(self, nz, tmp_path, n_records):
        src = tmp_path / "in"
        src.mkdir()
        (src / "a.txt").write_text(
            "\n".join(f"line{i} hello world" for i in range(n_records)) + "\n",
            encoding="utf-8",
        )
        dst = tmp_path / "out"
        normalize_dataset(nz, str(src), str(dst), "text", save_alignment=True)
        return [
            json.loads(line)["sentence_idx"]
            for line in (dst / "a.alignment.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
        ]

    def test_indices_unique_and_consecutive_past_one_chunk(self, nz, tmp_path):
        from mlnorm.runners import _TEXT_BATCH_SIZE

        n = _TEXT_BATCH_SIZE + 1
        indices = self._run(nz, tmp_path, n)
        assert indices == list(range(n))

    def test_indices_span_multiple_chunks(self, nz, tmp_path):
        from mlnorm.runners import _TEXT_BATCH_SIZE

        n = _TEXT_BATCH_SIZE * 2 + 3
        indices = self._run(nz, tmp_path, n)
        assert len(set(indices)) == n
        assert indices == sorted(indices)
