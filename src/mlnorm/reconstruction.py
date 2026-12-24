"""
Stage 5 — Reconstruction / Detokenization (Back-End) (§9).

Converts per-token ÚFAL outputs into a fluent normalized string.
Language-conditioned; handles COPY, SUB, SPLIT, MERGE, DELETE operations,
spacing, punctuation detokenization, and casing restoration.
"""

from __future__ import annotations

import re
from typing import Optional

from mlnorm.models import (
    Alignment,
    Candidate,
    EditOp,
    NormalizedToken,
    NormalizationResult,
    Token,
    TokenKind,
)
from mlnorm.profiles import LangProfile


# ---------------------------------------------------------------------------
# §9.1 — Op classification
# ---------------------------------------------------------------------------

def classify_ops(
    tokens: list[Token],
    outputs: list[str],
    scores: list[float],
    profile: LangProfile,
    backends: Optional[list[str]] = None,
    candidate_sources: Optional[list[str]] = None,
    abstained: Optional[list[bool]] = None,
    alternatives: Optional[list[list[Candidate]]] = None,
    score_kinds: Optional[list[Optional[str]]] = None,
) -> list[NormalizedToken]:
    """
    Classify each token's edit operation from its output (§9.1).

    Rules:
        - output == raw → COPY
        - output == "" and immediately adjacent to the previous non-empty
          token (or part of a contiguous run of empties after it) → MERGE (tail)
        - output == "" otherwise → DELETE
        - " " in output.strip() → SPLIT
        - else → SUB

    Args:
        tokens: Input tokens for a sentence.
        outputs: ÚFAL output string for each token.
        scores: Model score for each token.
        profile: Language profile.
        backends: Backend name per token (provenance).
        candidate_sources: Candidate source per token (provenance).
        abstained: Whether shared abstention reverted each token.
        alternatives: Runner-up candidates per token (only when the caller
            requested candidates).
        score_kinds: What each score stands for (``Candidate.score_kind``).

    Returns:
        List of NormalizedToken with classified ops.
    """
    normalized_tokens: list[NormalizedToken] = []
    # prev_op tracks the operation of the immediately preceding token.
    # MERGE is only valid when the preceding token was a merge-capable head
    # (SUB or SPLIT, meaning its output incorporated content from neighbours)
    # or another MERGE tail (continuing a multi-token merge chain).
    # A COPY head cannot start a merge — if the output equals the raw text,
    # the model didn't absorb any adjacent token.
    prev_op: Optional[EditOp] = None

    for i, (token, output, score) in enumerate(zip(tokens, outputs, scores)):
        raw = token.text

        if output == raw:
            op = EditOp.COPY
        elif output == "":
            # MERGE tail: the immediately preceding token was either
            # a merge head (SUB/SPLIT — its output differs from raw,
            # possibly incorporating this token's content) or another
            # MERGE tail (continuing a chain like "x á c" → "xác","","").
            # Otherwise this is a standalone DELETE (filler word removal).
            if prev_op in (EditOp.SUB, EditOp.SPLIT, EditOp.MERGE):
                op = EditOp.MERGE
            else:
                op = EditOp.DELETE
        elif " " in output.strip():
            op = EditOp.SPLIT
        else:
            op = EditOp.SUB

        normalized_tokens.append(NormalizedToken(
            source=[token],
            raw=token.text,
            output=output,
            op=op,
            score=score,
            backend=backends[i] if backends else "",
            candidate_source=candidate_sources[i] if candidate_sources else "",
            abstained=abstained[i] if abstained else False,
            alternatives=list(alternatives[i]) if alternatives else [],
            score_kind=score_kinds[i] if score_kinds else None,
        ))

        prev_op = op

    # Fold MERGE tails into their head's source list (for alignment/tracing)
    _fold_merge_sources(normalized_tokens)

    return normalized_tokens


def _fold_merge_sources(tokens: list[NormalizedToken]) -> None:
    """
    Fold MERGE tail tokens' sources into the preceding head token's source list.

    This is purely for the alignment/trace output — reconstruction already
    handles merges correctly by skipping empty outputs.
    """
    head_idx: Optional[int] = None
    for i, nt in enumerate(tokens):
        if nt.op == EditOp.MERGE and head_idx is not None:
            tokens[head_idx].source.append(nt.source[0])
        elif nt.output != "":
            head_idx = i


# ---------------------------------------------------------------------------
# §9.2 — Reconstruction algorithm
# ---------------------------------------------------------------------------

def reconstruct(
    normalized_tokens: list[NormalizedToken],
    profile: LangProfile,
    return_alignment: bool = False,
) -> tuple[str, list[Alignment]]:
    """
    Reconstruct the normalized string from per-token outputs (§9.2).

    Single left-to-right pass: skip empties, place pieces with appropriate spacing.
    Uses each source token's ``space_after`` flag to decide whether a space
    should separate it from the next piece, preserving the input's spacing
    decisions (e.g. standalone punctuation tokens stay space-separated).

    When *return_alignment* is True, alignment records are built during
    reconstruction using cursor positions — no post-hoc ``str.find()`` needed.

    Args:
        normalized_tokens: Classified normalized tokens.
        profile: Language profile.
        return_alignment: Whether to compute alignments.

    Returns:
        A tuple of (reconstructed_text, alignment_list).
        The alignment list is empty when *return_alignment* is False.
    """
    spaceless = not profile.uses_spaces
    out: list[str] = []
    cursor = 0  # current position in the output buffer
    prev_nt: Optional[NormalizedToken] = None
    # Pre-alignment records: (nt, out_start, out_end) before casing restoration.
    pre_align: list[tuple[NormalizedToken, int, int]] = []

    for nt in normalized_tokens:
        if nt.output == "":
            # MERGE tail or DELETE — contributes nothing
            continue

        piece = nt.output

        if not out:
            out.append(piece)
            if return_alignment:
                pre_align.append((nt, cursor, cursor + len(piece)))
            cursor += len(piece)
        elif spaceless:
            out.append(piece)
            if return_alignment:
                pre_align.append((nt, cursor, cursor + len(piece)))
            cursor += len(piece)
        else:
            # Use space_after from the previous non-empty token's last source
            # to decide whether a space belongs here. This preserves the
            # original spacing for standalone punctuation (e.g. "tu .").
            if prev_nt is not None and not prev_nt.source[-1].space_after:
                out.append(piece)
                if return_alignment:
                    pre_align.append((nt, cursor, cursor + len(piece)))
                cursor += len(piece)
            else:
                out.append(" " + piece)
                # Space occupies 1 char, then the piece follows
                if return_alignment:
                    pre_align.append((nt, cursor + 1, cursor + 1 + len(piece)))
                cursor += 1 + len(piece)

        prev_nt = nt

    text = "".join(out)

    text = restore_casing(text, normalized_tokens, profile)

    # Build alignment from cursor positions (already correct even after
    # casing restoration, because restore_casing preserves string length).
    alignments: list[Alignment] = []
    if return_alignment:
        for nt, out_start, out_end in pre_align:
            src_start = nt.source[0].start
            src_end = nt.source[-1].end
            alignments.append(Alignment(
                src_start=src_start,
                src_end=src_end,
                out_start=out_start,
                out_end=out_end,
                op=nt.op,
            ))

    return text, alignments


# ---------------------------------------------------------------------------
# §9.2 — Punctuation detokenization
# ---------------------------------------------------------------------------

# Punctuation that should not have a space BEFORE it
_NO_SPACE_BEFORE = set(",.!?;:)]}>»'\"")
# Punctuation that should not have a space AFTER it
_NO_SPACE_AFTER = set("([{<«'\"")


def detokenize_punctuation(text: str, profile: LangProfile) -> str:
    """
    Apply standard punctuation spacing rules (§9.2).

    Removes spurious spaces around punctuation marks to produce fluent output.
    """
    # Remove space before closing/trailing punctuation
    for ch in _NO_SPACE_BEFORE:
        text = text.replace(f" {ch}", ch)

    # Remove space after opening punctuation
    for ch in _NO_SPACE_AFTER:
        text = text.replace(f"{ch} ", ch)

    # Collapse multiple spaces
    text = re.sub(r"  +", " ", text)

    return text.strip()


# ---------------------------------------------------------------------------
# §9.4 — Casing restoration
# ---------------------------------------------------------------------------

def restore_casing(
    text: str,
    normalized_tokens: list[NormalizedToken],
    profile: LangProfile,
) -> str:
    """
    Optionally restore original casing for COPY tokens (§9.4).

    In 'faithful' mode (default): return as-is (lowercased for LC languages).
    In 'restore' mode: for COPY tokens, copy casing from source surface;
                       for SUB/SPLIT/MERGE, keep model output (lowercase).
    """
    if not profile.lowercase:
        return text
    if profile.casing != "restore":
        return text

    # Build a mapping from lowercased output pieces to their original casing
    # Only for COPY tokens where we can safely restore
    pieces: list[str] = []
    for nt in normalized_tokens:
        if nt.output == "":
            continue
        if nt.op == EditOp.COPY:
            # Use original surface form (preserves casing)
            pieces.append(nt.raw)
        else:
            pieces.append(nt.output)

    # Rejoin with the same spacing logic used by reconstruct()
    spaceless = not profile.uses_spaces
    out: list[str] = []
    prev_nt: Optional[NormalizedToken] = None
    piece_idx = 0
    for nt in normalized_tokens:
        if nt.output == "":
            continue
        piece = pieces[piece_idx]
        piece_idx += 1

        if not out:
            out.append(piece)
        elif spaceless:
            out.append(piece)
        else:
            if prev_nt is not None and not prev_nt.source[-1].space_after:
                out.append(piece)
            else:
                out.append(" " + piece)
        prev_nt = nt

    return "".join(out)


# ---------------------------------------------------------------------------
# §9.5 — Optional merge-repair heuristic
# ---------------------------------------------------------------------------

def apply_merge_repair(
    normalized_tokens: list[NormalizedToken],
    threshold: float = 0.5,
) -> list[NormalizedToken]:
    """
    Optional heuristic to detect and repair broken merges (§9.5).

    If a head token's output ends with a suffix that the next token's output
    would duplicate, drop the duplicate by setting its output to "" and op to MERGE.

    This is a heuristic — use with caution and measure its effect.

    Args:
        normalized_tokens: Classified tokens.
        threshold: Minimum overlap ratio (overlap_len / next_token_len) to trigger repair.

    Returns:
        Modified token list (in-place).
    """
    for i in range(len(normalized_tokens) - 1):
        head = normalized_tokens[i]
        tail = normalized_tokens[i + 1]

        if head.output == "" or tail.output == "":
            continue
        if tail.op == EditOp.COPY:
            # Check if head's output ends with tail's output
            tail_text = tail.output
            if head.output.endswith(tail_text):
                overlap_ratio = len(tail_text) / max(len(head.output), 1)
                if overlap_ratio >= threshold:
                    normalized_tokens[i + 1] = NormalizedToken(
                        source=tail.source,
                        raw=tail.raw,
                        output="",
                        op=EditOp.MERGE,
                        score=tail.score,
                        backend=tail.backend,
                        candidate_source=tail.candidate_source,
                        abstained=tail.abstained,
                        decision_trace=tail.decision_trace,
                        alternatives=tail.alternatives,
                        score_kind=tail.score_kind,
                    )

    return normalized_tokens


# ---------------------------------------------------------------------------
# §10.3 — Alignment computation
# ---------------------------------------------------------------------------

def compute_alignment(
    normalized_tokens: list[NormalizedToken],
    output_text: str,
    profile: LangProfile,
) -> list[Alignment]:
    """
    Compute input→output character-span alignments (§10.3).

    Maps each non-empty normalized token's source span to its position
    in the output string.

    Args:
        normalized_tokens: Classified tokens with source offsets.
        output_text: The reconstructed output string.
        profile: Language profile.

    Returns:
        List of Alignment objects.
    """
    alignments: list[Alignment] = []
    out_offset = 0

    for nt in normalized_tokens:
        if nt.output == "":
            continue

        # Source span: from the first source token's start to the last's end
        src_start = nt.source[0].start
        src_end = nt.source[-1].end

        # Find the output piece in the output text
        piece = nt.output
        out_start = output_text.find(piece, out_offset)
        if out_start == -1:
            # Fallback: use current offset
            out_start = out_offset
        out_end = out_start + len(piece)

        alignments.append(Alignment(
            src_start=src_start,
            src_end=src_end,
            out_start=out_start,
            out_end=out_end,
            op=nt.op,
        ))

        out_offset = out_end

    return alignments


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def reconstruct_normalized(
    tokens: list[Token],
    outputs: list[str],
    scores: list[float],
    profile: LangProfile,
    merge_repair: bool = False,
    return_alignment: bool = False,
    detokenize_punct: bool = False,
    backends: Optional[list[str]] = None,
    candidate_sources: Optional[list[str]] = None,
    abstained: Optional[list[bool]] = None,
    alternatives: Optional[list[list[Candidate]]] = None,
    score_kinds: Optional[list[Optional[str]]] = None,
) -> NormalizationResult:
    """
    Full Stage 5 pipeline: classify ops → reconstruct → compute alignment (§9, §10).

    Args:
        tokens: Input tokens for a sentence.
        outputs: ÚFAL output string per token.
        scores: Model score per token.
        profile: Language profile.
        merge_repair: Whether to apply the merge-repair heuristic (§9.5).
        return_alignment: Whether to compute alignments.
        detokenize_punct: Whether to apply punctuation spacing normalization
            (e.g. ``"hello ."`` → ``"hello."``).  When enabled together with
            *return_alignment*, alignment is computed on the **pre-detokenization**
            text and output offsets may not match the final string.
        backends: Backend name per token (provenance).
        candidate_sources: Candidate source per token (provenance).
        abstained: Whether shared abstention reverted each token.
        alternatives: Runner-up candidates per token (only when requested).
        score_kinds: What each score stands for (``Candidate.score_kind``).

    Returns:
        A NormalizationResult with the normalized text, tokens, and optional alignment.
    """
    normalized_tokens = classify_ops(
        tokens, outputs, scores, profile,
        backends=backends, candidate_sources=candidate_sources,
        abstained=abstained, alternatives=alternatives, score_kinds=score_kinds,
    )

    if merge_repair:
        normalized_tokens = apply_merge_repair(normalized_tokens)

    text, alignment = reconstruct(normalized_tokens, profile,
                                  return_alignment=return_alignment)

    if detokenize_punct:
        text = detokenize_punctuation(text, profile)

    return NormalizationResult(
        text=text,
        lang=profile.lang,
        tokens=normalized_tokens,
        alignment=alignment,
    )
