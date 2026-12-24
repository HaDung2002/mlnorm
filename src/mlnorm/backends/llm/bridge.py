"""
String-to-token alignment bridge for the LLM backend (SS5 of LLM_BACKEND_SPEC.md).

Implements a monotonic DP aligner that maps whitespace-split output words
to input tokens using character-level edit distance as the cost function.
Supports 1:1 (COPY/SUB), 1:N (SPLIT), N:1 (MERGE), and 1:0 (DELETE)
alignment transitions.
"""

from __future__ import annotations

from mlnorm.backend import Candidate, TokenPrediction
from mlnorm.models import SCORE_CONVENTION, SCORE_PLACEHOLDER, Token


def _rejoin_tokens(tokens: list[Token]) -> str:
    """Rejoin tokenized sentence back into a string (SS2.3)."""
    if not tokens:
        return ""
    parts: list[str] = []
    for tok in tokens:
        parts.append(tok.text)
        if tok.space_after:
            parts.append(" ")
    return "".join(parts).strip()


# ---------------------------------------------------------------------------
# Edit-distance cost for alignment
# ---------------------------------------------------------------------------

def _char_edit_distance(a: str, b: str) -> int:
    """Levenshtein edit distance between two strings."""
    if len(a) < len(b):
        return _char_edit_distance(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j] + 1, prev[j + 1] + 1, prev[j] + cost))
        prev = curr
    return prev[-1]


def _alignment_cost(src: str, tgt: str) -> float:
    """
    Normalized alignment cost between source and target strings.

    Uses case-folded edit distance / max(len) so that case-insensitive
    matches are preferred. Returns 0.0 for identical (case-insensitive)
    strings, up to 1.0 for completely different strings.
    """
    src_lower = src.lower()
    tgt_lower = tgt.lower()
    if src_lower == tgt_lower:
        return 0.0
    max_len = max(len(src_lower), len(tgt_lower))
    if max_len == 0:
        return 0.0
    return _char_edit_distance(src_lower, tgt_lower) / max_len


# ---------------------------------------------------------------------------
# Monotonic DP alignment
# ---------------------------------------------------------------------------

# Penalty for DELETE (input token has no output) — low enough that
# deletion is preferred over a bad MERGE that swallows unrelated words.
_DELETE_PENALTY = 0.8
# Penalty for MERGE operations (per merge step) — high enough to
# prevent merging unrelated adjacent tokens.
_MERGE_PENALTY = 0.5
# Max number of output words to consider for a SPLIT (1→N)
_MAX_SPLIT = 4
# Max number of input tokens to consider for a MERGE (N→1)
_MAX_MERGE = 4


def _monotonic_align(
    input_words: list[str],
    output_words: list[str],
) -> list[tuple[int, int, int]]:
    """
    Monotonic DP alignment between input tokens and output words.

    Returns a list of ``(input_idx, out_start, out_end)`` tuples, one
    per input token, where ``output_words[out_start:out_end]`` are the
    output words aligned to that input token.  ``out_start == out_end``
    means the input token was deleted (no output).

    Transitions:
      - 1:1 — one input token maps to one output word (COPY/SUB)
      - 1:N — one input token maps to N consecutive output words (SPLIT)
      - N:1 — N consecutive input tokens map to one output word (MERGE)
      - 1:0 — one input token maps to nothing (DELETE)
    """
    n = len(input_words)
    m = len(output_words)

    if n == 0:
        return []
    if m == 0:
        return [(i, 0, 0) for i in range(n)]

    # dp[i][j] = minimum cost to align input_words[:i] with output_words[:j]
    INF = float("inf")
    dp = [[INF] * (m + 1) for _ in range(n + 1)]
    # backtrack[i][j] = (prev_i, prev_j) for traceback
    bt = [[(0, 0)] * (m + 1) for _ in range(n + 1)]

    dp[0][0] = 0.0

    for i in range(n + 1):
        for j in range(m + 1):
            if dp[i][j] == INF:
                continue
            cost_here = dp[i][j]

            # Transition: DELETE — consume one input, zero output
            if i < n:
                new_cost = cost_here + _DELETE_PENALTY
                if new_cost < dp[i + 1][j]:
                    dp[i + 1][j] = new_cost
                    bt[i + 1][j] = (i, j)

            # Transition: 1:K — consume one input, K output words (K=1 is SUB/COPY, K>1 is SPLIT)
            if i < n:
                for k in range(1, min(_MAX_SPLIT, m - j) + 1):
                    merged_out = " ".join(output_words[j:j + k])
                    c = _alignment_cost(input_words[i], merged_out)
                    # Small penalty for splits (k > 1) to prefer 1:1
                    split_penalty = 0.1 * (k - 1)
                    new_cost = cost_here + c + split_penalty
                    if new_cost < dp[i + 1][j + k]:
                        dp[i + 1][j + k] = new_cost
                        bt[i + 1][j + k] = (i, j)

            # Transition: MERGE — consume K input tokens, one output word
            if j < m:
                for k in range(2, min(_MAX_MERGE, n - i) + 1):
                    merged_in = " ".join(input_words[i:i + k])
                    c = _alignment_cost(merged_in, output_words[j])
                    merge_penalty = _MERGE_PENALTY * (k - 1)
                    new_cost = cost_here + c + merge_penalty
                    if new_cost < dp[i + k][j + 1]:
                        dp[i + k][j + 1] = new_cost
                        bt[i + k][j + 1] = (i, j)

    # Find best endpoint — ideally dp[n][m], but allow unmatched trailing
    # output words (appended to last token)
    best_j = m
    best_cost = dp[n][m]
    # Allow consuming all input before all output is consumed
    for j in range(m + 1):
        if dp[n][j] < best_cost:
            best_cost = dp[n][j]
            best_j = j

    # Traceback
    path: list[tuple[int, int]] = []  # (i, j) states visited
    ci, cj = n, best_j
    while (ci, cj) != (0, 0):
        pi, pj = bt[ci][cj]
        path.append((pi, pj))
        ci, cj = pi, pj
    path.reverse()

    # Convert path to per-input-token alignment
    result: list[tuple[int, int, int]] = []
    for step_idx in range(len(path)):
        si, sj = path[step_idx]
        if step_idx + 1 < len(path):
            ni, nj = path[step_idx + 1]
        else:
            ni, nj = n, best_j

        consumed_input = ni - si
        consumed_output = nj - sj

        if consumed_input == 0:
            continue

        if consumed_input == 1:
            # 1:K (K=0 for DELETE, K=1 for COPY/SUB, K>1 for SPLIT)
            result.append((si, sj, nj))
        else:
            # N:1 MERGE — first input token gets the output, rest get empty
            if consumed_output > 0:
                result.append((si, sj, nj))
                for extra_i in range(si + 1, ni):
                    result.append((extra_i, nj, nj))
            else:
                # N:0 — all deleted
                for di in range(si, ni):
                    result.append((di, sj, sj))

    # If there are trailing output words not consumed, append to last token
    if best_j < m and result:
        last = result[-1]
        result[-1] = (last[0], last[1], m)

    # Sort by input index (should already be sorted, but ensure)
    result.sort(key=lambda x: x[0])

    # Fill in any missing input indices (shouldn't happen, but be safe)
    if len(result) < n:
        covered = {r[0] for r in result}
        for i in range(n):
            if i not in covered:
                result.append((i, 0, 0))
        result.sort(key=lambda x: x[0])

    return result


# ---------------------------------------------------------------------------
# Public bridge function
# ---------------------------------------------------------------------------

def _bridge_to_tokens(
    tokens: list[Token],
    output: str,
) -> list[TokenPrediction]:
    """
    Bridge string-level output to token-level predictions (SS5).

    Uses monotonic DP alignment to map whitespace-split output words to
    input tokens based on character-level edit distance. Supports COPY,
    SUB, SPLIT, MERGE, and DELETE operations.

    A word has no score of its own here: 1.0 for a token that is unchanged and
    0.5 for any other are fixed numbers, and labelled as such.
    """
    if not tokens:
        return []

    input_text = _rejoin_tokens(tokens)

    # Identical -> all copies (fast path)
    if output == input_text:
        return [
            TokenPrediction(i, [Candidate(tok.text, 1.0, "copy", SCORE_CONVENTION)], "llm",
                            copy_score=1.0)
            for i, tok in enumerate(tokens)
        ]

    input_words = [tok.text for tok in tokens]
    output_words = output.split() if output else []

    if not output_words:
        # Empty output -> all copies
        return [
            TokenPrediction(i, [Candidate(tok.text, 0.5, "copy", SCORE_PLACEHOLDER)], "llm",
                            copy_score=0.5)
            for i, tok in enumerate(tokens)
        ]

    alignment = _monotonic_align(input_words, output_words)
    preds: list[TokenPrediction] = []

    for i, tok in enumerate(tokens):
        if i < len(alignment):
            _, out_start, out_end = alignment[i]
        else:
            out_start, out_end = 0, 0

        if out_start == out_end:
            # DELETE — no output for this token, keep as empty (merge tail)
            cand = Candidate("", 0.5, "llm", SCORE_PLACEHOLDER)
        else:
            aligned_text = " ".join(output_words[out_start:out_end])
            if aligned_text == tok.text:
                cand = Candidate(tok.text, 1.0, "copy", SCORE_CONVENTION)
            else:
                cand = Candidate(aligned_text, 0.5, "llm", SCORE_PLACEHOLDER)

        preds.append(TokenPrediction(i, [cand], "llm"))

    return preds
