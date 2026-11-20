"""
Evaluation Design — Dual-Mode (§12).

Provides both oracle-mode (gold tokenization) and end-to-end (raw input)
evaluation. Adapted from ufal/utility/error.py to be self-contained.

Metrics:
  - Token-level: LAI, Accuracy, ERR, Precision, Recall, F1 (§12.1)
  - String-level: Exact match, CER, chrF (§12.2)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from mlnorm.norm_data import NormFileReport

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom exception for shape mismatches
# ---------------------------------------------------------------------------

class ShapeMismatchError(ValueError):
    """Raised when gold/pred shapes do not match during evaluation."""


def validate_raw_identity(
    gold_raw: list[list[str]],
    pred_raw: list[list[str]],
) -> None:
    """Verify that the raw (input) columns of gold and prediction match.

    Two .norm files may have the same shape but refer to different
    datasets.  Comparing them silently produces meaningless metrics.
    This check catches that scenario.

    Args:
        gold_raw: Raw column loaded from the gold file.
        pred_raw: Raw column loaded from the prediction file.

    Raises:
        ShapeMismatchError: If any raw token differs.
    """
    if len(gold_raw) != len(pred_raw):
        raise ShapeMismatchError(
            f"Raw column sentence count mismatch: "
            f"gold={len(gold_raw)}, pred={len(pred_raw)}"
        )
    for si, (g_sent, p_sent) in enumerate(zip(gold_raw, pred_raw)):
        if len(g_sent) != len(p_sent):
            raise ShapeMismatchError(
                f"Raw column sentence {si} token count mismatch: "
                f"gold={len(g_sent)}, pred={len(p_sent)}"
            )
        for ti, (g_tok, p_tok) in enumerate(zip(g_sent, p_sent)):
            if g_tok != p_tok:
                raise ShapeMismatchError(
                    f"Raw column mismatch at sentence {si}, token {ti}: "
                    f"gold={g_tok!r}, pred={p_tok!r}. "
                    f"Gold and prediction files may refer to different datasets."
                )


# ---------------------------------------------------------------------------
# Token-level metrics (adapted from ÚFAL's error.py)
# ---------------------------------------------------------------------------

@dataclass
class TokenOutcome:
    """Per-token evaluation outcome for error analysis and regression export."""
    sent_idx: int
    token_idx: int
    raw: str
    gold: str
    pred: str
    bucket: str  # one of the OUTCOME_* constants


# Mutually exclusive outcome buckets
OUTCOME_CORRECT_COPY = "correct_copy"
OUTCOME_CORRECT_NORM = "correct_normalization"
OUTCOME_OVER_NORM = "over_normalization"
OUTCOME_MISSED_NORM = "missed_normalization"
OUTCOME_WRONG_NORM = "wrong_normalization"


def classify_outcome(raw: str, gold: str, pred: str) -> str:
    """Classify a single token into one of five mutually exclusive outcome buckets."""
    if raw == gold and pred == gold:
        return OUTCOME_CORRECT_COPY
    if raw != gold and pred == gold:
        return OUTCOME_CORRECT_NORM
    if raw == gold and pred != gold:
        return OUTCOME_OVER_NORM
    if raw != gold and pred == raw:
        return OUTCOME_MISSED_NORM
    # raw != gold, pred != raw, pred != gold
    return OUTCOME_WRONG_NORM


@dataclass
class TokenMetrics:
    """Token-level evaluation metrics (§12.1)."""
    total: int = 0
    correct: int = 0
    changed: int = 0
    true_positive: int = 0
    true_negative: int = 0
    false_positive: int = 0
    false_negative: int = 0
    false_positives_indices: list[tuple[int, int]] = field(default_factory=list)
    false_negatives_indices: list[tuple[int, int]] = field(default_factory=list)

    # Error buckets: five mutually exclusive outcome counts
    correct_copy: int = 0
    correct_normalization: int = 0
    over_normalization: int = 0
    missed_normalization: int = 0
    wrong_normalization: int = 0

    # Per-token outcome records (populated when return_outcomes=True)
    outcomes: list[TokenOutcome] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0

    @property
    def lai(self) -> float:
        """Leave-As-Is baseline accuracy."""
        return (self.total - self.changed) / self.total if self.total > 0 else 0.0

    @property
    def err(self) -> Optional[float]:
        """Error Reduction Rate: (accuracy - LAI) / (1 - LAI).

        Returns None when LAI >= 1.0 (no tokens need normalization),
        since ERR is undefined in that case.
        """
        if self.lai >= 1.0:
            return None
        return (self.accuracy - self.lai) / (1.0 - self.lai)

    @property
    def precision(self) -> float:
        denom = self.true_positive + self.false_positive
        return self.true_positive / denom if denom > 0 else 0.0

    @property
    def recall(self) -> float:
        denom = self.true_positive + self.false_negative
        return self.true_positive / denom if denom > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    def summary(self) -> dict[str, float]:
        return {
            "LAI": self.lai,
            "Accuracy": self.accuracy,
            "ERR": self.err,
            "Precision": self.precision,
            "Recall": self.recall,
            "F1": self.f1,
        }

    def bucket_summary(self) -> dict[str, int]:
        """Return error bucket counts (five mutually exclusive outcomes)."""
        return {
            "correct_copy": self.correct_copy,
            "correct_normalization": self.correct_normalization,
            "over_normalization": self.over_normalization,
            "missed_normalization": self.missed_normalization,
            "wrong_normalization": self.wrong_normalization,
        }


def compute_token_metrics(
    raw: list[list[str]],
    gold: list[list[str]],
    pred: list[list[str]],
    *,
    return_outcomes: bool = False,
) -> TokenMetrics:
    """
    Compute token-level metrics matching ÚFAL's normEval.py (§12.1 Check 1).

    Adapted from ufal/utility/error.py to be self-contained.

    Args:
        raw: Raw input tokens per sentence.
        gold: Gold normalized tokens per sentence.
        pred: Predicted normalized tokens per sentence.
        return_outcomes: If True, populate ``metrics.outcomes`` with
            per-token :class:`TokenOutcome` records for error analysis.

    Returns:
        TokenMetrics with all counts and derived metrics.

    Raises:
        ShapeMismatchError: If sentence counts or per-sentence token counts
            do not match between raw/gold/pred.
    """
    if len(raw) != len(gold):
        raise ShapeMismatchError(
            f"Sentence count mismatch: raw={len(raw)}, gold={len(gold)}"
        )
    if len(gold) != len(pred):
        raise ShapeMismatchError(
            f"Sentence count mismatch: gold={len(gold)}, pred={len(pred)}"
        )

    metrics = TokenMetrics()

    for sent_idx, (sent_raw, sent_gold, sent_pred) in enumerate(
        zip(raw, gold, pred)
    ):
        if len(sent_raw) != len(sent_gold):
            raise ShapeMismatchError(
                f"Sentence {sent_idx} token count mismatch: "
                f"raw={len(sent_raw)}, gold={len(sent_gold)}"
            )
        if len(sent_gold) != len(sent_pred):
            raise ShapeMismatchError(
                f"Sentence {sent_idx} token count mismatch: "
                f"gold={len(sent_gold)}, pred={len(sent_pred)}"
            )

        for word_idx, (w_raw, w_gold, w_pred) in enumerate(
            zip(sent_raw, sent_gold, sent_pred)
        ):
            metrics.total += 1

            if w_raw != w_gold:
                metrics.changed += 1
            if w_gold == w_pred:
                metrics.correct += 1

            # TP/TN/FP/FN classification
            if w_raw == w_gold and w_gold == w_pred:
                metrics.true_negative += 1
            elif w_raw == w_gold and w_gold != w_pred:
                metrics.false_positive += 1
                metrics.false_positives_indices.append((sent_idx, word_idx))
            elif w_raw != w_gold and w_gold != w_pred:
                metrics.false_negative += 1
                metrics.false_negatives_indices.append((sent_idx, word_idx))
            elif w_raw != w_gold and w_gold == w_pred:
                metrics.true_positive += 1

            # Error bucket classification
            bucket = classify_outcome(w_raw, w_gold, w_pred)
            if bucket == OUTCOME_CORRECT_COPY:
                metrics.correct_copy += 1
            elif bucket == OUTCOME_CORRECT_NORM:
                metrics.correct_normalization += 1
            elif bucket == OUTCOME_OVER_NORM:
                metrics.over_normalization += 1
            elif bucket == OUTCOME_MISSED_NORM:
                metrics.missed_normalization += 1
            elif bucket == OUTCOME_WRONG_NORM:
                metrics.wrong_normalization += 1

            if return_outcomes:
                metrics.outcomes.append(TokenOutcome(
                    sent_idx=sent_idx,
                    token_idx=word_idx,
                    raw=w_raw,
                    gold=w_gold,
                    pred=w_pred,
                    bucket=bucket,
                ))

    return metrics


# ---------------------------------------------------------------------------
# String-level metrics (§12.2)
# ---------------------------------------------------------------------------

@dataclass
class StringMetrics:
    """String-level evaluation metrics (§12.2)."""
    total: int = 0
    exact_match: int = 0
    total_cer: float = 0.0
    total_chrf: float = 0.0
    corpus_chrf: float = 0.0
    total_ref_chars: int = 0
    total_edit_distance: int = 0

    @property
    def exact_match_rate(self) -> float:
        return self.exact_match / self.total if self.total > 0 else 0.0

    @property
    def avg_cer(self) -> float:
        return self.total_cer / self.total if self.total > 0 else 0.0

    @property
    def corpus_cer(self) -> Optional[float]:
        """Corpus-level CER: sum(edit_distance) / sum(reference_chars).

        Returns None when total reference characters is zero, since
        corpus CER is undefined in that case.
        """
        if self.total_ref_chars == 0:
            return None
        return self.total_edit_distance / self.total_ref_chars

    @property
    def avg_chrf(self) -> float:
        return self.total_chrf / self.total if self.total > 0 else 0.0

    def summary(self) -> dict[str, object]:
        chrf_label = "ChrF2" if _HAS_SACREBLEU else "ChrF(builtin)"
        return {
            "ExactMatch": self.exact_match_rate,
            "AvgCER": self.avg_cer,
            "CorpusCER": self.corpus_cer,
            f"Avg{chrf_label}": self.avg_chrf,
            f"Corpus{chrf_label}": self.corpus_chrf,
        }


def _edit_distance(s1: str, s2: str) -> int:
    """Compute character-level Levenshtein edit distance."""
    if len(s1) < len(s2):
        return _edit_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    prev_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row

    return prev_row[-1]


def _char_ngrams(text: str, n: int) -> dict[str, int]:
    """Extract character n-grams with counts."""
    ngrams: dict[str, int] = {}
    for i in range(len(text) - n + 1):
        ng = text[i:i + n]
        ngrams[ng] = ngrams.get(ng, 0) + 1
    return ngrams


def _chrf_score_builtin(
    reference: str, hypothesis: str, max_n: int = 6, beta: float = 2.0,
) -> float:
    """
    Compute chrF score between two strings (built-in fallback).

    Simplified version of chrF (character n-gram F-score).  Used only when
    sacrebleu is not installed.
    """
    if not reference and not hypothesis:
        return 1.0
    if not reference or not hypothesis:
        return 0.0

    total_precision = 0.0
    total_recall = 0.0
    count = 0

    for n in range(1, max_n + 1):
        ref_ngrams = _char_ngrams(reference, n)
        hyp_ngrams = _char_ngrams(hypothesis, n)

        if not ref_ngrams or not hyp_ngrams:
            continue

        matches = sum(
            min(ref_ngrams.get(ng, 0), hyp_ngrams.get(ng, 0))
            for ng in hyp_ngrams
        )

        precision = matches / sum(hyp_ngrams.values()) if hyp_ngrams else 0.0
        recall = matches / sum(ref_ngrams.values()) if ref_ngrams else 0.0

        total_precision += precision
        total_recall += recall
        count += 1

    if count == 0:
        return 0.0

    avg_p = total_precision / count
    avg_r = total_recall / count

    if avg_p + avg_r == 0:
        return 0.0

    beta_sq = beta ** 2
    chrf = (1 + beta_sq) * avg_p * avg_r / (beta_sq * avg_p + avg_r)
    return chrf


# Try to use sacrebleu for chrF2 (standard, reproducible, with signature).
# Falls back to the built-in simplified version if sacrebleu is not installed.
try:
    from sacrebleu.metrics import CHRF as _SB_CHRF

    _HAS_SACREBLEU = True
except ImportError:
    _HAS_SACREBLEU = False


def _chrf_score(reference: str, hypothesis: str) -> float:
    """Compute sentence-level chrF score (0–1 scale).

    Uses sacrebleu's chrF2 (beta=2, char_order=6, word_order=0) when
    available; falls back to the built-in simplified version otherwise.
    """
    if _HAS_SACREBLEU:
        metric = _SB_CHRF(char_order=6, word_order=0, beta=2)
        result = metric.corpus_score([hypothesis], [[reference]])
        return result.score / 100.0  # sacrebleu returns [0, 100]
    return _chrf_score_builtin(reference, hypothesis)


def corpus_chrf(
    references: list[str], hypotheses: list[str],
) -> float:
    """Compute corpus-level chrF2 score (0–1 scale).

    Uses sacrebleu for proper corpus-level aggregation when available.
    Falls back to macro-average of sentence-level scores otherwise.

    Raises:
        ShapeMismatchError: If reference and hypothesis lists differ in length.
    """
    if len(references) != len(hypotheses):
        raise ShapeMismatchError(
            f"corpus_chrf: length mismatch: "
            f"references={len(references)}, hypotheses={len(hypotheses)}"
        )
    if not references:
        return 0.0
    if _HAS_SACREBLEU:
        metric = _SB_CHRF(char_order=6, word_order=0, beta=2)
        result = metric.corpus_score(hypotheses, [references])
        return result.score / 100.0
    # Fallback: average sentence-level scores
    total = sum(
        _chrf_score_builtin(ref, hyp)
        for ref, hyp in zip(references, hypotheses)
    )
    return total / len(references)


def chrf_signature() -> str:
    """Return a reproducibility signature for the chrF implementation in use.

    When sacrebleu is available, returns its metric signature string.
    Otherwise returns a description of the built-in fallback.
    """
    if _HAS_SACREBLEU:
        metric = _SB_CHRF(char_order=6, word_order=0, beta=2)
        # sacrebleu requires a corpus_score call before signature is available
        metric.corpus_score(["x"], [["x"]])
        return metric.get_signature().format()
    return "builtin|char_order:6|word_order:0|beta:2|smoothing:none"


def has_sacrebleu() -> bool:
    """Return True if sacrebleu is available."""
    return _HAS_SACREBLEU


def compute_string_metrics(
    gold_strings: list[str],
    pred_strings: list[str],
) -> StringMetrics:
    """
    Compute string-level metrics (§12.2).

    Args:
        gold_strings: Gold normalized strings.
        pred_strings: Predicted normalized strings.

    Returns:
        StringMetrics with exact match, CER, and chrF.

    Raises:
        ShapeMismatchError: If gold and pred have different lengths.
    """
    if len(gold_strings) != len(pred_strings):
        raise ShapeMismatchError(
            f"String count mismatch: gold={len(gold_strings)}, "
            f"pred={len(pred_strings)}"
        )

    metrics = StringMetrics()

    for gold, pred in zip(gold_strings, pred_strings):
        metrics.total += 1

        if gold == pred:
            metrics.exact_match += 1

        # CER: edit distance / reference length
        ed = _edit_distance(gold, pred)
        ref_len = max(len(gold), 1)
        metrics.total_cer += ed / ref_len
        metrics.total_edit_distance += ed
        metrics.total_ref_chars += len(gold)

        # chrF (sentence-level)
        chrf = _chrf_score(gold, pred)
        metrics.total_chrf += chrf

    # Corpus-level chrF2
    metrics.corpus_chrf = corpus_chrf(gold_strings, pred_strings)

    return metrics


# ---------------------------------------------------------------------------
# Data I/O — .norm file format
# ---------------------------------------------------------------------------

class GoldValidationError(ValueError):
    """Raised when a file is not usable as scoring ground truth."""


def require_gold_for_scoring(path: str) -> "NormFileReport":
    """Refuse to score against a file that carries no supervision.

    A ``.norm`` file whose every target is empty is the shape of a *withheld*
    test split, not of a corpus that deletes every token. Scoring against one
    is not merely meaningless, it is maximally misleading: leave-as-is accuracy
    is 0, so a system that outputs nothing scores 1.0 accuracy, 1.0 ERR and 1.0
    F1, and its deletions are counted as correct normalizations.

    Three cases are deliberately kept apart:

    * **Masked gold** — tokens but no usable label: rejected.
    * **Legitimate empty targets** in an otherwise annotated file: kept. An
      empty target is a real merge-tail or deletion annotation, and dropping
      those would discard the very labels a deletion study needs.
    * **All-empty predictions**: never touched by this function. A system that
      deletes everything must stay scorable — that failure is the measurement.

    This is why the check lives here and not in :func:`load_norm_file`, which
    also loads predictions.

    Raises:
        GoldValidationError: If *path* has tokens but no usable gold label, or
            has no token lines at all.
    """
    from mlnorm.norm_data import MaskedDataError, require_gold_file

    try:
        report = require_gold_file(path, allow_empty=False)
    except MaskedDataError as exc:
        raise GoldValidationError(str(exc)) from None
    except FileNotFoundError:
        raise
    if report.suspicious:
        logger.warning(
            "%s: %.1f%% of targets are empty (%d of %d). Empty targets are "
            "legitimate deletion annotations, but this ratio is also what a "
            "partially withheld split looks like. Confirm the file's "
            "provenance before trusting the score.",
            path, 100.0 * report.empty_target_ratio,
            report.n_empty_target, report.n_tokens,
        )
    return report


def load_norm_file(
    path: str,
    load_outputs: bool = True,
    strict: bool = False,
) -> tuple[list[list[str]], ...]:
    """
    Load a .norm file (tab-separated, blank-line-delimited sentences).

    Adapted from ufal/data/abstract_data.py to be self-contained.

    Args:
        path: Path to the .norm file.
        load_outputs: Whether to load the second column (gold normalizations).
        strict: If True, raise an error when a line is missing its output
            column instead of silently copying the input. Use ``strict=True``
            when loading gold or prediction files to detect corruption.

    Returns:
        (inputs,) or (inputs, outputs), each List[List[str]].

    Raises:
        ShapeMismatchError: In strict mode, if any line lacks a second column.
    """
    with open(path, encoding="utf-8") as f:
        content = f.read()

    # Split by blank lines
    blocks = content.split("\n\n")
    # Remove trailing empty block
    blocks = [b for b in blocks if b.strip()]

    sentences = [block.split("\n") for block in blocks]

    inputs = []
    for sent in sentences:
        words = []
        for line in sent:
            if not line.strip():
                continue
            parts = line.split("\t")
            words.append(parts[0])
        if words:
            inputs.append(words)

    if not load_outputs:
        return (inputs,)

    outputs = []
    for sent_idx, sent in enumerate(sentences):
        words = []
        for line_idx, line in enumerate(sent):
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) > 1:
                words.append(parts[1])
            elif strict:
                raise ShapeMismatchError(
                    f"{path}: sentence {sent_idx}, line {line_idx} "
                    f"has no output column (raw={parts[0]!r}). "
                    f"File may be corrupt or is a raw-only file."
                )
            else:
                words.append(parts[0])  # fallback: copy raw
        if words:
            outputs.append(words)

    return inputs, outputs


def save_norm_file(
    path: str,
    inputs: list[list[str]],
    outputs: list[list[str]],
) -> None:
    """
    Save predictions in .norm file format.

    Args:
        path: Output file path.
        inputs: Raw tokens per sentence.
        outputs: Predicted tokens per sentence.

    Raises:
        ShapeMismatchError: If sentence counts or per-sentence token counts
            do not match between inputs and outputs.
    """
    if len(inputs) != len(outputs):
        raise ShapeMismatchError(
            f"save_norm_file: sentence count mismatch: "
            f"inputs={len(inputs)}, outputs={len(outputs)}"
        )
    for sent_idx, (sent_in, sent_out) in enumerate(zip(inputs, outputs)):
        if len(sent_in) != len(sent_out):
            raise ShapeMismatchError(
                f"save_norm_file: sentence {sent_idx} token count mismatch: "
                f"inputs={len(sent_in)}, outputs={len(sent_out)}"
            )

    with open(path, "w", encoding="utf-8") as f:
        for sent_in, sent_out in zip(inputs, outputs):
            for w_in, w_out in zip(sent_in, sent_out):
                f.write(f"{w_in}\t{w_out}\n")
            f.write("\n")


# ---------------------------------------------------------------------------
# Evaluation runners
# ---------------------------------------------------------------------------

def evaluate_oracle(
    raw: list[list[str]],
    gold: list[list[str]],
    pred: list[list[str]],
) -> TokenMetrics:
    """
    Oracle-mode evaluation with gold tokenization (§12.1).

    Uses gold raw-token lists directly (front-end bypassed).
    Token-level metrics must match ÚFAL's published numbers exactly.

    Args:
        raw: Gold raw tokens per sentence.
        gold: Gold normalized tokens per sentence.
        pred: Predicted normalized tokens per sentence.

    Returns:
        TokenMetrics.
    """
    return compute_token_metrics(raw, gold, pred)


def evaluate_end_to_end(
    gold_strings: list[str],
    pred_strings: list[str],
    raw_token_lists: Optional[list[list[str]]] = None,
    gold_token_lists: Optional[list[list[str]]] = None,
    pred_token_lists: Optional[list[list[str]]] = None,
) -> dict[str, object]:
    """
    End-to-end evaluation with raw input (§12.2).

    Computes string-level metrics (exact match, CER, chrF). Optionally
    computes token-level metrics if aligned token lists are provided.

    Args:
        gold_strings: Gold normalized strings.
        pred_strings: Predicted normalized strings.
        raw_token_lists: Optional raw tokens for token-level evaluation.
        gold_token_lists: Optional gold tokens for token-level evaluation.
        pred_token_lists: Optional predicted tokens for token-level evaluation.

    Returns:
        Dictionary with "string_metrics" and optionally "token_metrics".
    """
    # All-or-none: if any token list is provided, all three must be.
    token_args = (raw_token_lists, gold_token_lists, pred_token_lists)
    n_provided = sum(a is not None for a in token_args)
    if 0 < n_provided < 3:
        missing = []
        if raw_token_lists is None:
            missing.append("raw_token_lists")
        if gold_token_lists is None:
            missing.append("gold_token_lists")
        if pred_token_lists is None:
            missing.append("pred_token_lists")
        raise ValueError(
            f"Token-level evaluation requires all three token lists, "
            f"but missing: {', '.join(missing)}"
        )

    result: dict[str, object] = {}

    string_metrics = compute_string_metrics(gold_strings, pred_strings)
    result["string_metrics"] = string_metrics

    if n_provided == 3:
        token_metrics = compute_token_metrics(
            raw_token_lists, gold_token_lists, pred_token_lists  # type: ignore[arg-type]
        )
        result["token_metrics"] = token_metrics

    return result


def format_metrics(metrics: TokenMetrics | StringMetrics, title: str = "") -> str:
    """Format metrics as a human-readable string."""
    lines = []
    if title:
        lines.append(f"=== {title} ===")
    for key, value in metrics.summary().items():
        if isinstance(value, float):
            lines.append(f"  {key:>12s}: {value:.4f}")
        else:
            lines.append(f"  {key:>12s}: {value}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Backend comparison (§10 / Phase 5)
# ---------------------------------------------------------------------------

def format_comparison_table(
    results: dict[str, TokenMetrics | StringMetrics],
    title: str = "Backend Comparison",
) -> str:
    """
    Format a comparison table across multiple backends (§10 of
    PLUGGABLE_BACKENDS_PLAN.md).

    Args:
        results: Mapping from backend label to its metrics object.
        title: Table title.

    Returns:
        A human-readable comparison table string.
    """
    if not results:
        return ""

    # Collect column names from the first entry's summary
    first = next(iter(results.values()))
    columns = list(first.summary().keys())

    # Column widths: max of header and formatted values
    col_w = {c: len(c) for c in columns}
    label_w = max(len(label) for label in results)
    label_w = max(label_w, len("Backend"))

    rows: dict[str, list[str]] = {}
    for label, metrics in results.items():
        summary = metrics.summary()
        cells = []
        for c in columns:
            val = summary.get(c, "")
            cell = f"{val:.4f}" if isinstance(val, float) else str(val)
            col_w[c] = max(col_w[c], len(cell))
            cells.append(cell)
        rows[label] = cells

    # Build table
    lines = []
    if title:
        lines.append(f"=== {title} ===")

    # Header
    header = f"  {'Backend':<{label_w}}"
    for c in columns:
        header += f"  {c:>{col_w[c]}}"
    lines.append(header)

    # Separator
    sep = f"  {'-' * label_w}"
    for c in columns:
        sep += f"  {'-' * col_w[c]}"
    lines.append(sep)

    # Data rows
    for label, cells in rows.items():
        row = f"  {label:<{label_w}}"
        for c, cell in zip(columns, cells):
            row += f"  {cell:>{col_w[c]}}"
        lines.append(row)

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Per-language aggregation (§12 — multi-language evaluation)
# ---------------------------------------------------------------------------

def aggregate_token_metrics(
    per_lang: dict[str, TokenMetrics],
) -> dict[str, object]:
    """
    Aggregate per-language TokenMetrics into micro and macro averages.

    Args:
        per_lang: Mapping from language code to its TokenMetrics.

    Returns:
        Dict with keys ``"per_lang"``, ``"micro"``, ``"macro"``,
        ``"n_languages"`` (total number of languages), and
        ``"n_err_defined"`` (number of languages with defined ERR).
    """
    # Micro: sum sufficient statistics, then compute metrics
    micro = TokenMetrics()
    for m in per_lang.values():
        micro.total += m.total
        micro.correct += m.correct
        micro.changed += m.changed
        micro.true_positive += m.true_positive
        micro.true_negative += m.true_negative
        micro.false_positive += m.false_positive
        micro.false_negative += m.false_negative
        micro.correct_copy += m.correct_copy
        micro.correct_normalization += m.correct_normalization
        micro.over_normalization += m.over_normalization
        micro.missed_normalization += m.missed_normalization
        micro.wrong_normalization += m.wrong_normalization

    # Macro: average per-language metrics (equal weight per language)
    langs = list(per_lang.keys())
    n = len(langs)
    if n == 0:
        return {
            "per_lang": {},
            "micro": TokenMetrics(),
            "macro": {},
            "n_languages": 0,
            "n_err_defined": 0,
        }

    macro: dict[str, Optional[float]] = {}
    for key in ("LAI", "Accuracy", "Precision", "Recall", "F1"):
        values = [per_lang[l].summary()[key] for l in langs]
        macro[key] = sum(values) / n

    # ERR: exclude languages where ERR is undefined (None)
    err_values = [
        per_lang[l].err for l in langs if per_lang[l].err is not None
    ]
    macro["ERR"] = sum(err_values) / len(err_values) if err_values else None
    n_err_defined = len(err_values)

    return {
        "per_lang": {l: per_lang[l].summary() for l in langs},
        "micro": micro,
        "macro": macro,
        "n_languages": n,
        "n_err_defined": n_err_defined,
    }


# ---------------------------------------------------------------------------
# Regression comparison (§12 — error analysis)
# ---------------------------------------------------------------------------

# Comparison status when two systems are compared
STATUS_REGRESSION = "regression"
STATUS_IMPROVEMENT = "improvement"
STATUS_CHANGED_WRONG = "changed_wrong"
STATUS_STABLE_ERROR = "stable_error"
STATUS_BOTH_CORRECT = "both_correct"


@dataclass
class ComparisonRecord:
    """Per-token comparison between a baseline and a candidate system."""
    sent_idx: int
    token_idx: int
    raw: str
    gold: str
    baseline: str
    candidate: str
    status: str
    bucket: str  # outcome bucket of the *candidate*


def compare_predictions(
    raw: list[list[str]],
    gold: list[list[str]],
    baseline: list[list[str]],
    candidate: list[list[str]],
) -> list[ComparisonRecord]:
    """
    Compare two prediction systems token by token.

    Returns a list of :class:`ComparisonRecord` for every token where at
    least one system was wrong (both-correct tokens are excluded to keep
    the output manageable).

    Args:
        raw: Raw input tokens per sentence.
        gold: Gold normalized tokens per sentence.
        baseline: Baseline system predictions per sentence.
        candidate: Candidate system predictions per sentence.

    Returns:
        List of ComparisonRecord (only error-related tokens).

    Raises:
        ShapeMismatchError: If shapes do not match.
    """
    # Validate shapes
    for label, arr in [("gold", gold),
                       ("baseline", baseline), ("candidate", candidate)]:
        if len(arr) != len(raw):
            raise ShapeMismatchError(
                f"Sentence count mismatch: raw={len(raw)}, {label}={len(arr)}"
            )

    records: list[ComparisonRecord] = []

    for si, (s_raw, s_gold, s_base, s_cand) in enumerate(
        zip(raw, gold, baseline, candidate)
    ):
        for label, arr in [("gold", s_gold), ("baseline", s_base),
                           ("candidate", s_cand)]:
            if len(arr) != len(s_raw):
                raise ShapeMismatchError(
                    f"Sentence {si} token count mismatch: "
                    f"raw={len(s_raw)}, {label}={len(arr)}"
                )

        for ti, (w_raw, w_gold, w_base, w_cand) in enumerate(
            zip(s_raw, s_gold, s_base, s_cand)
        ):
            base_correct = (w_base == w_gold)
            cand_correct = (w_cand == w_gold)

            if base_correct and cand_correct:
                continue  # both correct — not interesting

            if base_correct and not cand_correct:
                status = STATUS_REGRESSION
            elif not base_correct and cand_correct:
                status = STATUS_IMPROVEMENT
            elif w_base != w_cand:
                status = STATUS_CHANGED_WRONG
            else:
                status = STATUS_STABLE_ERROR

            bucket = classify_outcome(w_raw, w_gold, w_cand)
            records.append(ComparisonRecord(
                sent_idx=si,
                token_idx=ti,
                raw=w_raw,
                gold=w_gold,
                baseline=w_base,
                candidate=w_cand,
                status=status,
                bucket=bucket,
            ))

    return records


def export_comparison_jsonl(
    records: list[ComparisonRecord],
    path: str,
    *,
    lang: Optional[str] = None,
) -> None:
    """
    Export comparison records to a JSONL file.

    Each line is a JSON object with keys: ``sent_idx``, ``token_idx``,
    ``raw``, ``gold``, ``baseline``, ``candidate``, ``status``, ``bucket``,
    and optionally ``lang``.

    Args:
        records: Output of :func:`compare_predictions`.
        path: Destination JSONL file path.
        lang: Optional language code to include in each record.
    """
    import json
    import os

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            d = {
                "sent_idx": rec.sent_idx,
                "token_idx": rec.token_idx,
                "raw": rec.raw,
                "gold": rec.gold,
                "baseline": rec.baseline,
                "candidate": rec.candidate,
                "status": rec.status,
                "bucket": rec.bucket,
            }
            if lang is not None:
                d["lang"] = lang
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def comparison_summary(records: list[ComparisonRecord]) -> dict[str, int]:
    """Summarize comparison records by status.

    Returns a dict like ``{"regression": 5, "improvement": 12, ...}``.
    """
    counts: dict[str, int] = {
        STATUS_REGRESSION: 0,
        STATUS_IMPROVEMENT: 0,
        STATUS_CHANGED_WRONG: 0,
        STATUS_STABLE_ERROR: 0,
    }
    for rec in records:
        counts[rec.status] = counts.get(rec.status, 0) + 1
    return counts
