"""
Stage 3 — ÚFAL Input Construction (§7).

Constructs the sentinel-wrapped model inputs from the tokenized word list,
mirroring ÚFAL's own input format exactly (§2.5–§2.8 of UFAL_IO_PROCESSING.md).
"""

from __future__ import annotations

from typing import Optional

from dataclasses import dataclass
from mlnorm.models import Token
from mlnorm.profiles import LangProfile


@dataclass
class ModelInput:
    """
    A single model input for one target word.

    Attributes:
        input_str: The sentinel-wrapped context string for ByT5.
        sentence_id: Index of the sentence this word belongs to.
        word_id: Index of the word within its sentence.
        raw_token: The original Token object for the target word.
    """
    input_str: str
    sentence_id: int
    word_id: int
    raw_token: Token


#: How a checkpoint expects whitespace around the sentinels.
#:
#: ``"spaced"``
#:     Every element joined with a single space, sentinels included::
#:
#:         das <extra_id_0> als <extra_id_1> gut
#:
#:     This is what a modern tokenizer encodes verbatim.
#:
#: ``"legacy"``
#:     No space on *either* side of a sentinel::
#:
#:         das<extra_id_0>als<extra_id_1>gut
#:
#:     transformers 4.8.2 — the version the ÚFAL models were trained with —
#:     stripped whitespace on both sides of a string-form special token, so
#:     feeding it the spaced form produced exactly these ids. Modern
#:     transformers keeps the spaces, so reproducing the training encoding
#:     means emitting the already-stripped string.
#:
#: In ByT5 a space is itself a byte (id 35), so the two forms are *different
#: encoder inputs*, not cosmetic variants. For ``das <0> als <1> gut`` the
#: real tokenizer gives 16 ids spaced against 12 legacy — four extra space
#: bytes, two of them between a sentinel and the target.
#:
#: Which form a checkpoint wants is a property of how it was trained and
#: cannot be read off its config, so it is declared per checkpoint.
#:
#: Note on empty slots: ``--strip-punct`` reduces a punctuation-only token to
#: an empty string. ``legacy`` removes the separator space that would then sit
#: against a sentinel, because 4.8.2's stripping did. ``spaced`` leaves a
#: double space, which training data would not have contained — there is no
#: verified reference for what ``spaced`` should do here, so it is left as it
#: has always behaved rather than guessed at. Decide it before using
#: ``spaced`` together with punctuation stripping for a fidelity run.
WHITESPACE_MODES = ("spaced", "legacy")


def build_sentinel_input(
    sentence_tokens: list[Token],
    target_index: int,
    lowercase: bool = False,
    whitespace: str = "spaced",
) -> str:
    """
    Build the sentinel-wrapped input string for a single target word (§7).

    For each token index `i` in a sentence, constructs:
        tokens[:i] + ["<extra_id_0>", tokens[i].text, "<extra_id_1>"] + tokens[i+1:]
    joined by single spaces.

    For languages with lowercase=True, the entire input is lowercased before
    being sent to the model. The ÚFAL models for these languages were trained
    on lowercased data (both fine-tuning and inference use lowercased .norm.masked files).

    Args:
        sentence_tokens: The full sentence as a list of Token objects.
        target_index: Index of the target word to mark with sentinels.
        lowercase: Whether to lowercase the input (matches ÚFAL's per-language config).
        whitespace: Sentinel spacing convention — see :data:`WHITESPACE_MODES`.
            Defaults to ``"spaced"``, the behaviour this function has always
            had. It is **not** established which form each checkpoint was
            trained with; ``"legacy"`` reproduces the transformers 4.8.2
            encoding so a checkpoint can declare it once verified against a
            reference.

    Returns:
        The sentinel-wrapped input string ready for ByT5 tokenization.

    Raises:
        ValueError: On an unknown *whitespace* mode.
    """
    if whitespace not in WHITESPACE_MODES:
        raise ValueError(
            f"unknown whitespace mode {whitespace!r}; "
            f"expected one of {', '.join(WHITESPACE_MODES)}"
        )

    words = [t.text for t in sentence_tokens]
    if lowercase:
        words = [w.lower() for w in words]

    target = words[target_index]
    before = words[:target_index]
    after = words[target_index + 1:]

    if whitespace == "legacy":
        # Strip *all* whitespace touching a sentinel, not one separator space.
        # 4.8.2 rstripped the text before a special token and lstripped the
        # text after it, so however much whitespace was adjacent disappeared.
        #
        # This matters because the context can contribute whitespace of its
        # own: with --strip-punct a punctuation-only token becomes an empty
        # string, and joining ["das", ""] yields "das " — a separator space
        # that ends up against the sentinel. Two consecutive empty slots give
        # two. Only the boundary is stripped; a gap inside the context is left
        # alone, since no sentinel touches it.
        before_text = " ".join(before).rstrip()
        after_text = " ".join(after).lstrip()
        return (
            f"{before_text}<extra_id_0>{target.strip()}<extra_id_1>{after_text}"
        )

    return " ".join([
        *before, "<extra_id_0>", target, "<extra_id_1>", *after,
    ])


#: Ceiling on the total bytes of materialized context for one call.
#: A sentence of n tokens becomes n full-context strings, so the cost grows
#: as n x context_bytes: a 3,743-token record with a 31 kB context is ~118 MB
#: of strings before a single tensor exists. The default is generous enough
#: that ordinary work never meets it, and finite so a pathological record
#: fails with an explanation instead of an OOM kill.
DEFAULT_MAX_MATERIALIZED_BYTES = 512 * 1024 * 1024


def estimate_materialized_bytes(
    sentences: list[list[Token]],
) -> list[tuple[int, int, int, int]]:
    """
    Per-sentence cost of building one full-context input per token.

    Returns:
        ``(sentence_id, n_tokens, context_bytes, n_tokens * context_bytes)``
        for each sentence, without building anything.
    """
    out: list[tuple[int, int, int, int]] = []
    for sent_id, sentence_tokens in enumerate(sentences):
        n = len(sentence_tokens)
        context_bytes = sum(
            len(t.text.encode("utf-8")) + 1 for t in sentence_tokens
        )
        out.append((sent_id, n, context_bytes, n * context_bytes))
    return out


def check_context_budget(
    sentences: list[list[Token]],
    *,
    max_materialized_bytes: Optional[int] = DEFAULT_MAX_MATERIALIZED_BYTES,
    max_context_bytes: Optional[int] = None,
) -> None:
    """
    Refuse a document whose context cost is beyond what was declared.

    Checked before anything is built, so the failure names the record rather
    than arriving as an allocation error from inside the model.

    Args:
        sentences: Token lists grouped by sentence.
        max_materialized_bytes: Ceiling on ``n_tokens * context_bytes`` summed
            over the call. ``None`` disables the check.
        max_context_bytes: Optional ceiling on any single sentence's context.
            Off by default: the encoder's practical limit depends on the model
            and the hardware, so it is a decision to declare, not to infer.

    Raises:
        ValueError: Naming the offending sentence and its measured size.
    """
    costs = estimate_materialized_bytes(sentences)

    if max_context_bytes is not None:
        over = [c for c in costs if c[2] > max_context_bytes]
        if over:
            sent_id, n, context_bytes, _ = max(over, key=lambda c: c[2])
            raise ValueError(
                f"sentence {sent_id} has a {context_bytes}-byte context, over "
                f"the declared max_context_bytes={max_context_bytes}. Every "
                f"one of its {n} tokens is encoded with the full context, so "
                f"attention cost grows with the square of this length. Split "
                f"the input with a declared context policy, or raise the cap."
            )

    if max_materialized_bytes is None:
        return
    total = sum(c[3] for c in costs)
    if total > max_materialized_bytes:
        sent_id, n, context_bytes, worst = max(costs, key=lambda c: c[3])
        raise ValueError(
            f"building one full-context input per token would materialize "
            f"~{total / 2**20:.0f} MiB of strings, over the "
            f"{max_materialized_bytes / 2**20:.0f} MiB budget. The largest "
            f"record is sentence {sent_id}: {n} tokens x {context_bytes} "
            f"bytes of context = ~{worst / 2**20:.0f} MiB on its own. Process "
            f"fewer records per call, or split long records with a declared "
            f"context policy."
        )


def construct_inputs(
    sentences: list[list[Token]],
    profile: LangProfile,
    *,
    max_materialized_bytes: Optional[int] = DEFAULT_MAX_MATERIALIZED_BYTES,
    max_context_bytes: Optional[int] = None,
    whitespace: str = "spaced",
) -> list[ModelInput]:
    """
    Construct all model inputs for a tokenized document (§7).

    Every token is a target at inference (no filtering), matching ÚFAL's
    inference behavior. Inputs are sorted by byte length for efficient
    padding during batching.

    The context budget is checked first: the cost of this step is quadratic in
    sentence length, so a long record can exhaust memory before any tensor is
    allocated.

    Args:
        sentences: Token lists grouped by sentence.
        profile: Language profile (drives lowercasing).
        max_materialized_bytes: Budget for the strings built here.
        max_context_bytes: Optional per-sentence context ceiling.
        whitespace: Sentinel spacing convention for this checkpoint.

    Returns:
        List of ModelInput objects, sorted by byte length for batching efficiency.

    Raises:
        ValueError: If the document exceeds the declared budget.
    """
    check_context_budget(
        sentences,
        max_materialized_bytes=max_materialized_bytes,
        max_context_bytes=max_context_bytes,
    )

    inputs: list[ModelInput] = []

    for sent_id, sentence_tokens in enumerate(sentences):
        for word_id, token in enumerate(sentence_tokens):
            input_str = build_sentinel_input(
                sentence_tokens, word_id,
                lowercase=profile.lowercase,
                whitespace=whitespace,
            )
            inputs.append(ModelInput(
                input_str=input_str,
                sentence_id=sent_id,
                word_id=word_id,
                raw_token=token,
            ))

    return inputs


def sort_by_length(inputs: list[ModelInput]) -> tuple[list[ModelInput], list[int]]:
    """
    Sort model inputs by byte length for efficient batched inference (§7).

    Returns the sorted inputs and an index map to restore original order.
    """
    indexed = list(enumerate(inputs))
    indexed.sort(key=lambda x: len(x[1].input_str.encode("utf-8")))
    sorted_inputs = [item for _, item in indexed]
    original_indices = [idx for idx, _ in indexed]
    return sorted_inputs, original_indices


def batch_inputs(
    inputs: list[ModelInput],
    batch_size: int = 32,
) -> list[list[ModelInput]]:
    """
    Split model inputs into batches for inference (§7).

    Args:
        inputs: Model inputs (ideally pre-sorted by length).
        batch_size: Maximum number of inputs per batch.

    Returns:
        List of batches.
    """
    return [
        inputs[i:i + batch_size]
        for i in range(0, len(inputs), batch_size)
    ]


# ---------------------------------------------------------------------------
# Bounded context (bounded_target_window_v1)
#
# A record whose full context exceeds the encoded budget cannot be normalized
# by shrinking the batch: the cost is inside one context. The policy here gives
# each target a window that always contains the whole target and as much
# neighbouring context as the budget allows, leaving the record's slots
# untouched. Only what the model *sees* changes; the output still has one
# record with its original slots.
# ---------------------------------------------------------------------------

#: Version of the windowing rules. Recorded in the plan and the manifest so a
#: later change to the bounds or the tie-break is visible rather than silent.
CONTEXT_POLICY_VERSION = "bounded_target_window_v1"

#: Two sentinel IDs plus EOS. ByT5 is byte-level, so an input's encoded length
#: is exactly the UTF-8 byte length of its text plus these three IDs — verified
#: against the real tokenizer for ASCII, accented, CJK and emoji input.
SENTINEL_OVERHEAD = 3


class OversizedTargetError(ValueError):
    """A single target cannot fit the budget even with no neighbouring context.

    Raised rather than truncating: cutting the target would change the word the
    model is asked to normalize, and dropping the slot would break the RAW→SYS
    contract. The caller isolates and blocks the record instead.
    """

    def __init__(
        self, sentence_id: int, word_id: int, required: int, budget: int,
        raw_token: str = "",
    ):
        self.sentence_id = sentence_id
        self.word_id = word_id
        self.required = required
        self.budget = budget
        self.raw_token = raw_token
        preview = raw_token[:40] + ("…" if len(raw_token) > 40 else "")
        super().__init__(
            f"target at (sentence_idx={sentence_id}, slot={word_id}) needs "
            f"{required} encoded IDs on its own, over the budget of {budget}. "
            f"Token starts {preview!r} ({len(raw_token.encode('utf-8'))} bytes). "
            f"Truncating it would change the word being normalized, so this "
            f"record is blocked rather than silently altered."
        )


@dataclass
class ContextStats:
    """How each completed target actually got its context.

    Kept per record so a shard can report the real windowed ratio instead of
    the RAW byte proxy, which over-counts: a long record may still fit once
    lowercased.
    """

    full_context_targets: int = 0
    windowed_targets: int = 0
    records_with_window: int = 0
    max_encoded_estimate: int = 0

    def merge(self, other: "ContextStats") -> None:
        self.full_context_targets += other.full_context_targets
        self.windowed_targets += other.windowed_targets
        self.records_with_window += other.records_with_window
        self.max_encoded_estimate = max(
            self.max_encoded_estimate, other.max_encoded_estimate)

    def to_dict(self) -> dict:
        completed = self.full_context_targets + self.windowed_targets
        return {
            "full_context_targets": self.full_context_targets,
            "windowed_targets": self.windowed_targets,
            "completed_targets": completed,
            "records_with_window": self.records_with_window,
            "max_encoded_estimate": self.max_encoded_estimate,
            "context_policy": CONTEXT_POLICY_VERSION,
        }


def _joined_length(lengths: list[int], lo: int, hi: int) -> int:
    """Byte length of ``" ".join(words[lo:hi])`` from precomputed lengths."""
    if hi <= lo:
        return 0
    return sum(lengths[lo:hi]) + (hi - lo - 1)


@dataclass
class _StripTable:
    """Per-record data for modelling ``legacy`` mode's rstrip/lstrip exactly.

    ``legacy`` builds ``" ".join(before).rstrip()`` and
    ``" ".join(after).lstrip()``. When a slot is empty — which is what a
    punctuation-only token becomes under ``--strip-punct`` — the join leaves
    separator spaces that the strip removes, and arithmetic that ignores the
    strip over-counts. Over-counting is safe (windows still fit) but it throws
    away context for no reason, so the strip is modelled rather than ignored.
    """

    lengths: list[int]
    #: Byte length of each word after ``.strip()``. Stored directly rather than
    #: derived as ``length - rtrim - ltrim``, which double-subtracts for a word
    #: that is entirely whitespace.
    stripped: list[int]
    #: Bytes removed from the right/left of each word by its own strip.
    rtrim: list[int]
    ltrim: list[int]
    #: Length of the run of entirely-whitespace words ending / starting here.
    ws_run_back: list[int]
    ws_run_fwd: list[int]

    @classmethod
    def build(cls, words: list[str]) -> "_StripTable":
        lengths = [len(w.encode("utf-8")) for w in words]
        stripped, rtrim, ltrim, blank = [], [], [], []
        for w in words:
            encoded = len(w.encode("utf-8"))
            stripped.append(len(w.strip().encode("utf-8")))
            rtrim.append(encoded - len(w.rstrip().encode("utf-8")))
            ltrim.append(encoded - len(w.lstrip().encode("utf-8")))
            blank.append(w.strip() == "")
        n = len(words)
        back = [0] * n
        for i in range(n):
            back[i] = (back[i - 1] + 1) if blank[i] and i else (1 if blank[i] else 0)
        fwd = [0] * n
        for i in range(n - 1, -1, -1):
            fwd[i] = (fwd[i + 1] + 1) if blank[i] and i + 1 < n else (1 if blank[i] else 0)
        return cls(lengths, stripped, rtrim, ltrim, back, fwd)

    def before_length(self, lo: int, hi: int) -> int:
        """``len(" ".join(words[lo:hi]).rstrip())`` in bytes."""
        if hi <= lo:
            return 0
        base = _joined_length(self.lengths, lo, hi)
        blanks = min(self.ws_run_back[hi - 1], hi - lo)
        if blanks == hi - lo:
            return 0                       # the whole slice strips away
        last = hi - blanks - 1
        removed = sum(self.lengths[last + 1:hi]) + blanks + self.rtrim[last]
        return base - removed

    def after_length(self, lo: int, hi: int) -> int:
        """``len(" ".join(words[lo:hi]).lstrip())`` in bytes."""
        if hi <= lo:
            return 0
        base = _joined_length(self.lengths, lo, hi)
        blanks = min(self.ws_run_fwd[lo], hi - lo)
        if blanks == hi - lo:
            return 0
        first = lo + blanks
        removed = sum(self.lengths[lo:first]) + blanks + self.ltrim[first]
        return base - removed


def encoded_length(
    lengths: list[int], lo: int, hi: int, target_index: int, *,
    whitespace: str = "spaced", strip: Optional["_StripTable"] = None,
) -> int:
    """Exact encoded-ID count for the window ``[lo, hi)`` around *target_index*.

    Mirrors :func:`build_sentinel_input` arithmetically. ByT5 maps one byte to
    one ID, so this is exact rather than an estimate — but the batch encode in
    ``InferenceEngine._run_batch`` remains the authoritative guard, since it is
    what actually allocates attention.
    """
    if whitespace == "legacy":
        # before.rstrip() + <s0> + target.strip() + <s1> + after.lstrip()
        if strip is not None:
            return (strip.before_length(lo, target_index)
                    + strip.stripped[target_index]
                    + strip.after_length(target_index + 1, hi)
                    + SENTINEL_OVERHEAD)
        before = _joined_length(lengths, lo, target_index)
        after = _joined_length(lengths, target_index + 1, hi)
        return before + lengths[target_index] + after + SENTINEL_OVERHEAD
    before = _joined_length(lengths, lo, target_index)
    after = _joined_length(lengths, target_index + 1, hi)
    target = lengths[target_index]
    # " ".join([*before, "<s0>", target, "<s1>", *after]) — one space on each
    # side of each sentinel, plus the spaces inside the joins already counted.
    # sentinel-adjacent spaces: before <s0> target <s1> after
    spaces = (1 if lo < target_index else 0) + 2 + (1 if target_index + 1 < hi else 0)
    return before + target + after + spaces + SENTINEL_OVERHEAD


def plan_window(
    lengths: list[int], target_index: int, *, budget: int,
    whitespace: str = "spaced", strip: Optional["_StripTable"] = None,
) -> tuple[int, int]:
    """Choose the widest window around *target_index* that fits *budget*.

    Grows outward from the target one slot at a time, **left first**, then
    right, alternating. When one side is exhausted the other keeps growing.
    That order is part of :data:`CONTEXT_POLICY_VERSION`: changing it changes
    what the model sees, so it may not be altered without a new version.

    Raises:
        OversizedTargetError: If the target alone exceeds *budget*.
    """
    alone = encoded_length(lengths, target_index, target_index + 1,
                           target_index, whitespace=whitespace, strip=strip)
    if alone > budget:
        raise OversizedTargetError(-1, target_index, alone, budget)

    lo, hi = target_index, target_index + 1
    n = len(lengths)
    grow_left = True
    while lo > 0 or hi < n:
        moved = False
        for _ in range(2):
            if grow_left and lo > 0:
                cand = encoded_length(lengths, lo - 1, hi, target_index,
                                      whitespace=whitespace, strip=strip)
                if cand <= budget:
                    lo -= 1
                    moved = True
            elif not grow_left and hi < n:
                cand = encoded_length(lengths, lo, hi + 1, target_index,
                                      whitespace=whitespace, strip=strip)
                if cand <= budget:
                    hi += 1
                    moved = True
            grow_left = not grow_left
            if moved:
                break
        if not moved:
            break
    return lo, hi


def construct_inputs_bounded(
    sentences: list[list[Token]],
    profile: LangProfile,
    *,
    whitespace: str = "spaced",
    max_encoded_length: Optional[int] = None,
    sentence_ids: Optional[list[int]] = None,
) -> tuple[list[ModelInput], ContextStats]:
    """Build model inputs, windowing only the records that need it.

    ``ModelInput.sentence_id`` and ``word_id`` stay on the *original* record and
    slot; only ``input_str`` is built from the window. ``raw_token`` remains the
    original target, so the postprocessor and punctuation reattachment behave
    exactly as they do on the full-context path.

    With *max_encoded_length* unset this is the existing full-context
    behaviour, so the same function serves both paths.

    Raises:
        OversizedTargetError: If a single target cannot fit the budget.
    """
    inputs: list[ModelInput] = []
    stats = ContextStats()

    for position, sentence_tokens in enumerate(sentences):
        sent_id = sentence_ids[position] if sentence_ids else position
        words = [t.text for t in sentence_tokens]
        if profile.lowercase:
            # Lowercasing can change byte length, so measure the text the model
            # will actually receive rather than the RAW form.
            words = [w.lower() for w in words]
        table = _StripTable.build(words)
        lengths = table.lengths
        n = len(sentence_tokens)
        if n == 0:
            continue

        record_windowed = False

        for word_id, token in enumerate(sentence_tokens):
            if max_encoded_length is None:
                lo, hi = 0, n
                windowed = False
            else:
                full = encoded_length(lengths, 0, n, word_id,
                                      whitespace=whitespace, strip=table)
                if full <= max_encoded_length:
                    lo, hi = 0, n
                    windowed = False
                else:
                    try:
                        lo, hi = plan_window(
                            lengths, word_id, budget=max_encoded_length,
                            whitespace=whitespace, strip=table)
                    except OversizedTargetError as exc:
                        raise OversizedTargetError(
                            sent_id, word_id, exc.required, exc.budget,
                            sentence_tokens[word_id].text) from None
                    windowed = True

            input_str = build_sentinel_input(
                sentence_tokens[lo:hi], word_id - lo,
                lowercase=profile.lowercase, whitespace=whitespace,
            )
            inputs.append(ModelInput(
                input_str=input_str,
                sentence_id=sent_id,
                word_id=word_id,
                raw_token=token,
            ))
            if windowed:
                stats.windowed_targets += 1
                record_windowed = True
            else:
                stats.full_context_targets += 1
            stats.max_encoded_estimate = max(
                stats.max_encoded_estimate,
                encoded_length(lengths, lo, hi, word_id,
                               whitespace=whitespace, strip=table),
            )
        if record_windowed:
            stats.records_with_window += 1

    return inputs, stats
