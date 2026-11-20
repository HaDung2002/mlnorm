"""
Which gold observations may become *context-free* lookup rules.

Background
----------
A ``.norm`` file has two columns and a merge is written across slots::

    ya      yourself
    self    <empty>

The merged form sits in the first slot and the tail is ``""``. Read as two
independent pairs this yields ``ya → yourself`` and ``self → ""`` — and a
lookup table built from those applies them anywhere, so a standard word such as
``self`` becomes an unconditional deletion rule, and ``ya`` can be rewritten to
``yourself`` in a sentence that has no ``self`` after it. Neither observation is
false; each is only true *together with its neighbour*.

The two-column format cannot always tell a merge tail from a genuine deletion,
and nothing here claims to. The policy below is **conservative**: it withholds
from lookup statistics every observation whose meaning may depend on a
neighbouring slot, and records each one so the decision can be audited. It
never rewrites or relabels a gold observation.

Policies
--------
``independent``
    The historical behaviour: every labelled line is an independent
    ``(raw, norm)`` observation. Still the default for building, because the
    same dictionaries also serve consumers (the MultiLexNorm benchmark
    baseline, dictionary validation) for which merges and deletions are part
    of the task.

``context_free_v1``
    For lookup rules applied one slot at a time, e.g. alignment-preserving
    normalization of UD/POS data. Grouping rule, applied per sentence:

    * **Scope.** One sentence — a maximal run of non-blank lines — of one file.
      Nothing is ever grouped across a sentence or file boundary.
    * **Observation.** A labelled line (``norm is not None``). Unlabelled lines
      are not observations: they are neither counted nor excluded here.
    * **Connector.** An observation that is empty (``norm == ""``), or an
      identity observation (``norm == raw``) whose RAW has no letter or digit —
      punctuation or a symbol standing between the parts of a split word
      (``didn ; t``, ``s * e * k * s``).
    * **Head search.** From each empty observation, step back over connectors.
      If the first non-connector reached is an observation whose target is
      neither empty nor its own RAW, it is the group's *head*: it plausibly
      absorbed the content of the empty slot(s).

    Classification (``reason``):

    * ``merge_like_tail`` — an empty observation with a head.
    * ``merge_like_head`` — that head. Its target encodes content from the
      tail slots, so it is only valid next to them.
    * ``unpaired_empty`` — an empty observation with no head (sentence start,
      an unlabelled or unchanged neighbour). This may be a genuine deletion,
      but a two-column file never shows that a deletion is valid *without its
      context*, so it is not evidence for an unconditional rule either.

    All three are excluded from the lookup statistics; every other observation
    — including other occurrences of the same RAW tokens, and the connectors
    between a head and its tails — is kept. The labels say *merge-like*, not
    *merge*: a changed token followed by an independent deletion is grouped
    too. That over-approximation only ever removes evidence; it cannot create a
    rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from mlnorm.norm_data import NormLine

POLICY_INDEPENDENT = "independent"
POLICY_CONTEXT_FREE = "context_free_v1"

#: Every build policy this code implements.
OBSERVATION_POLICIES = (POLICY_INDEPENDENT, POLICY_CONTEXT_FREE)

REASON_MERGE_HEAD = "merge_like_head"
REASON_MERGE_TAIL = "merge_like_tail"
REASON_UNPAIRED_EMPTY = "unpaired_empty"

#: Every exclusion reason ``context_free_v1`` can record.
EXCLUSION_REASONS = (REASON_MERGE_HEAD, REASON_MERGE_TAIL, REASON_UNPAIRED_EMPTY)

#: Reasons that describe an *empty* observation. Under ``context_free_v1`` every
#: empty observation carries one of these, which is what makes the artifact
#: unable to hold a deletion rule learned from this data.
EMPTY_REASONS = (REASON_MERGE_TAIL, REASON_UNPAIRED_EMPTY)


def validate_policy(policy: object) -> str:
    """Return *policy* if it names an implemented build policy, else raise."""
    if not isinstance(policy, str) or policy not in OBSERVATION_POLICIES:
        raise ValueError(
            f"observation_policy must be one of "
            f"{', '.join(OBSERVATION_POLICIES)}; got {policy!r}"
        )
    return policy


@dataclass(frozen=True)
class Exclusion:
    """One gold observation withheld from lookup statistics, and why.

    Carries enough to find the line again and to see what was withheld; the
    gold file itself is never modified.
    """

    line: int                 # 1-based line number in the source file
    sentence: int             # 0-based sentence index within the file
    slot: int                 # 0-based slot index within the sentence
    raw: str
    gold: str
    reason: str
    #: Slot of the group's head, for a ``merge_like_tail``.
    head_slot: Optional[int] = None

    def to_dict(self) -> dict:
        d = {
            "line": self.line, "sentence": self.sentence, "slot": self.slot,
            "raw": self.raw, "gold": self.gold, "reason": self.reason,
        }
        if self.head_slot is not None:
            d["head_slot"] = self.head_slot
        return d


def _is_connector(line: NormLine) -> bool:
    if line.norm is None:
        return False
    if line.norm == "":
        return True
    return line.norm == line.raw and not any(ch.isalnum() for ch in line.raw)


def classify_sentence(
    lines: Sequence[NormLine], *, sentence_index: int,
) -> list[Optional[Exclusion]]:
    """
    Classify one sentence under ``context_free_v1``.

    Returns a list parallel to *lines*: ``None`` for a kept observation (or an
    unlabelled line), otherwise the :class:`Exclusion` for it.
    """
    result: list[Optional[Exclusion]] = [None] * len(lines)
    for t, line in enumerate(lines):
        if line.norm != "":
            continue
        j = t - 1
        while j >= 0 and _is_connector(lines[j]):
            j -= 1
        head = lines[j] if j >= 0 else None
        if (
            head is not None
            and head.norm is not None
            and head.norm not in ("", head.raw)
        ):
            result[t] = Exclusion(
                line.lineno, sentence_index, t, line.raw, line.norm,
                REASON_MERGE_TAIL, head_slot=j,
            )
            if result[j] is None:
                result[j] = Exclusion(
                    head.lineno, sentence_index, j, head.raw, head.norm,
                    REASON_MERGE_HEAD,
                )
        else:
            result[t] = Exclusion(
                line.lineno, sentence_index, t, line.raw, line.norm,
                REASON_UNPAIRED_EMPTY,
            )
    return result
