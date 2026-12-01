"""
LLM output post-processing and structured response parsers (SS4 of LLM_BACKEND_SPEC.md).
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import unicodedata
from typing import Mapping, Optional

from mlnorm.backend import BackendContractError


# ---------------------------------------------------------------------------
# Post-processing helpers (SS4)
# ---------------------------------------------------------------------------

_STRIP_PATTERNS = [
    re.compile(r"^```[\w]*\n?", re.MULTILINE),                          # code fence open
    re.compile(r"\n?```$", re.MULTILINE),                                # code fence close
    re.compile(r'^["\']|["\']$'),                                        # surrounding quotes
    re.compile(r"^(?:Output|Normalized|Result)\s*:\s*", re.IGNORECASE),  # leading labels
]


def _postprocess(text: str, lang: str) -> str:
    """
    Light, deterministic cleanup of LLM output (SS4 of LLM_BACKEND_SPEC.md).

    Strips artifacts (quotes, code fences, labels), applies NFC
    normalization, and cleans up whitespace.
    """
    text = text.strip()
    if not text:
        return ""

    # Strip code fences first (they span multiple lines)
    text = re.sub(r"^```[\w]*\n?", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n?```$", "", text, flags=re.MULTILINE)
    text = text.strip()

    # Multi-line: take the first non-empty line (model added commentary)
    lines = text.split("\n")
    text = ""
    for line in lines:
        stripped = line.strip()
        if stripped:
            text = stripped
            break
    if not text:
        return ""

    # Strip remaining artifacts (quotes, labels)
    for pat in _STRIP_PATTERNS[2:]:  # skip code fence patterns (already handled)
        text = pat.sub("", text)
    text = text.strip()

    # NFC normalization (critical for Vietnamese, SS13)
    text = unicodedata.normalize("NFC", text)

    # Collapse multiple spaces
    text = re.sub(r" {2,}", " ", text).strip()

    # Spaceless scripts (th, ja): strip spaces between non-Latin characters
    if lang in ("th", "ja"):
        text = re.sub(r"(?<=[^\x00-\x7F]) (?=[^\x00-\x7F])", "", text)

    return text


# ---------------------------------------------------------------------------
# Structured output parsers
# ---------------------------------------------------------------------------

def _parse_batch_string_output(raw: str, expected: int) -> list[str]:
    """
    Parse numbered batch output from string-mode batching.

    Accepts formats like::

        [1] normalized sentence one
        [2] normalized sentence two

    Also tolerates ``1.``, ``1)``, ``1:`` prefixes.
    Returns a list of strings aligned by 1-based index.
    Missing entries are empty strings (caller should fall back).
    """
    result: list[str] = [""] * expected
    if not raw:
        return result

    for line in raw.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        # Match "[N] text" or "N. text" or "N) text" or "N: text"
        m = re.match(r"^\[(\d+)\]\s*(.*)", line) or \
            re.match(r"^(\d+)[.:\)]\s+(.*)", line)
        if m:
            idx = int(m.group(1)) - 1  # 1-based -> 0-based
            text = m.group(2).strip()
            if 0 <= idx < expected:
                result[idx] = text

    return result


# ---------------------------------------------------------------------------
# Token mode: slot-addressed JSON responses (SS7)
# ---------------------------------------------------------------------------

#: A target slot's address on the wire: ``(sid, id)`` — the caller's sentence
#: id and the slot's original index in that sentence.
SlotAddress = tuple[int, int]

_ITEM_KEYS = frozenset({"sid", "id", "src", "out"})

#: The recovery item field that replaces "src" after a quote-containing src
#: was echoed wrongly (TOKEN_SRC_B64_RECOVERY_VERSION): the model copies a
#: Base64 value the pipeline computed and never encodes anything itself.
SRC_B64_FIELD = "src_b64"


def src_b64(text: str) -> str:
    """Standard Base64 (RFC 4648, padded) of the UTF-8 bytes of *text*."""
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def decode_src_b64(value: object) -> str:
    """
    The text a ``src_b64`` value stands for; ValueError unless it is strict
    standard Base64 of valid UTF-8 (no whitespace, other alphabets or bad
    padding).
    """
    if not isinstance(value, str):
        raise ValueError(f"not a string ({type(value).__name__})")
    try:
        return base64.b64decode(value.encode("ascii"), validate=True).decode("utf-8")
    except (UnicodeEncodeError, binascii.Error, UnicodeDecodeError) as exc:
        raise ValueError(f"not Base64 of UTF-8 text ({type(exc).__name__})") from None

# One optional fence around the whole reply; anything else outside the JSON
# object is extra text and makes the reply invalid.
_OUTER_FENCE_RE = re.compile(r"\A\s*```[\w-]*[ \t]*\n(.*?)\n?```\s*\Z", re.DOTALL)

# How many individual problems a rejection message spells out.
_MAX_REPORTED_PROBLEMS = 5


class TokenSlotProtocolError(BackendContractError):
    """A token-mode response that does not answer exactly the targets sent."""

    def __init__(self, message: str, *, src_mismatches: tuple[SlotAddress, ...] = (),
                 address_errors: tuple[str, ...] = (),
                 received_src: Optional[Mapping[SlotAddress, object]] = None,
                 src_field: str = "src",
                 blank_outs: tuple[SlotAddress, ...] = (),
                 received_out: Optional[Mapping[SlotAddress, object]] = None):
        super().__init__(message)
        # Recovery must use parser facts, not match words in an error message
        # (which also includes arbitrary corpus/model text).
        self.src_mismatches = src_mismatches
        # The "src" value the reply wrote for each address in src_mismatches,
        # exactly as decoded from its JSON (a string, or any other JSON value).
        self.received_src = dict(received_src or {})
        # Which field carried the source: "src", or "src_b64" in a Base64
        # recovery reply (then received_src holds the raw Base64 values).
        self.src_field = src_field
        # Address/coverage faults found: "unknown" (sid/id not a target),
        # "duplicate" (a target answered twice), "missing" (a target unanswered).
        self.address_errors = address_errors
        # Targets whose item had a valid address and src but an "out" string
        # that is empty after stripping whitespace (never a deletion), in
        # reply order, each listed once; received_out holds the exact string
        # each of those items wrote. Every one is listed, not only those the
        # message shows. Not a target-binding fault: identity was correct.
        self.blank_outs = tuple(blank_outs)
        self.received_out = dict(received_out or {})

    @property
    def target_binding_faults(self) -> tuple[str, ...]:
        """Faults that the target-bound recovery schema addresses; empty if none."""
        return (("src_mismatch",) if self.src_mismatches else ()) + self.address_errors


class _DuplicateKeyError(ValueError):
    pass


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    """``json`` object hook: a repeated key is an error, not a silent overwrite."""
    obj: dict = {}
    for key, value in pairs:
        if key in obj:
            raise _DuplicateKeyError(key)
        obj[key] = value
    return obj


def _is_int(value: object) -> bool:
    # bool is a subclass of int; true/false are not slot ids.
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_token_slot_response(
    raw: str,
    expected: Mapping[SlotAddress, str],
    *,
    allow_deletion: bool,
    observed: Optional[dict] = None,
    src_field: str = "src",
) -> dict[SlotAddress, Optional[str]]:
    """
    Validate a token-mode response and return exactly one answer per target.

    The response must be one JSON object ``{"items": [...]}`` — optionally
    inside a single code fence, with nothing else around it — whose items are
    ``{"sid", "id", "src", "out"}`` and nothing more. It is checked as a whole
    before any answer is used:

    * every address in *expected* is answered exactly once, and no other
      address is answered: missing, duplicate and unknown addresses — including
      read-only context slots that were never targets — are all rejected;
    * ``src`` equals, character for character, the text sent for that address;
    * ``out`` is a non-empty string, or JSON ``null`` for an explicit
      deletion. ``null`` is accepted only when *allow_deletion* is set.

    Presence and value are kept apart: a missing item, a missing ``out`` field,
    an empty or blank string and the *string* ``"null"`` are never read as a
    deletion. The first three are rejected; ``"null"`` is an ordinary string
    answer, as is a literal ``'""'``.

    Answers are stripped of surrounding whitespace and NFC-normalized, as the
    numbered protocol did; ``src`` is compared unmodified.

    With *src_field* ``"src_b64"`` (a Base64 recovery reply) items carry
    ``src_b64`` instead of ``src``: it must equal, exactly, the standard
    Base64 of the UTF-8 bytes of the src sent, and decode strictly back to
    it. Nothing else changes.

    Args:
        raw: The provider's response text.
        expected: The targets sent, as ``address -> src``.
        allow_deletion: The run's deletion policy.
        observed: Optional dict the parser fills for ``--llm-trace-dir``, as
            it goes and whatever the outcome: ``json_readable``; ``items``,
            ``address -> [{n, src, src_present, out, out_present}]`` for every
            item with an integer address, exactly as decoded from the JSON;
            and ``changes``, ``address -> {stripped, nfc}`` for each string
            ``out`` the parser trimmed or NFC-normalized. It never changes
            what is accepted.

    Returns:
        ``address -> answer`` for every address in *expected*, where the answer
        is the normalized string, or ``None`` for an explicit deletion.

    Raises:
        TokenSlotProtocolError: On anything but a complete, exact answer.
    """
    src_mismatches: list[SlotAddress] = []
    received_src: dict[SlotAddress, object] = {}
    address_errors: set[str] = set()
    blank_outs: list[SlotAddress] = []
    received_out: dict[SlotAddress, object] = {}

    def reject(problems: list[str]) -> TokenSlotProtocolError:
        shown = "; ".join(problems[:_MAX_REPORTED_PROBLEMS])
        more = len(problems) - _MAX_REPORTED_PROBLEMS
        if more > 0:
            shown += f"; and {more} more"
        preview = raw.strip().replace("\n", " ")[:160]
        return TokenSlotProtocolError(
            f"llm: token-mode response rejected ({len(expected)} target(s) "
            f"sent) — {shown}. Response was: {preview!r}",
            src_mismatches=tuple(src_mismatches),
            address_errors=tuple(sorted(address_errors)),
            received_src=received_src,
            src_field=src_field,
            blank_outs=tuple(blank_outs),
            received_out=received_out,
        )

    if observed is not None:
        observed.update(json_readable=False, items={}, changes={})
    m = _OUTER_FENCE_RE.match(raw)
    text = m.group(1) if m else raw
    try:
        payload = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except _DuplicateKeyError as exc:
        raise reject([f"an object repeats the key {exc.args[0]!r}"]) from None
    except json.JSONDecodeError as exc:
        raise reject([f"not a single JSON object ({exc.msg})"]) from None
    if observed is not None:
        observed["json_readable"] = True

    if not isinstance(payload, dict) or set(payload) != {"items"}:
        found = sorted(payload) if isinstance(payload, dict) else type(payload).__name__
        raise reject([f"expected an object with only an 'items' list, got {found}"])
    items = payload["items"]
    if not isinstance(items, list):
        raise reject([f"'items' is {type(items).__name__}, not a list"])

    def where(address: SlotAddress) -> str:
        return f"sid={address[0]} id={address[1]} (src {expected[address]!r})"

    answers: dict[SlotAddress, Optional[str]] = {}
    answered: set[SlotAddress] = set()
    problems: list[str] = []
    for n, item in enumerate(items):
        if not isinstance(item, dict):
            problems.append(f"item {n} is {type(item).__name__}, not an object")
            continue
        if (observed is not None and _is_int(item.get("sid"))
                and _is_int(item.get("id"))):
            raw_item = {"n": n, src_field: item.get(src_field),
                        f"{src_field}_present": src_field in item,
                        "out": item.get("out"), "out_present": "out" in item}
            if src_field == SRC_B64_FIELD and src_field in item:
                # What the raw Base64 stands for, kept apart from it: the
                # model wrote src_b64, not src.
                try:
                    raw_item["src_b64_decoded"] = decode_src_b64(item[src_field])
                except ValueError as exc:
                    raw_item["src_b64_decoded"] = None
                    raw_item["src_b64_error"] = str(exc)
            observed["items"].setdefault((item["sid"], item["id"]), []).append(raw_item)
        item_keys = _ITEM_KEYS - {"src"} | {src_field}
        missing_keys = item_keys - set(item)
        extra_keys = set(item) - item_keys
        if missing_keys or extra_keys:
            detail = []
            if missing_keys:
                detail.append(f"missing {sorted(missing_keys)}")
            if extra_keys:
                detail.append(f"unexpected {sorted(extra_keys)}")
            problems.append(f"item {n} has {' and '.join(detail)}")
            continue
        sid, slot = item["sid"], item["id"]
        if not (_is_int(sid) and _is_int(slot)):
            problems.append(
                f"item {n} has non-integer address sid={sid!r} id={slot!r}"
            )
            continue
        address = (sid, slot)
        if address not in expected:
            address_errors.add("unknown")
            problems.append(
                f"item {n} answers sid={sid} id={slot}, which is not a target"
            )
            continue
        if address in answered:
            address_errors.add("duplicate")
            problems.append(f"{where(address)} is answered more than once")
            continue
        answered.add(address)

        src, out = item[src_field], item["out"]
        if src_field == SRC_B64_FIELD:
            wanted = src_b64(expected[address])
            try:
                decoded = decode_src_b64(src)
            except ValueError as exc:
                decoded, why = None, str(exc)
            else:
                why = f"decodes to {decoded!r}"
            if src != wanted or decoded != expected[address]:
                src_mismatches.append(address)
                received_src[address] = src
                problems.append(f"{where(address)} echoes src_b64 {src!r} ({why}), "
                                f"not {wanted!r}")
                continue
        elif src != expected[address]:
            src_mismatches.append(address)
            received_src[address] = src
            problems.append(f"{where(address)} echoes src {src!r}")
            continue
        if out is None:
            if not allow_deletion:
                problems.append(
                    f"{where(address)} asks for a deletion (null), but "
                    f"deletion is disabled for this run"
                )
                continue
            answers[address] = None
        elif isinstance(out, str):
            if "\x00" in out:
                # An actual NUL character (never the text "\\u0000"): not valid
                # output, and never removed or replaced with src here.
                problems.append(
                    f"{where(address)} has an 'out' containing a NUL character "
                    f"(U+0000)"
                )
                continue
            stripped = out.strip()
            value = unicodedata.normalize("NFC", stripped)
            if observed is not None and value != out:
                observed["changes"][address] = {
                    "stripped": stripped != out, "nfc": value != stripped,
                }
            if not value:
                blank_outs.append(address)
                received_out[address] = out
                problems.append(
                    f"{where(address)} has a blank 'out'; an empty string is "
                    f"not a deletion"
                )
                continue
            answers[address] = value
        else:
            problems.append(
                f"{where(address)} has 'out' of type {type(out).__name__}"
            )

    unanswered = [a for a in expected if a not in answered]
    if unanswered:
        address_errors.add("missing")
        problems.append(
            f"{len(unanswered)} target(s) not answered (first "
            f"{where(unanswered[0])})"
        )
    if problems:
        raise reject(problems)
    return answers


# ---------------------------------------------------------------------------
# Token mode: provider-side Structured Outputs schema (SS7)
# ---------------------------------------------------------------------------

#: Version of the JSON Schema below; recorded with the cache identity.
TOKEN_SCHEMA_VERSION = "token-slots-schema/1"

# Only used after a src mismatch. Ordinary requests retain their schema and
# cache identity. The wire envelope and validator are shared by both variants.
TOKEN_TARGET_SCHEMA_VERSION = "token-slots-target-schema/1"

# The target-bound schema of a Base64 recovery reply: (sid, id, src_b64).
TOKEN_B64_TARGET_SCHEMA_VERSION = "token-slots-b64-target-schema/1"


class TokenTargetSchemaLimitError(ValueError):
    """An identity-bound recovery schema exceeds provider schema limits."""


def src_enum_allowed(src: str) -> bool:
    """
    Whether *src* may be pinned as an enum literal in the recovery schema.
    OpenAI strict Structured Outputs reject a double quote in a string
    literal (HTTP 400: '" is not allowed in string literals'); such a target
    keeps sid/id pinned and leaves src a plain string. The validator still
    requires src to equal the input exactly.
    """
    return '"' not in src


#: ``json_schema.name``: [a-zA-Z0-9_-], at most 64 characters (OpenAI SDK).
TOKEN_SCHEMA_NAME = "mlnorm_token_slots"


def token_slot_response_format(
    n_targets: int, *, allow_deletion: bool, exact_count: bool = True,
    bound_targets: Optional[Mapping[SlotAddress, str]] = None,
    src_field: str = "src",
) -> dict:
    """
    OpenAI Chat Completions ``response_format`` for a token-mode request with
    *n_targets* targets: a strict JSON Schema of the same ``{"items": [...]}``
    envelope the validator reads.

    Every object is closed (``additionalProperties: false``) with all fields
    required; ``sid``/``id`` are integers, ``src`` a string, ``out`` a string —
    or ``null`` too, only when *allow_deletion*. With *exact_count*, the array
    is pinned to *n_targets* items (``minItems``/``maxItems``, the array
    "ranges" OpenAI added to Structured Outputs on 2025-05-20).

    The schema constrains shape, not coverage: *n_targets* items can still
    miss one target and repeat another, so the reply always goes through
    ``_parse_token_slot_response`` as well.

    On src-mismatch recovery, *bound_targets* restricts each item to one whole
    (sid, id, src) triple via anyOf and single-valued enums. Independent enums
    of all sids/ids/sources would allow invalid combinations. Coverage still
    needs validation: anyOf does not stop duplicate items. A src the provider
    cannot take as an enum literal (``src_enum_allowed``) is left a plain
    string in its branch; only the validator checks it.
    """
    if n_targets < 1:
        raise ValueError("a token-mode request needs at least one target")
    # src_b64 (Base64 recovery): the same shape with "src_b64" in place of
    # "src"; each bound value is the Base64 of the target's src, which never
    # holds a double quote, so every branch pins the whole (sid, id, src_b64).
    encode = src_b64 if src_field == SRC_B64_FIELD else (lambda text: text)
    items: dict = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "sid": {"type": "integer"},
                "id": {"type": "integer"},
                src_field: {"type": "string"},
                "out": {"type": ["string", "null"] if allow_deletion else "string"},
            },
            "required": ["sid", "id", src_field, "out"],
            "additionalProperties": False,
        },
    }
    if bound_targets is not None:
        if len(bound_targets) != n_targets:
            raise ValueError("bound targets must match the request target count")
        # OpenAI Structured Outputs: <=1000 enum values, <=5000 object
        # properties, <=120000 characters in property names / enum strings.
        # Each branch contributes two or three enum values and four
        # properties; the enum limit is stricter than the property limit here.
        values = {address: encode(src) for address, src in bound_targets.items()}
        pinned = [v for v in values.values() if src_enum_allowed(v)]
        enum_values = 2 * n_targets + len(pinned)
        string_size = len("items") + n_targets * (
            len("sid") + len("id") + len(src_field) + len("out")
        ) + sum(len(v) for v in pinned)
        if enum_values > 1000 or string_size > 120000:
            raise TokenTargetSchemaLimitError(
                "llm: target-bound recovery schema exceeds provider limits "
                f"({enum_values} enum values, {string_size} string characters; "
                "limits 1000 and 120000)"
            )
        variants = []
        for (sid, slot), src in values.items():
            variants.append({
                "type": "object",
                "properties": {
                    "sid": {"type": "integer", "enum": [sid]},
                    "id": {"type": "integer", "enum": [slot]},
                    src_field: ({"type": "string", "enum": [src]} if src_enum_allowed(src)
                                else {"type": "string"}),
                    "out": {"type": ["string", "null"] if allow_deletion else "string"},
                },
                "required": ["sid", "id", src_field, "out"],
                "additionalProperties": False,
            })
        items["items"] = {"anyOf": variants}
    if exact_count:
        items["minItems"] = n_targets
        items["maxItems"] = n_targets
    return {
        "type": "json_schema",
        "json_schema": {
            "name": TOKEN_SCHEMA_NAME,
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"items": items},
                "required": ["items"],
                "additionalProperties": False,
            },
        },
    }
