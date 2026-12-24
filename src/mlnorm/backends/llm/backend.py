"""
LLM Backend (SS6 of PLUGGABLE_BACKENDS_PLAN.md).

The default mode is token-level: the model answers each slot of a fixed
token list by address, under a strict contract. String mode (chosen
explicitly) has the model rewrite the whole sentence, bypassing per-token
reconstruction.

See LLM_BACKEND_SPEC.md for the full 20-section specification.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from typing import Mapping, NamedTuple, Optional, Sequence

from mlnorm.backend import (
    DELETION_SOURCE,
    BackendContractError,
    Backend,
    BackendCapabilities,
    Candidate,
    Context,
    PredictOptions,
    SlotSource,
    TextPrediction,
    TokenPrediction,
    register_backend,
)
from mlnorm.backends.llm.bridge import _bridge_to_tokens, _rejoin_tokens
from mlnorm.backends.llm.cache import (
    CACHE_CONTRACT,
    TOKEN_LOGPROBS_DETAIL,
    _make_cache_key,
    make_cache,
)
from mlnorm.backends.llm.config import LlmConfig, validate_config
from mlnorm.backends.llm.guards import (
    _apply_guards,
    _edit_ratio,
)
from mlnorm.backends.llm.parsing import (
    SRC_B64_FIELD,
    TOKEN_B64_TARGET_SCHEMA_VERSION,
    TOKEN_SCHEMA_VERSION,
    TOKEN_TARGET_SCHEMA_VERSION,
    SlotAddress,
    TokenSlotProtocolError,
    TokenTargetSchemaLimitError,
    _parse_batch_string_output,
    _parse_token_slot_response,
    _postprocess,
    src_b64,
    src_enum_allowed,
    token_slot_response_format,
)
from mlnorm.backends.llm.prompts import (
    TOKEN_B64_PROTOCOL,
    TOKEN_BLANK_OUT_RECOVERY_VERSION,
    TOKEN_PROMPT_VERSION,
    TOKEN_PROTOCOL,
    TOKEN_SRC_B64_RECOVERY_VERSION,
    TOKEN_SRC_RECOVERY_VERSION,
    _BATCH_SYSTEM_TEMPLATE,
    _DEFAULT_SYSTEM_TEMPLATE,
    _DOC_CONTEXT_RULE,
    _LANG_NAMES,
    _format_context_block,
    _format_extra_rules,
    _format_token_slot_request,
    _token_slot_b64_system_prompt,
    _token_blank_out_recovery_note,
    _token_slot_system_prompt,
    _token_src_b64_recovery_note,
    _token_src_recovery_note,
)
from mlnorm.backends.llm.providers import (
    CompletionStatus,
    IncompleteGenerationError,
    ModelLimits,
    TokenCount,
    is_loopback_endpoint,
    is_transient_provider_error,
    make_provider,
    retry_after_seconds,
    utf8_token_bound,
)
from mlnorm.backends.llm.slot_scores import (
    TOKEN_SLOT_SCORE_VERSION,
    UNAVAILABLE_REASONS,
    SlotScore,
    TokenLogprobs,
    score_slots,
)
from mlnorm.llm_trace import TRACEABLE_PROVIDERS, LlmTraceError, describe_exception
from mlnorm.models import (
    SCORE_CONVENTION,
    SCORE_PLACEHOLDER,
    SCORE_RESPONSE,
    SCORE_SLOT,
    SCORE_UNAVAILABLE,
    Token,
)
from mlnorm.protection import protected_category

logger = logging.getLogger(__name__)

# Longest Retry-After mlnorm will honour; a longer demand ends the retries
# (waiting less than the server asked would only fail again).
_MAX_RETRY_AFTER_S = 120.0


class ProviderUnavailableError(RuntimeError):
    """A provider call that kept failing transiently until max_retries ran out."""


def _describe_failure(exc: Optional[BaseException]) -> str:
    """An exception's class and HTTP status — never its (foreign) message."""
    if exc is None:
        return "none"
    status = getattr(exc, "status_code", None)
    return type(exc).__name__ + (f", HTTP {status}" if isinstance(status, int) else "")

# Token-mode output estimate (see _estimate_output_tokens): the identity reply
# counted like the prompt, plus this much room per target for an "out" longer
# than its "src" and for pretty-printing, plus a fixed margin (e.g. a fence).
_OUTPUT_ROOM_PER_TARGET = 8
_OUTPUT_MARGIN = 16


class TokenBudgetError(BackendContractError):
    """A token-mode sentence that cannot fit one request within the model's limits."""


class TokenBudgetConfigError(ValueError):
    """Token mode cannot budget its requests: the model's limits are unknown."""


#: Providers that report the model's limits themselves (``model_limits()``:
#: the huggingface provider reads the loaded model's config). Every other
#: provider takes them from the LLM config only.
_PROVIDERS_REPORTING_LIMITS = frozenset({"huggingface"})


class TokenStructuredOutputError(ValueError):
    """Structured output was configured for a provider that cannot take it."""


class TokenAbstentionError(ValueError):
    """Abstention asked of token mode where it could not work as configured."""


class TokenSlotScoringError(ValueError):
    """``scoring: slot_logprobs`` with a provider or reply that has no token logprobs."""


class _Scored(NamedTuple):
    """The score of one slot's answer, as its candidate carries it."""
    score: float
    kind: str
    #: What it was made of, or why there is none (``scoring: slot_logprobs``).
    slot: Optional[SlotScore] = None


def _needs_generation(
    core: str, raw: str, *, caller_protected: bool, enforce_passthrough: bool,
) -> bool:
    """
    Whether token mode asks the model about this slot at all.

    Precedence, first match wins:

    1. No letter or digit in *core* — empty, punctuation, symbols, emoji, or
       the empty core ``strip_punct`` leaves of them: nothing to normalize.
       Always copied (L04); ``enforce_passthrough`` does not change this.
    2. *caller_protected* — the caller restores the RAW slot verbatim
       (``protect_tokens``): copied, whatever ``enforce_passthrough`` says.
    3. With *enforce_passthrough*, a *raw* slot that is an identifier,
       emoji or numeric form (:func:`mlnorm.protection.protected_category`):
       copied. Judged on the RAW token, so ``@u`` stripped to ``u`` or ``-5``
       stripped to ``5`` is still protected, while a bare single digit
       (``2``) is not and can still be normalized.
    4. Otherwise: a target.

    Copying these here — rather than sending them and restoring the input
    afterwards — keeps them out of the request entirely.
    """
    return _passthrough_reason(
        core, raw, caller_protected=caller_protected,
        enforce_passthrough=enforce_passthrough,
    ) is None


def _passthrough_reason(
    core: str, raw: str, *, caller_protected: bool, enforce_passthrough: bool,
) -> Optional[str]:
    """
    Why a slot is not a generation target (see :func:`_needs_generation`),
    or ``None`` when it is one. The reason is what the trace records.
    """
    if not any(ch.isalnum() for ch in core):
        return "no letter or digit"
    if caller_protected:
        return "protected by the caller (protect_tokens)"
    if enforce_passthrough:
        category = protected_category(raw)
        if category is not None:
            return f"protected {category} (enforce_passthrough)"
    return None


@dataclass(frozen=True)
class _SlotSentence:
    """One ``predict()`` sentence, addressed for the token-slot protocol."""

    index: int                  # position in this predict() call
    sid: int                    # caller's sentence id on the wire
    slots: tuple[int, ...]      # original slot index of each token
    context: tuple[str, ...]    # read-only text shown for each token
    targets: tuple[int, ...]    # token indices the model is asked about
    # Per token: why it is not a target (None for a target). For the trace.
    passthrough: tuple[Optional[str], ...] = ()


@dataclass(frozen=True)
class _TokenBudget:
    """The model limits token-mode requests are planned against."""

    context_window: int
    max_output_tokens: int
    source: str


@dataclass(frozen=True)
class _PlannedRequest:
    """One token-mode request, rendered and budgeted before it is sent."""

    units: tuple[_SlotSentence, ...]
    user_prompt: str
    expected: dict                # SlotAddress -> src sent
    prompt: TokenCount            # counted, or bounded when not exact
    output_estimate: int          # heuristic size of the expected reply
    output_cap: int               # room left: min(output limit, window - prompt)
    max_tokens: int               # what is requested from the provider
    response_format: Optional[dict] = None  # provider-side schema, if enabled
    request_format: str = ""      # prompt version + response format identity
    bind_targets: bool = False    # identity-bound schema on src-mismatch recovery
    # After a src mismatch: the rejected targets and the note appended to the
    # system prompt for this attempt (empty for every first request).
    src_mismatches: tuple = ()
    recovery_note: str = ""
    # Base64 recovery (TOKEN_SRC_B64_RECOVERY_VERSION): targets carry src_b64
    # and the reply echoes it instead of src.
    src_b64: bool = False
    # After a blank "out" (TOKEN_BLANK_OUT_RECOVERY_VERSION): the rejected
    # targets ({"sid", "id", "src", "received_out"}) and the note appended to
    # the system prompt for this attempt (empty for every first request).
    blank_outs: tuple = ()
    blank_out_note: str = ""
    # The system prompt actually sent, when it is not the run's base prompt
    # (a recovery note, or the Base64 variant); "" for the base prompt.
    system_prompt: str = ""

    @property
    def protocol(self) -> str:
        return TOKEN_B64_PROTOCOL if self.src_b64 else TOKEN_PROTOCOL

    @property
    def src_field(self) -> str:
        return SRC_B64_FIELD if self.src_b64 else "src"

    @property
    def fits(self) -> bool:
        return self.output_cap >= self.output_estimate

    def where(self) -> str:
        """Addresses covered, for messages: sentence ids and slot ranges."""
        parts = []
        for u in self.units:
            slots = [u.slots[ti] for ti in u.targets]
            parts.append(
                f"sid={u.sid} slots {min(u.slots)}-{max(u.slots)} "
                f"({len(slots)} target(s))"
            )
        return "; ".join(parts)


@register_backend("llm")
class LlmBackend(Backend):
    """
    LLM-based normalization backend (SS6 of PLUGGABLE_BACKENDS_PLAN.md).

    The configuration must name ``provider`` and ``model``. The default mode
    is ``token``: each slot of a fixed token list is answered by address, and
    under the strict contract a slot the model did not answer fails the run
    rather than becoming a copy. Token mode needs the model's limits
    (``context_window_tokens``, ``max_output_tokens``) unless the provider
    reports them (``huggingface``); :meth:`check_requirements` refuses a
    configuration without them before any input is read.

    ``mode="string"`` (chosen explicitly) rewrites whole sentences; guards
    (edit/length sanity, passthrough enforcement, abstention) validate the
    output and fall back to a deterministic baseline (copy / MFR / UFAL,
    ``on_reject``) on rejection.

    ``scoring`` decides what the score of a prediction is: ``"logprobs"``
    (default), one number for a whole reply; ``"slot_logprobs"`` (token mode,
    providers ``openai`` and ``local``), one for each slot, from the tokens of
    its own answer (:mod:`mlnorm.backends.llm.slot_scores`); ``"none"``, no
    score. ``score_kind`` of the prediction says which it is. No score is the
    probability that an answer is correct.
    """

    name = "llm"
    # A model shown the stripped core (``e.a``) may restore the punctuation
    # itself (``e.a.``): put back only what its answer does not reproduce.
    overlap_aware_reattachment = True

    def __init__(self, **cfg):
        # Reject unknown config keys (prevents silent typos like
        # "batch_sentence" being ignored while default "batch_sentences" is used)
        unknown = set(cfg) - set(LlmConfig.__dataclass_fields__)
        if unknown:
            raise ValueError(
                f"Unknown LLM config key(s): {sorted(unknown)}. "
                f"Valid keys: {sorted(LlmConfig.__dataclass_fields__)}."
            )
        # LlmConfig refuses a configuration without provider and model, so
        # Normalizer, the CLI's --backend-config, cascade stages, direct
        # construction and LlmConfig users all meet the same rule.
        self.cfg = LlmConfig(**cfg)

        # Validate config values (enums, ranges, unimplemented features)
        validate_config(self.cfg)

        # Capabilities computed from config (SS15)
        self.capabilities = BackendCapabilities(
            granularity="string" if self.cfg.mode == "string" else "token",
            provides_scores=(self.cfg.scoring != "none"),
            provides_candidates=False,
            uses_sentence_context=True,
            # String mode can condition the prompt on preceding sentences;
            # token mode normalizes a fixed token list and cannot.
            supports_document_context=(self.cfg.mode == "string"),
            # By the endpoint's host for the providers that use one: a local
            # provider can point at another machine, and openai at this one.
            requires_network=(
                not is_loopback_endpoint(self.cfg.endpoint)
                if self.cfg.provider in ("openai", "local")
                else self.cfg.provider != "huggingface"),
            deterministic=False,
            batchable=True,
            alignment_fidelity="derived" if self.cfg.mode == "string" else "native",
        )

        # Lazy-init components
        self._provider = None
        self._cache = None
        self._fallback_backend = None

        # Token-usage tracking (SS11)
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_calls: int = 0

        # Token-mode responses by source, taken per file by the runner so its
        # manifest can tell provider calls from cache replays (resume).
        self._request_counts = {"provider": 0, "cache": 0, "no_response": 0}
        self._request_counts_lock = threading.Lock()
        # Slots by the kind of their score, with scoring: slot_logprobs; taken
        # the same way. Counted before abstention, which gives a slot without
        # a score the same label as any other copy.
        self._slot_score_counts: dict[str, dict[str, int]] = {}
        self._reset_slot_score_counts()

        # Per-call alignment fidelity (depends on predict() code path)
        self._last_fidelity: str = self.capabilities.alignment_fidelity
        self._format_logged = False

    def exports_score_kind(self) -> bool:
        """With a score per slot, 0.0 can be a score or stand for none."""
        return self._scores_slots

    def take_request_counts(self) -> dict[str, int]:
        """
        Token-mode responses since the last call, by source, then reset:
        ``provider`` (a response from the provider), ``cache`` (replayed from
        the cache) and ``no_response`` (the call raised). Accepted and
        rejected responses both count; a bad cache entry replaced by a fresh
        call counts once as ``cache`` and once as ``provider``.
        """
        with self._request_counts_lock:
            taken = dict(self._request_counts)
            for key in self._request_counts:
                self._request_counts[key] = 0
        return taken

    def take_slot_score_counts(self) -> dict[str, dict[str, int]]:
        """
        With ``scoring: slot_logprobs``, the slots predicted since the last
        call, then reset; ``{}`` with any other scoring.

        ``by_kind`` counts them by the ``score_kind`` of the prediction before
        abstention: ``slot`` (a score of its own), ``unavailable`` (an answer
        without a score) and ``convention`` (no answer of the model is used: a
        slot that was not sent, one the token guard or a fallback copied).
        ``unavailable_reasons`` divides the second by reason.
        """
        if not self._scores_slots:
            return {}
        with self._request_counts_lock:
            taken = self._slot_score_counts
            self._reset_slot_score_counts()
        return taken

    def _reset_slot_score_counts(self) -> None:
        self._slot_score_counts = {
            "by_kind": dict.fromkeys(
                (SCORE_SLOT, SCORE_UNAVAILABLE, SCORE_CONVENTION), 0),
            "unavailable_reasons": dict.fromkeys(UNAVAILABLE_REASONS, 0)}

    def _count_slot_scores(self, preds: Sequence[TokenPrediction],
                           scores: Mapping[int, _Scored]) -> None:
        with self._request_counts_lock:
            for pred in preds:
                self._slot_score_counts["by_kind"][pred.score_kind] += 1
                if pred.score_kind == SCORE_UNAVAILABLE:
                    reason = scores[pred.token_index].slot.reason
                    self._slot_score_counts["unavailable_reasons"][reason] += 1

    def _count_response(self, source: str) -> None:
        with self._request_counts_lock:
            self._request_counts[source] += 1

    # ------------------------------------------------------------------
    # Token-mode abstention (L07)
    # ------------------------------------------------------------------

    def effective_abstain_below(
        self, normalizer_value: Optional[float],
    ) -> tuple[Optional[float], Optional[str]]:
        """
        The ``abstain_below`` that applies to token-level predictions and where
        it comes from. Precedence: the Normalizer's value (CLI
        ``--abstain-below`` or the public API) when set, else this backend's
        config (YAML ``abstain_below``), else none.
        """
        if normalizer_value is not None:
            return normalizer_value, "normalizer (CLI --abstain-below / API)"
        if self.cfg.abstain_below is not None:
            return self.cfg.abstain_below, "backend config (abstain_below)"
        return None, None

    def resolve_token_abstention(self, options: PredictOptions) -> PredictOptions:
        """
        Apply the precedence rule of :meth:`effective_abstain_below` to
        token-level predictions (token mode, or ``force_token_mode``), and
        refuse — before any request — what token mode cannot honour:

        * ``abstain_margin``: it measures the top candidate against a copy
          score, which the LLM never reports for a changed token;
        * ``abstain_below: NaN`` with ``scoring: slot_logprobs``: no score can
          be compared with it, so abstention would silently be off. The other
          modes keep accepting it;
        * ``abstain_below`` without model scores: with ``scoring: none`` or a
          provider that returns no logprobs, every prediction carries the
          placeholder 0.5, which is not a confidence. With ``scoring:
          slot_logprobs``, a provider that does not report the tokens.

        String mode is untouched: there YAML ``abstain_below`` is a guard on
        the sentence score (``guards._apply_guards``).
        """
        if not (self.cfg.mode == "token" or options.force_token_mode):
            return options
        value, source = self.effective_abstain_below(options.abstain_below)
        if (options.abstain_below is not None and self.cfg.abstain_below is not None
                and options.abstain_below != self.cfg.abstain_below):
            logger.warning(
                "llm: abstain_below=%s from the Normalizer/CLI overrides the "
                "backend config's abstain_below=%s (precedence: CLI/API, then "
                "YAML)", options.abstain_below, self.cfg.abstain_below)
        if options.abstain_margin is not None:
            raise TokenAbstentionError(
                f"abstain_margin={options.abstain_margin} cannot apply to LLM "
                f"token mode: it compares a prediction with a copy score, and "
                f"this backend reports none. Remove --abstain-margin.")
        if value is not None:
            if self._scores_slots and math.isnan(value):
                raise TokenAbstentionError(
                    f"abstain_below={value} (from {source}) is not a number, so "
                    f"no score can be compared with it. Give a number, or remove "
                    f"abstain_below to run without abstention.")
            if self._provider is None and self._unconfigured_token_limits():
                # No request with a target can run under this config:
                # _predict_token_mode() refuses it (missing limits) before a
                # client is built or a credential read, and input with
                # nothing to predict needs neither limits nor scores. Building
                # the provider here to ask about logprobs would read the
                # credential first.
                return replace(options, abstain_below=value)
            provider = self._get_provider()
            if self._scores_slots:
                self._require_token_logprobs(provider)
            elif self.cfg.scoring != "logprobs" or not provider.supports_logprobs:
                raise TokenAbstentionError(
                    f"abstain_below={value} (from {source}) needs model scores, "
                    f"but this configuration produces none (scoring="
                    f"{self.cfg.scoring!r}, provider returns logprobs: "
                    f"{bool(provider.supports_logprobs)}). Every prediction "
                    f"would be compared with the placeholder score 0.5, which is "
                    f"not a confidence. Use scoring: logprobs with a provider "
                    f"that returns logprobs, or remove abstain_below.")
        return replace(options, abstain_below=value)

    def get_alignment_fidelity(self) -> str:
        """Return fidelity from the last predict() call.

        String-mode bridge produces ``"derived"`` alignment; token-mode
        (including ``force_token_mode``) produces ``"native"``.
        """
        return self._last_fidelity

    def check_requirements(self, *, force_token_mode: bool = False) -> None:
        """
        Verify, before any input is read, what the run will need.

        * The configured provider's SDK is importable.
        * Token mode — ``mode: token``, or *force_token_mode* for callers that
          always use the token protocol (``normalize_tokens``, the
          ``normalize-tokens`` CLI) whatever the config's ``mode`` — needs
          the model's limits. A provider that cannot report them (every one
          but ``huggingface``, whose limits are read from the model once it
          is loaded) must have both in the config; nothing is built or sent
          to find out.
        * String mode only: the ``on_reject`` fallback backend's own
          requirements. Token mode never uses that fallback.

        Raises:
            ImportError: A missing SDK, with the ``pip install`` command.
            TokenBudgetConfigError: Token mode without the model's limits.
        """
        token_mode = self.cfg.mode == "token" or force_token_mode
        provider = self.cfg.provider
        if provider in ("openai", "local"):
            try:
                import openai  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "The 'openai' package is required for the "
                    f"'{provider}' provider. Install it with: "
                    "pip install mlnorm-kit[llm]"
                ) from exc
        elif provider == "anthropic":
            try:
                import anthropic  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "The 'anthropic' package is required for the Anthropic "
                    "provider. Install it with: pip install anthropic"
                ) from exc
        elif provider == "huggingface":
            try:
                import torch  # noqa: F401
                import transformers  # noqa: F401
            except ImportError as exc:
                raise ImportError(
                    "The HuggingFace provider requires torch and transformers. "
                    "Install them with: pip install mlnorm-kit[llm-huggingface]"
                ) from exc
        if token_mode:
            self._require_configured_token_limits()
        # The fallback backend (on_reject) has its own requirements; only
        # string mode ever calls it.
        elif self.cfg.on_reject != "copy":
            fb = self._get_fallback_backend()
            if fb is not None:
                fb.check_requirements()

    # ------------------------------------------------------------------
    # Lazy accessors
    # ------------------------------------------------------------------

    def _get_provider(self):
        if self._provider is None:
            api_key = self.cfg.api_key
            if not api_key and self.cfg.api_key_file:
                with open(self.cfg.api_key_file, "r", encoding="utf-8") as f:
                    api_key = f.read().strip()
            self._provider = make_provider(
                self.cfg.provider,
                self.cfg.model,
                endpoint=self.cfg.endpoint,
                timeout=self.cfg.timeout_s,
                device=self.cfg.device,
                torch_dtype=self.cfg.torch_dtype,
                api_key=api_key,
            )
        return self._provider

    def _get_cache(self):
        if self._cache is None:
            self._cache = make_cache(
                self.cfg.cache, self.cfg.cache_path,
                wal_mode=(self.cfg.concurrency > 1),
            )
        return self._cache

    def _get_fallback_backend(self):
        """Lazy-load the fallback backend for on_reject (SS10.6)."""
        if self._fallback_backend is None and self.cfg.on_reject != "copy":
            from mlnorm.backend import make_backend
            self._fallback_backend = make_backend(self.cfg.on_reject)
        return self._fallback_backend

    # ------------------------------------------------------------------
    # Prompt building (SS3)
    # ------------------------------------------------------------------

    def _build_system_prompt(self, lang: str, *, document: bool = False) -> str:
        """Build the system prompt for string-level generation.

        With *document* set, an extra rule tells the model that a
        ``Context:`` block may precede the input and must not be echoed.
        """
        language = _LANG_NAMES.get(lang, lang)
        prompt = _DEFAULT_SYSTEM_TEMPLATE.format(language=language) + _format_extra_rules(lang)
        if document:
            prompt += _DOC_CONTEXT_RULE
        return prompt

    def _build_user_prompt(
        self, text: str, lang: str, previous: Optional[list[str]] = None,
    ) -> str:
        """Build the user prompt with the input sentence.

        When *previous* holds preceding document sentences, they are shown
        as a ``Context:`` block. Without them the prompt is byte-identical
        to the context-free form, so cached responses stay valid.
        """
        block = _format_context_block(previous) if previous else ""
        return f"{block}Input:  {text}\nOutput:"

    @staticmethod
    def _document_history(
        context: Optional[Context], call_index: int,
    ) -> list[str]:
        """
        Return the raw document sentences preceding this call's *call_index*.

        ``Context.preceding()`` resolves the document position of the
        *call_index*-th sentence of this call — via ``sentence_positions``
        when the call's sentences are not contiguous in the document (the
        Normalizer groups inputs by language), otherwise via
        ``sentence_index``. Sentences from earlier calls are visible too, so
        history survives chunking.

        Returns ``[]`` when no context was supplied, which keeps the
        no-context prompt path byte-identical.
        """
        if context is None:
            return []
        return [_rejoin_tokens(sent) for sent in context.preceding(call_index)]

    # ------------------------------------------------------------------
    # Cached completion (SS8, SS11)
    # ------------------------------------------------------------------

    def _cache_key_args(
        self, system: str, user: str, max_tokens: int, logprobs: bool,
        protocol: Optional[str], completion_gated: bool,
        request_format: Optional[str], logprob_detail: Optional[str] = None,
    ) -> tuple[tuple, dict]:
        """The (positional, keyword) arguments naming one cache entry."""
        return (
            (self.cfg.provider, self.cfg.model, system, user,
             self.cfg.temperature, self.cfg.seed, max_tokens),
            {"endpoint": self.cfg.endpoint, "logprobs": logprobs,
             "protocol": protocol, "completion": completion_gated,
             "request_format": request_format, "logprob_detail": logprob_detail},
        )

    def _cached_complete(
        self, system: str, user: str, *,
        logprobs: bool = False,
        max_tokens: Optional[int] = None,
        timeout: Optional[float] = None,
        protocol: Optional[str] = None,
        completion_gated: bool = False,
        response_format: Optional[dict] = None,
        request_format: Optional[str] = None,
        logprob_detail: Optional[str] = None,
        call_log: Optional[list] = None,
        store: bool = True,
        use_cache: bool = True,
    ):
        """Complete with cache lookup and retry logic (SS11, SS12).

        Retry policy (L09). One layer: the SDK clients mlnorm builds are
        created with ``max_retries=0``, so each attempt here is one SDK call.
        A failed call is retried only when it is transient
        (:func:`is_transient_provider_error`: connection/timeout, HTTP 408,
        409, 429, >= 500), at most ``max_retries`` calls in total. The wait is
        the server's ``Retry-After`` when it sends one (up to
        ``_MAX_RETRY_AFTER_S``; a longer demand ends the retries), otherwise
        exponential backoff with jitter. Any other error — authentication,
        invalid request/model, the offline network policy, file-system,
        trace or validation errors — propagates at once. Exhausted retries
        raise :class:`ProviderUnavailableError` (a ``RuntimeError``).

        *store* False (token mode): the response is not cached here; the
        caller caches it only once it has passed the completion gate and the
        validator. *use_cache* False skips the lookup (used after a cached
        entry was rejected).

        *call_log* (``--llm-trace-dir`` only) receives what this call did, as
        it happened: the cache lookup (hit, miss, disabled or bypassed, with
        the key), each provider call with its exact arguments and outcome,
        the error class and the wait before the next attempt.

        *response_format* is handed to the provider only when set, so
        providers without Structured Outputs keep their signature;
        *request_format* identifies it (with the prompt version) in the
        cache key.

        *protocol* names the response format the caller validates against; it
        is part of the cache key, so a response stored under another protocol
        is never replayed here.

        With *completion_gated* (token mode) the cache holds only responses
        whose generation was confirmed complete, with their completion
        metadata, under its own cache contract; everything else — and every
        entry written before that contract — is a miss. A hit still goes
        through the caller's completion gate and validator. String mode keeps
        the old cache behavior.

        *logprob_detail* (with *completion_gated*) asks for entries that keep
        the token log-probabilities; an entry without them is then a miss.
        """
        max_tokens = max_tokens or self.cfg.max_tokens
        cache = self._get_cache()
        provider = self._get_provider()
        key_args, key_kwargs = self._cache_key_args(
            system, user, max_tokens, logprobs, protocol, completion_gated,
            request_format, logprob_detail,
        )

        # Cache check
        cached = cache.get(*key_args, **key_kwargs) if use_cache else None
        if call_log is not None:
            lookup: dict = {"step": "cache", "type": self.cfg.cache,
                            "outcome": "disabled" if self.cfg.cache == "none"
                            else "bypassed" if not use_cache
                            else "hit" if cached is not None else "miss"}
            if self.cfg.cache != "none":
                # The key cache.get() uses, for correlating trace and cache.
                lookup["key"] = _make_cache_key(
                    *key_args, key_kwargs["endpoint"], logprobs, protocol,
                    CACHE_CONTRACT if completion_gated else None,
                    request_format if completion_gated else None,
                    logprob_detail,
                )
            call_log.append(lookup)
        if cached is not None:
            return cached
        extra = {} if response_format is None else {"response_format": response_format}

        # Call provider with retries (SS12, L09)
        last_error: Optional[BaseException] = None
        attempts = self.cfg.max_retries
        made = 0
        for attempt in range(attempts):
            arguments = dict(
                temperature=self.cfg.temperature,
                seed=self.cfg.seed if provider.supports_seed else None,
                max_tokens=max_tokens,
                logprobs=logprobs and provider.supports_logprobs,
                timeout=timeout,
                **extra,
            )
            attempt_log: Optional[dict] = None
            if call_log is not None:
                attempt_log = {
                    "step": "provider_call", "attempt": attempt + 1,
                    "arguments": {k: v for k, v in arguments.items()
                                  if k != "response_format"},
                    "response_format_sent": "response_format" in arguments,
                }
                call_log.append(attempt_log)
            made += 1
            try:
                response = provider.complete(system, user, **arguments)
            except Exception as exc:
                transient = is_transient_provider_error(exc)
                if attempt_log is not None:
                    attempt_log.update(outcome="exception",
                                       error=describe_exception(exc),
                                       retryable=transient)
                if not transient:
                    raise                 # auth, config, invalid request, ...
                last_error = exc
                if attempt + 1 >= attempts:
                    break
                wait, basis = self._retry_wait(exc, attempt)
                if attempt_log is not None:
                    attempt_log.update(wait_s=wait, wait_basis=basis)
                if wait is None:
                    logger.warning(
                        "LLM call attempt %d/%d failed (%s); %s — no further "
                        "attempts", attempt + 1, attempts,
                        _describe_failure(exc), basis,
                    )
                    break
                logger.warning(
                    "LLM call attempt %d/%d failed (%s); retrying in %.1fs (%s)",
                    attempt + 1, attempts, _describe_failure(exc), wait, basis,
                )
                time.sleep(wait)
                continue
            if attempt_log is not None:
                attempt_log["outcome"] = "response"
            self.total_prompt_tokens += response.prompt_tokens
            self.total_completion_tokens += response.completion_tokens
            self.total_calls += 1

            if store:
                stored = cache.put(*key_args, response, **key_kwargs)
                if call_log is not None:
                    call_log.append({"step": "cache_store", "stored": bool(stored)})
            return response

        raise ProviderUnavailableError(
            f"LLM call failed after {made} attempt(s) counted by mlnorm "
            f"(max_retries={attempts}; the SDK client does not retry on its "
            f"own): last error {_describe_failure(last_error)}"
        ) from last_error

    @staticmethod
    def _retry_wait(exc: BaseException, attempt: int) -> tuple[Optional[float], str]:
        """
        Seconds to wait before the next attempt and why; ``None`` when the
        server asks for a longer wait than mlnorm is willing to take.
        """
        asked = retry_after_seconds(exc)
        if asked is not None:
            if asked > _MAX_RETRY_AFTER_S:
                return None, (f"server asked to wait {asked:.0f}s (Retry-After), "
                              f"above the {_MAX_RETRY_AFTER_S:.0f}s limit")
            return asked, "Retry-After"
        base = min(2 ** attempt, 30)
        return base * (0.5 + random.random()), "exponential backoff"

    # ------------------------------------------------------------------
    # Guards wrapper (delegates to standalone function in guards.py)
    # ------------------------------------------------------------------

    def _apply_guards(
        self,
        input_text: str,
        output_text: str,
        lang: str,
        score: float,
        tokens=None,
    ) -> tuple[str, bool]:
        """Thin wrapper so tests can call ``backend._apply_guards(...)`` directly."""
        return _apply_guards(self.cfg, input_text, output_text, lang, score, tokens)

    # ------------------------------------------------------------------
    # Scoring helper
    # ------------------------------------------------------------------

    @property
    def _scores_slots(self) -> bool:
        """Whether each slot gets a score of its own (``scoring: slot_logprobs``)."""
        return self.cfg.scoring == "slot_logprobs"

    def _require_token_logprobs(self, provider) -> None:
        """Refuse a provider that cannot give each slot a score, before any request."""
        if not (provider.supports_logprobs
                and getattr(provider, "supports_token_logprobs", False)):
            raise TokenSlotScoringError(
                f"llm: scoring='slot_logprobs' is configured, but provider "
                f"{type(provider).__name__} does not report the log-probability "
                f"of each token for model {self.cfg.model!r}. Use scoring: none, "
                f"or a model whose endpoint returns log-probabilities.")

    def _score_answers(
        self, request: _PlannedRequest, response,
        answers: Mapping[SlotAddress, Optional[str]],
    ) -> dict[SlotAddress, _Scored]:
        """
        The score of every answer in an accepted reply.

        With ``scoring: slot_logprobs`` each comes from the tokens of its own
        answer, and one that cannot be made is ``unavailable``, with 0.0 as its
        number. Otherwise all of them share the score of the reply.
        """
        if self._scores_slots:
            slots = score_slots(response.token_logprobs, answers,
                                src_field=request.src_field)
            return {address: _Scored(0.0, SCORE_UNAVAILABLE, slot) if slot.score is None
                    else _Scored(slot.score, SCORE_SLOT, slot)
                    for address, slot in slots.items()}
        scored = (self.cfg.scoring == "logprobs"
                  and self._get_provider().supports_logprobs
                  and response.logprob is not None)
        return dict.fromkeys(answers, _Scored(
            self._compute_score(response),
            SCORE_RESPONSE if scored else SCORE_PLACEHOLDER))

    def _compute_score(self, response) -> float:
        """The score of a whole reply, from its mean log-probability; 0.5 without one."""
        use_logprobs = (
            self.cfg.scoring == "logprobs"
            and self._get_provider().supports_logprobs
        )
        if use_logprobs and response.logprob is not None:
            return 1.0 / (1.0 + math.exp(-response.logprob - 1.0))
        return 0.5

    # ------------------------------------------------------------------
    # String-level prediction (SS2, mode="string")
    # ------------------------------------------------------------------

    def predict_text(
        self,
        sentences: list[list[Token]],
        lang: str,
        options: Optional[PredictOptions] = None,
        context: Optional[Context] = None,
    ) -> list[TextPrediction]:
        """
        Authoritative string-level prediction (SS2 of LLM_BACKEND_SPEC.md).

        Returns the model's sentence rewrite verbatim as ``text``, plus a
        best-effort token view in ``derived_tokens`` (from the DP bridge)
        for alignment, provenance, and token metrics.

        This is what ``Normalizer`` calls in string mode. Re-joining
        ``derived_tokens`` would re-impose the *input's* spacing on the
        rewrite — e.g. turning ``"Hey! Are you there?"`` back into
        ``"Hey!Are you there?"`` — so the two travel side by side, with
        ``text`` authoritative and the tokens flagged ``"derived"``.
        """
        strings = self.predict_string(sentences, lang, context=context)
        self._last_fidelity = "derived"
        return [
            TextPrediction(
                text=text,
                score=None,
                derived_tokens=_bridge_to_tokens(sent_tokens, text),
                alignment_fidelity="derived",
            )
            for sent_tokens, text in zip(sentences, strings)
        ]

    def predict_string(
        self,
        sentences: list[list[Token]],
        lang: str,
        context: Optional[Context] = None,
    ) -> list[str]:
        """
        String-level prediction, ``mode="string"`` (SS2 of LLM_BACKEND_SPEC.md).

        Dispatches to sequential (one API call per sentence) or batched
        (multiple sentences per API call) based on ``batch_sentences``.
        """
        if self.cfg.batch_sentences > 1 and len(sentences) > 1:
            return self._predict_string_batched(sentences, lang, context)
        return self._predict_string_sequential(sentences, lang, context)

    def _predict_string_sequential(
        self,
        sentences: list[list[Token]],
        lang: str,
        context: Optional[Context] = None,
    ) -> list[str]:
        """One API call per sentence (original behavior)."""
        has_context = context is not None and context.doc_sentences is not None
        system = self._build_system_prompt(lang, document=has_context)
        use_logprobs = (
            self.cfg.scoring == "logprobs"
            and self._get_provider().supports_logprobs
        )

        results: list[str] = []
        for call_index, sent_tokens in enumerate(sentences):
            input_text = _rejoin_tokens(sent_tokens)

            if not input_text.strip():
                results.append(input_text)
                continue

            user_prompt = self._build_user_prompt(
                input_text, lang,
                previous=self._document_history(context, call_index),
            )

            try:
                response = self._cached_complete(
                    system, user_prompt, logprobs=use_logprobs,
                )
            except RuntimeError:
                logger.error("LLM call failed for input: %r", input_text)
                results.append(self._fallback(input_text, sent_tokens, lang))
                continue

            # Post-process (SS4)
            candidate = _postprocess(response.text, lang)

            # Score (SS9)
            score = 0.5  # default when scoring unavailable
            if use_logprobs and response.logprob is not None:
                score = 1.0 / (1.0 + math.exp(-response.logprob - 1.0))

            # Guards (SS10)
            candidate, accepted = _apply_guards(
                self.cfg, input_text, candidate, lang, score, sent_tokens,
            )

            if not accepted:
                candidate = self._fallback(input_text, sent_tokens, lang)

            results.append(candidate)

        return results

    def _predict_string_batched(
        self,
        sentences: list[list[Token]],
        lang: str,
        context: Optional[Context] = None,
    ) -> list[str]:
        """
        Batch multiple sentences into one API call using numbered format.

        Sends ``[1] sentence ... [N] sentence`` and parses ``[1] ... [N]``
        output.  Per-sentence guards and fallback still apply individually.

        With a document ``Context``, each batch also carries a ``Context:``
        block holding the document sentences that precede it. Without that,
        document context would silently stop at every ``batch_sentences``
        boundary: the second batch of a three-sentence document would see
        only its own sentence while the system prompt still claimed it was
        reading a document.
        """
        language = _LANG_NAMES.get(lang, lang)
        system = _BATCH_SYSTEM_TEMPLATE.format(language=language) + _format_extra_rules(lang)
        has_context = context is not None and context.doc_sentences is not None
        if has_context:
            system += _DOC_CONTEXT_RULE
        use_logprobs = (
            self.cfg.scoring == "logprobs"
            and self._get_provider().supports_logprobs
        )

        results: list[str] = [""] * len(sentences)

        # Separate empty sentences (skip LLM) from active ones
        active: list[tuple[int, list[Token], str]] = []  # (orig_idx, tokens, text)
        for i, sent_tokens in enumerate(sentences):
            text = _rejoin_tokens(sent_tokens)
            if not text.strip():
                results[i] = text
            else:
                active.append((i, sent_tokens, text))

        if not active:
            return results

        # Process in batches (optionally concurrent)
        bs = self.cfg.batch_sentences
        batches = [
            active[i:i + bs]
            for i in range(0, len(active), bs)
        ]

        def _process_one_batch(batch):
            """Process a single batch — returns list of (orig_idx, result_str)."""
            lines = [f"[{j + 1}] {text}" for j, (_, _, text) in enumerate(batch)]
            # Document sentences preceding this batch's first sentence, so
            # history carries across batch (and chunk) boundaries.
            block = ""
            if has_context:
                block = _format_context_block(
                    self._document_history(context, batch[0][0])
                )
            user_prompt = block + "\n".join(lines)
            batch_max_tokens = self.cfg.max_tokens * len(batch)
            batch_timeout = self.cfg.timeout_s * len(batch)

            try:
                response = self._cached_complete(
                    system, user_prompt,
                    logprobs=use_logprobs,
                    max_tokens=batch_max_tokens,
                    timeout=batch_timeout,
                )
            except RuntimeError:
                logger.error("Batched LLM call failed, falling back per-sentence")
                return [
                    (orig_idx, self._fallback(text, sent_tokens, lang))
                    for orig_idx, sent_tokens, text in batch
                ]

            score = 0.5
            if use_logprobs and response.logprob is not None:
                score = 1.0 / (1.0 + math.exp(-response.logprob - 1.0))

            parsed = _parse_batch_string_output(response.text, len(batch))
            batch_results = []
            for j, (orig_idx, sent_tokens, input_text) in enumerate(batch):
                candidate = parsed[j]
                if not candidate:
                    batch_results.append(
                        (orig_idx, self._fallback(input_text, sent_tokens, lang))
                    )
                    continue
                candidate = _postprocess(candidate, lang)
                candidate, accepted = _apply_guards(
                    self.cfg, input_text, candidate, lang, score, sent_tokens,
                )
                if not accepted:
                    candidate = self._fallback(input_text, sent_tokens, lang)
                batch_results.append((orig_idx, candidate))
            return batch_results

        if self.cfg.concurrency > 1 and len(batches) > 1:
            # Concurrent batch processing with bounded thread pool
            with ThreadPoolExecutor(max_workers=self.cfg.concurrency) as pool:
                futures = {pool.submit(_process_one_batch, b): b for b in batches}
                for future in as_completed(futures):
                    for orig_idx, result_str in future.result():
                        results[orig_idx] = result_str
        else:
            # Sequential processing (default)
            for batch in batches:
                for orig_idx, result_str in _process_one_batch(batch):
                    results[orig_idx] = result_str

        return results

    def _fallback(
        self,
        input_text: str,
        tokens: list[Token],
        lang: str,
    ) -> str:
        """Handle rejection fallback per ``on_reject`` config (SS10.6, SS12)."""
        if self.cfg.on_reject == "copy":
            return input_text

        fb = self._get_fallback_backend()
        if fb is None:
            return input_text

        try:
            preds = fb.predict([tokens], lang, PredictOptions())
            parts: list[str] = []
            for pred in preds[0]:
                parts.append(pred.output)
                idx = pred.token_index
                if idx < len(tokens) and tokens[idx].space_after:
                    parts.append(" ")
            return "".join(parts).strip()
        except Exception as exc:
            logger.warning(
                "Fallback backend %r failed: %s", self.cfg.on_reject, exc,
            )
            return input_text

    # ------------------------------------------------------------------
    # Token-level prediction (SS7: token mode, the default; string-mode bridge)
    # ------------------------------------------------------------------

    def predict(
        self,
        sentences: list[list[Token]],
        lang: str,
        options: PredictOptions,
        context: Optional[Context] = None,
    ) -> list[list[TokenPrediction]]:
        """
        Token-level prediction interface.

        In token mode (the default, or ``force_token_mode``): sends the
        sentences' target slots, by address, as a JSON request and accepts a
        response only if it answers exactly those addresses (see
        ``_predict_token_mode``).

        In string mode (``mode="string"``): calls ``predict_string()`` then
        bridges to token-level predictions via simple word alignment (SS5).

        Note:
            In string mode this path loses the model's own spacing, because
            the caller rebuilds the sentence from tokens. Callers that want
            the sentence should use ``predict_text()`` (as ``Normalizer``
            does); ``predict()`` remains for token-level consumers such as
            oracle evaluation and cascade stages.
        """
        if self.cfg.mode == "token" or options.force_token_mode:
            self._last_fidelity = "native"
            return self._predict_token_mode(
                sentences, lang, strict=options.strict,
                slot_sources=options.slot_sources,
                trace=options.trace,
                needs_scores=options.abstain_below is not None,
            )
        if options.trace is not None:
            raise LlmTraceError(
                "llm: tracing is implemented for token mode only; string "
                "mode was asked to trace and would record nothing.")

        # String mode -> bridge to tokens
        self._last_fidelity = "derived"
        strings = self.predict_string(sentences, lang, context=context)
        results: list[list[TokenPrediction]] = []
        for sent_tokens, output_str in zip(sentences, strings):
            preds = _bridge_to_tokens(sent_tokens, output_str)
            results.append(preds)
        return results

    def _predict_token_mode(
        self,
        sentences: list[list[Token]],
        lang: str,
        strict: bool = True,
        slot_sources: Optional[Sequence[SlotSource]] = None,
        trace=None,
        needs_scores: bool = False,
    ) -> list[list[TokenPrediction]]:
        """
        Token-level LLM prediction (SS7) over the slot-addressed protocol.

        Every slot is addressed as ``(sid, id)`` — the caller's sentence id
        and the slot's original index — before anything is filtered, and keeps
        that address through batching and back. Only slots that need
        generation become targets; the rest (punctuation, symbols, empty
        cores, protected kinds) are copied by the pipeline and appear in the
        request as read-only context at most. A sentence with no target is
        never sent, and a request is only made when it has a target.

        Sentences with targets are sent ``batch_sentences`` at a time, one
        request and one response contract regardless of the batch size. A
        response is used only after it has been checked to answer exactly the
        targets sent (see ``_parse_token_slot_response``); answers are then
        mapped back by address, never by position.

        Before anything is sent, every request is budgeted against the
        model's limits (``_plan_token_requests``): prompt plus expected reply
        must fit the context window and the reply the output cap. Sentences
        are regrouped whole — never cut — and a sentence that cannot fit even
        alone is refused before the first provider call. A response is used
        only if the provider confirms its generation completed (see
        ``providers.CompletionStatus``) *and* it answers exactly the targets
        sent.

        Under *strict*, a provider that stays down, an incomplete generation,
        an oversized sentence or a response that fails validation is a failed
        run rather than a sentence of copies: the output would otherwise be
        shaped correctly while containing tokens the model never answered
        for. Without *strict*, the targets concerned become ``"fallback"``
        copies — kept distinct from a slot the pipeline passed through and
        from one the model chose to leave alone.

        Args:
            slot_sources: One per sentence, from ``PredictOptions``; without
                them a sentence's ``sid`` is its position in this call and a
                slot's ``id`` its token index.
            trace: ``PredictOptions.trace`` (``--llm-trace-dir``): a scope that
                receives request, response, parse and prediction events. Each
                request gets its id before any is sent, so concurrent requests
                never share state; nothing in a request depends on it.
        """
        units = self._slot_sentences(
            sentences, slot_sources,
            enforce_passthrough=self.cfg.enforce_passthrough,
        )
        language = _LANG_NAMES.get(lang, lang)
        system = _token_slot_system_prompt(
            language, allow_deletion=self.cfg.allow_deletion,
            extra_rules=_format_extra_rules(lang),
        )

        # Per sentence: token index -> answer (None = explicit deletion), or
        # None as a whole when its request produced no valid answer.
        answers: list[Optional[dict[int, Optional[str]]]] = [{} for _ in units]
        # Per sentence: token index -> the score of its answer.
        scores: list[dict[int, _Scored]] = [{} for _ in units]
        unit_request: dict[int, str] = {}           # unit index -> request id
        oversized_units: set[int] = set()

        active = [u for u in units if u.targets]
        if active:
            # Limits no provider will report are checked before the client is
            # built or its credential read (the check_requirements() rule).
            self._require_configured_token_limits()
            provider = self._get_provider()
            if (
                self.cfg.structured_output == "json_schema"
                and not getattr(provider, "supports_json_schema", False)
            ):
                # Never downgrade to an unconstrained request on our own.
                raise TokenStructuredOutputError(
                    f"llm: structured_output='json_schema' is configured, but "
                    f"provider {type(provider).__name__} does not support "
                    f"response_format json_schema; set structured_output: none "
                    f"to run without it."
                )
            if self._scores_slots:
                self._require_token_logprobs(provider)
            if not self._format_logged:
                logger.info(
                    "LLM token mode: protocol %s, prompt %s, structured_output=%s%s",
                    TOKEN_PROTOCOL, TOKEN_PROMPT_VERSION, self.cfg.structured_output,
                    f" ({TOKEN_SCHEMA_VERSION}, exact_count="
                    f"{self.cfg.structured_output_exact_count})"
                    if self.cfg.structured_output == "json_schema" else "",
                )
                self._format_logged = True
            use_logprobs = self.cfg.scoring != "none" and provider.supports_logprobs
            budget = self._token_budget(provider)
            requests, oversized = self._plan_token_requests(
                active, sentences, system, provider, budget,
            )
            if oversized:
                message = (
                    f"llm: {len(oversized)} sentence(s) cannot fit one request "
                    f"within the model's limits; first: "
                    f"{self._describe_oversized(oversized[0], budget)}"
                )
                if strict:
                    raise TokenBudgetError(message)
                logger.warning("%s — their targets become fallback copies", message)
                for plan in oversized:
                    for u in plan.units:
                        answers[u.index] = None
                        oversized_units.add(u.index)

            request_ids: list[Optional[str]] = [
                trace.new_request_id() if trace is not None else None
                for _ in requests
            ]
            for request, rid in zip(requests, request_ids):
                for u in request.units:
                    unit_request[u.index] = rid

            def resolve(request: _PlannedRequest, rid: Optional[str],
                        recovery: Optional[dict], *,
                        bind_targets: bool = False,
                        after: Optional[BaseException] = None,
                        use_src_b64: bool = False) -> dict[int, Optional[tuple]]:
                """
                Recovery policy (L09), distinct from the budget regrouping
                above: a response that arrived but was rejected is retried
                ``recovery_retries`` times. After a src mismatch or an address
                fault, configured Structured Outputs bind each target's
                identity on recovery. After a src mismatch the attempt's
                system prompt also carries the src-recovery note naming the
                rejected targets (``TOKEN_SRC_RECOVERY_VERSION``; *after* seeds
                it for a split child). The request itself (user message,
                targets) stays unchanged. Then, when the
                request holds several sentences/fragments and recovery_split
                is on, each is sent alone — the very units planned above, with
                their sid, slot ids, src and context, never cut further. A
                lone unit that still fails: strict raises, lenient falls back.

                One specialized recovery beyond ``recovery_retries`` (at most
                once per request, never when ``recovery_retries`` is 0, never
                for a request that can still be split): when the last regular
                attempt is rejected for a src/address fault whose specialized
                recovery (src_b64 for a quote-holding src, else the
                target-bound schema; ``_specialized_recovery``) that attempt
                had not used yet — e.g. a truncated first reply spent the only
                retry, and the retry echoed a quoted src wrongly.
                Returns ``{unit index: (answers, scores, request id) | None}``.
                """
                splittable = self.cfg.recovery_split and len(request.units) > 1
                retries = self.cfg.recovery_retries
                last: Optional[BaseException] = None
                # The one extra specialized attempt, once granted: its kind.
                extra: Optional[str] = None
                limit = retries

                def extra_due(exc: BaseException, current: _PlannedRequest) -> Optional[str]:
                    if retries < 1 or splittable or extra is not None:
                        return None
                    return self._specialized_recovery(exc, current)
                # The latest rejected *response* for these targets (the
                # parent's, for a split child). Kept apart from *last*: a
                # budget/schema error while preparing recovery decides the
                # split, but must not erase what the note says was wrong.
                rejection: Optional[BaseException] = after
                n = 0
                while n <= limit:
                    # The notes always describe the latest rejection only.
                    mismatches = self._src_mismatch_rows(rejection, request.expected)
                    blanks = self._blank_out_rows(rejection, request.expected)
                    # Once a quote-holding src was echoed wrongly, this request
                    # recovers with src_b64 (the schema cannot pin such a src).
                    use_src_b64 = (use_src_b64 or request.src_b64
                                   or self._needs_src_b64(rejection, request.expected))
                    if ((bind_targets and not request.bind_targets)
                            or mismatches != request.src_mismatches
                            or blanks != request.blank_outs
                            or use_src_b64 != request.src_b64):
                        try:
                            bound = self._prepare_request(
                                request.units, sentences, system, provider, budget,
                                bind_targets=bind_targets or request.bind_targets,
                                src_mismatches=mismatches, use_src_b64=use_src_b64,
                                blank_outs=blanks,
                            )
                            if not bound.fits:
                                raise TokenBudgetError(
                                    "llm: recovery request (target-bound schema / "
                                    "src-recovery / blank-out note) does not fit: "
                                    + self._describe_oversized(bound, budget))
                        except (TokenTargetSchemaLimitError, TokenBudgetError) as exc:
                            # Split only the existing units, with bound schemas
                            # on every child. Never silently drop the schema,
                            # truncate targets or turn a budget error into COPY.
                            if not splittable:
                                raise
                            last = exc
                            logger.warning("%s — split recovery by existing units", exc)
                            break
                        request = bound
                        unbound = 0 if request.src_b64 else sum(
                            not src_enum_allowed(src) for src in request.expected.values())
                        faults = rejection
                        logger.info("llm: recovery for %s uses %s%s after %s%s",
                                    request.where(),
                                    (TOKEN_B64_TARGET_SCHEMA_VERSION if request.src_b64
                                     else TOKEN_TARGET_SCHEMA_VERSION) if request.bind_targets
                                    else "the unchanged schema",
                                    f" + {TOKEN_SRC_B64_RECOVERY_VERSION if request.src_b64 else TOKEN_SRC_RECOVERY_VERSION}"
                                    f" ({len(mismatches)} src mismatch(es))"
                                    if mismatches or request.src_b64 else "",
                                    (", ".join(faults.target_binding_faults) or "a non-address fault")
                                    if isinstance(faults, TokenSlotProtocolError)
                                    else "an earlier src/address fault",
                                    f" ({unbound} src not enum-bound)" if unbound else "")
                        if request.blank_outs:
                            logger.info("llm: recovery for %s names %d blank out(s) (%s)",
                                        request.where(), len(request.blank_outs),
                                        TOKEN_BLANK_OUT_RECOVERY_VERSION)
                    final = n == limit
                    exhausted = ("split" if splittable else "raised" if strict
                                 else "fallback copies")

                    def consequence(exc: BaseException, *, final: bool = final,
                                    current: _PlannedRequest = request) -> str:
                        # Decided on the actual rejection, so the trace never
                        # says "raised" for an attempt that recovery follows.
                        if not final:
                            return "retry"
                        due = extra_due(exc, current)
                        return (f"specialized recovery ({due}), once beyond recovery_retries"
                                if due else exhausted)

                    attempt_id = rid if n == 0 or rid is None else f"{rid}.retry{n}"
                    why = recovery if n == 0 else {
                        "kind": "retry", "parent": rid, "attempt": n + 1,
                        "after": type(last).__name__,
                        **({"faults": list(last.target_binding_faults)}
                           if isinstance(last, TokenSlotProtocolError) else {}),
                        **({"beyond_recovery_retries": extra} if n > retries else {})}
                    if request.blank_outs:
                        # Why this attempt carries the blank-out note: the
                        # addresses it names (a split child: its own only).
                        why = {**(why or {}), "blank_outs": [
                            [r["sid"], r["id"]] for r in request.blank_outs]}
                    try:
                        by_unit, scores_by_unit = self._request_token_slots(
                            request, system, use_logprobs, strict,
                            trace=trace, request_id=attempt_id,
                            recovery=why, consequence=consequence,
                            needs_scores=needs_scores,
                        )
                        return {u.index: (by_unit[u.index], scores_by_unit[u.index],
                                          attempt_id)
                                for u in request.units}
                    except (IncompleteGenerationError, TokenSlotProtocolError) as exc:
                        last = rejection = exc
                        # A wrong src, or an address/coverage fault (sid/id
                        # not a target, duplicate, missing): the next attempt
                        # pins each target's identity. Other faults (JSON,
                        # blank/null out, truncation) keep the schema.
                        if (isinstance(exc, TokenSlotProtocolError)
                                and exc.target_binding_faults
                                and self.cfg.structured_output == "json_schema"):
                            bind_targets = True
                        outcome = consequence(exc)
                        if final and extra is None:
                            due = extra_due(exc, request)
                            if due is not None:
                                extra = due
                                limit += 1          # once; never reset
                        logger.warning(
                            "llm: response for %s rejected (%s) — %s",
                            request.where(), type(exc).__name__, outcome)
                    except RuntimeError:
                        # max_retries of transient failures: no response to
                        # recover from. Strict: the run fails.
                        if strict:
                            logger.error(
                                "LLM token-mode call failed for %d sentence(s)",
                                len(request.units))
                            raise
                        logger.error(
                            "LLM token-mode call failed; %d target(s) become "
                            "fallback copies", len(request.expected))
                        return {u.index: None for u in request.units}
                    n += 1
                if splittable:
                    results: dict[int, Optional[tuple]] = {}
                    for k, u in enumerate(request.units, 1):
                        single = self._prepare_request(
                            [u], sentences, system, provider, budget)
                        results.update(resolve(
                            single, None if rid is None else f"{rid}.split{k}",
                            {"kind": "split", "parent": rid, "part": k,
                             "of": len(request.units), "after": type(last).__name__},
                            bind_targets=bind_targets, after=rejection,
                            # A child keeps src_b64 only for quote-holding targets.
                            use_src_b64=request.src_b64 and any(
                                '"' in src for src in single.expected.values()),
                        ))
                    return results
                if strict:
                    raise last
                logger.warning("%s — %d target(s) become fallback copies",
                               last, len(request.expected))
                return {u.index: None for u in request.units}

            def run(request: _PlannedRequest, rid: Optional[str]) -> None:
                for index, result in resolve(request, rid, None).items():
                    if result is None:
                        answers[index] = None
                    else:
                        answers[index], scores[index], unit_request[index] = result

            if self.cfg.concurrency > 1 and len(requests) > 1:
                with ThreadPoolExecutor(max_workers=self.cfg.concurrency) as pool:
                    for future in as_completed(
                        [pool.submit(run, r, rid)
                         for r, rid in zip(requests, request_ids)]
                    ):
                        future.result()
            else:
                for request, rid in zip(requests, request_ids):
                    run(request, rid)

        predictions = []
        for u in units:
            guards: Optional[dict] = {} if trace is not None else None
            preds = self._build_token_preds(
                sentences[u.index], u.targets, answers[u.index], scores[u.index],
                observed=guards,
            )
            if self._scores_slots:
                self._count_slot_scores(preds, scores[u.index])
            if trace is not None:
                self._trace_prediction(
                    trace, u, sentences[u.index], answers[u.index], preds,
                    unit_request.get(u.index), u.index in oversized_units, guards,
                    scores[u.index],
                )
            predictions.append(preds)
        return predictions

    @staticmethod
    def _slot_sentences(
        sentences: list[list[Token]],
        slot_sources: Optional[Sequence[SlotSource]],
        *,
        enforce_passthrough: bool = True,
    ) -> list[_SlotSentence]:
        """
        Address every slot and pick the targets, before anything is sent.

        Protection is judged on the RAW slot from the slot source; without
        one — a direct ``predict()`` call — ``Token.text`` is all there is
        and is used as the RAW text (see :func:`_needs_generation`).

        Raises:
            BackendContractError: When *slot_sources* does not describe
                *sentences* one-to-one, or two slots share an address — either
                would let an answer land on the wrong slot.
        """
        if slot_sources is not None and len(slot_sources) != len(sentences):
            raise BackendContractError(
                f"llm: {len(slot_sources)} slot source(s) for "
                f"{len(sentences)} sentence(s); a router that calls the "
                f"backend on a subset must pass PredictOptions.for_sentences()."
            )
        units: list[_SlotSentence] = []
        addresses: set[SlotAddress] = set()
        for k, sent in enumerate(sentences):
            if slot_sources is None:
                sid = k
                slots = tuple(range(len(sent)))
                context = tuple(tok.text for tok in sent)
                caller_protected: tuple[bool, ...] = (False,) * len(sent)
            else:
                source = slot_sources[k]
                sid, slots, context = source.sentence_id, source.slots, source.raw
                caller_protected = source.protected or (False,) * len(sent)
                if (
                    len(slots) != len(sent) or len(context) != len(sent)
                    or len(caller_protected) != len(sent)
                ):
                    raise BackendContractError(
                        f"llm: slot source for sentence_id={sid} describes "
                        f"{len(slots)} slot(s) / {len(context)} text(s) / "
                        f"{len(source.protected)} protection flag(s) for "
                        f"{len(sent)} token(s)."
                    )
            for slot in slots:
                if (sid, slot) in addresses:
                    raise BackendContractError(
                        f"llm: slot address sid={sid} id={slot} occurs twice "
                        f"in one call; answers could not be told apart."
                    )
                addresses.add((sid, slot))
            reasons = tuple(
                _passthrough_reason(
                    tok.text, context[ti],
                    caller_protected=caller_protected[ti],
                    enforce_passthrough=enforce_passthrough,
                )
                for ti, tok in enumerate(sent)
            )
            targets = tuple(ti for ti, reason in enumerate(reasons) if reason is None)
            units.append(_SlotSentence(k, sid, slots, context, targets, reasons))
        return units

    # ------------------------------------------------------------------
    # Token-mode budget (SS7)
    # ------------------------------------------------------------------

    def _token_budget(self, provider) -> _TokenBudget:
        """
        The model limits to plan against: explicit config, else what the
        provider can vouch for (huggingface: the loaded model's metadata).

        Raises:
            TokenBudgetConfigError: A limit is known from neither source.
        """
        reported = (
            provider.model_limits() if hasattr(provider, "model_limits")
            else ModelLimits(None, None, "none")
        )
        sources: list[str] = []

        def pick(explicit: Optional[int], known: Optional[int], name: str):
            if explicit is not None and known is not None and known < explicit:
                logger.warning(
                    "llm: %s=%d is above what %s reports (%d); using %d",
                    name, explicit, reported.source, known, known,
                )
                sources.append(f"{name}: {reported.source}")
                return known
            if explicit is not None:
                sources.append(f"{name}: config")
                return explicit
            if known is not None:
                sources.append(f"{name}: {reported.source}")
            return known

        window = pick(
            self.cfg.context_window_tokens, reported.context_window,
            "context_window_tokens",
        )
        output = pick(
            self.cfg.max_output_tokens, reported.max_output_tokens,
            "max_output_tokens",
        )
        missing = self._missing_token_limits(window, output)
        if missing:
            raise self._token_budget_error(missing)
        return _TokenBudget(window, min(output, window), "; ".join(sources))

    @staticmethod
    def _missing_token_limits(window: Optional[int],
                              output: Optional[int]) -> list[str]:
        """The token-mode limits still unknown (shared by preflight and predict)."""
        return [
            name for name, value in (
                ("context_window_tokens", window), ("max_output_tokens", output),
            ) if value is None
        ]

    def _require_configured_token_limits(self) -> None:
        """
        Token mode with a provider that cannot report the model's limits
        (every one but ``huggingface``): both must be in the config. Checked
        from the config alone — no client is built and no credential read.
        """
        missing = self._unconfigured_token_limits()
        if missing:
            raise self._token_budget_error(missing)

    def _unconfigured_token_limits(self) -> list[str]:
        """The limits this config must give and does not (none for huggingface)."""
        if self.cfg.provider in _PROVIDERS_REPORTING_LIMITS:
            return []
        return self._missing_token_limits(
            self.cfg.context_window_tokens, self.cfg.max_output_tokens,
        )

    def _token_budget_error(self, missing: list[str]) -> TokenBudgetConfigError:
        return TokenBudgetConfigError(
            f"llm token mode needs the limits of model {self.cfg.model!r} "
            f"(provider {self.cfg.provider!r}) to budget its requests, but "
            f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} "
            f"not known. Set {' and '.join(missing)} in the LLM config "
            f"(backend_config, or the --backend-config YAML) from the model's "
            f"documentation or provider metadata; no limit is assumed."
        )

    def _count_prompt(self, provider, system: str, user: str) -> TokenCount:
        overhead = self.cfg.prompt_overhead_tokens
        if hasattr(provider, "count_prompt_tokens"):
            return provider.count_prompt_tokens(system, user, overhead=overhead)
        return TokenCount(
            utf8_token_bound(system) + utf8_token_bound(user) + overhead,
            False, f"utf8-bytes+{overhead}",
        )

    @staticmethod
    def _count_text(provider, text: str) -> int:
        if hasattr(provider, "count_text_tokens"):
            return provider.count_text_tokens(text).tokens
        return utf8_token_bound(text)

    def _estimate_output_tokens(self, provider, expected: Mapping,
                                use_src_b64: bool = False) -> int:
        """
        Heuristic size of the reply to *expected*: the identity reply
        (``out == src`` for every item, sid/id/src/JSON structure included),
        counted like the prompt, plus per target the length of its ``src``
        again and a few tokens — room for an expansion and for
        pretty-printing — and a fixed margin.

        It only decides how requests are grouped; the provider is asked for
        at least this much. A reply that turns out longer is stopped by the
        output limit and rejected by the completion gate, never accepted.
        """
        identity = json.dumps({"items": [
            ({"sid": sid, "id": slot, SRC_B64_FIELD: src_b64(src), "out": src} if use_src_b64
             else {"sid": sid, "id": slot, "src": src, "out": src})
            for (sid, slot), src in expected.items()
        ]}, ensure_ascii=False)
        tokens = self._count_text(provider, identity) + _OUTPUT_MARGIN
        for src in expected.values():
            tokens += self._count_text(provider, src) + _OUTPUT_ROOM_PER_TARGET
        return tokens

    def _prepare_request(
        self,
        units: Sequence[_SlotSentence],
        sentences: list[list[Token]],
        system: str,
        provider,
        budget: _TokenBudget,
        *,
        bind_targets: bool = False,
        src_mismatches: Sequence[dict] = (),
        use_src_b64: bool = False,
        blank_outs: Sequence[dict] = (),
    ) -> _PlannedRequest:
        """
        Render one request and measure it against *budget*.

        *src_mismatches* (a recovery attempt only) adds the src-recovery note
        to the system prompt; it is counted here, named in ``request_format``
        and, through the system text, part of the cache key.

        *use_src_b64* (Base64 recovery) gives every target a pipeline-computed
        ``src_b64`` next to its ``src``, sends the Base64 variant of the
        system prompt and its note, the Base64 protocol id and the
        (sid, id, src_b64)-bound schema, and expects src_b64 in the reply.

        *blank_outs* (a recovery attempt only) adds the blank-out note after
        any src note, naming the targets whose "out" the latest rejected reply
        left blank. Like the src note it is counted here, named in
        ``request_format`` and part of the cache key through the system text;
        the user message and the schema are unchanged by it.
        """
        if use_src_b64:
            recovery_note = _token_src_b64_recovery_note(list(src_mismatches))
            sent_system = _token_slot_b64_system_prompt(system) + recovery_note
        else:
            recovery_note = _token_src_recovery_note(list(src_mismatches)) if src_mismatches else ""
            sent_system = system + recovery_note
        blank_out_note = (_token_blank_out_recovery_note(
            list(blank_outs), allow_deletion=self.cfg.allow_deletion) if blank_outs else "")
        sent_system += blank_out_note
        expected: dict[SlotAddress, str] = {}
        payload: list[dict] = []
        for u in units:
            sent = sentences[u.index]
            targets = []
            for ti in u.targets:
                expected[(u.sid, u.slots[ti])] = sent[ti].text
                targets.append({"id": u.slots[ti], "src": sent[ti].text,
                                **({SRC_B64_FIELD: src_b64(sent[ti].text)} if use_src_b64 else {})})
            payload.append({
                "sid": u.sid,
                "context": [
                    [slot, u.context[ti]] for ti, slot in enumerate(u.slots)
                ],
                "targets": targets,
            })
        user_prompt = _format_token_slot_request(
            payload, protocol=TOKEN_B64_PROTOCOL if use_src_b64 else TOKEN_PROTOCOL)
        prompt = self._count_prompt(provider, sent_system, user_prompt)
        response_format, request_format = self._response_format(
            len(expected), bound_targets=expected if bind_targets else None,
            use_src_b64=use_src_b64)
        if use_src_b64:
            request_format += (
                f"; {TOKEN_SRC_B64_RECOVERY_VERSION} protocol={TOKEN_B64_PROTOCOL} sha256:"
                f"{hashlib.sha256(recovery_note.encode('utf-8')).hexdigest()[:16]}")
        elif recovery_note:
            request_format += (
                f"; {TOKEN_SRC_RECOVERY_VERSION} sha256:"
                f"{hashlib.sha256(recovery_note.encode('utf-8')).hexdigest()[:16]}")
        if blank_out_note:
            request_format += (
                f"; {TOKEN_BLANK_OUT_RECOVERY_VERSION} sha256:"
                f"{hashlib.sha256(blank_out_note.encode('utf-8')).hexdigest()[:16]}")
        if response_format is not None:
            # The schema travels with the request and is processed with the
            # prompt: bound its size the same way (UTF-8 bytes, not a count).
            schema_tokens = utf8_token_bound(
                json.dumps(response_format, ensure_ascii=False))
            prompt = TokenCount(
                prompt.tokens + schema_tokens, False,
                f"{prompt.method}+schema-utf8-bytes",
            )
        estimate = self._estimate_output_tokens(provider, expected, use_src_b64)
        cap = min(budget.max_output_tokens, budget.context_window - prompt.tokens)
        return _PlannedRequest(
            units=tuple(units),
            user_prompt=user_prompt,
            expected=expected,
            prompt=prompt,
            output_estimate=estimate,
            output_cap=cap,
            max_tokens=min(cap, max(self.cfg.max_tokens, estimate)),
            response_format=response_format,
            request_format=request_format,
            bind_targets=bind_targets,
            src_mismatches=tuple(src_mismatches),
            recovery_note=recovery_note,
            src_b64=use_src_b64,
            blank_outs=tuple(blank_outs),
            blank_out_note=blank_out_note,
            system_prompt=sent_system if sent_system != system else "",
        )

    @staticmethod
    def _src_mismatch_rows(exc: Optional[BaseException],
                           expected: Mapping[SlotAddress, str]) -> tuple:
        """
        The validator's src mismatches that belong to *expected*, as
        ``{"sid", "id", "expected_src", "received_src"}`` rows — from its
        structured fields, never from the message text. After a Base64
        recovery reply the rows name ``expected_src_b64``/``received_src_b64``.
        """
        if not isinstance(exc, TokenSlotProtocolError):
            return ()
        b64 = exc.src_field == SRC_B64_FIELD
        field = exc.src_field
        return tuple(
            {"sid": sid, "id": slot,
             f"expected_{field}": src_b64(expected[(sid, slot)]) if b64 else expected[(sid, slot)],
             f"received_{field}": exc.received_src.get((sid, slot))}
            for sid, slot in exc.src_mismatches if (sid, slot) in expected)

    @staticmethod
    def _blank_out_rows(exc: Optional[BaseException],
                        expected: Mapping[SlotAddress, str]) -> tuple:
        """
        The validator's blank outs that belong to *expected*, as
        ``{"sid", "id", "src", "received_out"}`` rows — from its structured
        fields (every blank, in reply order), never from the message text.
        Empty for any other rejection, and for the targets of another request.
        """
        if not isinstance(exc, TokenSlotProtocolError):
            return ()
        return tuple(
            {"sid": sid, "id": slot, "src": expected[(sid, slot)],
             "received_out": exc.received_out.get((sid, slot))}
            for sid, slot in exc.blank_outs if (sid, slot) in expected)

    def _specialized_recovery(self, exc: Optional[BaseException],
                              request: _PlannedRequest) -> Optional[str]:
        """
        The specialized recovery a rejection of *request* calls for and that
        *request* did not use: ``"src_b64"`` for a src mismatch on a
        quote-holding target (``_needs_src_b64``), else ``"target_bound"``
        for a src/address fault under ``structured_output: json_schema``;
        ``None`` for any other fault, or when *request* already used it.
        """
        if not isinstance(exc, TokenSlotProtocolError) or not exc.target_binding_faults:
            return None
        if self._needs_src_b64(exc, request.expected):
            return None if request.src_b64 else "src_b64"
        if self.cfg.structured_output == "json_schema" and not request.bind_targets:
            return "target_bound"
        return None

    @staticmethod
    def _needs_src_b64(exc: Optional[BaseException],
                       expected: Mapping[SlotAddress, str]) -> bool:
        """
        Whether the rejection *exc* calls for src_b64 recovery of *expected*:
        a src mismatch in a plain reply on a target whose src holds a double
        quote (the case the schema cannot pin), or a src_b64 mismatch in a
        src_b64 reply on one of these targets (stay in that format).
        """
        if not isinstance(exc, TokenSlotProtocolError):
            return False
        hits = [a for a in exc.src_mismatches if a in expected]
        if exc.src_field == SRC_B64_FIELD:
            return bool(hits)
        return any('"' in expected[a] for a in hits)

    def _response_format(
        self, n_targets: int, *,
        bound_targets: Optional[Mapping[SlotAddress, str]] = None,
        use_src_b64: bool = False,
    ) -> tuple[Optional[dict], str]:
        """
        The provider-side response format for a request with *n_targets*
        targets, and its identity (prompt version + format) for the cache
        key and logs. The schema is rebuilt per request, so regrouping and
        splitting always pin the count of the request actually sent.
        """
        if self.cfg.structured_output != "json_schema":
            return None, f"{TOKEN_PROMPT_VERSION}; response_format=none"
        response_format = token_slot_response_format(
            n_targets, allow_deletion=self.cfg.allow_deletion,
            exact_count=self.cfg.structured_output_exact_count,
            bound_targets=bound_targets,
            src_field=SRC_B64_FIELD if use_src_b64 else "src",
        )
        version = (TOKEN_B64_TARGET_SCHEMA_VERSION if use_src_b64 and bound_targets is not None
                   else f"{TOKEN_B64_TARGET_SCHEMA_VERSION}(unbound)" if use_src_b64
                   else TOKEN_TARGET_SCHEMA_VERSION if bound_targets is not None
                   else TOKEN_SCHEMA_VERSION)
        digest = hashlib.sha256(
            json.dumps(response_format, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        return response_format, (
            f"{TOKEN_PROMPT_VERSION}; response_format=json_schema "
            f"{version} sha256:{digest}"
        )

    def _plan_token_requests(
        self,
        active: list[_SlotSentence],
        sentences: list[list[Token]],
        system: str,
        provider,
        budget: _TokenBudget,
    ) -> tuple[list[_PlannedRequest], list[_PlannedRequest]]:
        """
        Group sentences into requests that fit, in order, before any is sent.

        A sentence (or ``split_sentences`` fragment) joins the current request
        while the request stays within ``batch_sentences`` and the budget;
        otherwise it starts the next one. Sentences are never cut, targets
        never dropped, and each keeps its own context, sid and slot ids.
        Whether a sentence fits alone is judged the same way wherever it would
        sit — alone, last in a batch, after splitting, in a concurrent run.

        Returns:
            ``(requests, oversized)``: requests to send, and one single-sentence
            plan for each sentence that does not fit even alone.
        """
        requests: list[_PlannedRequest] = []
        oversized: list[_PlannedRequest] = []
        current: Optional[_PlannedRequest] = None
        for u in active:
            alone = self._prepare_request([u], sentences, system, provider, budget)
            if not alone.fits:
                oversized.append(alone)
                continue
            if current is not None and len(current.units) < self.cfg.batch_sentences:
                merged = self._prepare_request(
                    [*current.units, u], sentences, system, provider, budget,
                )
                if merged.fits:
                    current = merged
                    continue
            if current is not None:
                requests.append(current)
            current = alone
        if current is not None:
            requests.append(current)
        return requests, oversized

    @staticmethod
    def _describe_oversized(plan: _PlannedRequest, budget: _TokenBudget) -> str:
        counted = (
            f"counted ({plan.prompt.method})" if plan.prompt.exact
            else f"upper bound ({plan.prompt.method})"
        )
        return (
            f"{plan.where()}: prompt {plan.prompt.tokens} tokens [{counted}] "
            f"leaves {plan.output_cap} for output, but the reply is estimated "
            f"at {plan.output_estimate}; context window "
            f"{budget.context_window}, output cap {budget.max_output_tokens} "
            f"[{budget.source}]"
        )

    def _request_token_slots(
        self,
        request: _PlannedRequest,
        system: str,
        use_logprobs: bool,
        strict: bool = True,
        trace=None,
        request_id: Optional[str] = None,
        recovery: Optional[dict] = None,
        consequence=None,                  # str, or callable(rejection) -> str
        needs_scores: bool = False,
    ) -> tuple[dict[int, dict[int, Optional[str]]], dict[int, dict[int, _Scored]]]:
        """
        One attempt at a planned request: get a response (from the cache or
        the provider), accept it only if the generation is confirmed complete
        and it answers exactly the targets, and only then cache it.

        A cache hit that fails the completion gate or the validator — an entry
        cached before responses were validated first — is removed from the
        cache and replaced by one fresh provider call, in this same attempt.

        Rejections always raise; :meth:`_predict_token_mode` decides whether
        to retry, split, fail or fall back. *consequence* is that decision for
        this attempt, recorded in the trace; *recovery* says why the attempt
        exists (``None`` for a first attempt).

        With *trace*, the request is recorded before it is sent, the response
        (or the absence of one) as soon as it arrives — before the completion
        gate and the parser can reject it — and then the parse outcome.

        With ``scoring: slot_logprobs`` the reply must also carry the
        log-probability of its tokens. Whether it does is read from
        ``response.token_logprobs`` and never from their mean, which can be
        missing for a replayed reply that has them all.

        Returns:
            ``({sentence index: {token index: answer}},
            {sentence index: {token index: _Scored}})``.

        Raises:
            ProviderUnavailableError: Transient failures outlasted max_retries.
            IncompleteGenerationError: Generation not confirmed complete
                (truncated, refused, unsupported, unknown).
            TokenSlotProtocolError: Not an exact answer to the targets.
            TokenAbstentionError, TokenSlotScoringError: An exact answer
                without the log-probabilities this run needs.
            Any non-transient provider error (authentication, bad request).
        """
        expected = request.expected

        def rejected(exc: BaseException) -> str:
            # *consequence* is a string, or (recovery) decided on the rejection.
            if callable(consequence):
                return consequence(exc)
            return consequence or ("raised" if strict else "fallback copies")
        # The system prompt actually sent (and cached, counted and traced):
        # a src-recovery attempt carries its note.
        system = request.system_prompt or system
        if trace is not None:
            self._trace_request(trace, request_id, request, system, use_logprobs,
                                recovery)
        # Part of the cache key: reading, storing and removing an entry must all
        # name the same one.
        detail = TOKEN_LOGPROBS_DETAIL if self._scores_slots else None
        call = dict(
            logprobs=use_logprobs,
            logprob_detail=detail,
            max_tokens=request.max_tokens,
            timeout=self.cfg.timeout_s * len(request.units),
            protocol=request.protocol,
            completion_gated=True,
            response_format=request.response_format,
            request_format=request.request_format,
            store=False,              # cached below, once validated
        )
        use_cache = True
        while True:
            call_log: Optional[list] = [] if trace is not None else None
            try:
                response = self._cached_complete(
                    system, request.user_prompt, call_log=call_log,
                    use_cache=use_cache, **call)
            except Exception as exc:
                self._count_response("no_response")
                if trace is not None:
                    # No response exists: say so, never synthesize one.
                    trace.emit("response", request_id=request_id, source="none",
                               text=None, error=describe_exception(exc),
                               attempts=call_log)
                    self._trace_parse(
                        trace, request_id, request, "no_response",
                        consequence=(rejected(exc) if isinstance(exc, RuntimeError)
                                     else "raised"), error=exc)
                raise

            self._count_response("cache" if response.source == "cache" else "provider")
            if trace is not None:
                self._trace_response(trace, request_id, request, system, response,
                                     call_log)
            observed: Optional[dict] = {} if trace is not None else None
            try:
                by_address = self._validate_token_response(request, response, observed)
                if self._scores_slots:
                    if response.token_logprobs is None:
                        raise TokenSlotScoringError(
                            f"llm: scoring='slot_logprobs' is configured, but the "
                            f"response for {request.where()} carried no "
                            f"log-probabilities. The endpoint may not support "
                            f"them for this model; use scoring: none to run "
                            f"without scores.")
                elif needs_scores and response.logprob is None:
                    # Abstention is on: a placeholder 0.5 must not stand in
                    # for the score this response did not carry.
                    raise TokenAbstentionError(
                        f"llm: abstain_below is set, but the response for "
                        f"{request.where()} carried no logprobs, or not for "
                        f"every token; its predictions cannot be scored.")
            except (IncompleteGenerationError, TokenSlotProtocolError,
                    TokenAbstentionError, TokenSlotScoringError) as exc:
                unscored = isinstance(exc, (TokenAbstentionError, TokenSlotScoringError))
                outcome = ("rejected_incomplete"
                           if isinstance(exc, IncompleteGenerationError)
                           else "rejected_unscored" if unscored
                           else "rejected_invalid")
                if response.source == "cache" and use_cache:
                    # Written before validation came first (older code), or
                    # stored by a run that did not need scores: it cannot
                    # serve this request. Drop it and ask the provider, once.
                    removed = self._cache_entry(
                        "delete", system, request, use_logprobs,
                        logprob_detail=detail)
                    logger.warning(
                        "llm: cached response for %s was rejected (%s); entry "
                        "%s — requesting a fresh response",
                        request.where(), type(exc).__name__,
                        "removed" if removed else "not found")
                    if trace is not None:
                        self._trace_parse(
                            trace, request_id, request, outcome,
                            consequence="cache entry discarded; fresh request",
                            error=exc, observed=observed,
                            cache={"discarded": removed})
                    use_cache = False
                    continue
                if trace is not None:
                    # A response without the scores this run needs is a
                    # configuration/provider problem, not a model answer to
                    # recover from: it is raised, never retried or split.
                    self._trace_parse(
                        trace, request_id, request, outcome,
                        consequence="raised" if unscored else rejected(exc),
                        error=exc, observed=observed)
                raise

            stored = False
            if response.source != "cache":
                stored = self._cache_entry("put", system, request, use_logprobs,
                                           response, logprob_detail=detail)
            if trace is not None:
                self._trace_parse(trace, request_id, request, "accepted",
                                  consequence="used", observed=observed,
                                  answers=by_address,
                                  cache={"stored": stored,
                                         "replayed": response.source == "cache"})

            def by_unit(values: Mapping) -> dict[int, dict]:
                return {u.index: {ti: values[(u.sid, u.slots[ti])] for ti in u.targets}
                        for u in request.units}
            return by_unit(by_address), by_unit(
                self._score_answers(request, response, by_address))

    def _validate_token_response(self, request: _PlannedRequest, response,
                                 observed: Optional[dict]):
        """Completion gate, then the slot validator; raises on either."""
        # Completion first: a cut-off reply can be valid JSON that answers
        # every target, and still not be the model's answer.
        if response.completion is not CompletionStatus.COMPLETE:
            detail = f"; {response.completion_detail}" if response.completion_detail else ""
            raise IncompleteGenerationError(
                f"llm: generation for {request.where()} was not confirmed "
                f"complete — {response.completion.value}, finish_reason="
                f"{response.finish_reason!r}{detail}. None of its "
                f"{len(request.expected)} target(s) are used (max_tokens="
                f"{request.max_tokens})."
            )
        return _parse_token_slot_response(
            response.text, request.expected,
            allow_deletion=self.cfg.allow_deletion, observed=observed,
            src_field=request.src_field,
        )

    def _cache_entry(self, action: str, system: str, request: _PlannedRequest,
                     use_logprobs: bool, response=None,
                     logprob_detail: Optional[str] = None) -> bool:
        """Store a validated token-mode response, or delete a rejected one."""
        cache = self._get_cache()
        key_args, key_kwargs = self._cache_key_args(
            system, request.user_prompt, request.max_tokens, use_logprobs,
            request.protocol, True, request.request_format, logprob_detail,
        )
        if action == "put":
            return bool(cache.put(*key_args, response, **key_kwargs))
        return bool(cache.delete(*key_args, **key_kwargs))

    # ------------------------------------------------------------------
    # Trace records (--llm-trace-dir). Observation only: each writes what
    # the caller already holds, at the point it holds it, and returns nothing.
    # ------------------------------------------------------------------

    def trace_support_error(self) -> Optional[str]:
        """Why this configuration cannot be traced, or ``None`` if it can."""
        if self.cfg.provider not in TRACEABLE_PROVIDERS:
            return (
                f"--llm-trace-dir supports providers {list(TRACEABLE_PROVIDERS)}; "
                f"provider {self.cfg.provider!r} does not report its SDK response, "
                f"so the raw response could not be recorded as received."
            )
        return None

    def _trace_request(self, trace, request_id, request: _PlannedRequest,
                       system: str, use_logprobs: bool,
                       recovery: Optional[dict] = None) -> None:
        trace.emit(
            "request", request_id=request_id, recovery=recovery,
            sentences=[{
                "sid": u.sid,
                "slot_range": [u.slots[0], u.slots[-1]] if u.slots else None,
                "targets": [{"id": u.slots[ti],
                             "src": request.expected[(u.sid, u.slots[ti])]}
                            for ti in u.targets],
            } for u in request.units],
            target_count=len(request.expected),
            provider=self.cfg.provider, model=self.cfg.model,
            versions={"prompt": TOKEN_PROMPT_VERSION, "protocol": request.protocol,
                      "schema": (TOKEN_B64_TARGET_SCHEMA_VERSION if request.src_b64
                                 else TOKEN_TARGET_SCHEMA_VERSION if request.bind_targets
                                 else TOKEN_SCHEMA_VERSION)
                      if request.response_format is not None else None,
                      "src_recovery": (TOKEN_SRC_RECOVERY_VERSION
                                       if request.recovery_note and not request.src_b64 else None),
                      "src_b64_recovery": (TOKEN_SRC_B64_RECOVERY_VERSION
                                           if request.src_b64 else None),
                      # Only on an attempt that carries the blank-out note:
                      # every other request is traced exactly as before.
                      **({"blank_out_recovery": TOKEN_BLANK_OUT_RECOVERY_VERSION}
                         if request.blank_outs else {}),
                      **({"slot_score": TOKEN_SLOT_SCORE_VERSION}
                         if self._scores_slots else {})},
            **({"src_recovery": {"version": TOKEN_SRC_B64_RECOVERY_VERSION if request.src_b64
                                 else TOKEN_SRC_RECOVERY_VERSION,
                                 "reply_field": request.src_field,
                                 "mismatches": list(request.src_mismatches)}}
               if request.recovery_note else {}),
            **({"blank_out_recovery": {"version": TOKEN_BLANK_OUT_RECOVERY_VERSION,
                                       "allow_deletion": self.cfg.allow_deletion,
                                       "targets": list(request.blank_outs)}}
               if request.blank_outs else {}),
            request_format=request.request_format,
            system=system, user=request.user_prompt,
            response_format=request.response_format,
            **({"src_not_enum_bound": [
                {"sid": sid, "id": slot}
                for (sid, slot), src in request.expected.items()
                if not src_enum_allowed(src) and not request.src_b64]}
               if request.bind_targets and request.response_format is not None else {}),
            planned={
                "max_tokens": request.max_tokens,
                "timeout": self.cfg.timeout_s * len(request.units),
                "logprobs_requested": use_logprobs,
                "output_estimate": request.output_estimate,
                "output_cap": request.output_cap,
                "prompt_tokens": request.prompt.tokens,
                "prompt_count": request.prompt.method,
            },
        )

    def _trace_response(self, trace, request_id, request: _PlannedRequest,
                        system: str, response, call_log) -> None:
        from mlnorm.llm_trace import sha256_text
        from_cache = response.source == "cache"
        event = {
            "request_id": request_id,
            "source": "cache" if from_cache else "provider",
            "attempts": call_log,
            # Exactly what the adapter handed to the pipeline.
            "text": response.text,
            "completion": response.completion.value,
            "finish_reason": response.finish_reason,
            "completion_detail": response.completion_detail,
            "provider_metadata": None,
        }
        prov = response.provenance
        if prov is not None:
            meta = {k: v for k, v in prov.items()
                    if k not in ("message_content", "sdk_request", "sdk_messages_sha256")}
            content = prov.get("message_content")
            meta["message_content"] = {
                "type": prov.get("message_content_type"),
                # The SDK's message.content, when it is not the text above.
                "same_as_text": content == response.text,
                **({"value": content}
                   if content is not None and content != response.text else {}),
            }
            sent = dict(prov.get("sdk_request") or {})
            fmt = sent.pop("response_format", None)
            sent["response_format"] = None if fmt is None else {
                "same_as_request": fmt == request.response_format,
                "sha256": sha256_text(json.dumps(fmt, sort_keys=True)),
            }
            meta["sdk_request"] = sent
            hashes = prov.get("sdk_messages_sha256") or {}
            meta["sdk_messages_match_request"] = {
                "system": hashes.get("system") == sha256_text(system),
                "user": hashes.get("user") == sha256_text(request.user_prompt),
            }
            event["provider_metadata"] = meta
        if from_cache:
            event["cached_metadata"] = {
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "not_stored": "response id, returned model and "
                              "system_fingerprint are not kept in the cache: "
                              "unknown for this response"
                if self._scores_slots else
                              "response id, returned model, system_fingerprint "
                              "and raw message content are not kept in the "
                              "cache: unknown for this response",
            }
        if self._scores_slots:
            event["token_logprobs"] = self._token_logprobs_record(
                response.token_logprobs, response.text)
        trace.emit("response", **event)

    @staticmethod
    def _token_logprobs_record(tokens: Optional[TokenLogprobs], text: str) -> Optional[dict]:
        """
        How the tokens of a reply match its text; ``None`` without tokens.

        ``byte_span`` of a slot counts the UTF-8 bytes of the message content,
        which is *text* unless it is given here. A token without text covers no
        byte, so its log-probability is in no score.
        """
        if tokens is None:
            return None
        known = tokens.problem is None
        return {
            "problem": tokens.problem,
            "tokens": len(tokens.lengths) if known else None,
            "tokens_without_text": tokens.lengths.count(0) if known else None,
            "content_same_as_text": tokens.content == text,
            **({} if tokens.content == text else {"content": tokens.content}),
        }

    def _trace_parse(self, trace, request_id, request: _PlannedRequest,
                     outcome: str, *, consequence: str, error=None,
                     observed=None, answers=None, cache=None) -> None:
        observed = observed or {}
        items = observed.get("items", {})
        changes = observed.get("changes", {})
        slots = []
        for address, src in request.expected.items():
            entry = {"sid": address[0], "id": address[1], "src": src,
                     **({"expected_src_b64": src_b64(src)} if request.src_b64 else {}),
                     "raw_items": items.get(address, []),
                     "parsed_state": "none", "parsed": None}
            if answers is not None:
                value = answers[address]
                entry.update(parsed=value,
                             parsed_state="deletion" if value is None else "answer")
                change = changes.get(address)
                entry["parser_change"] = ({"changed": True, **change}
                                          if change else {"changed": False})
            slots.append(entry)
        trace.emit(
            "parse", request_id=request_id, outcome=outcome,
            consequence=consequence, cache=cache,
            error=None if error is None else describe_exception(error),
            **({"blank_outs": [{"sid": a[0], "id": a[1]} for a in error.blank_outs]}
               if isinstance(error, TokenSlotProtocolError) and error.blank_outs else {}),
            json_readable=observed.get("json_readable"),
            slots=slots,
            extra_items=[{"sid": a[0], "id": a[1], "items": v}
                         for a, v in items.items() if a not in request.expected],
        )

    def _trace_prediction(self, trace, unit: _SlotSentence, sent_tokens,
                          answers, preds, request_id, oversized: bool,
                          guards, scores: Mapping[int, _Scored]) -> None:
        if not unit.targets:
            no_request = "no generation target in this sentence"
        elif oversized:
            no_request = "does not fit the model's limits (lenient: fallback)"
        else:
            no_request = None
        slots = []
        for ti, (tok, pred) in enumerate(zip(sent_tokens, preds)):
            target = ti in unit.targets
            if not target:
                state = "not a target"
            elif answers is None:
                state = "no valid answer (fallback)"
            else:
                state = "deletion" if answers[ti] is None else "answer"
            top = pred.candidates[0]
            slots.append({
                "id": unit.slots[ti], "backend_text": tok.text,
                "role": "target" if target else "passthrough",
                "passthrough_reason": (unit.passthrough[ti]
                                       if unit.passthrough else None),
                "answer_state": state,
                "answer": answers[ti] if target and answers is not None else None,
                "candidate": top.text, "source": top.source,
                "token_guard": (guards or {}).get(ti),
                # Before abstention. "score" is the candidate's; "answer_score"
                # is that of "answer", also when the token guard rejected it.
                **({"score": top.score, "score_kind": top.score_kind,
                    "answer_score": (self._slot_score_record(scores[ti].slot)
                                     if ti in scores else None)}
                   if self._scores_slots else {}),
            })
        trace.emit(
            "prediction", sid=unit.sid, request_id=request_id,
            slot_range=[unit.slots[0], unit.slots[-1]] if unit.slots else None,
            no_request_reason=no_request, slots=slots,
        )

    @staticmethod
    def _slot_score_record(slot: SlotScore) -> dict:
        """All that the score of an answer was made of, so it can be made again."""
        return {
            "score": slot.score, "reason": slot.reason,
            "logprob_sum": slot.logprob_sum, "content_tokens": slot.content_tokens,
            "covering_tokens": slot.covering_tokens, "logprobs": list(slot.logprobs),
            "first_token": slot.first_token,
            "byte_span": None if slot.span is None else list(slot.span),
        }

    def _build_token_preds(
        self,
        sent_tokens: list[Token],
        targets: Sequence[int],
        answers: Optional[Mapping[int, Optional[str]]],
        scores: Mapping[int, _Scored],
        observed: Optional[dict] = None,
    ) -> list[TokenPrediction]:
        """
        Build one TokenPrediction per slot, keeping the slot states apart.

        *scores* holds the score of every answer and its kind. An answer
        equal to the input keeps the fixed score 1.0, except with ``scoring:
        slot_logprobs``: there it is an answer like any other, and its score is
        also the ``copy_score``. Where no answer of the model is used, the
        number is fixed and its kind is ``convention``.

        *observed* (trace only) receives, per token index, the token guard's
        decision when it rejects an answer.

        * Not a target: the pipeline copies it — source ``"passthrough"``.
        * A string answer: ``"llm"``, or ``"copy"`` when it equals the input.
        * An explicit deletion (``None``): ``""`` with source
          ``DELETION_SOURCE``. Never turned into a copy here.
        * No valid answer (*answers* is ``None``; non-strict runs only): a
          copy with source ``"fallback"``.

        Uses ``token_max_edit_ratio`` (default: None / disabled) instead
        of the string-mode ``max_edit_ratio`` guard, since per-token edit
        ratios are naturally high for abbreviation expansion. A deletion is
        governed by ``allow_deletion``, not by the edit ratio (which is 1.0
        for every deletion).
        """
        guard_ratio = self.cfg.token_max_edit_ratio
        target_set = set(targets)
        preds: list[TokenPrediction] = []
        for i, tok in enumerate(sent_tokens):
            if i not in target_set:
                preds.append(TokenPrediction(
                    i, [Candidate(tok.text, 1.0, "passthrough", SCORE_CONVENTION)],
                    "llm", copy_score=1.0,
                ))
                continue
            if answers is None:
                preds.append(TokenPrediction(
                    i, [Candidate(tok.text, 0.0, "fallback", SCORE_CONVENTION)], "llm",
                ))
                continue

            out = answers[i]
            score, kind, _ = scores[i]
            if out is None:
                preds.append(TokenPrediction(
                    i, [Candidate("", score, DELETION_SOURCE, kind)], "llm",
                ))
                continue

            copy_score: Optional[float] = None
            if out == tok.text:
                if not self._scores_slots:
                    score, kind = 1.0, SCORE_CONVENTION
                cand = Candidate(tok.text, score, "copy", kind)
                if kind != SCORE_UNAVAILABLE:
                    copy_score = score
            else:
                # Guard: per-token edit ratio (disabled by default)
                if guard_ratio is not None:
                    ratio = _edit_ratio(tok.text, out)
                    if ratio > guard_ratio:
                        logger.info(
                            "Token guard REJECT (edit_ratio=%.2f): %r -> %r",
                            ratio, tok.text, out,
                        )
                        if observed is not None:
                            observed[i] = {
                                "rejected_answer": out, "edit_ratio": ratio,
                                "token_max_edit_ratio": guard_ratio,
                            }
                        cand = Candidate(tok.text, 1.0, "copy", SCORE_CONVENTION)
                        preds.append(TokenPrediction(
                            i, [cand], "llm", copy_score=1.0,
                        ))
                        continue
                # The model proposed a change and does not score the
                # identity option, so copy_score stays unknown (None).
                cand = Candidate(out, score, "llm", kind)
            preds.append(TokenPrediction(i, [cand], "llm", copy_score=copy_score))
        return preds

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def unload(self, lang: str) -> None:
        """Release resources."""
        if self._cache is not None:
            self._cache.close()
            self._cache = None
