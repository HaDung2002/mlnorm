"""
LLM provider adapters (§8 of LLM_BACKEND_SPEC.md).

Provider-agnostic abstraction so the LLM backend is not tied to one API.
Heavy SDK imports (openai, anthropic) are lazy — the module is importable
without optional dependencies installed.
"""

from __future__ import annotations

import enum
import functools
import hashlib
import ipaddress
import logging
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Sequence

from mlnorm.backend import BackendContractError
from mlnorm.backends.llm.slot_scores import TokenLogprobs
from mlnorm.resource_registry import (
    check_remote_api_allowed,
    get_current_manifest,
    requires_local_only,
)

logger = logging.getLogger(__name__)


class CompletionStatus(str, enum.Enum):
    """
    Why a generation ended, as far as the provider's response can show it.

    Only ``COMPLETE`` is evidence that the model finished its answer. Every
    other status — including ``UNKNOWN``, the default — means the text may be
    cut short or may not be an answer at all, however well-formed it looks.
    """
    COMPLETE = "complete"        # natural end of the answer
    TRUNCATED = "truncated"      # a generation limit was reached
    REFUSED = "refused"          # refusal or content filtering
    UNSUPPORTED = "unsupported"  # tool call, paused turn, no text, ...
    UNKNOWN = "unknown"          # no (or unrecognized) evidence either way

    @classmethod
    def parse(cls, value: object) -> "CompletionStatus":
        """Read a stored status; anything unrecognized is UNKNOWN."""
        try:
            return cls(value)
        except ValueError:
            return cls.UNKNOWN


class IncompleteGenerationError(BackendContractError):
    """A response whose generation was not confirmed complete."""


@dataclass
class LlmResponse:
    """Response from an LLM provider.

    ``completion`` defaults to UNKNOWN: a response that does not say how its
    generation ended is not assumed to have finished. ``finish_reason`` keeps
    the provider's own reason verbatim (for Hugging Face, the evidence read off
    the generated token ids) and ``completion_detail`` whatever else explains
    the status — refusal text, unexpected content types, EOS evidence.
    """
    text: str
    logprob: Optional[float] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    completion: CompletionStatus = CompletionStatus.UNKNOWN
    finish_reason: Optional[str] = None
    completion_detail: Optional[str] = None
    #: What the adapter received from its SDK, for ``--llm-trace-dir``: the
    #: exact message content before the adapter touched it, response id,
    #: model, fingerprint, usage, and the arguments it handed to the SDK.
    #: ``None`` when the adapter does not report it (or for a cache hit).
    #: Never read by the pipeline.
    provenance: Optional[dict] = None
    #: ``"provider"`` for a fresh response, ``"cache"`` for a cache hit.
    source: str = "provider"
    #: The log-probability of each token with its place in the text, which
    #: ``logprob`` (their mean, ``None`` if a token has no value) cannot be
    #: taken apart into. ``None`` when the response carried none, or the adapter
    #: does not report them (``LlmProvider.supports_token_logprobs``).
    token_logprobs: Optional[TokenLogprobs] = None


@dataclass(frozen=True)
class TokenCount:
    """A token count, or an upper bound on it when ``exact`` is False."""
    tokens: int
    exact: bool
    method: str


@dataclass(frozen=True)
class ModelLimits:
    """Limits a provider can vouch for; ``None`` where it cannot."""
    context_window: Optional[int]
    max_output_tokens: Optional[int]
    source: str


def utf8_token_bound(text: str) -> int:
    """
    Upper bound on the tokens *text* encodes to: its UTF-8 byte length.

    Holds for byte-level BPE tokenizers (GPT-2/cl100k/o200k-style, Llama 3,
    Qwen) and SentencePiece with byte fallback, where every token covers at
    least one byte (special tokens and SentencePiece's leading dummy prefix
    aside — the per-request overhead allowance covers those). For closed
    tokenizers (OpenAI, Anthropic) it is an assumption, not a measurement.
    Typical text needs far fewer tokens than bytes, so the bound is loose.
    """
    return len(text.encode("utf-8"))


def _clip(text: Optional[str], limit: int = 200) -> Optional[str]:
    if text is None:
        return None
    text = str(text)
    return text if len(text) <= limit else text[:limit] + "..."



# ---------------------------------------------------------------------------
# Provider failure classification (L09)
# ---------------------------------------------------------------------------

#: HTTP statuses worth another attempt: request timeout, conflict (lock
#: timeout), rate limit, and server-side errors (>= 500).
_TRANSIENT_STATUS = frozenset({408, 409, 429})


def is_transient_provider_error(exc: BaseException) -> bool:
    """
    Whether a failed provider call may succeed if simply tried again.

    Transient: a connection or timeout error (built-in, or the OpenAI /
    Anthropic SDK's ``APIConnectionError`` / ``APITimeoutError``) and an HTTP
    status of 408, 409, 429 or >= 500. Everything else is not — an
    authentication, permission, not-found or invalid-request status, a local
    configuration error (e.g. the offline network policy), a file-system
    ``OSError`` other than a connection/timeout error, and any error raised by
    mlnorm itself (validation, trace writing). The response of a *completed*
    call is judged elsewhere (completion gate, validator), never here.
    """
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    for sdk in ("openai", "anthropic"):
        module = sys.modules.get(sdk)
        if module is None:
            continue
        connection = getattr(module, "APIConnectionError", None)
        if connection is not None and isinstance(exc, connection):
            return True               # includes APITimeoutError
        status_error = getattr(module, "APIStatusError", None)
        if status_error is not None and isinstance(exc, status_error):
            return _transient_status(getattr(exc, "status_code", None))
    return False


def _transient_status(status) -> bool:
    return isinstance(status, int) and (status in _TRANSIENT_STATUS or status >= 500)


def retry_after_seconds(exc: BaseException) -> Optional[float]:
    """
    The wait the server asked for, from ``Retry-After-Ms`` or ``Retry-After``
    (seconds or an HTTP date) on the error's HTTP response; ``None`` when the
    error carries no such header.
    """
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    try:
        value = headers.get("retry-after-ms")
        if value is not None:
            return max(float(value) / 1000.0, 0.0)
        value = headers.get("retry-after")
    except Exception:                                        # noqa: BLE001
        return None
    if value is None:
        return None
    try:
        return max(float(value), 0.0)
    except (TypeError, ValueError):
        pass
    try:
        from email.utils import parsedate_to_datetime
        from datetime import datetime, timezone
        when = parsedate_to_datetime(value)
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return max((when - datetime.now(timezone.utc)).total_seconds(), 0.0)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None


class LlmProvider(ABC):
    """Abstract base for LLM provider adapters."""
    supports_logprobs: bool = False
    #: ``complete(..., logprobs=True)`` also fills ``LlmResponse.token_logprobs``
    #: when the server returns log-probabilities. Separate from
    #: ``supports_logprobs``: an adapter that reports only their mean keeps
    #: working as before.
    supports_token_logprobs: bool = False
    supports_seed: bool = False
    #: Accepts ``complete(..., response_format=...)`` with an OpenAI-style
    #: ``{"type": "json_schema", ...}`` (Structured Outputs). Providers that
    #: do not must not be sent one.
    supports_json_schema: bool = False

    def count_text_tokens(self, text: str) -> TokenCount:
        """Tokens in *text*; by default the UTF-8 byte upper bound."""
        return TokenCount(utf8_token_bound(text), False, "utf8-bytes")

    def count_prompt_tokens(
        self, system: str, user: str, *, overhead: int,
    ) -> TokenCount:
        """
        Tokens the request's prompt occupies in the context window.

        By default an upper bound: the UTF-8 bytes of both messages plus
        *overhead* tokens for the chat formatting around them, which a remote
        provider applies out of sight. Providers that tokenize locally count
        exactly instead.
        """
        tokens = utf8_token_bound(system) + utf8_token_bound(user) + overhead
        return TokenCount(tokens, False, f"utf8-bytes+{overhead}")

    def model_limits(self) -> ModelLimits:
        """Limits known from the provider itself; none by default."""
        return ModelLimits(None, None, "none")

    @abstractmethod
    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.0,
        seed: Optional[int] = None,
        max_tokens: int = 256,
        logprobs: bool = False,
        timeout: Optional[float] = None,
    ) -> LlmResponse:
        ...


def _endpoint_host(endpoint: Optional[str]) -> Optional[str]:
    """The hostname of *endpoint* as the HTTP client will connect to it, or None."""
    if not isinstance(endpoint, str):
        return None
    try:
        from urllib.parse import urlsplit
        return urlsplit(endpoint).hostname or None
    except ValueError:
        return None


def _host_ip(host: str):
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return None
    mapped = getattr(ip, "ipv4_mapped", None)          # ::ffff:127.0.0.1
    return mapped if mapped is not None else ip


def is_loopback_endpoint(endpoint: Optional[str]) -> bool:
    """
    True if *endpoint* reaches this machine: its parsed hostname is exactly
    ``localhost`` or a loopback IP (``127.0.0.0/8``, ``::1``, also written as
    IPv4-mapped IPv6). Only the host counts — not a name that merely contains
    "localhost", nor the word in the path or query. ``0.0.0.0`` and ``::``
    name no host to connect to and are not loopback; a server bound to all
    interfaces is reached at ``127.0.0.1``.
    """
    host = _endpoint_host(endpoint)
    if host is None:
        return False
    if host == "localhost":
        return True
    ip = _host_ip(host)
    return ip is not None and ip.is_loopback


def _is_unspecified_endpoint(endpoint: Optional[str]) -> bool:
    host = _endpoint_host(endpoint)
    ip = _host_ip(host) if host else None
    return ip is not None and ip.is_unspecified


def check_endpoint_network(endpoint: Optional[str], provider_name: str) -> None:
    """
    Apply the network policy to a request for *endpoint*: a loopback host is
    always allowed; any other host only where the policy allows remote APIs.
    The error does not quote the endpoint.
    """
    if is_loopback_endpoint(endpoint):
        return
    try:
        check_remote_api_allowed(provider_name)
    except RuntimeError as exc:
        if _is_unspecified_endpoint(endpoint):
            raise RuntimeError(
                f"{exc} The endpoint's host is 0.0.0.0 or ::, which is not a "
                f"loopback address: to reach a server on this machine that "
                f"listens on all interfaces, use http://127.0.0.1:<port>/..."
            ) from None
        raise


def _loopback_http_client(openai_module):
    """
    The HTTP client for a loopback endpoint: requests stay on this machine.

    The network policy allows a loopback endpoint because nothing leaves the
    machine, so the client must not undo that. It takes no proxy from the
    environment (HTTP_PROXY, HTTPS_PROXY, ALL_PROXY would otherwise carry the
    request, text included, to the proxy's host), and it does not follow
    redirects (a local server could otherwise forward it anywhere): a 3xx
    reply fails the call. ``trust_env=False`` also leaves out .netrc and the
    SSL_CERT_* variables. Otherwise the SDK's own defaults (timeout, limits).
    """
    factory = getattr(openai_module, "DefaultHttpxClient", None)
    if factory is None:                       # openai SDKs before DefaultHttpxClient
        import httpx
        factory = httpx.Client
    return factory(trust_env=False, follow_redirects=False)


class OpenAIProvider(LlmProvider):
    """
    Provider for OpenAI API and OpenAI-compatible endpoints (vLLM, Ollama, TGI).

    Also used as the ``local`` provider with a custom ``endpoint``.
    """
    supports_logprobs = True
    supports_token_logprobs = True
    supports_seed = True
    supports_json_schema = True

    def __init__(
        self,
        model: str,
        endpoint: Optional[str] = None,
        timeout: float = 60.0,
        api_key: Optional[str] = None,
    ):
        from mlnorm.backends.llm.config import OPENAI_DEFAULT_ENDPOINT

        self.model = model
        # No endpoint means the OpenAI API, named explicitly so that the SDK
        # never falls back to OPENAI_BASE_URL (see make_provider for "local").
        self.endpoint = OPENAI_DEFAULT_ENDPOINT if endpoint is None else endpoint
        self.timeout = timeout
        self.api_key = api_key
        self._client = None
        # Narrow compatibility policy for the Luna smoke comparison. Keep
        # legacy OpenAI/local models on their existing request contract.
        # Luna runs at explicit medium reasoning, where sampling/logprobs
        # parameters are not supported; seed is omitted as well.
        self._luna_medium = model == "gpt-6-luna"
        if self._luna_medium:
            self.supports_logprobs = False
            self.supports_token_logprobs = False
            self.supports_seed = False

    def _get_client(self):
        if self._client is None:
            try:
                import openai
            except ImportError:
                raise ImportError(
                    "The 'openai' package is required for the OpenAI/local provider. "
                    "Install it with: pip install mlnorm-kit[llm]"
                )
            # Always explicit: the address the cache and checkpoint record is
            # the one requests go to, whatever OPENAI_BASE_URL says.
            kwargs = {"base_url": self.endpoint}
            if self.api_key:
                kwargs["api_key"] = self.api_key
            if is_loopback_endpoint(self.endpoint):
                kwargs["http_client"] = _loopback_http_client(openai)
            # max_retries=0: the backend's retry loop is the only one, so every
            # attempt is one SDK call it can count, classify and log (the
            # SDK's own retries would multiply attempts out of sight).
            self._client = openai.OpenAI(
                timeout=self.timeout, max_retries=0, **kwargs)
        return self._client

    def _is_local_endpoint(self) -> bool:
        """True if the endpoint's host is this machine (:func:`is_loopback_endpoint`)."""
        return is_loopback_endpoint(self.endpoint)

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.0,
        seed: Optional[int] = None,
        max_tokens: int = 256,
        logprobs: bool = False,
        timeout: Optional[float] = None,
        response_format: Optional[dict] = None,
    ) -> LlmResponse:
        # Block remote API calls in offline/explicit mode, judged on the
        # endpoint's parsed host; a loopback host is always allowed.
        check_endpoint_network(self.endpoint, "OpenAI-compatible")
        client = self._get_client()
        kwargs = {"model": self.model}
        if self._luna_medium:
            kwargs.update(reasoning_effort="medium", max_completion_tokens=max_tokens)
        else:
            kwargs.update(temperature=temperature, max_tokens=max_tokens)
        if seed is not None and self.supports_seed:
            kwargs["seed"] = seed
        if logprobs and self.supports_logprobs:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = 1
        if timeout is not None:
            kwargs["timeout"] = timeout
        if response_format is not None:
            # Passed through as given; a schema the API rejects fails the
            # call rather than being dropped.
            kwargs["response_format"] = response_format

        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **kwargs,
        )

        choices = getattr(response, "choices", None) or []
        provenance = _openai_provenance(
            client, response, choices,
            # Use the very same parameter set as the SDK call; messages
            # are recorded separately by their hashes below.
            kwargs,
            {"system": system, "user": user},
        )
        if not choices:
            return LlmResponse(
                text="", completion=CompletionStatus.UNKNOWN,
                completion_detail="response has no choices",
                provenance=provenance,
            )
        choice = choices[0]
        status, reason, detail, text = _openai_completion(choice)

        lp = token_logprobs = None
        if logprobs and self.supports_logprobs and choice.logprobs and choice.logprobs.content:
            tokens = choice.logprobs.content
            values = [t.logprob for t in tokens]
            # A server can leave the value of a token out (null). The reply then
            # has no mean: one of the other tokens, or with 0 for the missing
            # one, would be a number the model did not give.
            if all(isinstance(value, (int, float)) for value in values):
                lp = sum(values) / len(values)
            token_logprobs = _openai_token_logprobs(choice, tokens)

        return LlmResponse(
            text=text,
            logprob=lp,
            prompt_tokens=response.usage.prompt_tokens if response.usage else 0,
            completion_tokens=response.usage.completion_tokens if response.usage else 0,
            completion=status,
            finish_reason=reason,
            completion_detail=detail,
            provenance=provenance,
            token_logprobs=token_logprobs,
        )


def _openai_token_logprobs(choice, tokens) -> Optional[TokenLogprobs]:
    """
    The log-probabilities in *tokens* (``choice.logprobs.content``) with the
    text each one stands for, checked against the exact message content.

    ``None`` without text content. The SDK does not validate a server's
    response, so any field can be missing or of another type; that is recorded
    in the result and never raised, since the answer itself may be fine.
    """
    content = getattr(getattr(choice, "message", None), "content", None)
    if not isinstance(content, str):
        return None
    return TokenLogprobs.from_tokens(
        content, ((_openai_token_bytes(t), getattr(t, "logprob", None)) for t in tokens))


def _openai_token_bytes(token) -> Optional[bytes]:
    """
    The UTF-8 bytes of one logprobs entry.

    ``bytes`` first: a token can hold part of a character, which the string
    ``token`` cannot show. It is optional in the API ("null if there is no
    bytes representation"), and then the string stands for itself; whether the
    tokens really spell the content is checked on the whole reply.
    """
    values = getattr(token, "bytes", None)
    if values is not None:
        try:
            return bytes(values) if isinstance(values, (list, tuple)) else None
        except (TypeError, ValueError):              # not integers from 0 to 255
            return None
    text = getattr(token, "token", None)
    try:
        return text.encode("utf-8") if isinstance(text, str) else None
    except UnicodeEncodeError:
        return None


def _str_or_none(value) -> Optional[str]:
    return value if isinstance(value, str) else None


def _openai_usage(usage) -> Optional[dict]:
    """Token counts as the API reported them (allowlisted, integers only)."""
    if usage is None:
        return None
    out: dict = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = getattr(usage, key, None)
        out[key] = value if isinstance(value, int) else None
    for key in ("prompt_tokens_details", "completion_tokens_details"):
        details = getattr(usage, key, None)
        dump = getattr(details, "model_dump", None)
        if callable(dump):
            out[key] = {k: v for k, v in dump().items() if isinstance(v, int)}
    return out


@functools.lru_cache(maxsize=None)
def _package_version(name: str) -> Optional[str]:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:                                        # noqa: BLE001
        return None


def _openai_provenance(
    client, response, choices, sdk_request: dict, messages: dict,
) -> dict:
    """
    What the SDK handed back, before the adapter derives anything from it.

    ``message_content`` is the exact ``choices[0].message.content`` — the
    adapter strips it into ``LlmResponse.text``. Only allowlisted metadata:
    no headers, no client configuration beyond its retry count (the SDK's own
    retries happen inside one ``create()`` call and are not observed here).
    """
    retries = getattr(client, "max_retries", None)
    provenance = {
        "adapter": "OpenAIProvider",
        "sdk": "openai",
        "sdk_version": _package_version("openai"),
        "sdk_client_max_retries": retries if isinstance(retries, int) else None,
        "sdk_request": sdk_request,
        # The messages are the exact strings the caller passed; hashed here so
        # a trace can show they are the ones its request record holds.
        "sdk_messages_sha256": {
            role: hashlib.sha256(text.encode("utf-8")).hexdigest()
            for role, text in messages.items()
        },
        "response_id": _str_or_none(getattr(response, "id", None)),
        "response_model": _str_or_none(getattr(response, "model", None)),
        "system_fingerprint": _str_or_none(getattr(response, "system_fingerprint", None)),
        "choices": len(choices),
        "usage": _openai_usage(getattr(response, "usage", None)),
    }
    if choices:
        choice = choices[0]
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None)
        finish = getattr(choice, "finish_reason", None)
        provenance.update(
            finish_reason=finish if finish is None or isinstance(finish, str) else str(finish),
            message_content=content if isinstance(content, str) else None,
            message_content_type=type(content).__name__,
            refusal=_str_or_none(getattr(message, "refusal", None)),
        )
    return provenance


def _openai_completion(choice) -> tuple[CompletionStatus, Optional[str], Optional[str], str]:
    """
    Map one chat-completions choice to ``(status, raw reason, detail, text)``.

    ``finish_reason`` in the OpenAI SDK (3.x) is one of ``stop``, ``length``,
    ``tool_calls``, ``content_filter`` and ``function_call``. The SDK builds
    responses without validating them, so an OpenAI-compatible server (vLLM,
    TGI, Ollama) can hand over other strings or ``None``; those are UNKNOWN,
    never "probably stop". A refusal arrives in ``message.refusal`` whatever
    the finish reason says. ``stop`` counts as complete only with text
    content: ``content=None`` is not an answer.
    """
    message = getattr(choice, "message", None)
    finish = getattr(choice, "finish_reason", None)
    reason = finish if finish is None or isinstance(finish, str) else str(finish)
    content = getattr(message, "content", None)
    text = content.strip() if isinstance(content, str) else ""
    refusal = getattr(message, "refusal", None)

    if refusal:
        return CompletionStatus.REFUSED, reason, f"refusal: {_clip(refusal)}", text
    if reason == "content_filter":
        return CompletionStatus.REFUSED, reason, "output withheld by content filter", text
    if (
        getattr(message, "tool_calls", None)
        or getattr(message, "function_call", None)
        or reason in ("tool_calls", "function_call")
    ):
        return CompletionStatus.UNSUPPORTED, reason, "tool/function call instead of text", text
    if reason == "length":
        return CompletionStatus.TRUNCATED, reason, "stopped at the max_tokens limit", text
    if reason == "stop":
        if not isinstance(content, str):
            return CompletionStatus.UNSUPPORTED, reason, "no text content", text
        return CompletionStatus.COMPLETE, reason, None, text
    if reason is None:
        return CompletionStatus.UNKNOWN, None, "response has no finish_reason", text
    return CompletionStatus.UNKNOWN, reason, f"unrecognized finish_reason {reason!r}", text


class AnthropicProvider(LlmProvider):
    """Provider for the Anthropic Messages API (Claude family)."""
    supports_logprobs = False
    supports_seed = False

    def __init__(self, model: str, timeout: float = 60.0, api_key: Optional[str] = None):
        self.model = model
        self.timeout = timeout
        self.api_key = api_key
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError:
                raise ImportError(
                    "The 'anthropic' package is required for the Anthropic provider. "
                    "Install it with: pip install anthropic"
                )
            kwargs = {}
            if self.api_key:
                kwargs["api_key"] = self.api_key
            # See OpenAIProvider._get_client: one retry layer, the backend's.
            self._client = anthropic.Anthropic(
                timeout=self.timeout, max_retries=0, **kwargs)
        return self._client

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.0,
        seed: Optional[int] = None,
        max_tokens: int = 256,
        logprobs: bool = False,
        timeout: Optional[float] = None,
    ) -> LlmResponse:
        check_remote_api_allowed("Anthropic")
        client = self._get_client()
        kwargs = {}
        if timeout is not None:
            kwargs["timeout"] = timeout
        response = client.messages.create(
            model=self.model,
            system=system,
            messages=[{"role": "user", "content": user}],
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        status, reason, detail, text = _anthropic_completion(response)
        return LlmResponse(
            text=text,
            prompt_tokens=getattr(response.usage, "input_tokens", 0),
            completion_tokens=getattr(response.usage, "output_tokens", 0),
            completion=status,
            finish_reason=reason,
            completion_detail=detail,
        )


#: Content blocks that carry no part of the answer and may accompany it:
#: models that think by default return these alongside the text.
_ANTHROPIC_NON_OUTPUT_BLOCKS = frozenset({"thinking", "redacted_thinking"})


def _anthropic_completion(response) -> tuple[CompletionStatus, Optional[str], Optional[str], str]:
    """
    Map a Messages API response to ``(status, raw reason, detail, text)``.

    ``content`` is a list of typed blocks, not one text: the answer is every
    ``text`` block in order. ``thinking``/``redacted_thinking`` blocks are not
    output and are skipped; any other block type (``tool_use``, server-tool
    blocks, ...) makes the response something other than a normalization.
    Documented ``stop_reason`` values: ``end_turn`` (complete), ``max_tokens``
    (truncated), ``refusal`` (with ``stop_details``), and ``tool_use``,
    ``pause_turn`` and ``stop_sequence`` — no stop sequences are sent, and a
    paused turn is unfinished — which are unsupported here. Anything else,
    including a missing reason, is UNKNOWN.
    """
    reason = getattr(response, "stop_reason", None)
    if reason is not None and not isinstance(reason, str):
        reason = str(reason)
    texts: list[str] = []
    other_blocks: list[str] = []
    for block in getattr(response, "content", None) or []:
        kind = getattr(block, "type", None)
        if kind == "text":
            texts.append(getattr(block, "text", "") or "")
        elif kind not in _ANTHROPIC_NON_OUTPUT_BLOCKS:
            other_blocks.append(str(kind))
    text = "".join(texts).strip()

    if reason == "refusal":
        details = getattr(response, "stop_details", None)
        category = getattr(details, "category", None)
        explanation = getattr(details, "explanation", None)
        return (
            CompletionStatus.REFUSED, reason,
            f"refusal (category={category!r}): {_clip(explanation)}", text,
        )
    if reason == "max_tokens":
        return CompletionStatus.TRUNCATED, reason, "stopped at the max_tokens limit", text
    if other_blocks:
        return (
            CompletionStatus.UNSUPPORTED, reason,
            f"non-text content blocks {other_blocks}", text,
        )
    if reason == "end_turn":
        if not texts:
            return CompletionStatus.UNSUPPORTED, reason, "no text block", text
        return CompletionStatus.COMPLETE, reason, None, text
    if reason in ("tool_use", "pause_turn", "stop_sequence"):
        return CompletionStatus.UNSUPPORTED, reason, f"stop_reason {reason!r} is not a finished answer", text
    if reason is None:
        return CompletionStatus.UNKNOWN, None, "response has no stop_reason", text
    return CompletionStatus.UNKNOWN, reason, f"unrecognized stop_reason {reason!r}", text


class HuggingFaceProvider(LlmProvider):
    """
    Provider that loads models directly from HuggingFace Hub via transformers.

    No server required — the model runs in-process on GPU/CPU.
    Supports logprobs via generate() with output_scores.
    """
    supports_logprobs = True
    supports_seed = True

    def __init__(
        self,
        model: str,
        device: Optional[str] = None,
        torch_dtype: Optional[str] = None,
        timeout: float = 60.0,
    ):
        self.model_name = model
        self.device = device
        self.torch_dtype = torch_dtype
        self.timeout = timeout
        self._model = None
        self._tokenizer = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            raise ImportError(
                "The 'transformers' and 'torch' packages are required for the "
                "HuggingFace provider. Install them with: "
                "pip install transformers torch"
            )

        # Resolve dtype
        import torch as _torch
        dtype_map = {
            "float16": _torch.float16,
            "bfloat16": _torch.bfloat16,
            "float32": _torch.float32,
            "auto": "auto",
        }
        dtype = dtype_map.get(self.torch_dtype, "auto") if self.torch_dtype else "auto"

        # Resolve device
        if self.device is None:
            device = "cuda" if _torch.cuda.is_available() else "cpu"
        else:
            device = self.device

        local_only = requires_local_only()
        logger.info("Loading HuggingFace model %s on %s (dtype=%s)", self.model_name, device, dtype)
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            local_files_only=local_only,
        )

        # Try device_map (requires accelerate) for smart placement;
        # fall back to .to(device) if accelerate is not installed.
        _use_device_map = False
        if device != "cpu":
            try:
                import accelerate  # noqa: F401
                _use_device_map = True
            except ImportError:
                logger.info(
                    "accelerate not installed — loading model with .to('%s') "
                    "instead of device_map. Install accelerate for multi-GPU "
                    "support: pip install accelerate", device,
                )

        hf_kwargs = {
            "torch_dtype": dtype,
            "local_files_only": local_only,
        }
        if _use_device_map:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map=device,
                **hf_kwargs,
            )
        else:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                **hf_kwargs,
            )
            self._model = self._model.to(device)
        self._model.eval()

        # Record in run manifest
        manifest = get_current_manifest()
        manifest.record_resource(
            resource_id=f"llm.hf.{self.model_name}",
            repo_id=self.model_name,
            revision="unknown",
        )

    def _prompt_inputs(self, system: str, user: str, **tokenizer_kwargs):
        """Encode the chat prompt exactly as ``complete()`` sends it."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        if hasattr(self._tokenizer, "apply_chat_template"):
            prompt_text = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            # Fallback for tokenizers without chat template
            prompt_text = f"{system}\n\nUser: {user}\nAssistant:"

        return self._tokenizer(prompt_text, **tokenizer_kwargs)

    def count_text_tokens(self, text: str) -> TokenCount:
        self._ensure_loaded()
        ids = self._tokenizer(text, add_special_tokens=False)["input_ids"]
        return TokenCount(len(ids), True, "hf-tokenizer")

    def count_prompt_tokens(
        self, system: str, user: str, *, overhead: int,
    ) -> TokenCount:
        # The template, special tokens and all: the very ids generate() gets,
        # so no overhead allowance is needed.
        self._ensure_loaded()
        ids = self._prompt_inputs(system, user)["input_ids"]
        return TokenCount(len(ids), True, "hf-chat-template")

    def model_limits(self) -> ModelLimits:
        """
        Context window from the loaded model's own metadata.

        ``max_position_embeddings`` (of the text config, for multimodal
        models) and the tokenizer's ``model_max_length`` are used when set;
        the latter is ignored when it is transformers' "unbounded" sentinel
        (``int(1e30)``) or otherwise implausibly large. When both are known the
        smaller wins. Generation has no separate output cap here — only the
        context window bounds ``max_new_tokens``.
        """
        self._ensure_loaded()
        found: list[tuple[int, str]] = []
        config = getattr(self._model, "config", None)
        text_config = config
        get_text_config = getattr(config, "get_text_config", None)
        if callable(get_text_config):
            text_config = get_text_config()
        positions = getattr(text_config, "max_position_embeddings", None)
        if _plausible_limit(positions):
            found.append((positions, "model config max_position_embeddings"))
        tokenizer_max = getattr(self._tokenizer, "model_max_length", None)
        if _plausible_limit(tokenizer_max):
            found.append((tokenizer_max, "tokenizer model_max_length"))
        if not found:
            return ModelLimits(None, None, "no usable limit in model/tokenizer metadata")
        limit, source = min(found)
        return ModelLimits(limit, limit, f"{self.model_name}: {source}")

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.0,
        seed: Optional[int] = None,
        max_tokens: int = 256,
        logprobs: bool = False,
        timeout: Optional[float] = None,
    ) -> LlmResponse:
        self._ensure_loaded()
        import torch

        inputs = self._prompt_inputs(system, user, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self._model.device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self._model.device)
        prompt_len = input_ids.shape[1]

        # Set seed for reproducibility
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        # Generation kwargs
        do_sample = temperature > 0
        gen_kwargs = {
            "input_ids": input_ids,
            "max_new_tokens": max_tokens,
            "do_sample": do_sample,
            "return_dict_in_generate": True,
            "output_scores": logprobs,
        }
        if attention_mask is not None:
            gen_kwargs["attention_mask"] = attention_mask
        if do_sample:
            gen_kwargs["temperature"] = temperature
        else:
            # Override model-config defaults that conflict with greedy
            # decoding (suppresses warnings from models like Qwen that
            # ship with temperature/top_p/top_k in their generation config).
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None

        with torch.no_grad():
            output = self._model.generate(**gen_kwargs)

        # Decode only the generated tokens — but judge how generation ended
        # from the ids first: decoding drops the EOS token that says so.
        generated_ids = output.sequences[0][prompt_len:]
        status, reason, detail = _hf_completion(
            [int(t) for t in generated_ids],
            getattr(self._model, "generation_config", None),
            max_tokens,
        )
        text = self._tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        # Compute mean logprob if requested
        lp = None
        if logprobs and hasattr(output, "scores") and output.scores:
            log_probs_list = []
            for step_idx, step_scores in enumerate(output.scores):
                step_log_probs = torch.nn.functional.log_softmax(step_scores[0], dim=-1)
                token_id = generated_ids[step_idx]
                log_probs_list.append(step_log_probs[token_id].item())
            if log_probs_list:
                lp = sum(log_probs_list) / len(log_probs_list)

        return LlmResponse(
            text=text,
            logprob=lp,
            prompt_tokens=prompt_len,
            completion_tokens=len(generated_ids),
            completion=status,
            finish_reason=reason,
            completion_detail=detail,
        )


#: transformers marks "no known limit" with int(1e30); nothing near a
#: billion tokens is a real context window.
_IMPLAUSIBLE_LIMIT = 10 ** 9


def _plausible_limit(value: object) -> bool:
    return (
        isinstance(value, int) and not isinstance(value, bool)
        and 0 < value < _IMPLAUSIBLE_LIMIT
    )


def _token_ids(value: object) -> list[int]:
    """A generation-config token id field (None, int or list) as a list."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    if hasattr(value, "tolist"):
        listed = value.tolist()
        return [int(v) for v in (listed if isinstance(listed, list) else [listed])]
    return [int(value)]


def _hf_completion(
    generated: Sequence[int], generation_config, max_new_tokens: int,
) -> tuple[CompletionStatus, str, str]:
    """
    Decide how a single-sequence ``generate()`` ended, from its token ids.

    transformers stops a sequence when its last token is one of the
    generation config's ``eos_token_id`` (an int or a list), or when
    ``max_new_tokens`` is used up; other stopping criteria (``stop_strings``,
    custom criteria) can end it without an EOS. So:

    * first EOS found, and only padding/EOS after it -> COMPLETE;
    * no EOS and the limit reached -> TRUNCATED;
    * no EOS and the limit not reached -> UNKNOWN (something else stopped it);
    * an EOS on the very last allowed step while ``forced_eos_token_id`` is
      configured -> UNKNOWN: ``ForcedEOSTokenLogitsProcessor`` puts exactly
      that token there when the limit is hit, so it says nothing about the
      model finishing;
    * tokens other than pad/EOS after the first EOS -> UNKNOWN.

    ``pad_token_id`` may equal an EOS id; trailing tokens are accepted when
    they are either.
    """
    eos = set(_token_ids(getattr(generation_config, "eos_token_id", None)))
    pad = set(_token_ids(getattr(generation_config, "pad_token_id", None)))
    forced = set(_token_ids(getattr(generation_config, "forced_eos_token_id", None)))
    n = len(generated)
    evidence = (
        f"{n} of max_new_tokens={max_new_tokens} generated; "
        f"eos={sorted(eos)} pad={sorted(pad)} forced_eos={sorted(forced)}"
    )
    first_eos = next((i for i, t in enumerate(generated) if t in eos), None)
    if first_eos is None:
        if n >= max_new_tokens:
            return CompletionStatus.TRUNCATED, "length", evidence
        reason = "no_eos" if eos else "no_eos_configured"
        return CompletionStatus.UNKNOWN, reason, evidence
    token = generated[first_eos]
    if any(t not in eos and t not in pad for t in generated[first_eos + 1:]):
        return CompletionStatus.UNKNOWN, f"eos:{token}", "tokens follow the EOS; " + evidence
    if forced and token in forced and first_eos == max_new_tokens - 1:
        return (
            CompletionStatus.UNKNOWN, f"eos_at_limit:{token}",
            "EOS on the last allowed step with forced_eos_token_id set; " + evidence,
        )
    return CompletionStatus.COMPLETE, f"eos:{token}", evidence


def make_provider(
    provider: str,
    model: str,
    endpoint: Optional[str] = None,
    timeout: float = 60.0,
    device: Optional[str] = None,
    torch_dtype: Optional[str] = None,
    api_key: Optional[str] = None,
) -> LlmProvider:
    """
    Factory for LLM provider adapters.

    Args:
        provider: "openai", "anthropic", "local", or "huggingface".
        model: Model identifier (e.g. "gpt-4o", "Qwen/Qwen2.5-72B-Instruct").
        endpoint: API base URL (required for "local", optional for others).
        timeout: Request timeout in seconds.
        device: Torch device for "huggingface" provider (e.g. "cuda", "cpu").
        torch_dtype: Torch dtype for "huggingface" provider (e.g. "bfloat16", "float16", "auto").
        api_key: API key for the provider (falls back to environment variable if not set).
    """
    if provider in ("openai", "local"):
        from mlnorm.backends.llm.config import resolve_endpoint

        # The same resolution as LlmConfig: openai without one -> the OpenAI
        # API; local without one is refused before any client exists.
        return OpenAIProvider(
            model=model, endpoint=resolve_endpoint(provider, endpoint),
            timeout=timeout, api_key=api_key,
        )
    if provider == "anthropic":
        return AnthropicProvider(model=model, timeout=timeout, api_key=api_key)
    if provider == "huggingface":
        return HuggingFaceProvider(
            model=model, device=device, torch_dtype=torch_dtype, timeout=timeout,
        )
    raise ValueError(
        f"Unknown LLM provider: {provider!r}. "
        f"Use 'openai', 'anthropic', 'local', or 'huggingface'."
    )
