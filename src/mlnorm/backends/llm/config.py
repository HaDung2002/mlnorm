"""
LLM backend configuration (SS14 of LLM_BACKEND_SPEC.md).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional
from urllib.parse import parse_qsl, urlsplit

logger = logging.getLogger(__name__)


# Valid enum values for config fields
_VALID_MODES = frozenset({"string", "token"})
_VALID_PROVIDERS = frozenset({"openai", "anthropic", "local", "huggingface"})
_VALID_SCORING = frozenset({"logprobs", "none", "slot_logprobs"})
# Providers whose adapter can report each token of a reply with its text and
# log-probability, which a score per slot is made from.
_SLOT_SCORING_PROVIDERS = frozenset({"openai", "local"})
_VALID_ON_REJECT = frozenset({"copy", "mfr", "ufal"})
_VALID_CACHE = frozenset({"sqlite", "none"})
_VALID_TORCH_DTYPE = frozenset({"bfloat16", "float16", "float32", "auto", None})
_VALID_STRUCTURED_OUTPUT = frozenset({"none", "json_schema"})
# Both providers use the OpenAI-compatible adapter. Enable json_schema for
# local endpoints only when the server supports it and the caller opts in.
_JSON_SCHEMA_PROVIDERS = frozenset({"openai", "local"})

# Config fields that are defined but NOT YET IMPLEMENTED.
# Setting any of these to a non-default value raises NotImplementedError
# to prevent silent misconfiguration.
_UNIMPLEMENTED_FIELDS: dict[str, object] = {
    "shots": 0,
    "prompt_pack": None,
    "hints": "none",
    "detector_model": None,
    "self_consistency_k": 1,
    "bridge": "monotonic",
    "external_aligner": None,
    "sem_floor": None,
}


#: Where provider "openai" sends requests when the configuration gives no
#: endpoint (or null). Written out, so the client, the cache key and a
#: checkpoint all name the same address — and OPENAI_BASE_URL in the
#: environment cannot send the run elsewhere unrecorded.
OPENAI_DEFAULT_ENDPOINT = "https://api.openai.com/v1"

#: What an omitted endpoint was recorded as before it was resolved per
#: provider. The "anthropic" and "huggingface" providers ignore the endpoint;
#: they keep this value so that the cache keys and checkpoint identities of
#: existing configurations stay the same. It is never a request target.
_HISTORICAL_DEFAULT_ENDPOINT = "http://localhost:8000/v1"

#: Providers that send requests to the configured endpoint.
_ENDPOINT_PROVIDERS = frozenset({"openai", "local"})


class _Unset:
    """The default of a field the configuration did not set (told apart from null)."""

    def __repr__(self) -> str:
        return "<unset>"

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


_UNSET = _Unset()


@dataclass(frozen=True)
class LlmConfig:
    """
    Configuration for the LLM backend (SS14 of LLM_BACKEND_SPEC.md).

    The default mode is ``token``: the model answers each slot of a fixed
    token list, and a run that cannot be answered in full fails (strict)
    instead of being filled with copies. ``string`` (whole-sentence rewrite)
    must be chosen explicitly.

    ``provider`` and ``model`` are required: a configuration that does not
    name both is refused here, so no implicit model is ever sent a request.
    (They keep their place in the field order, after ``mode``, so that the
    recorded form of a configuration — ``asdict()``, checkpoint identities —
    is unchanged.)
    """
    # mode
    mode: str = "token"                     # token (default) | string
    # provider / model — required (see __post_init__)
    provider: Optional[str] = None          # openai | anthropic | local | huggingface
    model: Optional[str] = None
    # Resolved in __post_init__ (see resolve_endpoint): openai without one ->
    # OPENAI_DEFAULT_ENDPOINT; local must give one; anthropic/huggingface
    # ignore it.
    endpoint: Optional[str] = _UNSET  # type: ignore[assignment]
    api_key: Optional[str] = None           # direct API key (or use api_key_file)
    api_key_file: Optional[str] = None      # path to file containing the API key
    # huggingface provider options
    device: Optional[str] = None            # torch device for huggingface provider (auto-detected if None)
    torch_dtype: Optional[str] = None       # "bfloat16" | "float16" | "float32" | "auto" (default: auto)
    # prompting (NOT YET IMPLEMENTED — see _UNIMPLEMENTED_FIELDS)
    shots: int = 0                      # disabled until few-shot prompting is implemented
    prompt_pack: Optional[str] = None
    hints: str = "none"
    detector_model: Optional[str] = None
    # generation
    temperature: float = 0.0
    seed: Optional[int] = 0
    max_tokens: int = 256
    # scoring: "logprobs" (default): one score per reply, from its mean
    # log-probability, for every slot the reply changed. "slot_logprobs" (token
    # mode, providers openai and local): one per slot, from the tokens of its
    # own answer; see mlnorm.backends.llm.slot_scores. "none": no scores.
    scoring: str = "logprobs"               # logprobs | slot_logprobs | none
    self_consistency_k: int = 1             # NOT YET IMPLEMENTED
    # alignment bridge (NOT YET IMPLEMENTED — see _UNIMPLEMENTED_FIELDS)
    bridge: str = "monotonic"
    external_aligner: Optional[str] = None
    # guards (SS10)
    # String mode: reject a rewrite that drops a protected token. Token mode:
    # identifiers, emoji and numeric forms (judged on the RAW slot, see
    # mlnorm.protection) are never generation targets — copied verbatim. Off,
    # they become targets; empty/punctuation/symbol-only slots stay copied
    # either way, and protect_tokens=True still protects identifiers.
    enforce_passthrough: bool = True
    sem_floor: Optional[float] = None       # NOT YET IMPLEMENTED (None = disabled)
    max_edit_ratio: Optional[float] = 0.6
    token_max_edit_ratio: Optional[float] = None  # per-token guard for token mode (None = disabled)
    # Token mode only: may the model delete a slot? Off by default, and a
    # response that asks for a deletion (JSON null) is then rejected. When on,
    # a deleted slot's final output is "" — punctuation included.
    allow_deletion: bool = False
    # Token-mode request budget (see LLM_BACKEND_SPEC.md §7). The model's
    # limits: prompt + output must fit context_window_tokens, and output is
    # capped by max_output_tokens. No defaults — token mode refuses to run
    # without them unless the provider reports them (huggingface reads the
    # loaded model's config). Where both are known, the smaller wins.
    context_window_tokens: Optional[int] = None
    max_output_tokens: Optional[int] = None
    # Tokens allowed for chat formatting (role markers, template preamble)
    # when the prompt can only be bounded, not counted: remote providers.
    prompt_overhead_tokens: int = 64
    # Token mode only: constrain the reply with provider-side Structured
    # Outputs. "none" (default): prompt + validator, as before. "json_schema":
    # OpenAI response_format {type: json_schema, strict: true} describing the
    # {"items": [...]} envelope, pinned to the request's target count.
    # Supported by "openai" and opt-in for "local" servers that accept it.
    # A rejected schema fails the request. String mode never sends it, and
    # the token-slot validator runs on every token-mode reply.
    structured_output: str = "none"
    # With json_schema: pin the item count (minItems = maxItems = targets).
    # Set false only deliberately, e.g. if the API rejects the count keywords;
    # coverage is still enforced by the validator.
    structured_output_exact_count: bool = True
    max_len_ratio: Optional[float] = 2.0       # string mode only
    # Abstention threshold. String mode: a guard on the sentence score.
    # Token mode: the fallback for the Normalizer's abstain_below (a CLI
    # --abstain-below / public-API value takes precedence), and only with real
    # model scores — see LlmBackend.resolve_token_abstention().
    abstain_below: Optional[float] = None
    on_reject: str = "mfr"                  # copy | mfr | ufal (string mode only)
    # robustness / cost
    batch_sentences: int = 16
    # Transport retry budget: the maximum number of provider calls for one
    # request when the failure is transient (connection, timeout, HTTP 408/
    # 409/429/5xx), first call included. Retry-After is honoured up to
    # _MAX_RETRY_AFTER_S. The SDK clients mlnorm builds do not retry on their
    # own, so this is the only retry layer. Never used for authentication,
    # configuration, validation, trace or file errors.
    max_retries: int = 4
    # Token mode only — recovery from a response that arrived but was
    # rejected (not confirmed complete, or not an exact answer to the targets):
    # resend up to recovery_retries more times (src mismatches bind target
    # identities in the recovery schema when json_schema is enabled), then, if it
    # held several sentences/fragments and recovery_split is on, send each one
    # alone (each with the same recovery_retries). A lone sentence that still
    # fails is a failed run (strict) or fallback copies (lenient). A rejected
    # response is never cached and never partly used.
    recovery_retries: int = 1
    recovery_split: bool = True
    timeout_s: float = 60.0
    cache: str = "sqlite"
    cache_path: str = ".mlnorm_llm_cache.sqlite"
    # concurrency — max parallel API calls for independent batches.
    # 1 = sequential (default, safe for all providers).
    # >1 = bounded thread pool (requires API provider, not recommended
    # for huggingface local GPU). SQLite cache uses WAL mode when >1.
    concurrency: int = 1

    def __post_init__(self) -> None:
        missing = [name for name in ("provider", "model")
                   if not isinstance(getattr(self, name), str)
                   or not getattr(self, name).strip()]
        if missing:
            raise ValueError(
                f"LLM configuration needs {' and '.join(missing)} (e.g. "
                f"provider: openai and model: <model id>), in backend_config "
                f"or the --backend-config YAML; missing or empty: "
                f"{', '.join(missing)}."
            )
        # Checked here, so every way of building a configuration (API, CLI
        # YAML, a cascade stage, a direct LlmConfig) refuses it before any
        # client exists. Credentials first: no later message may quote it.
        check_endpoint(self.endpoint if isinstance(self.endpoint, str) else None)
        object.__setattr__(self, "endpoint",
                           resolve_endpoint(self.provider, self.endpoint))


# Query parameters that carry credentials, matched on the parameter name
# (lowercased, letters and digits only): anything containing one of the parts,
# or exactly one of the names (SAS signatures, Azure Functions keys). Matching
# is by name: a secret in the path, or a bare value with no name, cannot be told
# from a route and is not detected.
_CREDENTIAL_PARAM_PARTS = ("key", "token", "secret", "passw", "pwd", "auth",
                           "credential", "signature")
_CREDENTIAL_PARAM_NAMES = frozenset({"sig", "code", "pass"})


def _authorities(endpoint: str) -> list[str]:
    """
    The host part of *endpoint* as different readers may take it.

    ``urlsplit`` reads ``https://u:p@host`` and ``//u:p@host``; read again with
    ``//`` in front, it also finds the host of a scheme-less ``u:p@host/v1``
    (which it would otherwise take as scheme ``u``). The manual reading drops a
    leading scheme and any run of ``/`` or ``\\`` and stops at the first
    ``/``, ``\\``, ``?`` or ``#``: it also covers strings ``urlsplit`` rejects
    and lenient forms such as ``https:/u:p@host``. Credentials found by any
    reading count.
    """
    out = []
    for text in (endpoint, "//" + endpoint):
        try:
            out.append(urlsplit(text).netloc)
        except ValueError:
            pass
    rest = re.sub(r"^[A-Za-z][A-Za-z0-9+.\-]*:", "", endpoint, count=1)
    rest = rest.lstrip("/\\")
    out.append(re.split(r"[/\\?#]", rest, maxsplit=1)[0])
    return out


def endpoint_credential_problem(endpoint: Optional[str]) -> Optional[str]:
    """
    Why *endpoint* carries credentials, or None if it does not.

    Two forms are recognized: user info before the host
    (``https://user:secret@host/v1``, also without a scheme) and a query
    parameter named like a credential (``?api_key=…``, ``?sig=…``). The
    answer never quotes the URL, its parameters or their values.
    """
    if not endpoint or not isinstance(endpoint, str):
        return None
    if any("@" in authority for authority in _authorities(endpoint)):
        return "user info before the host, as in user:password@host"
    query = endpoint.split("?", 1)[1].split("#", 1)[0] if "?" in endpoint else ""
    for name, _ in parse_qsl(query, keep_blank_values=True):
        norm = re.sub(r"[^a-z0-9]", "", name.lower())
        if norm in _CREDENTIAL_PARAM_NAMES or any(p in norm for p in _CREDENTIAL_PARAM_PARTS):
            return ("a query parameter named like a key, token, secret, signature "
                    "or password")
    return None


def check_endpoint(endpoint: Optional[str]) -> None:
    """
    Refuse an endpoint that carries credentials.

    A URL is written to HTTP client logs and recorded with a run's settings
    (cache keys, checkpoint bindings, traces), so a key inside it would leak
    there. The error names the problem and the fix, not the URL.

    Raises:
        ValueError: *endpoint* carries credentials.
    """
    problem = endpoint_credential_problem(endpoint)
    if problem is not None:
        raise ValueError(
            f"The LLM endpoint contains credentials ({problem}). A URL is "
            f"written to HTTP logs and recorded with the run's settings, so it "
            f"must not hold a key. Remove the credentials from 'endpoint' (in "
            f"backend_config or the --backend-config YAML) and supply the key "
            f"with 'api_key_file' or the provider's environment variable (e.g. "
            f"OPENAI_API_KEY). The endpoint is not repeated here because it "
            f"holds the credential."
        )


def endpoint_shape_problem(endpoint: str) -> Optional[str]:
    """
    Why *endpoint* is not a usable http(s) URL with a host, or None.

    The answer describes the problem without quoting the URL.
    """
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in endpoint):
        return "it contains spaces or control characters"
    try:
        parts = urlsplit(endpoint)
        parts.port                                    # raises on a bad port
    except ValueError:
        return "it is not a valid URL (check the host and the port)"
    if parts.scheme.lower() not in ("http", "https"):
        return "it must start with http:// or https://"
    if not parts.hostname:
        return "it has no host"
    return None


def resolve_endpoint(provider: Optional[str], endpoint) -> Optional[str]:
    """
    The endpoint a configuration with *provider* and *endpoint* uses.

    * ``openai``: omitted or null -> :data:`OPENAI_DEFAULT_ENDPOINT`, whatever
      OPENAI_BASE_URL says; an explicit URL is kept.
    * ``local``: an explicit URL is required (``http://127.0.0.1:8000/v1``
      for a server on this machine); omitted, null or blank is refused.
    * ``anthropic``, ``huggingface`` (and an unknown provider, refused later):
      the endpoint is ignored by the provider and kept as given; omitted is
      recorded as before (:data:`_HISTORICAL_DEFAULT_ENDPOINT`).

    An explicit URL for ``openai`` or ``local`` must be http(s) with a host.
    Credentials are checked separately (:func:`check_endpoint`), first.

    Raises:
        ValueError: ``local`` without an endpoint, or an unusable URL. The
            message does not quote the URL.
    """
    if provider not in _ENDPOINT_PROVIDERS:
        return _HISTORICAL_DEFAULT_ENDPOINT if endpoint is _UNSET else endpoint
    if endpoint is _UNSET or endpoint is None:
        if provider == "openai":
            return OPENAI_DEFAULT_ENDPOINT
        raise ValueError(
            "provider 'local' needs an explicit endpoint: the URL of the "
            "OpenAI-compatible server, e.g. endpoint: http://127.0.0.1:8000/v1 "
            "for one on this machine. There is no default, so a run never "
            "sends text to a server it was not told about. Use provider "
            "'openai' (no endpoint) for the OpenAI API."
        )
    if not isinstance(endpoint, str) or not endpoint.strip():
        if provider == "local":
            raise ValueError(
                "provider 'local' needs an explicit endpoint, and the one "
                "given is empty: set it to the server's URL, e.g. "
                "http://127.0.0.1:8000/v1."
            )
        raise ValueError(
            "The 'openai' endpoint is empty. Leave it out (or set it to null) "
            f"to use the OpenAI API ({OPENAI_DEFAULT_ENDPOINT}), or give the "
            "server's URL."
        )
    problem = endpoint_shape_problem(endpoint)
    if problem is not None:
        raise ValueError(
            f"The '{provider}' endpoint is not usable: {problem}. Give the "
            f"server's base URL, e.g. http://127.0.0.1:8000/v1. The endpoint "
            f"is not repeated here."
        )
    return endpoint


def validate_config(cfg: LlmConfig) -> None:
    """
    Validate LlmConfig values at construction time.

    Raises ValueError for invalid enum/range values and
    NotImplementedError for unimplemented features set to
    non-default values.
    """
    # Enum validation
    if cfg.mode not in _VALID_MODES:
        raise ValueError(
            f"Invalid mode: {cfg.mode!r}. Must be one of {sorted(_VALID_MODES)}."
        )
    if cfg.provider not in _VALID_PROVIDERS:
        raise ValueError(
            f"Invalid provider: {cfg.provider!r}. "
            f"Must be one of {sorted(_VALID_PROVIDERS)}."
        )
    if cfg.scoring not in _VALID_SCORING:
        raise ValueError(
            f"Invalid scoring: {cfg.scoring!r}. "
            f"Must be one of {sorted(_VALID_SCORING)}. "
            f"'self-consistency' is not yet implemented."
        )
    if cfg.scoring == "slot_logprobs":
        if cfg.mode != "token":
            raise ValueError(
                f"scoring='slot_logprobs' gives each slot of token mode a score, "
                f"and mode={cfg.mode!r} has no slots. Use mode: token, or "
                f"scoring: logprobs."
            )
        if cfg.provider not in _SLOT_SCORING_PROVIDERS:
            raise ValueError(
                f"scoring='slot_logprobs' is available for providers "
                f"{sorted(_SLOT_SCORING_PROVIDERS)}, not {cfg.provider!r}: it "
                f"needs the text and log-probability of every token of a reply. "
                f"Use scoring: logprobs or none with {cfg.provider!r}."
            )
    if cfg.on_reject not in _VALID_ON_REJECT:
        raise ValueError(
            f"Invalid on_reject: {cfg.on_reject!r}. "
            f"Must be one of {sorted(_VALID_ON_REJECT)}."
        )
    if cfg.cache not in _VALID_CACHE:
        raise ValueError(
            f"Invalid cache: {cfg.cache!r}. "
            f"Must be one of {sorted(_VALID_CACHE)}."
        )
    if cfg.torch_dtype not in _VALID_TORCH_DTYPE:
        raise ValueError(
            f"Invalid torch_dtype: {cfg.torch_dtype!r}. "
            f"Must be one of {sorted(d for d in _VALID_TORCH_DTYPE if d)}."
        )

    # Range validation
    if cfg.batch_sentences < 1:
        raise ValueError(
            f"batch_sentences must be >= 1, got {cfg.batch_sentences}."
        )
    if cfg.max_retries < 1:
        raise ValueError(
            f"max_retries must be >= 1, got {cfg.max_retries}."
        )
    if (not isinstance(cfg.recovery_retries, int) or isinstance(cfg.recovery_retries, bool)
            or not 0 <= cfg.recovery_retries <= 5):
        raise ValueError(
            f"recovery_retries must be an integer in [0, 5], got {cfg.recovery_retries!r}."
        )
    if not isinstance(cfg.recovery_split, bool):
        raise ValueError(
            f"recovery_split must be true or false, got {cfg.recovery_split!r}."
        )
    if cfg.temperature < 0:
        raise ValueError(
            f"temperature must be >= 0, got {cfg.temperature}."
        )
    if cfg.max_tokens < 1:
        raise ValueError(
            f"max_tokens must be >= 1, got {cfg.max_tokens}."
        )
    if cfg.concurrency < 1:
        raise ValueError(
            f"concurrency must be >= 1, got {cfg.concurrency}."
        )
    if cfg.timeout_s <= 0:
        raise ValueError(
            f"timeout_s must be > 0, got {cfg.timeout_s}."
        )
    if cfg.max_edit_ratio is not None and not (0 <= cfg.max_edit_ratio <= 1):
        raise ValueError(
            f"max_edit_ratio must be in [0, 1], got {cfg.max_edit_ratio}."
        )
    if cfg.max_len_ratio is not None and cfg.max_len_ratio <= 0:
        raise ValueError(
            f"max_len_ratio must be > 0, got {cfg.max_len_ratio}."
        )
    if cfg.token_max_edit_ratio is not None and not (0 <= cfg.token_max_edit_ratio <= 1):
        raise ValueError(
            f"token_max_edit_ratio must be in [0, 1], got {cfg.token_max_edit_ratio}."
        )
    # A YAML "false"/"no" read as a string is truthy; a policy switch this
    # consequential must be a real boolean.
    if not isinstance(cfg.allow_deletion, bool):
        raise ValueError(
            f"allow_deletion must be true or false, got {cfg.allow_deletion!r}."
        )
    for name in ("context_window_tokens", "max_output_tokens"):
        value = getattr(cfg, name)
        if value is not None and (
            not isinstance(value, int) or isinstance(value, bool) or value < 1
        ):
            raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    if (
        cfg.context_window_tokens is not None
        and cfg.max_output_tokens is not None
        and cfg.max_output_tokens > cfg.context_window_tokens
    ):
        raise ValueError(
            f"max_output_tokens ({cfg.max_output_tokens}) cannot exceed "
            f"context_window_tokens ({cfg.context_window_tokens})."
        )
    if cfg.structured_output not in _VALID_STRUCTURED_OUTPUT:
        raise ValueError(
            f"Invalid structured_output: {cfg.structured_output!r}. "
            f"Must be one of {sorted(_VALID_STRUCTURED_OUTPUT)}."
        )
    if cfg.structured_output == "json_schema" and cfg.provider not in _JSON_SCHEMA_PROVIDERS:
        raise ValueError(
            f"structured_output='json_schema' is available for providers "
            f"{sorted(_JSON_SCHEMA_PROVIDERS)}, not {cfg.provider!r}. "
            f"Use structured_output: none with {cfg.provider!r}."
        )
    if not isinstance(cfg.structured_output_exact_count, bool):
        raise ValueError(
            f"structured_output_exact_count must be true or false, got "
            f"{cfg.structured_output_exact_count!r}."
        )
    if (
        not isinstance(cfg.prompt_overhead_tokens, int)
        or isinstance(cfg.prompt_overhead_tokens, bool)
        or cfg.prompt_overhead_tokens < 0
    ):
        raise ValueError(
            f"prompt_overhead_tokens must be a non-negative integer, got "
            f"{cfg.prompt_overhead_tokens!r}."
        )

    # Unimplemented features: reject non-default values
    for field_name, default_value in _UNIMPLEMENTED_FIELDS.items():
        actual = getattr(cfg, field_name)
        if actual != default_value:
            raise NotImplementedError(
                f"Config field {field_name!r} is not yet implemented. "
                f"Got {actual!r}, but only the default value "
                f"{default_value!r} is currently supported. "
                f"Setting it to a non-default value has no effect."
            )
