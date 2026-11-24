"""
How the CLI reports an exception that stops a run.

mlnorm builds its own messages, so an exception raised in mlnorm's code keeps
its message. One raised elsewhere — the provider SDK or its HTTP client,
re-raised unchanged by the backend — is named by type and HTTP status only, as
the LLM trace records it: its text is not ours and may quote a credential (an
authentication error can echo the key it rejected).

Shared by ``normalize``, ``normalize-dataset`` and ``normalize-tokens``.
"""

from __future__ import annotations

import os

# What an authentication or authorization refusal usually means, added to the
# type and status so the message says what to check without the SDK's text.
_STATUS_HINTS = {
    401: ("the provider rejected the credentials: check the API key (the "
          "provider's environment variable, e.g. OPENAI_API_KEY, or "
          "api_key_file in the backend configuration)"),
    403: ("the provider refused access: the API key may not be allowed to "
          "use this model or endpoint"),
}


def raised_outside_mlnorm(exc: BaseException) -> bool:
    """Whether *exc* was raised by code outside mlnorm (an SDK, an HTTP client)."""
    tb = exc.__traceback__
    if tb is None:
        return True
    while tb.tb_next is not None:
        tb = tb.tb_next
    module = tb.tb_frame.f_globals.get("__name__") or ""
    return not (module == "mlnorm" or module.startswith("mlnorm."))


def traceback_would_quote_outside_text(exc: BaseException) -> bool:
    """
    Whether printing *exc*'s traceback would show a message raised outside
    mlnorm: *exc* itself, or an exception chained to it that the traceback
    prints (its ``__cause__``, else its unsuppressed ``__context__``), e.g. a
    provider error wrapped after the retries ran out.
    """
    seen: set[int] = set()
    current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if raised_outside_mlnorm(current):
            return True
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__:
            current = current.__context__
        else:
            current = None
    return False


def failure_text(exc: BaseException, *, with_type: bool = True) -> str:
    """
    A failed run's exception as stderr (and ``normalize-tokens``'s manifest
    ``reason``) shows it.

    An exception raised in mlnorm keeps its message. One raised elsewhere is
    named by type and HTTP status, with what the status usually means for
    401 and 403; an OS error adds the system's description of its ``errno``,
    looked up here, since its ``strerror`` is whatever the raiser set.
    """
    if not raised_outside_mlnorm(exc):
        return f"{type(exc).__name__}: {exc}" if with_type else str(exc)
    cls = type(exc)
    name = (cls.__qualname__ if cls.__module__ == "builtins"
            else f"{cls.__module__}.{cls.__qualname__}")
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        name += f", HTTP {status}"
    if isinstance(exc, OSError) and type(exc.errno) is int:
        name += f": {os.strerror(exc.errno)}"
    text = (f"{name} (raised outside mlnorm; its message is not shown, since "
            f"it may quote a credential)")
    hint = _STATUS_HINTS.get(status) if isinstance(status, int) else None
    return f"{text} — {hint}" if hint else text


def run_failure_message(exc: BaseException) -> "str | None":
    """
    The one line ``normalize`` and ``normalize-dataset`` print for an
    exception their run cannot handle, or None to let it propagate as before.

    Only an exception whose traceback would quote text raised outside mlnorm
    is reported here (by :func:`failure_text`, without that text); any other
    keeps its usual traceback.
    """
    if traceback_would_quote_outside_text(exc):
        return failure_text(exc)
    return None
