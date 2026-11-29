"""
What the UFAL backend does with a selected candidate that is not a usable
prediction. Torch-free, so a configuration is checked before anything loads.
"""

from __future__ import annotations

#: Version of the check applied to the selected candidate's bytes. Recorded
#: with the run: a later change to what counts as valid output is visible.
DECODE_VALIDATION_POLICY = "selected_beam_utf8_ids_v1"

#: ``generation_failures`` values.
#:
#: ``fail`` (default)
#:     Under strict execution, a selected candidate whose bytes are not valid
#:     UTF-8, or that never finished once every configured retry was spent,
#:     stops the run.
#: ``record``
#:     Those two failures become a marked fallback (RAW text, source
#:     ``"fallback"``, the failure recorded) and the run continues. Every
#:     other strict check is unchanged.
#:
#: Under ``strict=False`` the two failures are always a marked fallback,
#: whatever this setting says.
GENERATION_FAILURE_POLICIES = ("fail", "record")


def validate_generation_failures(value) -> str:
    """Return *value* if it is a ``generation_failures`` policy, else raise."""
    if not isinstance(value, str) or value not in GENERATION_FAILURE_POLICIES:
        raise ValueError(
            f"generation_failures must be one of "
            f"{', '.join(repr(p) for p in GENERATION_FAILURE_POLICIES)}; "
            f"got {value!r}."
        )
    return value
