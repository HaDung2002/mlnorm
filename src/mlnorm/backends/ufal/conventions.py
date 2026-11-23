"""
Which UFAL checkpoint a run uses, at which revision, and how to talk to it.

A ByT5 normalization checkpoint is only usable together with the convention
it was trained with: how whitespace sits around the sentinel tokens of the
input, whether the target is plain text or a sentinel-wrapped span, and which
ID the model gives ``<extra_id_0>``. Nothing in a checkpoint's files states
that convention, so it is **declared**, per checkpoint *and revision*, never
guessed from ``vocab_size`` or from a config value.

:data:`PACKAGE_DECLARATIONS` holds the declarations that ship with mlnorm.
:func:`resolve_checkpoint` is the single place that turns a language, the
profile's checkpoint and a backend configuration into the checkpoint,
revision and convention a run uses. The runtime, ``mlnorm download`` and the
UFAL preflight diagnostic all call it, so they cannot disagree.

This module does not import torch or transformers.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from mlnorm.backends.ufal.input_construction import WHITESPACE_MODES

logger = logging.getLogger(__name__)

#: The fields that make up a convention.
CONVENTION_KEYS = ("whitespace", "target_format", "sentinel_id_0_model")
#: Keys a ``compatibility_map`` entry may hold.
DECLARATION_KEYS = CONVENTION_KEYS + ("revision",)
TARGET_FORMATS = ("span", "plain")

#: Used through the language profile and offered by ``mlnorm download``.
STATUS_SUPPORTED = "supported"
#: Declared, but not enabled through the language profile in this release:
#: usable only when the checkpoint is selected explicitly (``model_map``), and
#: not offered by ``mlnorm download``.
STATUS_EXPLICIT_ONLY = "explicit_only"

#: Lockfile resource ID of the base ByT5 tokenizer, used for a checkpoint
#: whose own tokenizer files cannot be loaded.
TOKENIZER_FALLBACK_RESOURCE = "tokenizer.byt5-small"

_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")


def is_commit_sha(revision: Any) -> bool:
    """A full Hub commit SHA: 40 lowercase hex characters.

    Only a commit identifies fixed files. A branch or tag (``main``, ``v1``)
    can be moved to other weights while keeping its name, so a cache entry,
    a declaration or a checkpoint binding keyed by it would still match.
    """
    return isinstance(revision, str) and _COMMIT_SHA.fullmatch(revision) is not None


def _require_commit_sha(revision: Any, where: str) -> str:
    if not is_commit_sha(revision):
        raise UfalConventionError(
            f"{where} is {revision!r}, not a full commit SHA (40 lowercase hex "
            f"characters). A branch or tag such as 'main' can be moved to other "
            f"files under the same name, so it cannot identify what a run used; "
            f"pin the commit.",
            reason="its revision is not a commit SHA")
    return revision


class UfalConventionError(ValueError):
    """
    The run cannot establish which checkpoint, revision or convention to use.

    ``reason`` is a short, self-contained statement of why — for callers such
    as ``mlnorm download`` that report the refusal in their own words.
    """

    def __init__(self, message: str, reason: Optional[str] = None):
        super().__init__(message)
        self.reason = reason or message


@dataclass(frozen=True)
class Convention:
    """How one checkpoint must be encoded for and decoded from."""

    whitespace: str
    target_format: str
    sentinel_id_0_model: int

    def to_dict(self) -> dict:
        return {
            "whitespace": self.whitespace,
            "target_format": self.target_format,
            "sentinel_id_0_model": self.sentinel_id_0_model,
        }


@dataclass(frozen=True)
class CheckpointDeclaration:
    """A convention that ships with mlnorm, bound to one checkpoint revision."""

    model: str
    revision: str
    convention: Convention
    status: str
    evidence: str


@dataclass(frozen=True)
class ExplicitDeclaration:
    """A caller's ``compatibility_map`` entry, validated."""

    convention: Convention
    revision: Optional[str] = None


# ---------------------------------------------------------------------------
# Declarations shipped with the package
# ---------------------------------------------------------------------------

_ORIG_CONVENTION = Convention(whitespace="legacy", target_format="plain",
                              sentinel_id_0_model=383)
_ORIG_EVIDENCE = (
    "UFAL MultiLexNorm 2021 release, trained under transformers 4.8.2: the "
    "family shares its tokenizer files and model config, and its encoding is "
    "that of the 4.8.2 slow ByT5 tokenizer (whitespace dropped next to "
    "string-form special tokens; <extra_id_0> is ID 383 on the model side). "
    "Checked against gold for German, where this convention reproduces UFAL's "
    "published output (ERR 65.77 vs 65.65 on the MultiLexNorm test set)."
)
# The two code-switched varieties of the same release share the family's
# tokenizer files and model config, but each was checked on its own before
# being declared: the family evidence above alone is not taken as enough.
_ORIG_SEPARATELY_CHECKED = {
    "iden": (
        "1c193cc1720deb17c99597efd841d3d630b0780a",
        "UFAL MultiLexNorm 2021 release, Indonesian-English: same tokenizer "
        "files and model config as the rest of the family. Checked on its own "
        "on the first 50 sentences of the MultiLexNorm test set: output "
        "identical to UFAL's published predictions on all 1,178 tokens "
        "(case-sensitive comparison). The convention previously guessed for "
        "it (spaced whitespace, span targets) fails at decoding.",
    ),
    "trde": (
        "63680a172c5e560df398b522a49a22828c4f3fd6",
        "UFAL MultiLexNorm 2021 release, Turkish-German: same tokenizer files "
        "and model config as the rest of the family. Checked on its own on "
        "the first 50 sentences of the MultiLexNorm test set, with the trde "
        "casing cleanup (capitals the model adds to an all-lowercase token are "
        "kept): output identical to UFAL's published predictions on 843 of 850 "
        "tokens. The convention previously guessed for it (spaced whitespace, "
        "span targets) fails at decoding.",
    ),
}

_MLNPP_CONVENTION = Convention(whitespace="spaced", target_format="plain",
                               sentinel_id_0_model=259)
_MLNPP_EVIDENCE = (
    "MultiLexNorm++ fine-tune: convention taken from its training source and "
    "checked against the encoding of its training collator (transformers "
    "5.9.0). Not yet checked against gold."
)

# Revisions are written out here, not read from the registry's pins: a
# declaration describes one revision, so re-pinning a checkpoint must not
# silently carry the old declaration over to new weights.
_ORIG_REVISIONS = {
    "da": "5801d4c68aa0b0479b93e5585f1e44d0f55c67bf",
    "de": "d2703323a9d30a21ed0b9b96aa794e23399064f5",
    "en": "b8f5714c7ba4e3aae248d7e8e7bdfabcd42b1742",
    "es": "a1895685bb3eae96bce577687e8a51ad0bb04f28",
    "hr": "131dc5a6c0e56bde520ca94c7d2f53793e6ae27a",
    "it": "4892d9e77ff7c2b47692bbff0e3234bb4edb141b",
    "nl": "c9a9d364dc95b1bff5856992c2b311ff1c93c455",
    "sl": "4d17b4e780a0470172c60beccec15dd08c2f832a",
    "sr": "69fa2dbecbd5a561e8cecd2bcc1a1d4ccb5f37e3",
    "tr": "2ba20643a0875b07f0681d2d8ef5eedd8c6e5eb8",
}
_MLNPP_REVISIONS = {
    "hadung1802/ufal-id": "f3442497060fd0c5b05bcb7d310e00302d4069bc",
    "hadung1802/ufal-vi": "8ad1cd5cdbf861780512dda06926c0e5f0a8b305",
}


def _build_declarations() -> dict[tuple[str, str], CheckpointDeclaration]:
    out: dict[tuple[str, str], CheckpointDeclaration] = {}
    for lang, revision in _ORIG_REVISIONS.items():
        model = f"ufal/byt5-small-multilexnorm2021-{lang}"
        out[(model, revision)] = CheckpointDeclaration(
            model=model, revision=revision, convention=_ORIG_CONVENTION,
            status=STATUS_SUPPORTED, evidence=_ORIG_EVIDENCE)
    for lang, (revision, evidence) in _ORIG_SEPARATELY_CHECKED.items():
        model = f"ufal/byt5-small-multilexnorm2021-{lang}"
        out[(model, revision)] = CheckpointDeclaration(
            model=model, revision=revision, convention=_ORIG_CONVENTION,
            status=STATUS_SUPPORTED, evidence=evidence)
    for model, revision in _MLNPP_REVISIONS.items():
        out[(model, revision)] = CheckpointDeclaration(
            model=model, revision=revision, convention=_MLNPP_CONVENTION,
            status=STATUS_EXPLICIT_ONLY, evidence=_MLNPP_EVIDENCE)
    return out


#: ``(model, revision) -> declaration`` for the checkpoints mlnorm ships a
#: convention for. A checkpoint or revision absent here has no convention
#: unless the caller declares one.
PACKAGE_DECLARATIONS: dict[tuple[str, str], CheckpointDeclaration] = _build_declarations()


def package_declaration(model: str, revision: Optional[str]) -> Optional[CheckpointDeclaration]:
    """The shipped declaration for *model* at *revision*, if there is one."""
    if revision is None:
        return None
    return PACKAGE_DECLARATIONS.get((model, revision))


# ---------------------------------------------------------------------------
# Validating a caller's declarations
# ---------------------------------------------------------------------------

def _convention_from(entry: Mapping[str, Any], where: str) -> Convention:
    whitespace = entry["whitespace"]
    if whitespace not in WHITESPACE_MODES:
        raise UfalConventionError(
            f"{where}: whitespace must be one of {', '.join(WHITESPACE_MODES)}; "
            f"got {whitespace!r}.")
    target_format = entry["target_format"]
    if target_format not in TARGET_FORMATS:
        raise UfalConventionError(
            f"{where}: target_format must be one of {', '.join(TARGET_FORMATS)}; "
            f"got {target_format!r}.")
    sentinel = entry["sentinel_id_0_model"]
    if type(sentinel) is not int or sentinel < 0:
        raise UfalConventionError(
            f"{where}: sentinel_id_0_model must be a non-negative integer; "
            f"got {sentinel!r}.")
    return Convention(whitespace=whitespace, target_format=target_format,
                      sentinel_id_0_model=sentinel)


def validate_compatibility_map(
    compatibility_map: Optional[Mapping[str, Any]],
) -> dict[str, ExplicitDeclaration]:
    """
    Check a backend config's ``compatibility_map`` and return it parsed.

    Each entry, keyed by the checkpoint it describes (a Hub repo id or a local
    directory, as the run resolves it), must state the whole convention —
    ``whitespace``, ``target_format`` and ``sentinel_id_0_model`` — and may
    name the ``revision`` it was established for, as a full commit SHA. A
    partial entry is refused: the missing half would otherwise be filled in
    by a guess.

    Raises:
        UfalConventionError: Naming the entry and the field at fault.
    """
    if compatibility_map is None:
        return {}
    if not isinstance(compatibility_map, Mapping):
        raise UfalConventionError(
            f"compatibility_map must be a mapping of checkpoint -> declaration; "
            f"got {type(compatibility_map).__name__}.")
    parsed: dict[str, ExplicitDeclaration] = {}
    for model, entry in compatibility_map.items():
        where = f"compatibility_map[{model!r}]"
        if not isinstance(model, str) or not model:
            raise UfalConventionError(
                f"compatibility_map keys must name a checkpoint; got {model!r}.")
        if not isinstance(entry, Mapping):
            raise UfalConventionError(
                f"{where} must be a mapping; got {type(entry).__name__}.")
        unknown = sorted(set(entry) - set(DECLARATION_KEYS))
        if unknown:
            raise UfalConventionError(
                f"{where}: unknown key(s) {', '.join(map(repr, unknown))}; "
                f"allowed: {', '.join(DECLARATION_KEYS)}.")
        missing = [k for k in CONVENTION_KEYS if k not in entry]
        if missing:
            raise UfalConventionError(
                f"{where} declares no {', '.join(missing)}. A declaration states "
                f"the whole convention ({', '.join(CONVENTION_KEYS)}); a missing "
                f"field is not filled in by a guess.")
        revision = entry.get("revision")
        if revision is not None:
            _require_commit_sha(revision, f"{where}: revision")
        parsed[model] = ExplicitDeclaration(
            convention=_convention_from(entry, where), revision=revision)
    return parsed


def validate_override_flag(value: Any) -> bool:
    """``allow_convention_override`` must be a real boolean, not a truthy stand-in."""
    if type(value) is not bool:
        raise UfalConventionError(
            f"allow_convention_override must be true or false; got {value!r}.")
    return value


# ---------------------------------------------------------------------------
# Resolution
# ---------------------------------------------------------------------------

def names_a_local_path(path: str) -> bool:
    """A model_map value that can only be a filesystem path, not a repo id."""
    return (os.path.isabs(path) or path.startswith((".", "~"))
            or path.count("/") > 1 or os.sep != "/" and os.sep in path)


def is_local_checkpoint(path: str) -> bool:
    """True for a checkpoint read from a directory rather than the Hub."""
    return names_a_local_path(path) or os.path.isdir(path)


@dataclass(frozen=True)
class ResolvedCheckpoint:
    """The checkpoint, revision and convention a run uses for one language."""

    lang: str
    model: str
    local: bool
    revision: Optional[str]
    #: "lockfile", "registry", "declaration" (the caller's compatibility_map)
    #: or "local" (a checkpoint directory has no revision).
    revision_source: str
    convention: Convention
    #: "package" (shipped declaration), "explicit" (the caller's declaration
    #: for a checkpoint mlnorm ships none for) or "override" (the caller's
    #: declaration replacing a shipped one, with allow_convention_override).
    convention_source: str
    #: The shipped convention for this checkpoint and revision, if any — the
    #: default an override replaced.
    package_convention: Optional[Convention]
    status: Optional[str]
    selected_explicitly: bool
    #: The base ByT5 tokenizer used when the checkpoint's own tokenizer files
    #: cannot be loaded — part of what decides the encoding, so it is pinned
    #: and recorded like the checkpoint.
    tokenizer_fallback_repo: Optional[str] = None
    tokenizer_fallback_revision: Optional[str] = None

    @property
    def tokenizer_fallback(self) -> Optional[tuple[str, str]]:
        if self.tokenizer_fallback_repo is None:
            return None
        return self.tokenizer_fallback_repo, self.tokenizer_fallback_revision

    def _tokenizer_fallback_dict(self) -> dict:
        return {"repo": self.tokenizer_fallback_repo,
                "revision": self.tokenizer_fallback_revision}

    def describe(self) -> dict:
        """Manifest form: what was used and where each part came from."""
        return {
            "model": self.model,
            "revision": self.revision,
            "revision_source": self.revision_source,
            "convention": self.convention.to_dict(),
            "convention_source": self.convention_source,
            "package_convention": (self.package_convention.to_dict()
                                   if self.package_convention else None),
            "tokenizer_fallback": self._tokenizer_fallback_dict(),
        }

    def identity(self) -> dict:
        """
        Checkpoint-binding form: everything that decides the slots produced.

        The tokenizer is the checkpoint's own (identified by model and
        revision) or, when that cannot be loaded, the base tokenizer — so the
        base tokenizer's pin is part of the identity either way. Which of the
        two a run uses is only known once it loads, after the binding is
        checked; recording both keeps a resume from crossing a tokenizer
        change.
        """
        return {
            "model": self.model,
            "revision": self.revision,
            **self.convention.to_dict(),
            "convention_source": self.convention_source,
            "tokenizer_fallback": self._tokenizer_fallback_dict(),
        }


def resolve_tokenizer_fallback() -> tuple[str, str, str]:
    """
    The base ByT5 tokenizer a checkpoint falls back to: ``(repo, revision,
    source)``, with source ``"lockfile"`` or ``"registry"``.

    The lockfile's ``tokenizer.byt5-small`` entry is used when it names that
    repository; otherwise the registry's pin. Either must be a commit SHA.

    Raises:
        UfalConventionError: The pin is a branch or tag, not a commit.
    """
    from mlnorm.resource_registry import (
        TOKENIZER_REPO_ID, TOKENIZER_REVISION, load_active_lockfile,
    )

    lockfile = load_active_lockfile()
    entry = (lockfile.resources.get(TOKENIZER_FALLBACK_RESOURCE)
             if lockfile is not None else None)
    if entry is not None and entry.repo_id == TOKENIZER_REPO_ID:
        revision, source = entry.revision, "lockfile"
    else:
        revision, source = TOKENIZER_REVISION, "registry"
    _require_commit_sha(
        revision, f"The {source} pin of the base tokenizer {TOKENIZER_REPO_ID} "
                  f"({TOKENIZER_FALLBACK_RESOURCE})")
    return TOKENIZER_REPO_ID, revision, source


def _effective_revision(model: str, lang: str) -> tuple[Optional[str], Optional[str]]:
    """
    The pinned revision of Hub checkpoint *model*, and where the pin came from.

    A lockfile entry is used only when it pins *this* repository. Entries are
    looked up by resource ID (``ufal.model.<lang>``), so with ``model_map``
    pointing a language at another repository, that language's entry pins a
    checkpoint the run does not load.
    """
    from mlnorm.resource_registry import UFAL_MODEL_REVISIONS, load_active_lockfile

    lockfile = load_active_lockfile()
    if lockfile is not None:
        entry = lockfile.resources.get(f"ufal.model.{lang}")
        if entry is not None and entry.repo_id == model:
            return _require_commit_sha(
                entry.revision, f"The lockfile pin ufal.model.{lang} of {model}"), "lockfile"
        if entry is not None:
            logger.info(
                "Lockfile entry ufal.model.%s pins %s, not %s; not applied.",
                lang, entry.repo_id, model)
        for other in lockfile.resources.values():
            if other.repo_id == model and other.resource_id.startswith("ufal.model."):
                return _require_commit_sha(
                    other.revision,
                    f"The lockfile pin {other.resource_id} of {model}"), "lockfile"
    pinned = UFAL_MODEL_REVISIONS.get(model)
    if pinned is not None:
        return _require_commit_sha(pinned, f"The registry pin of {model}"), "registry"
    return None, None


def _short(revision: Optional[str]) -> str:
    return revision[:12] if revision else "unpinned"


def resolve_checkpoint(
    lang: str,
    profile_model: Optional[str],
    *,
    model_map: Optional[Mapping[str, str]] = None,
    compatibility_map: Optional[Mapping[str, Any]] = None,
    allow_convention_override: bool = False,
) -> ResolvedCheckpoint:
    """
    Decide the checkpoint, revision and convention for *lang*.

    1. **Checkpoint.** ``model_map[lang]``, else ``model_map[profile_model]``,
       else the profile's checkpoint. A ``model_map`` entry is an explicit
       selection.
    2. **Revision** (Hub checkpoints). The lockfile's pin when it names this
       repository, else the registry's pin, else the ``revision`` the
       caller's declaration names. A declared revision that differs from the
       pin is refused, and every revision must be a full commit SHA — a
       branch or tag can move to other weights. A checkpoint directory has no
       revision.
    3. **Convention.** The shipped declaration for this checkpoint and
       revision. A caller's declaration that agrees with it is accepted; one
       that disagrees is refused unless ``allow_convention_override`` is
       ``True`` and the declaration names the revision. For a checkpoint
       mlnorm ships no declaration for, the caller's declaration is used —
       naming the revision for a Hub checkpoint. Otherwise the checkpoint is
       refused: nothing is guessed.
    4. **Status.** A shipped declaration that is not enabled through the
       language profile is usable only when the checkpoint was selected
       explicitly.
    5. **Tokenizer fallback.** The base ByT5 tokenizer, at its pinned commit,
       used if the checkpoint's own tokenizer files cannot be loaded.

    Raises:
        UfalConventionError: With what is missing or in conflict, and how to
            supply it.
        FileNotFoundError: A ``model_map`` entry naming a directory that does
            not exist.
    """
    model_map = model_map or {}
    declarations = validate_compatibility_map(compatibility_map)
    validate_override_flag(allow_convention_override)

    # 1. Checkpoint
    if lang in model_map:
        model, selected = model_map[lang], True
    elif profile_model is not None and profile_model in model_map:
        model, selected = model_map[profile_model], True
    elif profile_model is not None:
        model, selected = profile_model, False
    else:
        raise UfalConventionError(
            f"No checkpoint available for language '{lang}'. The Hugging Face "
            f"checkpoint for this language has not been published yet. Provide "
            f"a local path via model_map (e.g. Normalizer(lang='{lang}', "
            f"backend='ufal', model_map={{'{lang}': '/path/to/checkpoint'}})).",
            reason="no checkpoint is published for this language")
    if not isinstance(model, str) or not model.strip():
        raise UfalConventionError(
            f"model_map for '{lang}' must name a checkpoint; got {model!r}.")
    local = is_local_checkpoint(model)
    if local and names_a_local_path(model) and not os.path.isdir(model):
        raise FileNotFoundError(
            f"UFAL checkpoint directory {model!r} for '{lang}' (model_map) "
            f"does not exist.")

    explicit = declarations.get(model)

    # 2. Revision
    if local:
        if explicit is not None and explicit.revision is not None:
            raise UfalConventionError(
                f"compatibility_map[{model!r}] names revision "
                f"{explicit.revision!r}, but {model!r} is a checkpoint directory, "
                f"which has no revision. Remove 'revision' from that entry.")
        revision, revision_source = None, "local"
    else:
        revision, revision_source = _effective_revision(model, lang)
        if explicit is not None and explicit.revision is not None:
            if revision is None:
                revision, revision_source = explicit.revision, "declaration"
            elif explicit.revision != revision:
                raise UfalConventionError(
                    f"compatibility_map[{model!r}] was declared for revision "
                    f"{explicit.revision}, but this run resolves {model} to "
                    f"revision {revision} ({revision_source}). A declaration "
                    f"describes one revision; declare the revision the run "
                    f"loads, or pin the declared one in a lockfile.",
                    reason="the declared revision is not the revision this run loads")
        if revision is None:
            raise UfalConventionError(
                f"UFAL checkpoint {model} for '{lang}' has no pinned revision. "
                f"Pin it in a lockfile (mlnorm-lock.json), or name the "
                f"'revision' in its compatibility_map entry, so the run is bound "
                f"to the weights its convention was established for.",
                reason="the checkpoint has no pinned revision")

    # 3. Convention
    package = None if local else package_declaration(model, revision)
    where = f"UFAL checkpoint {model} (revision {_short(revision)}) for '{lang}'"
    if package is not None and explicit is not None \
            and explicit.convention != package.convention:
        if not allow_convention_override:
            raise UfalConventionError(
                f"{where}: compatibility_map declares {explicit.convention.to_dict()}, "
                f"but mlnorm ships {package.convention.to_dict()} for this "
                f"checkpoint and revision. Remove the entry to use the shipped "
                f"convention. To run with a different convention on purpose "
                f"(e.g. an experiment), set allow_convention_override: true and "
                f"name the revision in the entry; the run manifest then records "
                f"both conventions.",
                reason="the declared convention conflicts with the shipped one")
        if explicit.revision is None:
            raise UfalConventionError(
                f"{where}: an override of the shipped convention must name the "
                f"revision it applies to; add 'revision: {revision}' to "
                f"compatibility_map[{model!r}].",
                reason="an override must name its revision")
        convention, source = explicit.convention, "override"
    elif package is not None:
        convention, source = package.convention, "package"
    elif explicit is not None:
        if not local and explicit.revision is None:
            raise UfalConventionError(
                f"{where}: mlnorm ships no convention for this checkpoint and "
                f"revision, so compatibility_map[{model!r}] must also name the "
                f"revision it was established for (revision: {revision}).",
                reason="the declaration must name its revision")
        convention, source = explicit.convention, "explicit"
    else:
        raise UfalConventionError(
            f"{where}: no convention is declared for this checkpoint"
            f"{'' if local else ' and revision'}. mlnorm does not guess how to "
            f"encode for and decode from a checkpoint. If you have established "
            f"its convention, declare it in the backend config: "
            f"compatibility_map: {{{model!r}: {{whitespace: ..., "
            f"target_format: ..., sentinel_id_0_model: ..."
            f"{'' if local else ', revision: ' + repr(revision)}}}}}.",
            reason="no convention is declared for this checkpoint")

    # 4. Status
    status = package.status if package is not None else None
    if status == STATUS_EXPLICIT_ONLY and not selected:
        raise UfalConventionError(
            f"{where} is not enabled through the language profile in this "
            f"release. To use it deliberately, select the checkpoint "
            f"explicitly: model_map={{'{lang}': '{model}'}} (CLI: "
            f"--model-path {model}).",
            reason="not enabled through the language profile in this release")

    # 5. The tokenizer the checkpoint falls back to.
    tokenizer_repo, tokenizer_revision, _ = resolve_tokenizer_fallback()

    return ResolvedCheckpoint(
        lang=lang, model=model, local=local, revision=revision,
        revision_source=revision_source, convention=convention,
        convention_source=source,
        package_convention=package.convention if package is not None else None,
        status=status, selected_explicitly=selected,
        tokenizer_fallback_repo=tokenizer_repo,
        tokenizer_fallback_revision=tokenizer_revision,
    )
