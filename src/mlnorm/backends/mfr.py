"""
MFR (Most-Frequent-Replacement) backend (§5 of PLUGGABLE_BACKENDS_PLAN.md).

Pure-lookup baseline: for each source token, returns the most frequent
normalized form seen in training data. No GPU, no network — trivially
fast, deterministic, and cacheable.

Tables are NOT shipped as package data (mixed licensing). Users build
them from their own ``.norm`` files via ``mlnorm mfr-build``.

Table building, serialization, and loading live in ``mfr_table.py``;
this module contains only runtime inference logic. Build functions are
re-exported here for backward compatibility.
"""

from __future__ import annotations

import hashlib
import logging
import os
from typing import Optional

from mlnorm.backend import (
    Backend,
    BackendCapabilities,
    Candidate,
    Context,
    PredictOptions,
    TokenPrediction,
    register_backend,
)
from mlnorm.models import Token
from mlnorm.backends.mfr_table import (
    MfrTable,
    build_mfr_table,
    iter_norm_pairs,
    load_mfr_provenance,
    load_mfr_table,
    parse_mfr_table,
    save_mfr_table,
)
from mlnorm.dict_provenance import (
    ArtifactVerdict,
    BuildProvenance,
    ContaminatedArtifactError,
    chain_observation_policy,
    verify_provenance,
)
from mlnorm.dict_sources.observation_policy import validate_policy

logger = logging.getLogger(__name__)

#: ``empty_target_policy`` values. ``allow`` is the historical behaviour: an
#: empty lookup result is emitted as a deletion. ``copy`` never emits one.
EMPTY_TARGET_ALLOW = "allow"
EMPTY_TARGET_COPY = "copy"
EMPTY_TARGET_POLICIES = (EMPTY_TARGET_ALLOW, EMPTY_TARGET_COPY)

#: ``candidate_source`` of a slot kept because ``empty_target_policy="copy"``
#: refused the table's empty result. Distinct from ``"lookup"`` (the table
#: chose the form, including an identity), ``"known"`` (no mapping, standard
#: word) and ``"copy"`` (no mapping at all), so a run's policy-driven copies
#: can always be counted and told apart.
EMPTY_TARGET_BLOCKED_SOURCE = "empty_target_blocked"


# ---------------------------------------------------------------------------
# MfrBackend
# ---------------------------------------------------------------------------

class ArtifactChangedError(RuntimeError):
    """An artifact's content differs from what the run recorded for it."""


# Recorded for a language that had no artifact when a binding was made.
_NO_ARTIFACT = "(none)"


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


@register_backend("mfr")
class MfrBackend(Backend):
    """
    Most-Frequent-Replacement baseline backend (§5 of PLUGGABLE_BACKENDS_PLAN.md).

    Pure lookup — no GPU, no network. For each token, returns the most
    frequent normalized form from the training data. Unseen tokens are
    left as-is (copy) with score 0.0.

    Also serves as:
      - The standard MultiLexNorm baseline for comparison.
      - A fast-path / first stage in CascadeBackend.
      - A user-lexicon substrate (user supplies their own table).

    Args:
        table_dir: Directory containing per-language JSON tables named
                   ``mfr_{lang}.json`` (e.g. ``mfr_en.json``). Tables
                   are loaded lazily on first use of each language.
        table_paths: Explicit mapping from language codes to JSON table
                     file paths.
        normdict_dir: Directory containing ``{lang}.normdict.json`` files.
        normdict_paths: Explicit mapping from language codes to NormDict
                        file paths.
        require_provenance: Refuse to load an artifact whose build provenance
                            is missing or fails verification. Applies to both
                            formats — a legacy table is no more self-evident
                            than a NormDict. Off by default so that existing
                            artifacts still load, but a failing artifact is
                            always logged.
        require_eval_independence: Refuse an artifact that counted a held-out
                            split, even a deliberately declared one. Set it
                            when the loaded dictionary will score the
                            benchmark it was built from.
        empty_target_policy: What to do when the table's best form for a
                            token is the empty string. ``"allow"`` (default)
                            emits it, as MFR always has — right for the
                            MultiLexNorm benchmark, where merges and deletions
                            are scored. ``"copy"`` never emits a deletion: the
                            token is kept, with ``candidate_source``
                            ``"empty_target_blocked"``. For runs that must
                            keep every slot's content, such as UD/POS data. A
                            two-column ``.norm`` file cannot show that a
                            deletion is valid without its context, and a
                            1/1 observation scores 1.0, so no threshold can
                            substitute for this. Non-empty mappings are
                            unaffected.
        require_observation_policy: Refuse an artifact whose mappings were not
                            all built under this observation policy (e.g.
                            ``"context_free_v1"``), across its whole build
                            chain. The runtime guard above handles deletions;
                            only the build policy removes the *other* half of a
                            merge (``ya → yourself`` learned next to
                            ``self → ""``).

    Artifact resolution order (first hit wins)::

        1. normdict_paths[lang]        # explicit, user-supplied
        2. table_paths[lang]           # explicit, user-supplied
        3. normdict_dir/{lang}.normdict.json
        4. table_dir/{lang}.normdict.json
        5. table_dir/mfr_{lang}.json
        6. <installed resources>/normdict/{lang}.normdict.json
        7. <package>/tables/mfr_{lang}.json

    Step 6 only reads a copy already installed (``MLNORM_RESOURCES_DIR`` or
    the Hugging Face cache); the backend never downloads a dictionary. This
    release provides no managed ``normdict`` resource, so pass your own.

    An explicitly configured path always wins over a bundled or downloaded
    resource, so pointing the backend at a rebuilt dictionary cannot be
    silently overridden by a cached one. :meth:`describe_source` reports
    which artifact a language was actually loaded from.
    """

    name = "mfr"
    # Dictionary targets can already contain punctuation stripped from RAW
    # (po -> po', oz -> oz.). Restore only the missing boundary punctuation.
    overlap_aware_reattachment = True
    capabilities = BackendCapabilities(
        granularity="token",
        provides_scores=True,
        provides_candidates=False,
        uses_sentence_context=False,
        supports_document_context=False,
        requires_network=False,
        deterministic=True,
    )

    def __init__(
        self,
        *,
        table_dir: Optional[str] = None,
        table_paths: Optional[dict[str, str]] = None,
        normdict_dir: Optional[str] = None,
        normdict_paths: Optional[dict[str, str]] = None,
        require_provenance: bool = False,
        require_eval_independence: bool = False,
        empty_target_policy: str = EMPTY_TARGET_ALLOW,
        require_observation_policy: Optional[str] = None,
    ):
        # Validated before anything is loaded: an unrecognised value must not
        # fall back to deleting tokens.
        if empty_target_policy not in EMPTY_TARGET_POLICIES:
            raise ValueError(
                f"empty_target_policy must be one of "
                f"{', '.join(EMPTY_TARGET_POLICIES)}; got {empty_target_policy!r}"
            )
        if require_observation_policy is not None:
            validate_policy(require_observation_policy)
        self._empty_target_policy = empty_target_policy
        self._require_observation_policy = require_observation_policy
        # Policy fallbacks since the last take_counters(); see there.
        self._counters: dict[str, int] = {EMPTY_TARGET_BLOCKED_SOURCE: 0}
        self._table_dir = table_dir
        self._table_paths = table_paths or {}
        self._normdict_dir = normdict_dir
        self._normdict_paths = normdict_paths or {}
        self._require_provenance = require_provenance
        self._require_eval_independence = require_eval_independence
        self._tables: dict[str, MfrTable] = {}
        self._normdicts: dict[str, "NormDict"] = {}  # vocabulary for known-word detection
        # Which artifact each loaded language actually came from.
        self._sources: dict[str, tuple[str, str]] = {}
        # Build provenance and verification verdict, per loaded language.
        self._provenances: dict[str, Optional[BuildProvenance]] = {}
        self._verdicts: dict[str, ArtifactVerdict] = {}
        self._observation_policies: dict[str, Optional[str]] = {}
        # SHA-256 of the bytes each loaded artifact was read from, and the
        # digest a checkpoint binding recorded for a language before its
        # artifact was loaded (configuration_identity()).
        self._artifact_sha256: dict[str, str] = {}
        self._bound_sha256: dict[str, str] = {}

    def _bundled_normdict_path(self, lang: str) -> Optional[str]:
        """Path to a downloaded ``{lang}.normdict.json`` resource, if present."""
        try:
            from mlnorm.resource_manager import get_resource_dir
            normdict_dir = get_resource_dir("normdict", auto_download=False)
        except (FileNotFoundError, ImportError):
            return None
        candidate = os.path.join(str(normdict_dir), f"{lang}.normdict.json")
        return candidate if os.path.isfile(candidate) else None

    def _resolve_artifact(self, lang: str) -> tuple[str, str]:
        """
        Resolve which artifact to load for *lang*.

        Explicitly configured paths are checked before any bundled or
        downloaded resource, so a user-supplied dictionary is never shadowed
        by a cached one.

        Returns:
            ``(kind, path)`` where *kind* is ``"normdict"`` or ``"table"``.

        Raises:
            FileNotFoundError: If no artifact can be found.
        """
        # 1. Explicit NormDict path
        if lang in self._normdict_paths:
            return "normdict", self._normdict_paths[lang]

        # 2. Explicit legacy table path
        if lang in self._table_paths:
            return "table", self._table_paths[lang]

        # 3. normdict_dir convention
        if self._normdict_dir is not None:
            candidate = os.path.join(self._normdict_dir, f"{lang}.normdict.json")
            if os.path.isfile(candidate):
                return "normdict", candidate

        # 4./5. table_dir may hold either format
        if self._table_dir is not None:
            candidate = os.path.join(self._table_dir, f"{lang}.normdict.json")
            if os.path.isfile(candidate):
                return "normdict", candidate
            candidate = os.path.join(self._table_dir, f"mfr_{lang}.json")
            if os.path.isfile(candidate):
                return "table", candidate

        # 6. Downloaded resource
        bundled_nd = self._bundled_normdict_path(lang)
        if bundled_nd is not None:
            return "normdict", bundled_nd

        # 7. Bundled package table
        bundled = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "tables", f"mfr_{lang}.json",
        )
        if os.path.isfile(bundled):
            return "table", bundled

        from mlnorm.resource_registry import managed_resources_provided
        if managed_resources_provided():
            managed = ("; or download the released dictionaries with: "
                       "mlnorm download --resource normdict")
        else:
            managed = (". This release provides no ready-made dictionaries; "
                       "they are planned for a later release.")
        raise FileNotFoundError(
            f"No MFR table or NormDict found for language '{lang}'. Point the "
            f"backend at your own dictionary with normdict_paths or "
            f"normdict_dir (or table_paths/table_dir) in its configuration; "
            f"build one from annotated .norm data with: mlnorm dict-build "
            f"--lang {lang} --sources multilexnorm --train /path/to/train.norm "
            f"--output {lang}.normdict.json (or --data-dir DIR holding "
            f"{lang}/train.norm){managed}"
        )

    def _resolve_table_path(self, lang: str) -> str:
        """Resolve a legacy JSON table path for a language (kept for callers
        that specifically want the legacy format)."""
        if lang in self._table_paths:
            return self._table_paths[lang]
        if self._table_dir is not None:
            path = os.path.join(self._table_dir, f"mfr_{lang}.json")
            if os.path.isfile(path):
                return path
        bundled = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "tables", f"mfr_{lang}.json",
        )
        if os.path.isfile(bundled):
            return bundled
        raise FileNotFoundError(
            f"No MFR table found for language '{lang}'. "
            f"Provide table_dir or table_paths in backend config, "
            f"or build a table with: mlnorm mfr-build --lang {lang} "
            f"--train /path/to/train.norm --output mfr_{lang}.json"
        )

    def load(self, lang: str) -> None:
        """Load the lookup artifact for a language (lazy, idempotent).

        Build provenance is verified for whichever format is found: problems
        are logged, and raise when the backend was constructed with
        ``require_provenance=True``. A legacy table carries no more evidence
        about its origin than a NormDict does, so both go through the same
        check.

        Nothing is written to the backend's caches until the artifact has been
        read *and* verified. A load that fails for any reason therefore leaves
        no partial state behind, so a retry cannot succeed by finding a table
        that an earlier failed attempt had already cached.
        """
        if lang in self._tables:
            return

        kind, path = self._resolve_artifact(lang)
        # Read once: the digest and the table come from the same bytes, so the
        # digest names the content actually loaded even if the file changes
        # (or is swapped and swapped back) under the same path meanwhile.
        with open(path, "rb") as f:
            raw_bytes = f.read()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        bound = self._bound_sha256.get(lang)
        if bound is not None and digest != bound:
            then = ("no artifact" if bound == _NO_ARTIFACT
                    else f"SHA-256 {bound[:12]}…")
            raise ArtifactChangedError(
                f"MFR artifact '{path}' for '{lang}' changed after this run "
                f"recorded it ({then} then, SHA-256 {digest[:12]}… now); the "
                f"run's checkpoint binding would name a dictionary it did not "
                f"use. Start the run again, or call reload('{lang}') to adopt "
                f"the new file outside a run."
            )

        # Everything below builds locals only. See the docstring: committing a
        # table before verification finished is what let a failed strict load
        # be bypassed by simply calling load() again.
        nd = None
        if kind == "normdict":
            from mlnorm.dictionary import NormDict
            # Loaded unverified, then verified once here, so the verdict is
            # available to describe_source() instead of only being logged.
            nd = NormDict.from_bytes(raw_bytes, path, verify=False)
            table = nd.to_mfr_table()
            provenance = nd.provenance
            n_entries = len(nd.entries)
        else:
            table, raw = parse_mfr_table(raw_bytes, path)
            provenance = (
                BuildProvenance.from_dict(raw) if isinstance(raw, dict) else None
            )
            n_entries = len(table)
        del raw_bytes                     # parsed; the file can be large

        verdict = verify_provenance(
            provenance,
            require_provenance=self._require_provenance,
            require_eval_independence=self._require_eval_independence,
            n_mapping_entries=n_entries,
        )

        for issue in verdict.errors:
            logger.error("MFR artifact '%s': %s", path, issue)
        for issue in verdict.warnings:
            logger.warning("MFR artifact '%s': %s", path, issue)

        # Unusable in any mode (corrupt record, or a data policy this build
        # does not implement), then unusable under the caller's policy.
        verdict.raise_if_fatal(path)
        if self._require_provenance or self._require_eval_independence:
            verdict.raise_if_errors(path)

        observation_policy = chain_observation_policy(provenance)
        required = self._require_observation_policy
        if required is not None and n_entries and observation_policy != required:
            raise ContaminatedArtifactError(
                f"MFR artifact '{path}' was built under observation policy "
                f"{observation_policy or 'unrecorded'}, but this run requires "
                f"{required}: some of its mappings may be one half of a merge "
                f"that is only valid next to its neighbour. Build a new "
                f"artifact with: mlnorm dict-build --observation-policy "
                f"{required} (with its --sources and data), and point the "
                f"backend at it."
            )

        # Commit: from here on the load has succeeded.
        self._tables[lang] = table
        if nd is not None:
            self._normdicts[lang] = nd  # vocabulary for known-word detection
            logger.info(
                "MFR table loaded from NormDict '%s' (%d entries)",
                path, len(table),
            )
        self._sources[lang] = (kind, path)
        self._provenances[lang] = provenance
        self._verdicts[lang] = verdict
        self._observation_policies[lang] = observation_policy
        self._artifact_sha256[lang] = digest

    def reload(self, lang: str) -> None:
        """
        Drop and re-read a language's artifact.

        Loaded tables are held in memory, so replacing a file on disk does not
        change a running backend. Call this after swapping in a rebuilt
        dictionary. It also forgets the digest a checkpoint binding recorded
        for *lang* (configuration_identity()): asking for the new file is
        explicit, so a later binding names it instead.
        """
        self.unload(lang)
        self._bound_sha256.pop(lang, None)
        self.load(lang)

    def loaded_languages(self) -> list[str]:
        """
        Languages whose artifact is currently loaded.

        Lets a caller record what was *actually* used. Under ``lang="auto"`` the
        requested name is not an artifact name, and several dictionaries may
        have been loaded during one run.
        """
        return sorted(self._sources)

    def describe_source(self, lang: str) -> Optional[dict]:
        """
        Report which artifact *lang* was loaded from, and how it verified.

        Covers both formats, so a legacy table's verdict is as visible as a
        NormDict's. Returns ``None`` if the language has not been loaded yet.

        ``verified`` is true only when verification flagged *nothing at all*,
        warnings included — a missing checksum or a suspicious-looking source
        makes it false even though the artifact loaded. Read ``issues`` to see
        which, and their severities.
        """
        if lang not in self._sources:
            return None
        kind, path = self._sources[lang]
        provenance = self._provenances.get(lang)
        verdict = self._verdicts.get(lang)
        info: dict = {
            "kind": kind,
            "path": path,
            "sha256": self._artifact_sha256.get(lang),
            "entries": len(self._tables.get(lang, {})),
            "provenance": provenance.to_dict() if provenance is not None else None,
            "verified": verdict.ok if verdict is not None else None,
            "issues": [str(i) for i in verdict.issues] if verdict is not None else [],
        }
        # The real entry count, per format: a NormDict's own entries, or the
        # legacy table's. Checking accounting against the artifact beats
        # checking it against what the record says about itself.
        nd = self._normdicts.get(lang)
        n_entries = (
            len(nd.entries) if nd is not None
            else len(self._tables.get(lang, {}))
        )
        # Without provenance there is no evidence of independence, so report
        # the absence of the claim rather than the absence of a problem.
        info["eval_independent"] = (
            provenance.eval_independent(n_mapping_entries=n_entries)
            if provenance is not None else False
        )
        if provenance is not None:
            info["splits_used"] = provenance.splits_used
        if nd is not None:
            info["mapping_stats"] = nd.audit()
        else:
            from mlnorm.backends.mfr_table import table_stats
            info["mapping_stats"] = table_stats(self._tables.get(lang, {}))
        # How the artifact was built, and how the run treats empty results:
        # together they say whether this run could emit a context-free deletion.
        info["observation_policy"] = self._observation_policies.get(lang)
        info["required_observation_policy"] = self._require_observation_policy
        info["empty_target_policy"] = self._empty_target_policy
        # Runtime policy used with strip_punct=True, not a dictionary build
        # property. Keep it in manifests even when the artifact is unchanged.
        info["overlap_aware_reattachment"] = type(self).overlap_aware_reattachment
        return info

    def take_counters(self) -> dict[str, int]:
        """
        Return policy-fallback counts since the last call, and reset them.

        Counts are taken, not read, so that a caller can attribute them to one
        unit of work: take once before a file to discard anything left by an
        earlier failure, then after each successful batch. Counts from a batch
        that raised are dropped at the next take instead of being charged to
        the following file.
        """
        taken = dict(self._counters)
        for key in self._counters:
            self._counters[key] = 0
        return taken

    def unload(self, lang: str) -> None:
        """Release a language's table and vocabulary from memory."""
        self._tables.pop(lang, None)
        self._normdicts.pop(lang, None)
        self._sources.pop(lang, None)
        self._provenances.pop(lang, None)
        self._verdicts.pop(lang, None)
        self._observation_policies.pop(lang, None)
        self._artifact_sha256.pop(lang, None)

    def configuration_identity(self, lang: str) -> dict:
        """
        What decides this backend's output for *lang*, for a checkpoint
        binding made without a configuration file (the Python API).

        The effective options, and the dictionary each language would use —
        identified by the SHA-256 of its content, since a file can change
        under the same path. For ``"auto"``, every profile language. The
        digest is remembered: if the artifact a later :meth:`load` reads for
        that language has other content, the load is refused, so the binding
        names the dictionary actually used. A language without an artifact
        is recorded as missing: its load fails as it would without a binding,
        and is refused if an artifact has appeared since.
        """
        from mlnorm.profiles import SUPPORTED_LANGUAGES

        dictionaries: dict = {}
        for code in (SUPPORTED_LANGUAGES if lang == "auto" else [lang]):
            try:
                kind, path = (self._sources[code] if code in self._sources
                              else self._resolve_artifact(code))
                # An explicit path is returned whether or not the file exists.
                digest = self._artifact_sha256.get(code) or _file_sha256(path)
            except FileNotFoundError:
                self._bound_sha256[code] = _NO_ARTIFACT
                dictionaries[code] = {"missing": True}
                continue
            self._bound_sha256[code] = digest
            dictionaries[code] = {"kind": kind, "sha256": digest}
        return {
            "options": {
                "empty_target_policy": self._empty_target_policy,
                "require_provenance": self._require_provenance,
                "require_eval_independence": self._require_eval_independence,
                "require_observation_policy": self._require_observation_policy,
            },
            "dictionaries": dictionaries,
        }

    def predict(
        self,
        sentences: list[list[Token]],
        lang: str,
        options: PredictOptions,
        context: Optional[Context] = None,
    ) -> list[list[TokenPrediction]]:
        """
        Look up each token in the MFR table.

        Unseen tokens → copy with score 0.0.
        Seen tokens → best normalization with confidence = count_best / count_total.

        ``copy_score`` is reported only when the table actually says
        something about keeping the token — i.e. when the most frequent
        normalization *is* the identity. When the table's best form differs
        from the raw token, the identity's own frequency is not stored, so
        the copy score is genuinely unknown and stays ``None`` rather than
        being reported as 0.0 (which would make ``abstain_margin`` behave
        like an absolute threshold).
        """
        self.load(lang)
        table = self._tables[lang]
        normdict = self._normdicts.get(lang)

        result: list[list[TokenPrediction]] = []
        for sent in sentences:
            preds: list[TokenPrediction] = []
            for i, tok in enumerate(sent):
                entry = table.get(tok.text)
                copy_score: Optional[float] = None
                if (entry is not None and entry[0] == "" and tok.text != ""
                        and self._empty_target_policy == EMPTY_TARGET_COPY):
                    # The table's evidence is about deleting the token, not
                    # keeping it, so the kept form carries no lookup score and
                    # no copy score. Its source says why it was kept. An empty
                    # *input* (a punctuation-only token's stripped core) is
                    # not a deletion and goes through the ordinary path.
                    cand = Candidate(tok.text, 0.0, EMPTY_TARGET_BLOCKED_SOURCE)
                    self._counters[EMPTY_TARGET_BLOCKED_SOURCE] += 1
                elif entry is not None:
                    best, cb, ct = entry
                    cand = Candidate(best, cb / ct, "lookup")
                    if best == tok.text:
                        copy_score = cb / ct
                elif normdict is not None and normdict.is_known(tok.text):
                    # Token is a known standard word — return copy with
                    # high confidence so the cascade doesn't forward it
                    # to expensive backends unnecessarily.
                    cand = Candidate(tok.text, 1.0, "known")
                    copy_score = 1.0
                else:
                    cand = Candidate(tok.text, 0.0, "copy")
                    copy_score = 0.0
                preds.append(
                    TokenPrediction(i, [cand], "mfr", copy_score=copy_score)
                )
            result.append(preds)
        return result
