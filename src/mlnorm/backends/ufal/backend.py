"""
ÚFAL backend — wraps the existing Stages 3–4 (§4 of PLUGGABLE_BACKENDS_PLAN.md).

Absorbs sentinel wrapping (construct_inputs), beam-search inference
(InferenceEngine), the postprocessor + cleanup, and the outputs_by_sent
reassembly that previously lived in normalizer.py.

This is a refactor, not a rewrite: every existing behavior — sentinel
wrapping, lowercasing, byte budgets, beam search, the AlnumPostprocessor +
bias rebalancing, tied-weight repair, sentinel-ID remapping, first-span
extraction, and rule-based cleanup — lives *inside* UfalBackend.

Phase 1 parity guarantee: byte-identical output vs the pre-refactor pipeline.
"""

from __future__ import annotations

import copy
import logging
from typing import Optional

from mlnorm.backend import (
    Backend,
    BackendCapabilities,
    BackendContractError,
    Candidate,
    Context,
    PredictOptions,
    TokenPrediction,
    register_backend,
)
from mlnorm.backends.ufal.generation_policy import DECODE_VALIDATION_POLICY
from mlnorm.models import FALLBACK_SOURCE, Token
from mlnorm.postprocessor import load_dict_validator
from mlnorm.profiles import LangProfile, get_profile

logger = logging.getLogger(__name__)


@register_backend("ufal")
class UfalBackend(Backend):
    """
    ÚFAL ByT5 normalization backend (§4 of PLUGGABLE_BACKENDS_PLAN.md).

    Wraps the existing InferenceEngine and construct_inputs as an internal
    implementation detail. Only the public Backend interface crosses the
    boundary.

    Args:
        device: Torch device ("cpu", "cuda", etc.). Auto-detected if None.
        batch_size: Batch size for model inference.
        model_map: Mapping from profile model IDs to actual HF paths or
                   local paths.
        cache_dir: Directory for caching downloaded models.
        enhance: Whether to apply dict validation and confidence triage.
                 Safety rules (casing-only, false-merge, punctuation-only,
                 hyphen-prefix) always run regardless of this setting.
        dict_validation: Enable Tier-1 dictionary validation (requires
            enhance=True). Auto-detects dict/freq resources per language.
        dict_path: Explicit path to a *-dict.jsonl file (overrides auto).
        freq_path: Explicit path to a wortschatz *-words.txt file (overrides auto).
        lambda_freq: Dictionary reranking weight (default: 0.5).
        oov_penalty: Penalty for out-of-vocabulary words (default: -5.0).
        decoder_retry_max_length: Optional finite output-ID ceiling. Retry
            incomplete selected candidates with a doubled decoder budget up
            to this ceiling before treating them as a generation failure.
        generation_failures: ``"fail"`` (default) or ``"record"``. What a
            strict run does with a selected candidate whose bytes are not
            valid UTF-8, or that never finished once the retries are spent:
            ``"fail"`` raises; ``"record"`` returns a marked fallback (RAW
            text, source ``"fallback"``, ``generation_failure`` set) and
            writes a per-slot status next to the output tokens. Every other
            strict check is unchanged. Under ``strict=False`` the two failures
            are always a marked fallback. See
            :mod:`mlnorm.backends.ufal.generation_policy`.
        compatibility_map: Declarations for checkpoints mlnorm ships none
            for, keyed by checkpoint; each states ``whitespace``,
            ``target_format`` and ``sentinel_id_0_model`` and, for a Hub
            checkpoint, the ``revision`` it holds for (a full commit SHA).
        allow_convention_override: ``True`` lets a ``compatibility_map`` entry
            replace a shipped convention (experiments only; recorded in the
            manifest). Must be a boolean.

    A checkpoint is used only with a declared convention — shipped with mlnorm
    for its exact revision, or given in ``compatibility_map``. See
    :mod:`mlnorm.backends.ufal.conventions`.
    """

    name = "ufal"
    capabilities = BackendCapabilities(
        granularity="token",
        provides_scores=True,
        provides_candidates=True,
        # Sentinel wrapping conditions every prediction on the whole sentence,
        # but the model never sees neighbouring sentences.
        uses_sentence_context=True,
        supports_document_context=False,
        requires_network=False,
        deterministic=True,
    )

    def __init__(
        self,
        *,
        device: Optional[str] = None,
        batch_size: int = 32,
        model_map: Optional[dict[str, str]] = None,
        compatibility_map: Optional[dict[str, dict]] = None,
        max_materialized_bytes: Optional[int] = None,
        max_context_bytes: Optional[int] = None,
        max_encoded_length: Optional[int] = None,
        cache_dir: Optional[str] = None,
        enhance: bool = False,
        dict_validation: bool = False,
        dict_path: Optional[str] = None,
        freq_path: Optional[str] = None,
        lambda_freq: float = 0.5,
        oov_penalty: float = -5.0,
        context_policy: Optional[str] = None,
        decoder_retry_max_length: Optional[int] = None,
        allow_convention_override: bool = False,
        generation_failures: str = "fail",
    ):
        from mlnorm.backends.ufal.conventions import (
            validate_compatibility_map, validate_override_flag,
        )
        from mlnorm.backends.ufal.generation_policy import validate_generation_failures

        if decoder_retry_max_length is not None and (
            type(decoder_retry_max_length) is not int or decoder_retry_max_length < 2
        ):
            raise ValueError("decoder_retry_max_length must be an integer >= 2 or None")
        self._generation_failures = validate_generation_failures(generation_failures)
        # Recorded generation failures since the last take_counters(), by kind.
        self._failure_counters: dict[str, int] = {}
        # Optional per-attempt trace (UfalTraceWriter); see set_trace().
        self._trace = None
        # Private copies, nested levels included, taken once: the caller may
        # change its dicts after the backend is built. What the backend
        # resolves, what its registry loads and what a checkpoint binding
        # records then all come from the same maps.
        model_map = copy.deepcopy(model_map)
        compatibility_map = copy.deepcopy(compatibility_map or {})
        # A malformed declaration is a configuration error: report it when the
        # backend is built, not when a checkpoint is first needed.
        validate_compatibility_map(compatibility_map)
        self._allow_convention_override = validate_override_flag(allow_convention_override)
        self._device = device
        self._batch_size = batch_size
        self._model_map = model_map
        self._cache_dir = cache_dir
        self._enhance = enhance
        self._dict_validation = dict_validation
        self._dict_path = dict_path
        self._freq_path = freq_path
        self._lambda_freq = lambda_freq
        self._oov_penalty = oov_penalty
        # None keeps the historical full-context construction. Set to
        # CONTEXT_POLICY_VERSION to window records that exceed
        # max_encoded_length instead of failing on them.
        self._context_policy = context_policy
        # Accumulated across predict() calls. A per-call value would be
        # overwritten by the next batch, leaving a shard unable to report what
        # fraction of its targets was actually windowed.
        self._context_stats = None

        # Lazily initialized
        self._registry = None
        self._compatibility_map = compatibility_map
        self._max_materialized_bytes = max_materialized_bytes
        self._max_context_bytes = max_context_bytes
        self._max_encoded_length = max_encoded_length
        self._decoder_retry_max_length = decoder_retry_max_length
        # Which checkpoint served which language, so the run
        # manifest can name what was used rather than requested.
        self._loaded_langs: set[str] = set()
        self._lang_model_path: dict[str, str] = {}
        self._engine = None
        self._dict_validators: dict[str, object] = {}  # per-lang cache

    def check_requirements(self, lang: Optional[str] = None) -> None:
        """
        Verify torch/transformers are importable, without loading a model.

        With *lang*, also resolve the checkpoint that language would use —
        checkpoint, revision and declared convention — so a checkpoint that
        cannot be used is refused before any input is read. Nothing is
        loaded or downloaded.

        Raises:
            ImportError: torch or transformers is missing.
            UfalConventionError: *lang*'s checkpoint has no usable declaration.
        """
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "The UFAL backend requires torch and transformers. "
                "Install them with: pip install mlnorm-kit[ufal]"
            ) from exc
        if lang is not None and lang != "auto":
            try:
                self.resolve_checkpoint(lang)
            except FileNotFoundError:
                # A missing checkpoint directory is a resource problem,
                # reported when the checkpoint is first needed (as for a
                # checkpoint absent from the cache); this check is about
                # configuration.
                pass

    def resolve_checkpoint(self, lang: str):
        """
        The checkpoint, revision and convention *lang* would use, without
        loading anything. See :func:`mlnorm.backends.ufal.conventions.resolve_checkpoint`.
        """
        from mlnorm.backends.ufal.conventions import resolve_checkpoint

        return resolve_checkpoint(
            lang, get_profile(lang).model,
            model_map=self._model_map,
            compatibility_map=self._compatibility_map,
            allow_convention_override=self._allow_convention_override,
        )

    def configuration_identity(self, lang: str) -> dict:
        """
        The settings this backend was built with, as it holds them, for a
        checkpoint binding made from the Python API.

        Read from the backend, not from the configuration dict it was given:
        a caller may change that dict after the backend was built, which the
        backend never sees. Every constructor argument but the device and the
        model cache (which do not change the output). Which checkpoint,
        revision and convention *lang* uses is :meth:`binding_identity`.
        """
        return {
            "allow_convention_override": self._allow_convention_override,
            "batch_size": self._batch_size,
            "compatibility_map": self._compatibility_map,
            "context_policy": self._context_policy,
            "decoder_retry_max_length": self._decoder_retry_max_length,
            "dict_path": self._dict_path,
            "dict_validation": self._dict_validation,
            "enhance": self._enhance,
            "freq_path": self._freq_path,
            "generation_failures": self._generation_failures,
            "lambda_freq": self._lambda_freq,
            "max_context_bytes": self._max_context_bytes,
            "max_encoded_length": self._max_encoded_length,
            "max_materialized_bytes": self._max_materialized_bytes,
            "model_map": self._model_map,
            "oov_penalty": self._oov_penalty,
        }

    def binding_identity(self, lang: str) -> dict:
        """
        What decides this backend's output for *lang*, for a checkpoint binding.

        The backend configuration a user passes does not say which convention
        a run used: two runs with the same (or no) configuration can use
        different conventions once the shipped declarations change. A resumed
        run is compatible only if this record is unchanged.

        For ``"auto"`` the record covers every profile language: the one each
        would use, or ``{"refused": true}`` for one that cannot be used.
        """
        from mlnorm.backends.ufal.conventions import UfalConventionError
        from mlnorm.profiles import SUPPORTED_LANGUAGES

        if lang != "auto":
            return self.resolve_checkpoint(lang).identity()
        out: dict = {}
        for code in SUPPORTED_LANGUAGES:
            try:
                out[code] = self.resolve_checkpoint(code).identity()
            except UfalConventionError:
                out[code] = {"refused": True}
        return {"auto": out}

    def _ensure_engine(self):
        """Lazily initialize ModelRegistry and InferenceEngine."""
        if self._engine is None:
            try:
                from mlnorm.backends.ufal.inference import InferenceEngine, ModelRegistry
            except ImportError as exc:
                raise ImportError(
                    "The UFAL backend requires torch and transformers. "
                    "Install them with: pip install mlnorm-kit[ufal]"
                ) from exc

            self._registry = ModelRegistry(
                device=self._device,
                model_map=self._model_map,
                cache_dir=self._cache_dir,
                compatibility_map=self._compatibility_map,
                allow_convention_override=self._allow_convention_override,
            )
            self._engine = InferenceEngine(
                registry=self._registry,
                batch_size=self._batch_size,
                max_encoded_length=self._max_encoded_length,
                decoder_retry_max_length=self._decoder_retry_max_length,
                generation_failures=self._generation_failures,
            )
        return self._engine

    def load(self, lang: str) -> None:
        """Pre-load the checkpoint for a language (optional, idempotent)."""
        engine = self._ensure_engine()
        profile = get_profile(lang)
        self._registry.get_model(profile.model, lang)
        self._loaded_langs.add(lang)
        self._lang_model_path[lang] = self._registry.model_path_for_lang(lang)

    def loaded_languages(self) -> list[str]:
        """
        Languages whose checkpoint is currently loaded.

        Read from the registry, which records every resolution — including the
        lazy ones that ``predict()`` triggers without the backend's ``load()``
        ever being called.
        """
        if self._registry is None:
            return []
        return sorted(set(self._loaded_langs) | set(self._registry.loaded_languages()))

    def take_context_stats(self) -> Optional[dict]:
        """Return the accumulated windowing counters and reset them.

        Taken rather than read so each shard reports its own targets: leaving
        the totals in place would make every shard after the first report the
        whole worker's history.
        """
        from mlnorm.backends.ufal.input_construction import ContextStats

        stats = self._context_stats
        self._context_stats = None
        if stats is None:
            return None
        return stats.to_dict()

    def describe_source(self, lang: str) -> Optional[dict]:
        """
        Describe the checkpoint serving *lang*, for the run manifest.

        Without this the manifest records only ``{"requested_lang": ..., 
        "backend": "ufal"}`` — the intent of the run, not what it used. Two
        runs with different checkpoints or sentinel conventions would leave
        identical records.
        """
        if self._registry is None:
            return None
        path = (
            self._lang_model_path.get(lang)
            or self._registry.model_path_for_lang(lang)
        )
        if path is None:
            return None
        compat = self._registry.loaded_models().get(path)
        if compat is None:
            return None
        return {
            "kind": "checkpoint",
            "path": path,
            "revision": compat.get("revision"),
            "revision_source": compat.get("revision_source"),
            "tokenizer_source": compat.get("tokenizer_source"),
            "tokenizer_revision": compat.get("tokenizer_revision"),
            "sentinel_id_0_tokenizer": compat.get("sentinel_id_0_tokenizer"),
            "sentinel_id_0_model": compat.get("sentinel_id_0_model"),
            "needs_sentinel_remap": compat.get("needs_sentinel_remap"),
            "target_format": compat.get("target_format"),
            "whitespace": compat.get("whitespace"),
            # "package", "explicit" or "override"; with an override, the
            # shipped convention it replaced, so an experiment's manifest
            # shows both the default and what actually ran.
            "convention_source": compat.get("convention_source"),
            "package_convention": compat.get("package_convention"),
            # The base tokenizer this checkpoint would fall back to — the
            # same pair the checkpoint binding records.
            "tokenizer_fallback": compat.get("tokenizer_fallback"),
            "tied_lm_head_repaired": compat.get("tied_lm_head_repaired"),
            "context_policy": self._context_policy,
            "decoder_max_length_initial": get_profile(lang).decoder_max_length,
            "decoder_retry_max_length": self._decoder_retry_max_length,
            "decoder_retry_policy": (
                "incomplete_selected_beam_double_v1"
                if self._decoder_retry_max_length is not None else None
            ),
            # What counts as a usable selected candidate, and what happens to
            # one that is not (raise, or a marked fallback per slot).
            "decode_validation_policy": DECODE_VALIDATION_POLICY,
            "generation_failures": self._generation_failures,
        }

    # ------------------------------------------------------------------
    # Generation failures: counters, per-slot status, trace
    # ------------------------------------------------------------------

    @property
    def slot_status_enabled(self) -> bool:
        """True when recorded failures are written as a per-slot status.

        Only ``generation_failures="record"``: under the default a failure
        stops a strict run, so every written slot is a model prediction.
        """
        return self._generation_failures == "record"

    def take_counters(self) -> dict[str, int]:
        """Recorded generation failures since the last call, by kind; reset.

        Taken, not read, so a runner can attribute them to one batch: counts
        from a batch that raised are dropped at the next take.
        """
        taken = dict(self._failure_counters)
        self._failure_counters = {}
        return taken

    def set_trace(self, trace) -> None:
        """Send every decision on a model-generated slot to *trace*.

        *trace* has ``attempt(record)``; see
        :class:`mlnorm.backends.ufal.trace.UfalTraceWriter`. ``None`` stops
        tracing. Tracing changes no prediction.
        """
        self._trace = trace

    def predict(
        self,
        sentences: list[list[Token]],
        lang: str,
        options: PredictOptions,
        context: Optional[Context] = None,
    ) -> list[list[TokenPrediction]]:
        """
        Run ÚFAL Stages 3–4 and return TokenPredictions.

        1. Resolve effective bias from options / LangProfile.
        2. construct_inputs() — sentinel wrapping (Stage 3).
        3. engine.run() — beam search + postprocessing (Stage 4).
        4. Convert WordPrediction → TokenPrediction per sentence.
        """
        from mlnorm.backends.ufal.input_construction import construct_inputs

        # Before any model is loaded: a recorded failure is a RAW fallback,
        # told apart from a prediction only by the per-slot status, so a
        # strict call whose caller keeps none (a string-mode normalize, a
        # cascade, a direct call) must not record one.
        if (self._generation_failures == "record" and options.strict
                and not options.slot_status):
            raise BackendContractError(
                "ufal: generation_failures='record' replaces a failed slot with "
                "a RAW fallback that only the per-slot status marks, and this "
                "call keeps no per-slot status. Use normalize-tokens (or "
                "Normalizer.normalize_tokens(slot_status=[...])), or the "
                "default generation_failures='fail'."
            )

        engine = self._ensure_engine()

        # Resolve effective bias: per-call override > profile default
        base_profile = get_profile(lang)
        effective_bias = (
            options.bias if options.bias is not None else base_profile.bias
        )
        # Get profile with effective bias for postprocessor
        profile = (
            get_profile(lang, bias=effective_bias)
            if effective_bias != base_profile.bias
            else base_profile
        )

        # Stage 3: construct model inputs (UFAL-specific sentinel wrapping)
        from mlnorm.backends.ufal.input_construction import (
            DEFAULT_MAX_MATERIALIZED_BYTES,
        )
        # Resolve the checkpoint *before* building its input. Falling back to
        # a default on failure is worse than failing: a transient load error
        # here, followed by a successful load inside engine.run(), encodes the
        # input under one convention while the manifest records the other —
        # a run that looks clean and reproducible and is neither.
        model = self._registry.get_model(profile.model, lang)
        whitespace = self._registry.whitespace_mode(model)

        if self._context_policy is None:
            model_inputs = construct_inputs(
                sentences, profile,
                whitespace=whitespace,
                max_materialized_bytes=(
                    self._max_materialized_bytes
                    if self._max_materialized_bytes is not None
                    else DEFAULT_MAX_MATERIALIZED_BYTES
                ),
                max_context_bytes=self._max_context_bytes,
            )
        else:
            # Bounded context: a record over the budget gets one window per
            # target instead of one oversized context. Slot addressing is
            # unchanged — only what the model sees differs.
            from mlnorm.backends.ufal.input_construction import (
                CONTEXT_POLICY_VERSION, construct_inputs_bounded,
            )
            if self._context_policy != CONTEXT_POLICY_VERSION:
                raise BackendContractError(
                    f"ufal: unknown context_policy {self._context_policy!r}; "
                    f"this build implements {CONTEXT_POLICY_VERSION!r}. A "
                    f"policy name decides what the model sees, so it is not "
                    f"guessed."
                )
            model_inputs, batch_stats = construct_inputs_bounded(
                sentences, profile,
                whitespace=whitespace,
                max_encoded_length=self._max_encoded_length,
            )
            if self._context_stats is None:
                self._context_stats = batch_stats
            else:
                self._context_stats.merge(batch_stats)

        if not model_inputs:
            return [[] for _ in sentences]

        # Load dict validator (cached per language) if enabled
        dict_validator = None
        if self._dict_validation and self._enhance:
            if lang not in self._dict_validators:
                self._dict_validators[lang] = load_dict_validator(
                    lang,
                    dict_path=self._dict_path,
                    freq_path=self._freq_path,
                    lambda_freq=self._lambda_freq,
                    oov_penalty=self._oov_penalty,
                )
            dict_validator = self._dict_validators[lang]

        # Stage 4: run inference (beam search + postprocessor + optional cleanup)
        if self._trace is not None:
            engine.trace_sink = self._trace_sink(lang, options)
        try:
            word_predictions = engine.run(
                model_inputs, profile, enhance=self._enhance,
                dict_validator=dict_validator,
                strict=options.strict,
            )
        finally:
            engine.trace_sink = None
            if self._trace is not None:
                self._trace.flush()
        for wp in word_predictions:
            failure = getattr(wp, "failure", None)
            if failure is not None:
                self._failure_counters[failure] = self._failure_counters.get(failure, 0) + 1

        # Convert WordPrediction → TokenPrediction, organized by sentence.
        # This replaces the outputs_by_sent reassembly in normalizer.py.
        return self._reassemble(
            sentences, word_predictions,
            return_candidates=options.return_candidates,
            lowercase=profile.lowercase,
            strict=options.strict,
        )

    def _trace_sink(self, lang: str, options: PredictOptions):
        """
        A sink that names each traced slot the way the caller does.

        The engine sees sentences by their position in this call and tokens by
        their position in the (possibly split) sentence. ``slot_sources``
        maps both back to the caller's ``sentence_idx`` and original slot;
        without it the positions are recorded as given.
        """
        sources = options.slot_sources
        trace = self._trace

        def sink(record: dict) -> None:
            local_sentence, local_token = record["sentence"], record["token"]
            if sources is None:
                sentence_idx, slot = local_sentence, local_token
            else:
                # A slot the addresses do not cover would be traced under a
                # wrong or missing name; replay keys on these names.
                if not (0 <= local_sentence < len(sources)
                        and 0 <= local_token < len(sources[local_sentence].slots)):
                    raise BackendContractError(
                        f"ufal: trace: no slot address for (sentence={local_sentence}, "
                        f"token={local_token}) in this call's {len(sources)} "
                        f"sentence address(es)")
                src = sources[local_sentence]
                sentence_idx, slot = src.sentence_id, src.slots[local_token]
            trace.attempt({"lang": lang, "sentence_idx": sentence_idx, "slot": slot,
                           **{k: v for k, v in record.items()
                              if k not in ("sentence", "token")}})
        return sink

    @staticmethod
    def _check_prediction_keys(sentences, word_predictions) -> None:
        """
        Verify the predictions address exactly the tokens that were sent.

        ``construct_inputs()`` emits one input per ``(sentence_id, word_id)``,
        so the returned set must match that exactly. Indexing into a dict built
        from a short or duplicated list hides the discrepancy: a missing key
        silently became a copy of the raw token, so the file came out the right
        shape carrying a token no model ever predicted, and every downstream
        shape check passed.

        Raises:
            BackendContractError: On a missing, duplicate or out-of-range key.
        """
        expected = {
            (sent_id, word_id)
            for sent_id, sent in enumerate(sentences)
            for word_id in range(len(sent))
        }
        seen: set[tuple[int, int]] = set()
        duplicates: list[tuple[int, int]] = []
        out_of_range: list[tuple[int, int]] = []
        for wp in word_predictions:
            key = (wp.sentence_id, wp.word_id)
            if key in seen:
                duplicates.append(key)
            seen.add(key)
            if key not in expected:
                out_of_range.append(key)
        missing = sorted(expected - seen)

        problems: list[str] = []
        if missing:
            problems.append(
                f"{len(missing)} token(s) without a prediction, first at "
                f"(sentence={missing[0][0]}, token={missing[0][1]})"
            )
        if duplicates:
            problems.append(
                f"{len(duplicates)} duplicate prediction(s), first at "
                f"(sentence={duplicates[0][0]}, token={duplicates[0][1]})"
            )
        if out_of_range:
            problems.append(
                f"{len(out_of_range)} prediction(s) outside the input, first at "
                f"(sentence={out_of_range[0][0]}, token={out_of_range[0][1]})"
            )
        if problems:
            raise BackendContractError(
                f"ufal: predictions do not match the tokens that were sent — "
                f"{'; '.join(problems)}. Expected {len(expected)} prediction(s), "
                f"got {len(word_predictions)}."
            )

    @staticmethod
    def _reassemble(
        sentences: list[list[Token]],
        word_predictions,
        return_candidates: bool = False,
        lowercase: bool = False,
        strict: bool = True,
    ) -> list[list[TokenPrediction]]:
        """
        Convert WordPrediction list → list[list[TokenPrediction]].

        Indexes WordPrediction by (sentence_id, word_id), then builds
        TokenPrediction per token.

        Under *strict* (the default) the prediction keys are verified against
        the tokens that were sent **before** the index is built, so a missing
        or duplicated prediction raises instead of being papered over with a
        copy of the raw token. With ``strict=False`` the historical
        best-effort fallback is kept for callers that have chosen it.

        The beam list is attached as runner-up candidates only when
        *return_candidates* is set; the identity beam's score is always
        reported through ``copy_score`` so abstention margins keep working
        without carrying the whole beam around.
        """
        if strict:
            UfalBackend._check_prediction_keys(sentences, word_predictions)

        # Build index: (sentence_id, word_id) → WordPrediction
        pred_index: dict[tuple[int, int], object] = {}
        for wp in word_predictions:
            pred_index[(wp.sentence_id, wp.word_id)] = wp

        result: list[list[TokenPrediction]] = []
        for sent_id, sent_tokens in enumerate(sentences):
            sent_preds: list[TokenPrediction] = []
            for word_id in range(len(sent_tokens)):
                wp = pred_index.get((sent_id, word_id))
                token_text = sent_tokens[word_id].text
                failure = getattr(wp, "failure", None) if wp is not None else None
                if failure is not None:
                    # A recorded generation failure: a marker, not a
                    # prediction. No beams are attached and no copy score is
                    # claimed, so nothing downstream mistakes it for the
                    # model's COPY decision.
                    sent_preds.append(
                        TokenPrediction(
                            token_index=word_id,
                            candidates=[Candidate(text=token_text, score=0.0,
                                                  source=FALLBACK_SOURCE)],
                            backend="ufal",
                            generation_failure=failure,
                        )
                    )
                elif wp is not None:
                    # Build candidates[0] from the final postprocessed output
                    # and the score of the selected candidate (matched from
                    # the beam list in inference.py).  wp.source tracks whether
                    # a safety rule modified the output ("safety_rule") or the
                    # model output was used as-is ("model").
                    candidates = [
                        Candidate(
                            text=wp.output,
                            score=wp.score,
                            source=wp.source,
                        )
                    ]
                    if return_candidates:
                        # Attach the beam list as runner-up candidates.
                        # Beams equal to the chosen output (the usual case —
                        # the postprocessor normally picks beam 0) are
                        # skipped, along with duplicate beam texts, so
                        # ``alternatives`` really holds runners-up rather
                        # than repeating the chosen candidate.
                        seen_texts = {wp.output}
                        for text, score in wp.all_beams:
                            if text in seen_texts:
                                continue
                            seen_texts.add(text)
                            candidates.append(
                                Candidate(text=text, score=score, source="model")
                            )

                    # Identity score from the beam list (None if the model
                    # never proposed keeping the token). For lowercase
                    # languages the model sees — and emits — lowercased
                    # text, so compare on that basis (as inference.py does).
                    identity = token_text.lower() if lowercase else token_text
                    copy_score = next(
                        (s for t, s in wp.all_beams if t == identity), None
                    )
                    if copy_score is None and wp.output == token_text:
                        copy_score = wp.score

                    sent_preds.append(
                        TokenPrediction(
                            token_index=word_id,
                            candidates=candidates,
                            backend="ufal",
                            copy_score=copy_score,
                        )
                    )
                else:
                    # Only reachable with strict=False: the key check above
                    # rejects a missing prediction outright.
                    # Fallback: token not in predictions → copy
                    sent_preds.append(
                        TokenPrediction(
                            token_index=word_id,
                            candidates=[
                                Candidate(
                                    text=token_text,
                                    score=0.0,
                                    source="copy",
                                )
                            ],
                            backend="ufal",
                            copy_score=0.0,
                        )
                    )
            result.append(sent_preds)

        return result
