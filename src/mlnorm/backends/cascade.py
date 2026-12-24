"""
Cascade backend -- per-token routing through an ordered stage list
(SS7 of PLUGGABLE_BACKENDS_PLAN.md).

A meta-backend that composes existing backends into an ordered
pipeline: cheap/fast stages handle confident tokens first, and
sentences that are fully resolved are skipped by later stages.
Pending tokens in partially-resolved sentences are still processed
by each subsequent stage (the full sentence context is preserved
for backends like UFAL that need it).

Example configuration::

    Normalizer(
        lang="en",
        backend="cascade",
        backend_config={
            "stages": [
                {"name": "mfr",  "min_confidence": 0.95},
                {"name": "ufal", "min_confidence": -1.0},
                # final backstop -- no threshold. An LLM stage names its
                # provider and model and, unless the provider reports them
                # (huggingface), the model's token limits.
                {"name": "llm", "provider": "openai", "model": "<model id>",
                 "context_window_tokens": 128000, "max_output_tokens": 16384},
            ]
        },
    )

Score semantics per backend (Tier 0 — for setting ``min_confidence``)
---------------------------------------------------------------------

Each backend produces scores with different ranges and semantics.
``min_confidence`` thresholds are compared against each stage's *own*
score scale — there is no cross-backend normalization yet.

=======  ===========  ===============================================
Backend  Score range  Interpretation
=======  ===========  ===============================================
MFR      [0, 1]       Frequency ratio: count/total from the training
                       dictionary. 0.95 means 95% of training examples
                       agree on this normalization. *Not* a calibrated
                       probability of correctness on unseen data.
UFAL     (-∞, 0]      Log-probability from beam search. Typical values
                       are -0.5 to -5.0. Higher (closer to 0) = more
                       confident. A threshold of -1.0 is a reasonable
                       starting point; -0.5 is strict.
LLM      [0, 1]       ``scoring: logprobs`` (default): sigmoid of the
                       mean log-probability of the whole reply plus 1,
                       so at most about 0.731 and the same for every
                       slot that reply changed; 0.5 when the reply has
                       no log-probabilities, 1.0 for a slot it left
                       unchanged. ``scoring: slot_logprobs``: a score
                       per slot, from the tokens of its own answer.
                       Neither is a probability of correctness.
=======  ===========  ===============================================

Recommended ``min_confidence`` ranges:

- **MFR**: 0.90–0.99 (frequency ratio, already in [0, 1])
- **UFAL**: -2.0 to -0.5 (log-prob; use a negative threshold)
- **LLM**: none. With ``scoring: logprobs`` a threshold above 0.731 passes on
  every change, and the 0.5 of a reply without log-probabilities is compared
  like a score. A threshold chosen for it does not carry over to
  ``slot_logprobs``, where a slot without a score meets no threshold and an
  unchanged slot is compared like any other.

Note: a cascade requires token-granularity stages. The LLM backend is
token-level by default; a stage configured with ``mode="string"``
(sentence-level) is refused.
"""

from __future__ import annotations

import logging
import math
from dataclasses import replace
from typing import Optional

from mlnorm.backend import (
    Backend,
    BackendCapabilities,
    Candidate,
    Context,
    PredictOptions,
    TokenPrediction,
    apply_abstention,
    exports_score_kind,
    make_backend,
    meets_score_threshold,
    register_backend,
    validate_predictions,
)
from mlnorm.models import SCORE_CONVENTION, Token

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stage spec parsing
# ---------------------------------------------------------------------------

def _parse_stages(
    raw_stages: list,
) -> list[tuple[str, dict, Optional[float]]]:
    """
    Normalize stage configuration into ``(name, backend_kwargs, min_confidence)``
    triples.

    Accepted formats per entry:

    * ``("mfr", {"min_confidence": 0.95})`` — tuple/list form from Python API
    * ``{"name": "mfr", "min_confidence": 0.95}``   — dict form from YAML config

    ``min_confidence`` is extracted from the dict and NOT forwarded to the
    backend constructor (it is cascade-specific).
    """
    parsed: list[tuple[str, dict, Optional[float]]] = []
    for entry in raw_stages:
        if isinstance(entry, (list, tuple)):
            if len(entry) != 2:
                raise ValueError(
                    f"Tuple-form stage must be (name, config_dict), got {entry!r}"
                )
            name, cfg = entry[0], dict(entry[1])
        elif isinstance(entry, dict):
            cfg = dict(entry)
            name = cfg.pop("name", cfg.pop("backend", None))
            if name is None:
                raise ValueError(
                    f"Dict-form stage must have a 'name' or 'backend' key: {entry!r}"
                )
        else:
            raise ValueError(f"Invalid stage config: {entry!r}")

        min_confidence: Optional[float] = cfg.pop("min_confidence", None)
        parsed.append((name, cfg, min_confidence))

    return parsed


# ---------------------------------------------------------------------------
# CascadeBackend
# ---------------------------------------------------------------------------

@register_backend("cascade")
class CascadeBackend(Backend):
    """
    Meta-backend that routes per-token through an ordered list of backends,
    each guarded by an acceptance threshold (SS7 of PLUGGABLE_BACKENDS_PLAN.md).

    **How it works:**

    1. Run stage 1 on sentences with pending tokens.
    2. Tokens whose prediction meets the stage's ``min_confidence`` are
       *frozen* — their prediction is final.
    3. Sentences where all tokens are frozen are skipped by later stages.
    4. Remaining sentences pass to stage 2, and so on.
    5. The last stage is the backstop — no threshold required.

    Each ``TokenPrediction`` records provenance (``backend="cascade:mfr"``
    etc.), giving a free analysis of how work distributes across engines.

    **Score comparability.** Cascade acceptance guards compare against each
    stage's *own* score, not a cross-backend normalized score.  Each guard is
    configured per-stage with a threshold tuned to that backend's semantics
    (SS7 of the plan).

    **Validation.** On first use, the cascade validates that all stages have
    token-level granularity, that stages with ``min_confidence`` provide
    scores, and warns if a non-final stage without a threshold would make
    downstream stages unreachable.

    Args:
        stages: Ordered list of stage specifications.  Each entry is either
                ``("name", {"min_confidence": 0.95, ...})`` (tuple form) or
                ``{"name": "mfr", "min_confidence": 0.95, ...}`` (dict form).
                Backend-specific kwargs are forwarded to ``make_backend()``.
        validate_stages: Check each stage's ``predict()`` output against the
                backend contract (default True). This is the cascade's own
                integrity check — it merges stage results by ``token_index``,
                so a stage that returns a stray index would corrupt the
                merge. ``Normalizer(validate_backend_output=False)`` disables
                only the Normalizer's own boundary check; set this to False
                as well to disable validation inside the cascade.
    """

    name = "cascade"

    def __init__(
        self,
        *,
        stages: Optional[list] = None,
        validate_stages: bool = True,
        **kwargs,
    ):
        if not stages:
            raise ValueError(
                "CascadeBackend requires a non-empty 'stages' list. "
                "Example: stages=[('mfr', {'min_confidence': 0.95}), ('ufal', {})]"
            )
        self._stage_specs = _parse_stages(stages)
        self._validate_stages = validate_stages
        self._stages: Optional[list[tuple[Backend, Optional[float]]]] = None

        # Capabilities are aggregates of the stages, so they are only
        # accurate once the stages exist. The ``capabilities`` property
        # below forces that lazy construction; this is the placeholder used
        # until then.
        self._capabilities = BackendCapabilities(
            granularity="token",
            provides_scores=True,
            provides_candidates=False,
            uses_sentence_context=True,
            supports_document_context=False,
            requires_network=False,
            deterministic=True,
            batchable=True,
        )

    @property
    def capabilities(self) -> BackendCapabilities:
        """Aggregated capabilities of the configured stages.

        Reading this instantiates the stages if needed: a cascade cannot
        know whether it is batchable, deterministic, or context-aware until
        it knows what it is made of, and callers act on these flags *before*
        calling predict() — a stale ``batchable=True`` would hand a
        non-batchable stage a batch it declared it cannot take.
        """
        self._ensure_stages()
        return self._capabilities

    def _ensure_stages(self) -> list[tuple[Backend, Optional[float]]]:
        """
        Lazily instantiate the child backends and validate configuration.

        The stages and the capabilities are stored only once every stage has
        passed, so after a failure the next call builds and checks them again
        instead of running with the stages built so far.
        """
        if self._stages is None:
            stages: list[tuple[Backend, Optional[float]]] = []
            any_network = False
            any_nondeterministic = False
            n_stages = len(self._stage_specs)

            any_candidates = False
            all_document_context = True
            any_sentence_context = False
            all_batchable = True

            for idx, (name, cfg, min_conf) in enumerate(self._stage_specs):
                backend = make_backend(name, **cfg)
                is_last = idx == n_stages - 1

                # A stage that records generation failures (UFAL
                # generation_failures="record") hands back RAW fallbacks that
                # only a per-slot status marks; a cascade writes none, so its
                # output would carry them as predictions.
                if getattr(backend, "slot_status_enabled", False) is True:
                    raise ValueError(
                        f"Cascade stage {idx} ({name!r}) sets "
                        f"generation_failures='record'. A cascade writes no "
                        f"per-slot status, so a recorded failure would be read "
                        f"as a prediction; use the default 'fail' in a cascade."
                    )

                # Validate: token-granularity required for cascade routing
                if backend.capabilities.granularity != "token":
                    raise ValueError(
                        f"Cascade stage {idx} ({name!r}) has "
                        f"granularity={backend.capabilities.granularity!r}, "
                        f"but cascade requires token-granularity backends."
                    )

                # Validate: min_confidence requires score availability
                if min_conf is not None and not backend.capabilities.provides_scores:
                    raise ValueError(
                        f"Cascade stage {idx} ({name!r}) has min_confidence="
                        f"{min_conf} but the backend does not provide scores "
                        f"(provides_scores=False). The threshold would be "
                        f"meaningless."
                    )

                # Warn: non-final stage without min_confidence absorbs all tokens
                if not is_last and min_conf is None:
                    logger.warning(
                        "Cascade stage %d (%r) has no min_confidence — it will "
                        "accept every token, making stage(s) %d–%d unreachable.",
                        idx, name, idx + 1, n_stages - 1,
                    )

                stages.append((backend, min_conf))
                if backend.capabilities.requires_network:
                    any_network = True
                if not backend.capabilities.deterministic:
                    any_nondeterministic = True
                if backend.capabilities.provides_candidates:
                    any_candidates = True
                if backend.capabilities.uses_sentence_context:
                    any_sentence_context = True
                if not backend.capabilities.supports_document_context:
                    all_document_context = False
                if not backend.capabilities.batchable:
                    all_batchable = False

            # Alignment fidelity: worst (least precise) of all stages
            _fidelity_order = {"native": 0, "derived": 1, "unavailable": 2}
            worst_fidelity = "native"
            for b, _ in stages:
                bf = getattr(b.capabilities, "alignment_fidelity", "native")
                if _fidelity_order.get(bf, 2) > _fidelity_order.get(worst_fidelity, 0):
                    worst_fidelity = bf

            # Recompute capabilities now that children are known
            self._capabilities = BackendCapabilities(
                granularity="token",
                provides_scores=True,
                provides_candidates=any_candidates,
                uses_sentence_context=any_sentence_context,
                # Document context is only usable if every stage can use it —
                # otherwise a token routed to a context-blind stage silently
                # loses it.
                supports_document_context=all_document_context,
                requires_network=any_network,
                deterministic=not any_nondeterministic,
                # The cascade can only take a batch if every stage can:
                # a non-batchable stage is called sentence-by-sentence
                # below, but the caller should still see the honest
                # capability rather than a hard-coded True.
                batchable=all_batchable,
                alignment_fidelity=worst_fidelity,
            )
            self._stages = stages
        return self._stages

    def binding_stages(self) -> list[tuple[str, dict, Optional[float], Backend]]:
        """
        The stages in the order they run: ``(name, constructor config,
        min_confidence, backend)``. For a checkpoint binding, which needs each
        stage's configuration as it takes effect, not only as it was written.
        """
        backends = self._ensure_stages()
        return [
            (name, dict(cfg), min_conf, backend)
            for (name, cfg, min_conf), (backend, _) in zip(self._stage_specs, backends)
        ]

    def get_alignment_fidelity(self) -> str:
        """Return worst-case fidelity across all stages.

        Forces lazy stage initialization so capabilities are up-to-date.
        """
        self._ensure_stages()
        return self.capabilities.alignment_fidelity

    def exports_score_kind(self) -> bool:
        """Whether any stage does: its files say it for every token."""
        return any(exports_score_kind(backend) for backend, _ in self._ensure_stages())

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def check_requirements(self) -> None:
        """Verify every stage's optional dependencies are installed."""
        for backend, _ in self._ensure_stages():
            backend.check_requirements()

    def load(self, lang: str) -> None:
        for backend, _ in self._ensure_stages():
            backend.load(lang)

    def unload(self, lang: str) -> None:
        if self._stages is not None:
            for backend, _ in self._stages:
                backend.unload(lang)

    def supports(self, lang: str) -> bool:
        return all(
            backend.supports(lang)
            for backend, _ in self._ensure_stages()
        )

    # ------------------------------------------------------------------
    # Per-stage policies
    # ------------------------------------------------------------------

    def _stage_options(self, options: PredictOptions) -> list[PredictOptions]:
        """
        The options each stage predicts under: *options* with that stage's
        own abstention precedence applied (``resolve_token_abstention`` — for
        an LLM stage, CLI/API ``abstain_below`` first, else its YAML value,
        and refusal without real scores). ``abstain_margin`` is left out of
        the stage's resolution and kept as given: the Normalizer applies it to
        every token as before, and a stage that cannot score a copy (LLM)
        must not make the whole cascade refuse it.

        A ``min_confidence`` of NaN is refused here for a stage that scores
        each slot, as such a stage refuses it for ``abstain_below``: the stage
        would be asked, and none of its answers used.
        """
        out = []
        for idx, (backend, min_conf) in enumerate(self._ensure_stages()):
            if (isinstance(min_conf, float) and math.isnan(min_conf)
                    and exports_score_kind(backend)):
                raise ValueError(
                    f"Cascade stage {idx} ({backend.name!r}) has min_confidence="
                    f"{min_conf}, which is not a number, so no score can meet "
                    f"it. Give a number, or remove min_confidence."
                )
            resolve = getattr(type(backend), "resolve_token_abstention", None)
            if not callable(resolve):
                out.append(options)
                continue
            resolved = resolve(backend, replace(options, abstain_margin=None))
            out.append(replace(resolved, abstain_margin=options.abstain_margin))
        return out

    def resolve_token_abstention(self, options: PredictOptions) -> PredictOptions:
        """
        Resolve every stage's abstention now — so a stage that would refuse
        (e.g. an LLM stage without scores) does so before any inference —
        and leave the shared options unchanged; each stage's own settings are
        applied to the tokens it produces (see :meth:`predict`).
        """
        self._stage_options(options)
        return options

    def overlap_aware_prediction(self, pred: TokenPrediction) -> bool:
        """
        The punctuation policy of the stage that produced *pred*: as recorded
        on it when this cascade froze it (which also covers a nested
        cascade, whose label ``cascade:cascade`` no longer names the stage
        underneath), else looked up by the stage name in its provenance.
        """
        if pred.overlap_aware_reattachment is not None:
            return pred.overlap_aware_reattachment is True
        prefix = f"{self.name}:"
        if not pred.backend.startswith(prefix):
            return False                  # the copy safety net, or unknown
        name = pred.backend[len(prefix):]
        for backend, _ in self._ensure_stages():
            if backend.name == name:
                policy = getattr(type(backend), "overlap_aware_prediction", None)
                return callable(policy) and policy(backend, pred) is True
        return False

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(
        self,
        sentences: list[list[Token]],
        lang: str,
        options: PredictOptions,
        context: Optional[Context] = None,
    ) -> list[list[TokenPrediction]]:
        """
        Per-token cascaded prediction.

        For each stage, runs ``predict()`` on sentences that still have
        pending tokens, then accepts or defers each pending token based
        on the stage's ``min_confidence`` threshold.  Accepted tokens
        are frozen with provenance ``"cascade:{stage.name}"``.
        Sentences where all tokens are already frozen are skipped
        entirely.  The final stage is always the backstop (no threshold).

        Every stage's output is validated at its own boundary, so a broken
        stage names itself instead of corrupting the merged result.
        """
        stages = self._ensure_stages()

        if not sentences:
            return []

        # Each stage's own abstention settings, resolved (and refused where
        # they cannot apply) before any stage runs.
        own_options = self._stage_options(options)

        # Initialize result grid: None = pending
        results: list[list[Optional[TokenPrediction]]] = [
            [None] * len(sent) for sent in sentences
        ]

        for stage_idx, (backend, min_conf) in enumerate(stages):
            is_last = stage_idx == len(stages) - 1

            # Sentence-level residue: only send sentences with pending tokens
            active_indices = [
                si for si, sent_results in enumerate(results)
                if any(r is None for r in sent_results)
            ]
            if not active_indices:
                break

            active_sentences = [sentences[si] for si in active_indices]
            own = own_options[stage_idx]
            stage_options = own.for_sentences(active_indices)
            # A stage whose own abstain_below differs from the shared one
            # (an LLM stage's YAML value, with no CLI/API value) applies it
            # here, to the tokens it produces; the Normalizer's shared pass
            # then leaves them as they are. Otherwise the shared pass does it.
            own_abstention = (
                replace(own, abstain_margin=None)
                if own.abstain_below != options.abstain_below else None
            )
            stage_policy = getattr(type(backend), "overlap_aware_prediction", None)
            stage_preds = self._call_stage(
                backend, active_sentences, lang, stage_options, context,
                active_indices,
            )
            # Fail at the offending stage's own boundary — an out-of-range or
            # duplicated token_index here would otherwise be dropped silently
            # (or, when negative, wrap around and overwrite another token).
            if self._validate_stages:
                stage_preds = validate_predictions(
                    active_sentences, stage_preds,
                    f"{self.name} stage {stage_idx} ({backend.name})",
                    stage_options,
                )

            # Map predictions back to original sentence indices
            for active_idx, sent_preds in enumerate(stage_preds):
                si = active_indices[active_idx]
                for pred in sent_preds:
                    ti = pred.token_index
                    if results[si][ti] is not None:
                        continue  # already frozen by earlier stage

                    # A generation failure (strict=False: a marked RAW
                    # fallback) is not a prediction, whatever its score says:
                    # a later stage gets the token. The last stage keeps the
                    # mark below.
                    failed = getattr(pred, "generation_failure", None) is not None
                    accepted = (
                        is_last
                        or (not failed and (min_conf is None
                                            or meets_score_threshold(pred, min_conf)))
                    )
                    if accepted:
                        if own_abstention is not None:
                            pred = apply_abstention(
                                pred, active_sentences[active_idx][ti].text,
                                own_abstention,
                            )
                        # Ask the stage now, while *pred* still carries its
                        # own provenance: the relabelled prediction below
                        # would only say "cascade:<stage name>".
                        results[si][ti] = TokenPrediction(
                            token_index=ti,
                            candidates=pred.candidates,
                            backend=f"cascade:{backend.name}",
                            abstained=pred.abstained,
                            copy_score=pred.copy_score,
                            overlap_aware_reattachment=(
                                callable(stage_policy)
                                and stage_policy(backend, pred) is True
                            ),
                            generation_failure=getattr(
                                pred, "generation_failure", None),
                        )

        # Safety net: fill any remaining None slots with copy fallback
        for si, sent in enumerate(sentences):
            for ti, tok in enumerate(sent):
                if results[si][ti] is None:
                    results[si][ti] = TokenPrediction(
                        token_index=ti,
                        candidates=[Candidate(tok.text, 0.0, "copy", SCORE_CONVENTION)],
                        backend="cascade:fallback",
                        copy_score=0.0,
                        overlap_aware_reattachment=False,
                    )

        return results  # type: ignore[return-value]

    @staticmethod
    def _call_stage(
        backend: Backend,
        sentences: list[list[Token]],
        lang: str,
        options: PredictOptions,
        context: Optional[Context],
        active_indices: list[int],
    ) -> list[list[TokenPrediction]]:
        """
        Run one stage over *sentences*, honouring its ``batchable`` flag.

        A stage that declares ``batchable=False`` is called one sentence at
        a time; the Context is narrowed to that sentence so a split call
        still knows where it sits in the document.
        """
        if backend.capabilities.batchable or len(sentences) <= 1:
            return backend.predict(sentences, lang, options, context)

        preds: list[list[TokenPrediction]] = []
        for local_idx, sent in enumerate(sentences):
            sub_context = None
            if context is not None:
                position = context.position_of(active_indices[local_idx])
                sub_context = Context(
                    doc_sentences=context.doc_sentences,
                    sentence_index=position,
                    sentence_positions=(position,) if position is not None else None,
                )
            preds.extend(backend.predict(
                [sent], lang, options.for_sentences([local_idx]), sub_context,
            ))
        return preds

    # ------------------------------------------------------------------
    # Provenance summary
    # ------------------------------------------------------------------

    def provenance_summary(
        self,
        predictions: list[list[TokenPrediction]],
    ) -> dict[str, int]:
        """
        Count how many tokens were handled by each stage.

        Returns a dict like ``{"cascade:mfr": 42, "cascade:ufal": 8}``.
        Useful for analysis and paper figures.
        """
        counts: dict[str, int] = {}
        for sent_preds in predictions:
            for pred in sent_preds:
                counts[pred.backend] = counts.get(pred.backend, 0) + 1
        return counts
