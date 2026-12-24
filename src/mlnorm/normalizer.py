"""
Main Normalizer class — the public API (§10.2).

Orchestrates the pipeline:
  Stage 1 → Language Resolution
  Stage 2 → Preprocessing + Tokenization
  Backend → predict() (ÚFAL Stages 3–4, or MFR / LLM / Cascade)
  Stage 5 → Reconstruction / Detokenization

Two backend granularities are supported, and they are *not* forced into the
same mould:

* token-level backends (UFAL, MFR, cascade, LLM in its default
  ``mode="token"``) go through ``predict()`` → abstention → reconstruction;
* string-level backends (LLM with ``mode="string"``, chosen explicitly) go through
  ``predict_text()`` and their sentence output is returned verbatim, with a
  derived token view attached for alignment and provenance.
"""

from __future__ import annotations

import json
import logging
import unicodedata
from dataclasses import replace
from typing import Optional, Sequence

from mlnorm.backend import (
    DELETION_SOURCE, Backend, BackendContractError, Candidate, Context,
    PredictOptions, SlotSource, TextPrediction, TokenPrediction,
    apply_abstention, exports_score_kind, make_backend, validate_predictions,
    validate_text_predictions,
)
from mlnorm.models import (
    SCORE_CONVENTION, SLOT_STATUS_OK, Alignment, NormalizationResult, NormalizedToken, Token,
)
from mlnorm.profiles import LangProfile, get_profile
from mlnorm.protection import is_identifier
from mlnorm.tokenization import tokenize, tokenize_from_gold
from mlnorm.reconstruction import classify_ops, reconstruct_normalized

logger = logging.getLogger(__name__)

# Unicode categories treated as strippable punctuation/symbols
_STRIP_CATEGORIES = frozenset(("P", "S"))  # Punctuation, Symbol


def _is_protected_token(token: str) -> bool:
    """
    True when *token* is an identifier that must be passed through as-is:
    a handle, hashtag, URL or e-mail address — the whole slot, or wrapped in
    plain punctuation (``(@u)``, ``"#u"``, ``<u@u.com>``). See
    :mod:`mlnorm.protection` for the forms recognized.

    Judged on the whole slot, not searched inside it: ``d@mn``, ``amig@s``
    and ``t.i.`` are words, not identifiers.

    ``protect_tokens=True`` means **copy**, not merely "do not strip": a handle
    that the dictionary happens to have a mapping for (``@u → @other``) must
    still survive unchanged, otherwise protection would depend on which
    dictionary was loaded.
    """
    return is_identifier(token)


def _split_punct(token: str) -> tuple[str, str, str]:
    """
    Split a token into (prefix_punct, core, suffix_punct).

    Strips leading and trailing characters whose Unicode general category
    starts with P (punctuation) or S (symbol). Characters inside the core
    (e.g. apostrophe in "don't", hyphen in "well-known") are preserved.

    Examples::

        "Trung,"   → ("", "Trung", ",")
        "(hello)"  → ("(", "hello", ")")
        "don't"    → ("", "don't", "")
        ","        → (",", "", "")
        "hello"    → ("", "hello", "")
        ""hello""  → ("“", "hello", "”")

    Returns:
        (prefix, core, suffix) where prefix + core + suffix == token.
    """
    start = 0
    while start < len(token) and unicodedata.category(token[start])[0] in _STRIP_CATEGORIES:
        start += 1
    end = len(token)
    while end > start and unicodedata.category(token[end - 1])[0] in _STRIP_CATEGORIES:
        end -= 1
    return token[:start], token[start:end], token[end:]


def _finalize_alignment(
    alignment: list[dict],
    sentences: list[list[str]],
    normalized: list[list[str]],
    clean_sentences: list[list[str]],
) -> None:
    """
    Rewrite alignment records in place so they describe the real input/output.

    Records are produced from the *stripped* tokens, before punctuation is
    reattached, so on their own they misreport both ends of the mapping: a
    token given as ``u!`` and emitted as ``you!`` appears as ``u`` → ``you``.

    After this pass each entry carries:

    ``raw``     the token as the caller supplied it
    ``core``    the stripped form the backend actually saw (only when it differs)
    ``norm``    the token as the caller receives it, punctuation reattached
    ``changed`` whether ``raw`` differs from ``norm``

    ``score``, ``backend``, ``candidate_source`` and ``abstained`` are left as
    the backend reported them — they describe the decision about the core.
    """
    for record in alignment:
        si = record.get("sentence_idx")
        if not isinstance(si, int) or si >= len(sentences):
            continue
        raw_sent = sentences[si]
        out_sent = normalized[si]
        core_sent = clean_sentences[si]
        for entry in record.get("tokens", []):
            ti = entry.get("raw_idx")
            if not isinstance(ti, int) or ti >= len(raw_sent):
                continue
            original = raw_sent[ti]
            final = out_sent[ti] if ti < len(out_sent) else entry.get("norm", "")
            core = core_sent[ti] if ti < len(core_sent) else original
            entry["raw"] = original
            if core != original:
                entry["core"] = core
            entry["norm"] = final
            entry["changed"] = original != final


def _build_alignment_records(
    sentences: list[list[Token]],
    predictions: list[list["TokenPrediction"]],  # noqa: F821
    sentence_offset: int = 0,
    with_score_kind: bool = False,
) -> list[dict]:
    """
    Build per-sentence alignment dicts from raw tokens and predictions.

    Includes provenance fields (``backend``, ``candidate_source``,
    ``score``, ``abstained``) so that downstream analysis can trace
    each token's normalization back to its decision source.

    Returns a list of dicts, one per sentence::

        {"sentence_idx": N, "tokens": [
            {"raw_idx": 0, "raw": "ạmo", "norm": "Mạo", "changed": true,
             "score": 0.95, "backend": "ufal",
             "candidate_source": "model", "abstained": false},
            ...
        ]}

    *with_score_kind* adds ``score_kind`` after ``score`` in every entry
    (``Backend.exports_score_kind``).
    """
    records: list[dict] = []
    for si, (sent_tokens, sent_preds) in enumerate(zip(sentences, predictions)):
        token_entries: list[dict] = []
        for pred in sent_preds:
            idx = pred.token_index
            raw = sent_tokens[idx].text if idx < len(sent_tokens) else ""
            norm = pred.output
            # Determine candidate_source
            if pred.abstained:
                source = "abstention"
            elif pred.candidates:
                source = pred.candidates[0].source
            else:
                source = ""
            entry = {
                "raw_idx": idx,
                "raw": raw,
                "norm": norm,
                "changed": raw != norm,
                "score": round(pred.score, 4),
                **({"score_kind": pred.score_kind} if with_score_kind else {}),
                "backend": pred.backend,
                "candidate_source": source,
                "abstained": pred.abstained,
            }
            # Only present for a recorded generation failure, so records of
            # every prediction the model made keep their shape.
            failure = getattr(pred, "generation_failure", None)
            if failure is not None:
                entry["generation_failure"] = failure
            token_entries.append(entry)
        records.append({
            "sentence_idx": sentence_offset + si,
            "tokens": token_entries,
        })
    return records


def _join_sentence_texts(
    texts: list[str],
    sentences: list[list[Token]],
    profile: LangProfile,
) -> tuple[str, list[tuple[int, int]]]:
    """
    Join per-sentence strings back into one document string.

    Used by the string-level path, where each sentence's text comes from the
    backend verbatim. The separator between two sentences follows the input:
    a space when the preceding sentence's last token had ``space_after``,
    nothing otherwise (and never for spaceless scripts).

    Returns:
        ``(text, spans)`` where ``spans[i]`` is the ``(start, end)`` offset
        of sentence *i* inside *text*. Empty sentences get an empty span at
        the current cursor.
    """
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    prev_space_after = False

    for i, (text, sent_tokens) in enumerate(zip(texts, sentences)):
        if not text:
            spans.append((cursor, cursor))
        else:
            if parts and profile.uses_spaces and prev_space_after:
                parts.append(" ")
                cursor += 1
            parts.append(text)
            spans.append((cursor, cursor + len(text)))
            cursor += len(text)
        prev_space_after = bool(sent_tokens) and sent_tokens[-1].space_after

    return "".join(parts), spans


def _has_alnum(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def _reattach_punctuation(
    prefix: str, out: str, suffix: str, overlap_aware: bool,
) -> tuple[str, int, int]:
    """
    Put a slot's stripped RAW punctuation back around a changed prediction.

    Returns ``(value, prefix chars not re-added, suffix chars not re-added)``.

    Without *overlap_aware* (MFR, UFAL): ``prefix + out + suffix``.

    Boundary-overlap policy (*overlap_aware*, the LLM backend). The model was
    shown the core without its punctuation and may restore some of it
    itself; the pipeline must not add that part a second time, and must not
    take anything away from the prediction:

    * suffix — find the longest ``k`` such that *out* ends with the first
      ``k`` characters of the RAW suffix **and** the rest of *out* before them
      still holds a letter or digit (the prediction's word). Append only
      ``suffix[k:]``. RAW ``e.a.`` (core ``e.a``), out ``e.a.`` → ``e.a.``;
      RAW ``e.a.,`` → ``e.a.,``.
    * prefix — likewise the longest ``k`` such that *out* starts with the last
      ``k`` characters of the RAW prefix and the part of *out* after them
      (up to a reproduced suffix) holds a letter or digit. Prepend only
      ``prefix[:-k]``.
    * otherwise the whole affix is put back, as before: RAW ``(u).``, out
      ``-you`` → ``(-you).``; a prediction with no letter or digit (``:)``,
      ``...``) is kept whole and gets the whole affix, since nothing shows
      which of its characters would be a restoration.

    *out* itself is never cut: punctuation the model wrote — at either end,
    repeated, or inside the token — stays. Deleted and kept (COPY) slots and
    protected tokens never reach this function.
    """
    if not overlap_aware:
        return prefix + out + suffix, 0, 0
    kept_s = 0
    for k in range(len(suffix), 0, -1):
        if out.endswith(suffix[:k]) and _has_alnum(out[:len(out) - k]):
            kept_s = k
            break
    body_end = len(out) - kept_s
    kept_p = 0
    for k in range(len(prefix), 0, -1):
        if out.startswith(prefix[len(prefix) - k:]) and _has_alnum(out[k:body_end]):
            kept_p = k
            break
    return prefix[:len(prefix) - kept_p] + out + suffix[kept_s:], kept_p, kept_s


def _check_traceable(backend: Backend) -> None:
    """Refuse, before inference, a backend whose run cannot be traced."""
    from mlnorm.llm_trace import LlmTraceError
    if getattr(backend, "name", None) != "llm":
        raise LlmTraceError(
            f"--llm-trace-dir traces the LLM backend only; backend "
            f"{getattr(backend, 'name', type(backend).__name__)!r} would run "
            f"untraced.")
    problem = backend.trace_support_error()
    if problem:
        raise LlmTraceError(problem)


def _trace_sentences(trace, sentences, ids, sub_map, token_sentences,
                     punct_map, protected, options: dict) -> None:
    """One ``sentence`` event per input sentence, before inference."""
    for si, sent in enumerate(sentences):
        fragments = [(sub, start, end) for sub, (orig, start, end)
                     in enumerate(sub_map) if orig == si and end > start]
        slots = []
        for ti, raw in enumerate(sent):
            where = next(((n, sub, start) for n, (sub, start, end)
                          in enumerate(fragments) if start <= ti < end), None)
            prefix, suffix = punct_map[si][ti] if punct_map is not None else ("", "")
            slots.append({
                "id": ti, "raw": raw,
                "backend_text": (token_sentences[where[1]][ti - where[2]].text
                                 if where is not None else None),
                "prefix": prefix, "suffix": suffix,
                "caller_protected": protected is not None and ti in protected[si],
                "fragment": where[0] if where is not None else None,
            })
        trace.emit(
            "sentence", sid=ids[si], raw=list(sent), slots=slots,
            fragments=[{"fragment": n, "slot_range": [start, end - 1]}
                       for n, (_sub, start, end) in enumerate(fragments)],
            options=options,
        )


def _accepts_keyword(func, name: str) -> bool:
    """
    Whether *func* can be called with the keyword argument *name*: a
    parameter of that name that may be passed by keyword, or ``**kwargs``.
    A positional-only parameter of the same name does not count.
    """
    import inspect
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    param = params.get(name)
    if param is not None and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
        return True
    # **kwargs takes the keyword whatever the parameter is called — even
    # ``**force_token_mode``.
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


class Normalizer:
    """
    End-to-end multilingual lexical normalizer (§10.2).

    Accepts a raw user-generated string and returns a normalized string,
    optionally with word-level alignment and edit trace.

    Usage:
        nz = Normalizer(lang="en", backend="ufal")
        result = nz.normalize("u wanna go?")
        print(result.text)  # "you want to go?"

        # Rich output
        result = nz.normalize("u wanna go?", return_alignment=True)
        print(result.tokens)   # per-token detail
        print(result.alignment)  # character-level spans

        # Batch — one fused backend call per language, not one per text
        results = nz.normalize_batch(["u wanna go?", "im gr8"])

        # Document — same fusion, plus cross-sentence Context for backends
        # that declare supports_document_context
        results = nz.normalize_document(paragraph_lines)

        # Pluggable backends: every Normalizer names its backend
        nz = Normalizer(lang="en", backend="ufal")       # ByT5 models
        nz = Normalizer(lang="en", backend="mfr")        # MFR baseline

    Args:
        lang: Language code (e.g. "en", "vi"), or "auto" to detect the
            language of each input (needs the ``auto`` extra). Required.
        bias: Conservativeness bias (>1 = keep originals, <1 = normalize more).
        casing: Casing mode ("faithful" or "restore").
        device: Torch device ("cpu", "cuda", etc.). Auto-detected if None.
        batch_size: Batch size for model inference.
        model_map: Mapping from profile model IDs to actual HF paths or local paths.
        cache_dir: Directory for caching downloaded models.
        merge_repair: Whether to enable the merge-repair heuristic (§9.5).
        enhance: Whether to apply rule-based cleanup after postprocessing.
        backend: Backend name ("ufal", "mfr", "llm", "cascade"). Required,
            keyword-only: there is no default backend.
        backend_config: Additional backend-specific configuration dict.
        abstain_below: Score threshold for abstention — if the top
            candidate's score is below this value, keep the original token.
            ``None`` (default) disables the threshold.
        abstain_margin: Minimum margin between the top candidate's score
            and the copy (identity) score. If the margin is smaller, the
            original token is kept. ``None`` (default) disables the margin.
            Requires a backend that reports an identity score; on backends
            that do not, the margin is skipped with a warning instead of
            being compared against a fabricated zero.
        return_candidates: Keep runner-up candidates on each result token
            (``NormalizedToken.alternatives``). Off by default, which also
            keeps backends from carrying whole beam lists around.
        validate_backend_output: Check every backend result against the
            predict() contract (default on). Disable only for a backend you
            trust and profile as hot; a violation then silently truncates or
            mis-assigns output instead of raising.
    """

    def __init__(
        self,
        lang: str,
        *,
        bias: Optional[float] = None,
        casing: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: int = 32,
        model_map: Optional[dict[str, str]] = None,
        cache_dir: Optional[str] = None,
        merge_repair: bool = False,
        enhance: bool = False,
        backend: str,
        backend_config: Optional[dict] = None,
        abstain_below: Optional[float] = None,
        abstain_margin: Optional[float] = None,
        return_candidates: bool = False,
        validate_backend_output: bool = True,
    ):
        # Both choices are the caller's: a missing language is not guessed
        # and a missing backend is not defaulted to one that needs PyTorch.
        if not isinstance(lang, str) or not lang.strip():
            raise ValueError(
                f"Normalizer needs a language: pass lang='en' (a language "
                f"code) or lang='auto' to detect it; got {lang!r}."
            )
        if not isinstance(backend, str) or not backend.strip():
            raise ValueError(
                f"Normalizer needs a backend: pass backend='mfr', 'ufal', "
                f"'llm' or 'cascade'; got {backend!r}."
            )
        self.default_lang = lang
        self.bias = bias
        self.casing = casing
        self.merge_repair = merge_repair
        self.enhance = enhance
        self.abstain_below = abstain_below
        self.abstain_margin = abstain_margin
        self.return_candidates = return_candidates
        self.validate_backend_output = validate_backend_output

        # Backend setup
        self._backend_name = backend
        self._backend_config = backend_config or {}
        self._backend: Optional[Backend] = None
        self._built_backend_kwargs: Optional[dict] = None

        # Legacy UFAL params — forwarded to backend_config when backend="ufal"
        self._device = device
        self._batch_size = batch_size
        self._model_map = model_map
        self._cache_dir = cache_dir

    def _backend_kwargs(self) -> dict:
        """The keyword arguments the backend is (or will be) constructed with."""
        cfg = dict(self._backend_config)

        # Forward legacy UFAL constructor params into backend config
        if self._backend_name == "ufal":
            cfg.setdefault("device", self._device)
            cfg.setdefault("batch_size", self._batch_size)
            cfg.setdefault("model_map", self._model_map)
            cfg.setdefault("cache_dir", self._cache_dir)
            cfg.setdefault("enhance", self.enhance)
        elif self._backend_name == "llm":
            cfg.setdefault("batch_sentences", self._batch_size)
        return cfg

    def _ensure_backend(self) -> Backend:
        """Lazily initialize the backend."""
        if self._backend is None:
            kwargs = self._backend_kwargs()
            self._backend = make_backend(self._backend_name, **kwargs)
            # A copy of what the backend was built with, for a checkpoint
            # binding (mlnorm.checkpoint.api_identity): the caller's
            # backend_config may be changed afterwards, which the built
            # backend never sees.
            try:
                self._built_backend_kwargs = json.loads(json.dumps(
                    kwargs, ensure_ascii=False, sort_keys=True, default=str))
            except (TypeError, ValueError):
                self._built_backend_kwargs = None

        return self._backend

    def _resolve_profile(
        self,
        lang: Optional[str] = None,
        context_unit: Optional[str] = None,
        text: Optional[str] = None,
    ) -> LangProfile:
        """Resolve language to a LangProfile (§5).

        When *lang* is ``"auto"``, uses ``langdetect`` to identify the
        language from *text*.  Raises ``ValueError`` if *text* is not
        provided or detection fails.
        """
        lang = lang or self.default_lang

        if lang == "auto":
            if not text:
                raise ValueError(
                    "lang='auto' requires input text for detection. "
                    "Please specify a language code explicitly (e.g. lang='en')."
                )
            from mlnorm.lang_detect import detect_language
            lang = detect_language(text)

        return get_profile(lang, bias=self.bias, casing=self.casing,
                           context_unit=context_unit)

    def _make_predict_options(
        self, *, force_token_mode: bool = False, strict: bool = True,
        backend: Optional[Backend] = None,
    ) -> PredictOptions:
        """
        Build PredictOptions from the Normalizer's settings.

        With *backend*, its ``resolve_token_abstention()`` has the last word
        on the abstention that applies to its token-level predictions — for
        the LLM, the CLI/API value takes precedence over its YAML
        ``abstain_below``, and an unusable setting is refused here, before
        any inference. Other backends leave the options as they are.
        """
        options = PredictOptions(
            bias=self.bias,
            return_candidates=self.return_candidates,
            abstain_below=self.abstain_below,
            abstain_margin=self.abstain_margin,
            force_token_mode=force_token_mode,
            strict=strict,
        )
        # A class-level declaration (Backend.resolve_token_abstention): read
        # from the class, so a stand-in object cannot answer in its place.
        resolve = getattr(type(backend), "resolve_token_abstention", None)
        return resolve(backend, options) if callable(resolve) else options

    @staticmethod
    def _check_backend_supports(backend: Backend, lang: str) -> None:
        """Validate that the backend supports the requested language."""
        if not backend.supports(lang):
            supported = backend.capabilities.languages
            raise ValueError(
                f"Backend '{backend.name}' does not support language "
                f"'{lang}'. Supported: {sorted(supported)}"
            )

    # ------------------------------------------------------------------
    # Backend invocation (contract-checked)
    # ------------------------------------------------------------------

    @staticmethod
    def _slice_context(
        context: Optional[Context], call_index: int,
    ) -> Optional[Context]:
        """
        Narrow a Context to a single sentence of the current call.

        Used when a backend declares ``batchable=False`` and the call must
        be split: each one-sentence call still needs to know where it sits
        in the document, or the split would silently drop the context.
        """
        if context is None:
            return None
        position = context.position_of(call_index)
        return Context(
            doc_sentences=context.doc_sentences,
            sentence_index=position,
            sentence_positions=(position,) if position is not None else None,
        )

    def _predict_tokens(
        self,
        backend: Backend,
        sentences: list[list[Token]],
        lang: str,
        options: PredictOptions,
        context: Optional[Context] = None,
    ) -> list[list[TokenPrediction]]:
        """
        Call ``backend.predict()`` and validate its output (§3.2).

        Validation runs at the backend boundary so that a contract
        violation — a short prediction list, a stray ``token_index``, an
        empty candidate list — is reported against the backend that caused
        it, instead of silently truncating the reconstructed text or
        raising a bare ``IndexError`` several stages later.

        Backends that declare ``batchable=False`` are called one sentence at
        a time; pooling would hand them input they said they cannot take.
        """
        def call(batch, opts, ctx):
            # Context is only passed when there is one, so backends written
            # against the three-argument signature keep working.
            if ctx is not None:
                return backend.predict(batch, lang, opts, ctx)
            return backend.predict(batch, lang, opts)

        if backend.capabilities.batchable or len(sentences) <= 1:
            predictions = call(sentences, options, context)
        else:
            predictions = []
            for i, sent in enumerate(sentences):
                predictions.extend(call(
                    [sent], options.for_sentences([i]),
                    self._slice_context(context, i),
                ))

        if self.validate_backend_output:
            predictions = validate_predictions(
                sentences, predictions, backend.name, options,
            )
        return predictions

    def _predict_text(
        self,
        backend: Backend,
        sentences: list[list[Token]],
        lang: str,
        options: PredictOptions,
        context: Optional[Context] = None,
    ) -> list[TextPrediction]:
        """
        Call ``backend.predict_text()`` and validate its output.

        Honours ``batchable=False`` the same way as ``_predict_tokens``.
        """
        if backend.capabilities.batchable or len(sentences) <= 1:
            predictions = backend.predict_text(sentences, lang, options, context)
        else:
            predictions = []
            for i, sent in enumerate(sentences):
                predictions.extend(backend.predict_text(
                    [sent], lang, options, self._slice_context(context, i),
                ))

        if self.validate_backend_output:
            predictions = validate_text_predictions(
                sentences, predictions, backend.name, options,
            )
        return predictions

    def _use_string_path(self, backend: Backend) -> bool:
        """Whether this backend's authoritative output is a whole sentence."""
        return backend.capabilities.granularity == "string"

    @staticmethod
    def _apply_abstention(
        sentences: list[list[Token]],
        predictions: list[list[TokenPrediction]],
        options: PredictOptions,
    ) -> None:
        """Apply shared abstention (§3.4) in place, uniformly across backends."""
        for si, sent_preds in enumerate(predictions):
            for pi, pred in enumerate(sent_preds):
                raw_text = sentences[si][pred.token_index].text
                predictions[si][pi] = apply_abstention(pred, raw_text, options)

    # ------------------------------------------------------------------
    # Lifecycle / preflight
    # ------------------------------------------------------------------

    def warmup(self, lang: Optional[str] = None) -> None:
        """Pre-load the backend and (optionally) language-specific resources.

        Without *lang*, only the backend object is constructed — cheap, but
        the first ``normalize()`` call still pays the cost of loading
        language-specific models or tables.

        With *lang*, also calls ``backend.load(lang)`` so that model
        download, GPU transfer, or table loading happens eagerly.

        Args:
            lang: Language code to preload (e.g. ``"en"``).  When ``None``,
                only the backend instance is created.
        """
        backend = self._ensure_backend()
        if lang is None:
            return
        if lang == "auto":
            # "auto" is a detection setting, not a language: there is no
            # checkpoint, dictionary or profile by that name. Passing it
            # through would fail inside backend.load() with an unsupported
            # language error, hiding what was actually asked for.
            logger.info(
                "warmup(lang='auto'): nothing to preload — the language is "
                "resolved per call, so resources load on first use."
            )
            return
        backend.load(lang)

    def check_requirements(
        self,
        lang: Optional[str] = None,
        *,
        input_is_tokenized: bool = False,
        force_token_mode: bool = False,
    ) -> None:
        """
        Verify that this configuration's optional dependencies are installed.

        The core package deliberately ships without heavy dependencies, so
        ``backend="ufal"`` needs ``mlnorm-kit[ufal]`` (PyTorch),
        ``lang="auto"`` needs ``mlnorm-kit[auto]`` (langdetect), and Thai or
        Japanese need their segmenters. Calling this first turns "crash
        after reading a 10k-line file" into an immediate, actionable error
        naming the exact install command.

        Checks, in order: language detection (when the language is
        ``"auto"``), else the language's profile (an unknown code is refused)
        and, for raw text, its tokenizer; that the backend supports the
        language; and the backend's own dependencies.

        Args:
            lang: Language to check. Defaults to the Normalizer's language.
                The tokenizer check is skipped when the language resolves to
                ``"auto"``, since the tokenizer is not known until detection
                runs.
            input_is_tokenized: Set for callers that pass pre-tokenized input
                (:meth:`normalize_tokens`, :meth:`normalize_oracle`). Those
                paths never run a segmenter, so requiring one would demand an
                install that the run cannot use — Japanese and Thai are the
                cases where this bites. Backend and language-detection checks
                still apply.
            force_token_mode: Set for callers that will use the token-slot
                protocol whatever the backend's own mode
                (:meth:`normalize_tokens`), so the backend checks what that
                protocol needs — for the LLM, the model's token limits.
                Forwarded only to a backend whose ``check_requirements``
                takes it; distinct from *input_is_tokenized*, which is about
                the segmenter.

        Raises:
            ImportError: With the ``pip install`` command needed.
            ValueError: An unknown language, a language the backend does not
                support, or a backend configuration the run cannot use (e.g.
                LLM token mode without the model's limits).
        """
        effective = lang or self.default_lang
        profile = None
        if effective == "auto":
            from mlnorm.lang_detect import _check_langdetect
            _check_langdetect()
        else:
            # An unknown language is refused here, also for pre-tokenized
            # input, rather than once the input is being read.
            profile = get_profile(effective, bias=self.bias, casing=self.casing)
            if not input_is_tokenized:
                from mlnorm.tokenization import check_tokenizer_requirements
                check_tokenizer_requirements(profile)

        backend = self._ensure_backend()
        if profile is not None:
            self._check_backend_supports(backend, profile.lang)
        check = getattr(backend, "check_requirements", None)
        if callable(check):
            # Each extra is passed only to a backend that takes it, so a
            # plugin's older check_requirements() keeps working.
            kwargs: dict = {}
            if force_token_mode and _accepts_keyword(check, "force_token_mode"):
                kwargs["force_token_mode"] = True
            # A backend whose usable configuration depends on the language
            # (UFAL: the checkpoint and its declared convention) checks it here,
            # before any input is read.
            if profile is not None and _accepts_keyword(check, "lang"):
                kwargs["lang"] = profile.lang
            check(**kwargs)

    # ------------------------------------------------------------------
    # Single-string normalization
    # ------------------------------------------------------------------

    def normalize(
        self,
        text: str,
        *,
        lang: Optional[str] = None,
        return_alignment: bool = False,
        context_unit: Optional[str] = None,
        collect_alignment: Optional[list] = None,
        sentence_offset: int = 0,
        context: Optional[Context] = None,
    ) -> NormalizationResult:
        """
        Normalize a single raw string (§10.2).

        Args:
            text: Raw input string.
            lang: Override language code for this call.
            return_alignment: Whether to compute input→output alignments.
            context_unit: Override profile context_unit (e.g. ``"sentence"``
                to split long text into individual sentences).
            collect_alignment: If a list is passed, per-sentence alignment
                dicts are appended (token-level decisions before
                reconstruction).
            sentence_offset: Starting sentence index for alignment records.
            context: Optional document ``Context`` for backends that declare
                ``supports_document_context``. Normally supplied by
                ``normalize_document()`` rather than by hand.

        Returns:
            NormalizationResult with normalized text, tokens, and optional alignment.
        """
        profile = self._resolve_profile(lang, context_unit=context_unit, text=text)
        backend = self._ensure_backend()
        self._check_backend_supports(backend, profile.lang)

        sentences = tokenize(text, profile)
        if not any(sentences):
            return NormalizationResult(text="", lang=profile.lang)

        options = self._make_predict_options(backend=backend)

        if self._use_string_path(backend):
            text_preds = self._predict_text(
                backend, sentences, profile.lang, options, context,
            )
            return self._assemble_string_result(
                profile, sentences, text_preds, backend,
                return_alignment=return_alignment,
                collect_alignment=collect_alignment,
                sentence_offset=sentence_offset,
            )

        predictions = self._predict_tokens(
            backend, sentences, profile.lang, options, context,
        )
        self._apply_abstention(sentences, predictions, options)
        return self._assemble_token_result(
            profile, sentences, predictions,
            return_alignment=return_alignment,
            collect_alignment=collect_alignment,
            sentence_offset=sentence_offset,
        )

    # ------------------------------------------------------------------
    # Result assembly
    # ------------------------------------------------------------------

    def _assemble_token_result(
        self,
        profile: LangProfile,
        sentences: list[list[Token]],
        predictions: list[list[TokenPrediction]],
        *,
        return_alignment: bool = False,
        collect_alignment: Optional[list] = None,
        sentence_offset: int = 0,
    ) -> NormalizationResult:
        """Stage 5 for token-level backends: reconstruct text from tokens."""
        if collect_alignment is not None:
            collect_alignment.extend(
                _build_alignment_records(
                    sentences, predictions, sentence_offset,
                    with_score_kind=exports_score_kind(self._ensure_backend()))
            )

        all_tokens: list[Token] = []
        for sent in sentences:
            all_tokens.extend(sent)

        flat_outputs: list[str] = []
        flat_scores: list[float] = []
        flat_kinds: list[Optional[str]] = []
        flat_backends: list[str] = []
        flat_sources: list[str] = []
        flat_abstained: list[bool] = []
        flat_alternatives: list[list[Candidate]] = []
        for sent_preds in predictions:
            for pred in sent_preds:
                flat_outputs.append(pred.output)
                flat_scores.append(pred.score)
                flat_kinds.append(pred.score_kind)
                flat_backends.append(pred.backend)
                flat_abstained.append(pred.abstained)
                flat_alternatives.append(pred.alternatives)
                # candidate_source: abstention overrides the original source
                if pred.abstained:
                    flat_sources.append("abstention")
                elif pred.candidates:
                    flat_sources.append(pred.candidates[0].source)
                else:
                    flat_sources.append("")

        result = reconstruct_normalized(
            tokens=all_tokens,
            outputs=flat_outputs,
            scores=flat_scores,
            profile=profile,
            merge_repair=self.merge_repair,
            return_alignment=return_alignment,
            backends=flat_backends,
            candidate_sources=flat_sources,
            abstained=flat_abstained,
            alternatives=flat_alternatives if self.return_candidates else None,
            score_kinds=flat_kinds,
        )
        result.text_source = "reconstruction"
        result.alignment_fidelity = "native"
        return result

    def _assemble_string_result(
        self,
        profile: LangProfile,
        sentences: list[list[Token]],
        text_preds: list[TextPrediction],
        backend: Backend,
        *,
        return_alignment: bool = False,
        collect_alignment: Optional[list] = None,
        sentence_offset: int = 0,
    ) -> NormalizationResult:
        """
        Stage 5 for string-level backends: keep the backend's text verbatim.

        The backend rewrote each sentence as free text — it may have
        re-spaced, re-punctuated, or reordered it. Rebuilding that from the
        derived tokens would re-impose the *input's* spacing and corrupt
        correct output (``"Hey! Are you there?"`` → ``"Hey!Are you there?"``),
        so the sentence strings are joined as-is and the token view is
        attached alongside, flagged as derived.
        """
        texts = [tp.text for tp in text_preds]
        text, spans = _join_sentence_texts(texts, sentences, profile)

        fidelity = "unavailable"
        if text_preds:
            # Worst fidelity across sentences (they share a backend, so this
            # is normally uniform).
            order = {"native": 0, "derived": 1, "unavailable": 2}
            fidelity = max(
                (tp.alignment_fidelity for tp in text_preds),
                key=lambda f: order.get(f, 2),
            )

        derived: list[list[TokenPrediction]] = [
            tp.derived_tokens for tp in text_preds
        ]
        has_tokens = any(derived)

        if collect_alignment is not None and has_tokens:
            collect_alignment.extend(
                _build_alignment_records(
                    sentences, derived, sentence_offset,
                    with_score_kind=exports_score_kind(backend))
            )

        tokens: list[NormalizedToken] = []
        alignment = []
        if has_tokens:
            for si, (sent_tokens, sent_preds) in enumerate(zip(sentences, derived)):
                if not sent_preds:
                    continue
                sent_tokens_out = classify_ops(
                    sent_tokens,
                    [p.output for p in sent_preds],
                    [p.score for p in sent_preds],
                    profile,
                    backends=[p.backend for p in sent_preds],
                    candidate_sources=[
                        p.candidates[0].source if p.candidates else ""
                        for p in sent_preds
                    ],
                    abstained=[p.abstained for p in sent_preds],
                    alternatives=(
                        [p.alternatives for p in sent_preds]
                        if self.return_candidates else None
                    ),
                    score_kinds=[p.score_kind for p in sent_preds],
                )
                tokens.extend(sent_tokens_out)
                if return_alignment:
                    alignment.extend(
                        self._derived_alignment(
                            sent_tokens_out, texts[si], spans[si],
                        )
                    )

        return NormalizationResult(
            text=text,
            lang=profile.lang,
            tokens=tokens,
            alignment=alignment,
            text_source="backend",
            alignment_fidelity=fidelity,
        )

    @staticmethod
    def _derived_alignment(
        normalized_tokens: list[NormalizedToken],
        sentence_text: str,
        span: tuple[int, int],
    ) -> list:
        """
        Locate each derived token's output inside the backend's sentence text.

        Best-effort by construction — the offsets are only as good as the
        aligner that produced the token view, which is why the result is
        labelled ``alignment_fidelity="derived"``. Offsets always refer to
        the final output string.
        """
        out: list[Alignment] = []
        base, end = span
        cursor = 0
        for nt in normalized_tokens:
            if nt.output == "":
                continue
            found = sentence_text.find(nt.output, cursor)
            if found == -1:
                continue  # aligner text not present verbatim — skip the span
            out_start = base + found
            out_end = min(out_start + len(nt.output), end)
            cursor = found + len(nt.output)
            out.append(Alignment(
                src_start=nt.source[0].start,
                src_end=nt.source[-1].end,
                out_start=out_start,
                out_end=out_end,
                op=nt.op,
            ))
        return out

    # ------------------------------------------------------------------
    # Batch / document normalization
    # ------------------------------------------------------------------

    def normalize_batch(
        self,
        texts: list[str],
        *,
        lang: Optional[str] = None,
        return_alignment: bool = False,
        context_unit: Optional[str] = None,
        collect_alignment: Optional[list] = None,
        sentence_offset: Optional[int] = None,
    ) -> list[NormalizationResult]:
        """
        Normalize a list of strings with fused backend calls (§10.2).

        All texts are tokenized first, grouped by resolved language profile,
        and each group's sentences are sent to the backend in **one**
        ``predict()`` call. That is what makes this different from calling
        ``normalize()`` in a loop: GPU backends batch across texts, and the
        LLM backend's per-call sentence batching (``batch_sentences``)
        actually engages instead of degenerating into one API request per
        text.

        Results are returned in input order regardless of grouping.

        Args:
            texts: List of raw input strings.
            lang: Language code (applied to all strings; ``"auto"`` detects
                per text, which is what creates multiple groups).
            return_alignment: Whether to compute alignments.
            context_unit: Override profile context_unit.
            collect_alignment: If a list is passed, per-sentence alignment
                dicts are appended in input order, numbered consecutively
                across the whole batch — and continuing from any records
                already in the list, so chunked callers stay consecutive.
            sentence_offset: First ``sentence_idx`` to assign. Defaults to
                continuing from ``len(collect_alignment)``.

        Returns:
            List of NormalizationResult, one per input string.
        """
        return self._normalize_many(
            texts, lang=lang, return_alignment=return_alignment,
            context_unit=context_unit, document=False,
            collect_alignment=collect_alignment,
            sentence_offset=sentence_offset,
        )

    def normalize_document(
        self,
        texts: list[str],
        *,
        lang: Optional[str] = None,
        return_alignment: bool = False,
        context_unit: Optional[str] = None,
        collect_alignment: Optional[list] = None,
        sentence_offset: Optional[int] = None,
        history: Optional[list] = None,
    ) -> list[NormalizationResult]:
        """
        Normalize consecutive pieces of **one document**.

        Identical to ``normalize_batch()`` in batching and return shape, but
        the sentences are treated as a continuous document: backends that
        declare ``supports_document_context`` receive a ``Context`` carrying
        every sentence of the document and the position of the current call
        inside it, so they can disambiguate using neighbouring sentences
        (e.g. resolving an abbreviation from the previous sentence).

        Backends without that capability are unaffected — they receive no
        Context, so their prompts and outputs are unchanged.

        Args:
            texts: Document pieces (lines, paragraphs, or turns), in order.
            lang: Language code for the document.
            return_alignment: Whether to compute alignments.
            context_unit: Override profile context_unit.
            collect_alignment: If a list is passed, per-sentence alignment
                dicts are appended in document order.

        Returns:
            List of NormalizationResult, one per input piece, in order.
        """
        return self._normalize_many(
            texts, lang=lang, return_alignment=return_alignment,
            context_unit=context_unit, document=True,
            collect_alignment=collect_alignment,
            sentence_offset=sentence_offset,
            history=history,
        )

    def _normalize_many(
        self,
        texts: list[str],
        *,
        lang: Optional[str],
        return_alignment: bool,
        context_unit: Optional[str],
        document: bool,
        collect_alignment: Optional[list] = None,
        sentence_offset: Optional[int] = None,
        history: Optional[list[list[Token]]] = None,
        collect_document_sentences: Optional[list] = None,
    ) -> list[NormalizationResult]:
        """
        Shared implementation of normalize_batch() / normalize_document().

        Args:
            sentence_offset: First ``sentence_idx`` to assign in
                *collect_alignment*. ``None`` continues from the records
                already in that list, so a caller that normalizes a file in
                chunks and appends to one list gets consecutive numbering
                instead of each chunk restarting at 0.
            history: Document sentences processed before this call. Used to
                build the ``Context`` so document context survives chunking.
            collect_document_sentences: If a list is passed, this call's
                sentences are appended to it in document order, so a
                ``DocumentSession`` can carry them into the next call.
        """
        if not texts:
            return []

        backend = self._ensure_backend()
        options = self._make_predict_options(backend=backend)
        string_path = self._use_string_path(backend)

        # --- Stage 1+2: resolve profile and tokenize every input ----------
        prepared: list[tuple[Optional[LangProfile], list[list[Token]]]] = []
        for text in texts:
            profile = self._resolve_profile(lang, context_unit=context_unit, text=text)
            self._check_backend_supports(backend, profile.lang)
            sentences = tokenize(text, profile)
            if not any(sentences):
                prepared.append((profile, []))
            else:
                prepared.append((profile, sentences))

        # --- Document view: every sentence of this call, in reading order,
        # preceded by whatever earlier calls already processed. Grouping by
        # language below reorders the backend calls but never this view, so
        # a backend always sees the true document.
        want_context = document and backend.capabilities.supports_document_context
        doc_sentences: list[list[Token]] = list(history or []) if want_context else []
        doc_position: dict[int, list[int]] = {}  # text_idx -> positions
        for idx, (_profile, sentences) in enumerate(prepared):
            if want_context:
                positions = []
                for sent in sentences:
                    positions.append(len(doc_sentences))
                    doc_sentences.append(sent)
                doc_position[idx] = positions
            if collect_document_sentences is not None:
                collect_document_sentences.extend(sentences)

        # --- Group by profile so one backend call serves many texts -------
        groups: dict[LangProfile, list[int]] = {}
        for idx, (profile, sentences) in enumerate(prepared):
            if not sentences:
                continue
            groups.setdefault(profile, []).append(idx)

        results: list[Optional[NormalizationResult]] = [None] * len(texts)
        # Alignment records are collected per text and renumbered afterwards,
        # so grouping by language never reorders them.
        per_text_records: Optional[list[list[dict]]] = (
            [[] for _ in texts] if collect_alignment is not None else None
        )

        for profile, indices in groups.items():
            # Pool every sentence of the group into a single backend call.
            pooled: list[list[Token]] = []
            slices: list[tuple[int, int, int]] = []  # (text_idx, start, end)
            positions: list[int] = []
            for idx in indices:
                start = len(pooled)
                pooled.extend(prepared[idx][1])
                slices.append((idx, start, len(pooled)))
                if want_context:
                    positions.extend(doc_position[idx])

            context = (
                Context(
                    doc_sentences=doc_sentences,
                    sentence_index=positions[0] if positions else None,
                    sentence_positions=tuple(positions),
                )
                if want_context
                else None
            )

            if string_path:
                pooled_preds = self._predict_text(
                    backend, pooled, profile.lang, options, context,
                )
                for idx, start, end in slices:
                    results[idx] = self._assemble_string_result(
                        profile, prepared[idx][1], pooled_preds[start:end],
                        backend, return_alignment=return_alignment,
                        collect_alignment=(
                            per_text_records[idx] if per_text_records else None
                        ),
                    )
            else:
                pooled_preds = self._predict_tokens(
                    backend, pooled, profile.lang, options, context,
                )
                self._apply_abstention(pooled, pooled_preds, options)
                for idx, start, end in slices:
                    results[idx] = self._assemble_token_result(
                        profile, prepared[idx][1], pooled_preds[start:end],
                        return_alignment=return_alignment,
                        collect_alignment=(
                            per_text_records[idx] if per_text_records else None
                        ),
                    )

        # Empty inputs never reached the backend.
        for idx, (profile, sentences) in enumerate(prepared):
            if results[idx] is None:
                results[idx] = NormalizationResult(text="", lang=profile.lang)

        # Emit alignment records in input order with consecutive numbering,
        # continuing from whatever the caller collected earlier so that a
        # chunked run does not restart at 0 and produce duplicate indices.
        if per_text_records is not None:
            counter = (
                sentence_offset if sentence_offset is not None
                else len(collect_alignment)
            )
            for records in per_text_records:
                for record in records:
                    record["sentence_idx"] = counter
                    counter += 1
                    collect_alignment.append(record)

        return results  # type: ignore[return-value]

    def document_session(
        self,
        *,
        lang: Optional[str] = None,
        context_unit: Optional[str] = None,
        history_sentences: int = 8,
    ) -> "DocumentSession":
        """
        Open a session for normalizing one document in several calls.

        ``normalize_document()`` gives cross-sentence context only *within*
        one call. A file processed in chunks (as the CLI does, to bound
        memory) would otherwise restart the document at every chunk. A
        session keeps a rolling window of already-processed sentences and
        feeds it to each call's ``Context``, so document context — and
        consecutive alignment numbering — survive chunk boundaries.

        Usage::

            session = nz.document_session(lang="vi")
            for chunk in chunks:
                results = session.normalize(chunk)

        Args:
            lang: Language code for the document.
            context_unit: Override profile context_unit.
            history_sentences: How many preceding sentences to carry
                forward. Bounded so a long document does not grow prompts
                or memory without limit.

        Returns:
            A :class:`DocumentSession`.
        """
        return DocumentSession(
            self, lang=lang, context_unit=context_unit,
            history_sentences=history_sentences,
        )

    # ------------------------------------------------------------------
    # Pre-tokenized entry points
    # ------------------------------------------------------------------

    def normalize_oracle(
        self,
        raw_tokens: list[str],
        *,
        lang: Optional[str] = None,
    ) -> list[str]:
        """
        Oracle-mode normalization: given gold tokenization, return per-token outputs.

        Bypasses the front-end tokenizer (Stage 2) and uses the provided token list
        directly. Used for fidelity testing (§12.1 Check 1).

        Args:
            raw_tokens: Pre-tokenized word list from the gold .norm file.
            lang: Language code.

        Returns:
            List of output strings, one per input token.
        """
        profile = self._resolve_profile(lang, text=" ".join(raw_tokens))
        backend = self._ensure_backend()
        self._check_backend_supports(backend, profile.lang)
        options = self._make_predict_options(backend=backend)

        # Build Token objects from the gold word list
        sentences = tokenize_from_gold(raw_tokens, profile.uses_spaces)

        # Backend: predict (replaces Stages 3–4)
        predictions = self._predict_tokens(
            backend, sentences, profile.lang, options,
        )
        self._apply_abstention(sentences, predictions, options)

        # Return outputs in original order (flat list, one per input token)
        outputs: list[str] = []
        for sent_preds in predictions:
            for pred in sent_preds:
                outputs.append(pred.output)

        return outputs

    @staticmethod
    def _check_sentence_ids(
        sentence_ids: Optional[Sequence[int]], n_sentences: int,
    ) -> list[int]:
        """Validate caller-supplied sentence ids; default to positions."""
        if sentence_ids is None:
            return list(range(n_sentences))
        ids = list(sentence_ids)
        if len(ids) != n_sentences:
            raise ValueError(
                f"sentence_ids has {len(ids)} id(s) for {n_sentences} "
                f"sentence(s); pass one id per sentence."
            )
        for sid in ids:
            # bool is a subclass of int — reject it explicitly.
            if not isinstance(sid, int) or isinstance(sid, bool):
                raise ValueError(
                    f"sentence_ids must be ints, got {sid!r} "
                    f"({type(sid).__name__})."
                )
        if len(set(ids)) != len(ids):
            raise ValueError(
                "sentence_ids must be unique: a repeated id would give two "
                "sentences the same slot addresses."
            )
        return ids

    def normalize_tokens(
        self,
        sentences: list[list[str]],
        *,
        lang: Optional[str] = None,
        strip_punct: bool = False,
        split_sentences: bool = False,
        max_tokens: Optional[int] = None,
        protect_tokens: bool = False,
        build_alignment: bool = True,
        strict: bool = True,
        sentence_ids: Optional[Sequence[int]] = None,
        trace=None,
        slot_status: Optional[list] = None,
    ) -> tuple[list[list[str]], list[dict]]:
        """
        Normalize pre-tokenized sentences, bypassing the front-end tokenizer.

        Takes user-provided tokenization as-is — no re-tokenization. Each
        input sentence is a list of raw token strings; the output mirrors the
        same shape with normalized strings.

        Contract: ``len(output[i]) == len(input[i])`` for every sentence ``i``.

        A slot's output is its raw token when the backend kept the (stripped)
        token as it was, and ``""`` when the backend declared an explicit
        deletion (``DELETION_SOURCE``; only the LLM backend with
        ``allow_deletion``) — the whole slot goes, stripped punctuation
        included. Any other output gets the stripped punctuation back.

        Args:
            sentences: List of sentences, each a list of raw token strings.
            lang: Language code.
            strip_punct: If True, strip leading/trailing punctuation from each
                token before normalization and reattach after. This prevents
                attached punctuation (e.g. ``"Trung,"`` → strip ``,``,
                normalize ``"Trung"``, reattach ``,``) from degrading
                backend accuracy.
            split_sentences: If True, split long token lists into
                sub-sentences at sentence-ending punctuation (``.``, ``!``,
                ``?``) before normalization, then merge back. Keeps each
                model input within the byte budget.
            strict: Refuse to substitute a copy for work that did not happen —
                a sentence over *max_tokens*, or a backend that returned no
                prediction for a token. Legitimate copies are unaffected.
                Default True.
            max_tokens: If set, sentences (or sub-sentences after splitting)
                with more tokens than this limit are copied unchanged.
                Prevents OOM on unusually long sequences.
            sentence_ids: The caller's id for each sentence — the corpus
                ``sentence_idx`` when the runner has one. It addresses the
                sentence towards the backend (the LLM puts it on the wire) and
                is reported as ``sentence_id`` in the alignment. Defaults to the
                position in *sentences*. Must be unique ints.
            trace: A ``mlnorm.llm_trace.TraceBatch`` (``--llm-trace-dir``).
                Records each sentence's slots before inference and each
                slot's value after every shared stage; the LLM backend records
                its requests and responses under the same scope. Only the LLM
                backend can be traced: any other raises ``LlmTraceError``
                before inference. It never changes the result.
            slot_status: An empty list to fill with one list per sentence,
                one value per slot: ``"ok"``, or the generation failure the
                backend recorded for the slot instead of raising
                (``"invalid_utf8"``, ``"incomplete_generation"``; UFAL with
                ``generation_failures="record"`` or ``strict=False``). A slot
                whose output the model does not decide (a protected token) is
                ``"ok"``. It never changes the result.

        Returns:
            A tuple of ``(normalized_sentences, alignment_records)``:
              - ``normalized_sentences``: same shape as input, with normalized tokens.
              - ``alignment_records``: per-sentence dicts suitable for JSONL
                output. ``sentence_idx`` is the position in *sentences*;
                ``sentence_id`` (only when *sentence_ids* was given) is the
                caller's id.
        """
        ids = self._check_sentence_ids(sentence_ids, len(sentences))
        profile = self._resolve_profile(
            lang, text=" ".join(t for s in sentences for t in s),
        )
        backend = self._ensure_backend()
        self._check_backend_supports(backend, profile.lang)
        options = self._make_predict_options(
            force_token_mode=True, strict=strict, backend=backend,
        )
        if slot_status is not None:
            # The caller keeps a per-slot status, so a backend that records
            # generation failures in place of raising may do so here.
            options = replace(options, slot_status=True)
        if trace is not None:
            _check_traceable(backend)

        # Punctuation stripping: decompose each token into
        # (prefix_punct, core, suffix_punct) so the backend sees clean words.
        # Tokens to pass through untouched, whether or not punctuation is
        # being stripped: protection is about the identifier, not the stripper.
        protected: Optional[list[set[int]]] = None
        if protect_tokens:
            protected = [
                {ti for ti, tok in enumerate(sent) if _is_protected_token(tok)}
                for sent in sentences
            ]

        if strip_punct:
            punct_map: list[list[tuple[str, str]]] = []  # (prefix, suffix) per token
            clean_sentences: list[list[str]] = []
            for si, sent in enumerate(sentences):
                prefixes_suffixes: list[tuple[str, str]] = []
                clean_sent: list[str] = []
                for ti, tok in enumerate(sent):
                    if protected is not None and ti in protected[si]:
                        # Keep the identifier whole so the backend never sees a
                        # bare word where a handle was.
                        prefixes_suffixes.append(("", ""))
                        clean_sent.append(tok)
                        continue
                    prefix, core, suffix = _split_punct(tok)
                    prefixes_suffixes.append((prefix, suffix))
                    clean_sent.append(core)
                punct_map.append(prefixes_suffixes)
                clean_sentences.append(clean_sent)
        else:
            punct_map = None
            clean_sentences = sentences

        # Sentence splitting: split long token lists into sub-sentences.
        # We split based on the ORIGINAL tokens (before strip_punct) so
        # that sentence-ending punctuation like "." in "ok." is detected
        # even after the "." is stripped from the core.
        if split_sentences:
            # For each input sentence, produce sub-sentence slices
            sub_sentences: list[list[str]] = []  # flat list of sub-sentences (cleaned)
            # Map: (original_sent_idx, start_tok_idx, end_tok_idx)
            sub_map: list[tuple[int, int, int]] = []

            for si, orig_sent in enumerate(sentences):
                clean_sent = clean_sentences[si]
                # Find split points in original tokens
                boundaries: list[int] = []  # indices where sub-sentence ends (exclusive)
                for ti, tok in enumerate(orig_sent):
                    # Check if original token ends with sentence-ending punct
                    stripped = tok.rstrip()
                    if stripped and stripped[-1] in ".!?":
                        boundaries.append(ti + 1)

                if not boundaries or boundaries[-1] != len(orig_sent):
                    boundaries.append(len(orig_sent))

                start = 0
                for end in boundaries:
                    if start < end:
                        sub_sentences.append(clean_sent[start:end])
                        sub_map.append((si, start, end))
                    start = end
        else:
            sub_sentences = clean_sentences
            sub_map = [(si, 0, len(sent)) for si, sent in enumerate(sentences)]

        # Address every slot by (sentence id, original slot) now, before a
        # backend filters, batches or reorders anything, so an answer can only
        # come back to the slot it was given for.
        options = replace(options, slot_sources=tuple(
            SlotSource(
                sentence_id=ids[orig_si],
                slots=tuple(range(start, end)),
                raw=tuple(sentences[orig_si][start:end]),
                # The slots restored verbatim below: a backend that would send
                # them off (LLM token mode) need not ask about them at all.
                protected=(
                    tuple(ti in protected[orig_si] for ti in range(start, end))
                    if protected is not None else ()
                ),
            )
            for orig_si, start, end in sub_map
        ))

        # Build Token objects for all (sub-)sentences
        all_token_sentences: list[list[Token]] = []
        for raw_tokens in sub_sentences:
            token_objs = tokenize_from_gold(raw_tokens, profile.uses_spaces)[0]
            all_token_sentences.append(token_objs)

        if trace is not None:
            options = replace(options, trace=trace)
            _trace_sentences(
                trace, sentences, ids, sub_map, all_token_sentences, punct_map,
                protected, dict(lang=profile.lang, strip_punct=strip_punct,
                                split_sentences=split_sentences,
                                protect_tokens=protect_tokens,
                                max_tokens=max_tokens, strict=strict),
            )
        skipped_subs: set[int] = set()

        # Sentences over max_tokens are not sent to the model. Copying them
        # unchanged makes an un-normalized sentence indistinguishable from one
        # the model chose to leave alone, so under the strict contract the cap
        # is a refusal rather than a silent skip.
        if max_tokens is not None:
            oversized = [
                (si, len(sent)) for si, sent in enumerate(all_token_sentences)
                if len(sent) > max_tokens
            ]
            if oversized and strict:
                si, n = oversized[0]
                orig_si, start, end = sub_map[si]
                raise BackendContractError(
                    f"{len(oversized)} sentence(s) exceed max_tokens="
                    f"{max_tokens} and would be copied without being "
                    f"normalized; first is sentence_id={ids[orig_si]} "
                    f"(slots {start}-{end - 1}) with {n} tokens. "
                    f"Raise the cap, split the input with a declared context "
                    f"policy, or pass strict=False to accept copies."
                )
            skipped: set[int] = skipped_subs
            active_sentences: list[list[Token]] = []
            active_indices: list[int] = []
            for si, sent in enumerate(all_token_sentences):
                if len(sent) > max_tokens:
                    skipped.add(si)
                    logger.warning(
                        "Skipping sentence %d: %d tokens exceeds "
                        "--max-tokens %d", si, len(sent), max_tokens,
                    )
                else:
                    active_sentences.append(sent)
                    active_indices.append(si)

            if active_sentences:
                active_preds = self._predict_tokens(
                    backend, active_sentences, profile.lang,
                    options.for_sentences(active_indices),
                )
            else:
                active_preds = []

            # Reassemble: skipped sentences get copy predictions
            predictions: list[list[TokenPrediction]] = []
            active_iter = iter(active_preds)
            for si, sent in enumerate(all_token_sentences):
                if si in skipped:
                    predictions.append([
                        TokenPrediction(
                            i, [Candidate(tok.text, 1.0, "copy", SCORE_CONVENTION)],
                            backend.name, copy_score=1.0,
                        )
                        for i, tok in enumerate(sent)
                    ])
                else:
                    predictions.append(next(active_iter))
        else:
            # Single backend call with all (sub-)sentences
            predictions = self._predict_tokens(
                backend, all_token_sentences, profile.lang, options,
            )

        # What the backend returned, before anything shared touches it.
        backend_view = (
            [[(p.candidates[0].text, p.candidates[0].source, p.abstained)
              for p in sent_preds] for sent_preds in predictions]
            if trace is not None else None
        )

        # Shared abstention
        self._apply_abstention(all_token_sentences, predictions, options)

        # Build alignment records. Skipping this matters on large inputs: the
        # records are one dict per token, which is a significant share of peak
        # memory for a caller that only needs the normalized tokens.
        if not build_alignment:
            alignment: list[dict] = []
        else:
            # Remap (sub-)sentence alignment indices back to original sentences:
            # group records by original sentence and offset raw_idx so it
            # refers to the original slot.
            raw_alignment = _build_alignment_records(
                all_token_sentences, predictions,
                with_score_kind=exports_score_kind(backend),
            )
            merged: dict[int, list[dict]] = {}
            for sub_idx, (orig_si, start, _end) in enumerate(sub_map):
                record = raw_alignment[sub_idx]
                for tok_entry in record["tokens"]:
                    tok_entry["raw_idx"] += start
                merged.setdefault(orig_si, []).extend(record["tokens"])
            alignment = []
            for si in range(len(sentences)):
                record = {"sentence_idx": si}
                if sentence_ids is not None:
                    record["sentence_id"] = ids[si]
                record["tokens"] = merged.get(si, [])
                alignment.append(record)

        # Reassemble (sub-)sentence results into the original slots. A slot
        # the backend explicitly deleted is remembered here, while the
        # prediction still says so: after this point it is only an empty
        # string, which punctuation restoration would otherwise build on.
        normalized: list[list[str]] = [list(s) for s in clean_sentences]
        # Per slot: "ok" or the generation failure recorded for it.
        statuses: Optional[list[list[str]]] = (
            [[SLOT_STATUS_OK] * len(s) for s in sentences]
            if slot_status is not None else None
        )
        deleted: set[tuple[int, int]] = set()
        # Punctuation policy per slot, from the backend that produced its
        # prediction (a cascade answers for its stage). Read from the class,
        # so a stand-in object cannot answer in its place.
        overlap_policy = getattr(type(backend), "overlap_aware_prediction", None)
        overlap_aware: set[tuple[int, int]] = set()
        # Trace only: (sentence, slot) -> the slot's record, filled per stage.
        traced: Optional[dict[tuple[int, int], dict]] = {} if trace is not None else None
        abstention_on = (options.abstain_below is not None
                         or options.abstain_margin is not None)
        for sub_idx, (orig_si, start, _end) in enumerate(sub_map):
            for pi, pred in enumerate(predictions[sub_idx]):
                orig_ti = start + pred.token_index
                if orig_ti < len(normalized[orig_si]):
                    normalized[orig_si][orig_ti] = pred.output
                    failure = getattr(pred, "generation_failure", None)
                    if statuses is not None and failure is not None:
                        statuses[orig_si][orig_ti] = failure
                    if (
                        pred.candidates[0].source == DELETION_SOURCE
                        and pred.output == ""
                    ):
                        deleted.add((orig_si, orig_ti))
                    if (punct_map is not None and callable(overlap_policy)
                            and overlap_policy(backend, pred) is True):
                        overlap_aware.add((orig_si, orig_ti))
                    if traced is not None:
                        text, source, was_abstained = backend_view[sub_idx][pi]
                        entry = traced[(orig_si, orig_ti)] = {
                            "id": orig_ti, "raw": sentences[orig_si][orig_ti],
                            "backend_candidate": text, "backend_source": source,
                            "note": ("sentence over max_tokens: copied, not sent"
                                     if sub_idx in skipped_subs else None),
                            "stages": [],
                        }
                        if abstention_on:
                            entry["stages"].append({
                                "stage": "abstention", "value": pred.output,
                                "reason": ("abstained: prediction reverted to the "
                                           "token (abstain_below/abstain_margin)"
                                           if pred.abstained and not was_abstained
                                           else None),
                            })

        # Reattach stripped punctuation — once, and only to a changed core. A
        # kept core *is* the raw token, and a deleted slot has nothing left.
        if punct_map is not None:
            for si, ps_list in enumerate(punct_map):
                for ti, (prefix, suffix) in enumerate(ps_list):
                    reason = None
                    if (si, ti) in deleted:
                        reason = "explicit deletion: nothing reattached"
                    elif normalized[si][ti] == clean_sentences[si][ti]:
                        normalized[si][ti] = sentences[si][ti]
                        reason = "core kept: RAW slot restored"
                    elif prefix or suffix:
                        normalized[si][ti], kept_p, kept_s = _reattach_punctuation(
                            prefix, normalized[si][ti], suffix,
                            (si, ti) in overlap_aware)
                        reason = "stripped punctuation reattached"
                        if kept_p or kept_s:
                            reproduced = " and ".join(
                                f"{what} {text!r}" for what, text in (
                                    ("prefix", prefix[len(prefix) - kept_p:]),
                                    ("suffix", suffix[:kept_s])) if text)
                            reason += (f"; the prediction already had RAW "
                                       f"{reproduced} at its edge: not repeated")
                    if traced is not None and (si, ti) in traced:
                        traced[(si, ti)]["stages"].append({
                            "stage": "punctuation", "value": normalized[si][ti],
                            "reason": reason,
                        })

        # Restore protected tokens verbatim. Done last so it also overrides a
        # dictionary mapping for the identifier itself — "protected" has to mean
        # the same thing regardless of which dictionary is loaded.
        if protected is not None:
            for si, indices in enumerate(protected):
                for ti in indices:
                    if ti < len(normalized[si]):
                        normalized[si][ti] = sentences[si][ti]
                        if statuses is not None:
                            # Restored verbatim: the model does not decide it.
                            statuses[si][ti] = SLOT_STATUS_OK
                        if traced is not None and (si, ti) in traced:
                            traced[(si, ti)]["stages"].append({
                                "stage": "protection", "value": normalized[si][ti],
                                "reason": "protected token restored verbatim",
                            })

        if traced is not None:
            for si, sent in enumerate(normalized):
                slots = []
                for ti, value in enumerate(sent):
                    entry = traced.get((si, ti), {"id": ti, "raw": sentences[si][ti],
                                                  "note": "no prediction recorded"})
                    entry["final"] = value
                    entry["deleted"] = (si, ti) in deleted
                    slots.append(entry)
                trace.emit("final", sid=ids[si], slots=slots)

        # Reconcile the alignment with what the caller actually receives.
        # It is built from the stripped cores, so without this a consumer
        # reading it as a trace of input → output sees "u" → "you" for a
        # token that was emitted as "you!".
        if alignment:
            _finalize_alignment(alignment, sentences, normalized, clean_sentences)

        if statuses is not None:
            slot_status.extend(statuses)
        return normalized, alignment


class DocumentSession:
    """
    Stateful helper for normalizing one document across several calls.

    Created by :meth:`Normalizer.document_session`. Each call normalizes the
    next slice of the document while two pieces of state carry forward:

    * a bounded rolling window of already-processed sentences, handed to the
      backend as ``Context.doc_sentences`` — so a backend that conditions on
      preceding sentences keeps seeing them across chunk boundaries;
    * the alignment sentence counter, so ``sentence_idx`` stays consecutive
      over the whole document instead of restarting per chunk.

    Usage::

        session = nz.document_session(lang="vi")
        for chunk in chunks:
            results = session.normalize(chunk, collect_alignment=records)
    """

    def __init__(
        self,
        normalizer: Normalizer,
        *,
        lang: Optional[str] = None,
        context_unit: Optional[str] = None,
        history_sentences: int = 8,
    ):
        if history_sentences < 0:
            raise ValueError(
                f"history_sentences must be >= 0, got {history_sentences}"
            )
        self._nz = normalizer
        self._lang = lang
        self._context_unit = context_unit
        self._history_sentences = history_sentences
        self._history: list[list[Token]] = []
        self._sentence_count = 0

    @property
    def sentences_seen(self) -> int:
        """Number of sentences normalized so far in this document."""
        return self._sentence_count

    def normalize(
        self,
        texts: list[str],
        *,
        return_alignment: bool = False,
        collect_alignment: Optional[list] = None,
    ) -> list[NormalizationResult]:
        """
        Normalize the next slice of the document.

        Args:
            texts: The next pieces, in document order.
            return_alignment: Whether to compute alignments.
            collect_alignment: Optional list to append alignment records to;
                numbering continues across calls.

        Returns:
            List of NormalizationResult, one per input piece, in order.
        """
        produced: list[list[Token]] = []
        results = self._nz._normalize_many(
            texts,
            lang=self._lang,
            return_alignment=return_alignment,
            context_unit=self._context_unit,
            document=True,
            collect_alignment=collect_alignment,
            sentence_offset=self._sentence_count,
            history=self._history,
            collect_document_sentences=produced,
        )

        self._sentence_count += len(produced)
        if self._history_sentences:
            self._history = (self._history + produced)[-self._history_sentences:]
        return results

    def reset(self) -> None:
        """Forget the document history and restart sentence numbering."""
        self._history = []
        self._sentence_count = 0
