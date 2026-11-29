"""
Stage 4 — ÚFAL Inference and Model Routing (§8).

Manages model loading (with LRU caching), beam-search generation, and
postprocessing. Self-contained — does not import from ufal/.
"""

from __future__ import annotations

import logging
import os
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Callable, Optional

import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

from mlnorm.backend import BackendContractError
from mlnorm.models import (
    FALLBACK_SOURCE,
    GENERATION_FAILURE_INCOMPLETE,
    GENERATION_FAILURE_INVALID_UTF8,
)
from mlnorm.backends.ufal.conventions import (
    ResolvedCheckpoint,
    UfalConventionError,
    names_a_local_path,
    package_declaration,
    resolve_checkpoint,
    resolve_tokenizer_fallback,
    validate_compatibility_map,
    validate_override_flag,
)
from mlnorm.backends.ufal.generation_policy import (  # noqa: F401 (re-exported)
    DECODE_VALIDATION_POLICY,
    GENERATION_FAILURE_POLICIES,
    validate_generation_failures,
)
from mlnorm.backends.ufal.input_construction import ModelInput, batch_inputs, sort_by_length
from mlnorm.postprocessor import CleanupRules, DictValidator, get_postprocessor, load_dict_validator
from mlnorm.profiles import LangProfile
from mlnorm.resource_registry import (
    TOKENIZER_REPO_ID,
    TOKENIZER_REVISION,
    get_current_manifest,
    requires_local_only,
    resolve_revision,
)

logger = logging.getLogger(__name__)


def classify_source(
    postprocessor_forced: bool,
    output: str,
    pre_cleanup: str,
) -> str:
    """
    Classify the provenance source of a word prediction.

    Args:
        postprocessor_forced: Whether the postprocessor guard rules forced
            a copy (e.g. multi-digit number, non-alphanumeric token).
        output: Final output after cleanup.
        pre_cleanup: Output after postprocessor, before cleanup.

    Returns:
        One of "passthrough", "safety_rule", or "model".
    """
    if output != pre_cleanup:
        return "safety_rule"
    if postprocessor_forced:
        return "passthrough"
    return "model"


def _hub_cache_miss(model_path: str, revision: Optional[str],
                    cache_dir: Optional[str]) -> bool:
    """
    Whether *model_path* is a Hub repo whose snapshot is absent from the local
    cache (its ``config.json`` is not there). False for a local directory, for
    a cached snapshot, and when the cache cannot be inspected.
    """
    if os.path.isdir(model_path):
        return False
    try:
        from huggingface_hub import try_to_load_from_cache
        cached = try_to_load_from_cache(
            model_path, "config.json", cache_dir=cache_dir, revision=revision)
    except Exception:                                        # noqa: BLE001
        return False
    return not isinstance(cached, str)


def _network_off(local_only: bool) -> Optional[str]:
    """Why the Hub may not be contacted, or None if it may."""
    if local_only:
        from mlnorm.resource_registry import get_network_policy
        return (f"the network policy is '{get_network_policy().value}' "
                f"(MLNORM_NETWORK_POLICY)")
    if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on"):
        return "HF_HUB_OFFLINE is set"
    return None

@dataclass
class WordPrediction:
    """
    Prediction result for a single word (§8 output).

    Attributes:
        sentence_id: Sentence index.
        word_id: Word index within the sentence.
        raw_token_text: Original surface form.
        output: Postprocessed output string.
        score: Top beam score.
        all_beams: All beam candidates with scores (for debugging/analysis).
        source: How the output was determined ("model", "safety_rule", "passthrough").
    """
    sentence_id: int
    word_id: int
    raw_token_text: str
    output: str
    score: float
    all_beams: list[tuple[str, float]]
    source: str = "model"
    #: Set only for a recorded generation failure (``generation_failures:
    #: record``, or ``strict=False``): ``"invalid_utf8"`` or
    #: ``"incomplete_generation"``. ``output`` is then the RAW token and
    #: ``source`` is ``"fallback"`` — a marker, not a prediction.
    failure: Optional[str] = None


@dataclass
class ModelCompatibility:
    """
    How one checkpoint must be encoded for and decoded from.

    These properties belong to a *checkpoint*, not to the registry: the ÚFAL
    models were trained across different tokenizer generations, so two models
    served by the same process can disagree about sentinel numbering and target
    format. Holding one tokenizer and one remap for the whole registry meant
    the first model loaded silently decided the convention for every model
    after it — and `de→vi` could then differ from `vi→de`.

    ``target_format`` is declared, not guessed. ``vocab_size`` tells you how
    many embeddings a checkpoint has, not what its training targets looked
    like.
    """

    model_path: str
    revision: Optional[str] = None
    tokenizer_source: Optional[str] = None
    sentinel_id_0_tokenizer: Optional[int] = None
    sentinel_id_0_model: Optional[int] = None
    needs_sentinel_remap: bool = False
    sentinel_remap_offset: int = 0
    sentinel_id_min: int = 0
    sentinel_id_max: int = 0
    #: "span" for sentinel-wrapped targets, "plain" for bare text.
    target_format: str = "span"
    #: Sentinel spacing this checkpoint was trained with — see
    #: ``input_construction.WHITESPACE_MODES``. Declared, not inferred.
    whitespace: str = "spaced"
    #: True/False once the tied-weight guard ran; None if it was not reached.
    tied_lm_head_repaired: Optional[bool] = None
    #: Revision of the tokenizer files used — the checkpoint's own revision,
    #: or the base tokenizer's when the checkpoint ships none.
    tokenizer_revision: Optional[str] = None
    #: Where ``revision`` came from: lockfile, registry, declaration or local.
    revision_source: Optional[str] = None
    #: Where the convention came from: package, explicit or override.
    convention_source: Optional[str] = None
    #: The shipped convention an override replaced (None without one).
    package_convention: Optional[dict] = None
    #: The base tokenizer this bundle would fall back to (``repo``,
    #: ``revision``), as resolved when it was built. Part of the checkpoint
    #: binding, so a bundle is reused only under the same pair.
    tokenizer_fallback_repo: Optional[str] = None
    tokenizer_fallback_revision: Optional[str] = None

    def to_dict(self) -> dict:
        """Serializable form, for the run manifest."""
        return {
            "model_path": self.model_path,
            "revision": self.revision,
            "revision_source": self.revision_source,
            "tokenizer_source": self.tokenizer_source,
            "tokenizer_revision": self.tokenizer_revision,
            "sentinel_id_0_tokenizer": self.sentinel_id_0_tokenizer,
            "sentinel_id_0_model": self.sentinel_id_0_model,
            "needs_sentinel_remap": self.needs_sentinel_remap,
            "sentinel_remap_offset": self.sentinel_remap_offset,
            "target_format": self.target_format,
            "whitespace": self.whitespace,
            "convention_source": self.convention_source,
            "package_convention": self.package_convention,
            "tokenizer_fallback": {"repo": self.tokenizer_fallback_repo,
                                   "revision": self.tokenizer_fallback_revision},
            "tied_lm_head_repaired": self.tied_lm_head_repaired,
        }


@dataclass
class ModelBundle:
    """A checkpoint together with the tokenizer and conventions it needs."""

    model: object
    tokenizer: object
    compat: ModelCompatibility


@dataclass
class DecodedOutput:
    """
    One decoded beam, with enough state to tell a finished prediction from a
    truncated one.

    ``text`` alone cannot carry that difference: an empty string is both the
    deletion label and what a decode that never produced anything looks like.
    """

    text: str
    #: The sequence reached a natural end (span closed, or EOS seen).
    complete: bool
    saw_span_start: bool
    saw_span_end: bool
    saw_eos: bool
    #: Content bytes arrived without any sentinel opening a span. Under the
    #: span contract that is a *format mismatch*, not an empty prediction:
    #: the checkpoint emitted a plain-text target. Reporting it as ``""``
    #: would delete a word the model actually produced.
    content_without_span: bool = False
    #: The content bytes, read from the IDs (3..258 -> bytes 0..255), are
    #: valid UTF-8. Judged on the IDs, never on ``text``: ByT5's decode drops
    #: invalid bytes (``errors="ignore"``), so ``text`` can look valid when
    #: the bytes were not. Independent of ``complete``: a sequence can end
    #: with EOS and still stop in the middle of a character.
    utf8_valid: bool = True
    #: Why the bytes are not valid UTF-8 (reason and byte offset), if not.
    utf8_error: Optional[str] = None
    #: ``(position, id)`` of IDs a plain target cannot hold: UNK, sentinels or
    #: padding before EOS, and anything but padding/EOS after it. A format
    #: problem, not a generation failure; never silently dropped.
    unexpected_ids: tuple = ()
    #: The generated IDs (decoder start included) and the position of the
    #: first EOS, for the trace.
    ids: tuple = ()
    eos_index: Optional[int] = None

    @property
    def format_problem(self) -> bool:
        """The output cannot be read under the configured target format."""
        return self.content_without_span or bool(self.unexpected_ids)


_BYTE_ID_MIN, _BYTE_ID_MAX = 3, 258   # ByT5: IDs 3..258 are bytes 0..255
_PAD_ID, _EOS_ID = 0, 1


def _utf8_status(byte_ids) -> tuple[bool, Optional[str]]:
    """Whether the byte IDs form valid UTF-8, and why not."""
    data = bytes(i - _BYTE_ID_MIN for i in byte_ids)
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as exc:
        return False, f"{exc.reason} at byte {exc.start} of {len(data)}"
    return True, None


class UfalGenerationFailure(BackendContractError):
    """
    The selected candidate is not a usable prediction: its bytes are not
    valid UTF-8, or it never finished within the decoder budget once every
    configured retry was spent.

    The only failures ``generation_failures: record`` may record instead of
    raising. Every other contract error keeps its own type and stops a strict
    run.
    """

    def __init__(self, message: str, *, kind: str, sentence_id: int,
                 word_id: int, decoder_max_length: int):
        super().__init__(message)
        self.kind = kind
        self.sentence_id = sentence_id
        self.word_id = word_id
        self.decoder_max_length = decoder_max_length



class ModelRegistry:
    """
    Model registry with lazy loading and LRU caching (§8).

    Loads per-language ByT5 checkpoints from Hugging Face Hub on first use
    and caches them. An LRU cache evicts the least-recently-used model
    when the cache exceeds max_models.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        max_models: int = 3,
        cache_dir: Optional[str] = None,
        model_map: Optional[dict[str, str]] = None,
        compatibility_map: Optional[dict[str, dict]] = None,
        allow_convention_override: bool = False,
    ):
        """
        Args:
            device: Torch device ("cpu", "cuda", "cuda:0", etc.).
                    Auto-detects if not provided.
            max_models: Maximum number of models to keep in memory.
            cache_dir: Local cache directory for downloaded models.
            model_map: Optional mapping from a language code or a profile
                       model ID to the checkpoint to load (a Hugging Face repo
                       or a local directory). An entry selects the checkpoint
                       explicitly.
            compatibility_map: Optional declarations, keyed by checkpoint (as
                       the run resolves it), each stating ``whitespace``,
                       ``target_format`` and ``sentinel_id_0_model`` and,
                       optionally, the ``revision`` they hold for. Needed for
                       a checkpoint mlnorm ships no declaration for; see
                       :func:`mlnorm.backends.ufal.conventions.resolve_checkpoint`.
            allow_convention_override: Let a ``compatibility_map`` entry
                       replace the shipped convention of a checkpoint. Off by
                       default; for deliberate experiments, which the run
                       manifest then records as such.
        """
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.max_models = max_models
        self.cache_dir = cache_dir
        self.model_map = model_map or {}
        self.compatibility_map = compatibility_map or {}
        # Validated up front: a malformed declaration is a configuration error,
        # reported before any checkpoint is touched.
        validate_compatibility_map(self.compatibility_map)
        self.allow_convention_override = validate_override_flag(allow_convention_override)
        # Cache of fully-built bundles, keyed by resolved model path. A
        # bundle is published only once its model, tokenizer and conventions
        # are all in place, so a failure part-way through a load cannot leave
        # a half-configured entry for the next caller to pick up.
        self._cache: OrderedDict[str, ModelBundle] = OrderedDict()
        # id(model) -> bundle, so a caller holding a model can ask for the
        # conventions that belong to *that* model.
        self._bundles: dict[int, ModelBundle] = {}
        # lang -> resolved model path, recorded on every load so a run
        # manifest reflects the inference path, not just explicit load()
        # calls. Lazy inference never calls the backend's load().
        self._lang_paths: dict[str, str] = {}
        # Compatibility records for every checkpoint this registry has ever
        # loaded, kept apart from the weights cache. That cache evicts under
        # memory pressure, which would otherwise erase the provenance of a
        # model the run genuinely used — leaving a manifest that names a
        # language and cannot say which checkpoint served it. A record is a
        # few hundred bytes; the weights are what needed evicting.
        self._compat_history: dict[str, ModelCompatibility] = {}
        # Tokenizers by resolved source@revision. Checkpoints that share a
        # source share the object; ones that do not, do not.
        self._tokenizers: dict[str, object] = {}
        self._tokenizer = None
        self._tokenizer_source: Optional[str] = None
        # Sentinel token ID remapping (needed when tokenizer and model disagree)
        self._needs_sentinel_remap: bool = False
        self._sentinel_remap_offset: int = 0  # remap_sum = tok_id_0 + model_id_0
        self._sentinel_id_min: int = 0
        self._sentinel_id_max: int = 0

    def _tokenizer_sources(
        self, model_path: str, revision: Optional[str] = None,
        fallback: Optional[tuple[str, str]] = None,
    ) -> list[tuple[str, Optional[str]]]:
        """
        Where *model_path*'s tokenizer may come from, each with its revision:
        the checkpoint's own files at the checkpoint's revision, then the base
        ByT5 tokenizer (*fallback*: the ``(repo, revision)`` the resolver
        pinned, which the checkpoint binding records). Without *revision*, a
        Hub checkpoint's pin is looked up — lockfile included, when it names
        this repository; without *fallback*, the base tokenizer's pin is.
        """
        if revision is None and not names_a_local_path(model_path) \
                and not os.path.isdir(model_path):
            revision = resolve_revision(model_path)
        if fallback is None:
            fallback_repo, fallback_revision, _ = resolve_tokenizer_fallback()
            fallback = (fallback_repo, fallback_revision)
        return [(model_path, revision), fallback]

    def _get_or_load_tokenizer(
        self, model_path: str, revision: Optional[str] = None,
        fallback: Optional[tuple[str, str]] = None,
    ) -> tuple[object, str]:
        """
        Load the ByT5 tokenizer **for this checkpoint**.

        Each checkpoint ships its own ``tokenizer_config.json`` and
        ``special_tokens_map.json``, and the ÚFAL models span tokenizer
        generations that number sentinels differently. Returning the first
        tokenizer ever loaded to every later checkpoint made the first model
        decide the convention for all of them, and made a bundle's recorded
        ``tokenizer_source`` describe some other model.

        Tokenizers are cached by the source they were resolved from, so the
        common case — every checkpoint falling back to the same base — still
        loads once.

        Args:
            model_path: The checkpoint.
            revision: The checkpoint revision the run loads, so its tokenizer
                files come from the same revision as its weights. Looked up
                when omitted.
            fallback: ``(repo, revision)`` of the base tokenizer to fall back
                to, as resolved for the run. Looked up when omitted.

        Returns:
            ``(tokenizer, source)`` for *model_path*.
        """
        # use_fast=False loads the slow ByT5Tokenizer (vocab_size=384),
        # which matches the model's sentinel token convention exactly.
        local_only = requires_local_only()
        sources = self._tokenizer_sources(model_path, revision, fallback)
        errors: list[str] = []
        for source, revision in sources:
            cache_key = f"{source}@{revision or 'default'}"
            cached = self._tokenizers.get(cache_key)
            if cached is not None:
                return cached, source
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    source,
                    cache_dir=self.cache_dir,
                    use_fast=False,
                    revision=revision,
                    local_files_only=local_only,
                )
            except Exception as e:
                errors.append(f"{source}: {e}")
                continue

            self._tokenizers[cache_key] = tokenizer
            # Record in run manifest
            manifest = get_current_manifest()
            manifest.record_resource(
                resource_id=f"tokenizer.{source}",
                repo_id=source,
                revision=revision or "unknown",
                local_path=self.cache_dir,
            )
            # Keep the legacy single-tokenizer attributes pointing at the
            # first one loaded, for callers that still read them.
            if self._tokenizer is None:
                self._tokenizer = tokenizer
                self._tokenizer_source = source
            logger.info(
                "Tokenizer for '%s' loaded from '%s' (vocab_size=%s)",
                model_path, source, tokenizer.vocab_size,
            )
            return tokenizer, source

        raise RuntimeError(
            f"Could not load ByT5 tokenizer for '{model_path}' from the "
            f"checkpoint or the base model. Tried: {'; '.join(errors)}. "
            "Ensure transformers is installed and, if network policy is "
            "'explicit' or 'offline', that models are pre-downloaded."
        )

    def compat_for(self, model) -> ModelCompatibility:
        """
        The verified conventions for *model*.

        Raises:
            BackendContractError: If the model did not come from this registry,
                and so has no established compatibility record. Guessing one
                is what this class exists to stop.
        """
        bundle = self._bundles.get(id(model))
        if bundle is None:
            raise BackendContractError(
                "ufal: no compatibility record for this model. Load it through "
                "ModelRegistry.get_model() so its tokenizer, sentinel "
                "convention and target format are established together."
            )
        return bundle.compat

    def tokenizer_for(self, model):
        """
        The tokenizer that belongs to *model*.

        Falls back to the registry-wide tokenizer for a model supplied
        directly — a test double, or a caller embedding the engine — so this
        stays usable without a registry load.
        """
        bundle = self._bundles.get(id(model))
        if bundle is not None:
            return bundle.tokenizer
        return self.tokenizer

    def whitespace_mode(self, model) -> str:
        """Sentinel spacing convention for *model*."""
        try:
            return self.compat_for(model).whitespace
        except BackendContractError:
            return "spaced"

    def target_format(self, model) -> str:
        """Whether *model* emits sentinel-wrapped spans or plain text."""
        try:
            return self.compat_for(model).target_format
        except BackendContractError:
            # A model supplied directly by a test or an embedding caller: fall
            # back to the historical span reader rather than failing the run.
            return "span"

    def remap_input_ids(
        self, input_ids: torch.Tensor, model=None,
    ) -> torch.Tensor:
        """
        Remap sentinel token IDs from tokenizer convention to model convention.

        When *model* is given the remap comes from that model's own record, so
        serving several checkpoints from one registry cannot apply the first
        one's convention to the rest.
        """
        compat = None
        if model is not None:
            compat = self._bundles.get(id(model))
            compat = compat.compat if compat is not None else None

        if compat is not None:
            if not compat.needs_sentinel_remap:
                return input_ids
            offset = compat.sentinel_remap_offset
            lo, hi = compat.sentinel_id_min, compat.sentinel_id_max
        else:
            if not self._needs_sentinel_remap:
                return input_ids
            offset = self._sentinel_remap_offset
            lo, hi = self._sentinel_id_min, self._sentinel_id_max

        input_ids = input_ids.clone()
        mask = (input_ids >= lo) & (input_ids <= hi)
        input_ids[mask] = offset - input_ids[mask]
        return input_ids

    def _fix_tied_lm_head(
        self, model: T5ForConditionalGeneration, model_path: str,
        revision: Optional[str] = None,
    ) -> Optional[bool]:
        """
        Fix incorrectly tied lm_head.weight on older transformers versions.

        Returns True if the head was reloaded, False if no repair was needed,
        and None if the check could not be completed — recorded on the
        compatibility record so a run does not silently assume the weights
        were verified.

        Some fine-tuned checkpoints have tie_word_embeddings=True in config
        but ship separate shared.weight and lm_head.weight (the LM head
        diverged during fine-tuning). Older transformers (<5.0) silently
        tie them, overwriting lm_head. This method detects and repairs that.

        *revision* is the revision the weights were loaded from, so the head is
        re-read from the same files (a lockfile may pin a revision other than
        the registry's).
        """
        if not (
            hasattr(model, 'lm_head')
            and hasattr(model, 'shared')
            and model.lm_head.weight.data_ptr() == model.shared.weight.data_ptr()
        ):
            return False  # Not tied, nothing to fix

        try:
            from huggingface_hub import hf_hub_download

            # Try to download the checkpoint file
            ckpt_path = None
            local_only = requires_local_only()
            for filename in ["model.safetensors", "pytorch_model.bin"]:
                try:
                    ckpt_path = hf_hub_download(
                        model_path, filename,
                        cache_dir=self.cache_dir,
                        revision=revision,
                        local_files_only=local_only,
                    )
                    break
                except Exception:
                    continue

            if ckpt_path is None:
                # Try local path
                import os
                for filename in ["model.safetensors", "pytorch_model.bin"]:
                    local = os.path.join(model_path, filename)
                    if os.path.isfile(local):
                        ckpt_path = local
                        break

            if ckpt_path is None:
                return None

            # Load only lm_head.weight from the checkpoint
            if ckpt_path.endswith(".safetensors"):
                from safetensors.torch import load_file
                state = load_file(ckpt_path)
            else:
                state = torch.load(
                    ckpt_path, map_location="cpu", weights_only=True
                )

            if "lm_head.weight" not in state or "shared.weight" not in state:
                return None

            if torch.equal(state["lm_head.weight"], state["shared.weight"]):
                return False  # Weights are genuinely the same, tying is correct

            # Weights differ — untie by restoring lm_head from checkpoint
            logger.warning(
                f"Fixing tied lm_head.weight for '{model_path}': checkpoint "
                f"has separate shared.weight and lm_head.weight but they were "
                f"incorrectly tied during loading. Restoring lm_head.weight "
                f"from checkpoint. To fix permanently, update the model's "
                f"config.json with \"tie_word_embeddings\": false."
            )
            model.lm_head.weight = torch.nn.Parameter(
                state["lm_head.weight"].clone()
            )
            # Critical: also update config so T5's forward pass does NOT
            # apply the model_dim^{-0.5} rescaling meant for tied weights.
            # Without this, logits are scaled by ~0.044 (for d_model=512),
            # acting like temperature=22.7 and producing near-uniform
            # distributions → garbled beam search output.
            model.config.tie_word_embeddings = False
            return True

        except Exception as e:
            # Not fatal, but it must not read as a successful verification.
            logger.warning(
                "Could not verify tied weights for '%s': %s. The checkpoint's "
                "output projection is unverified for this run.", model_path, e,
            )
            return None

    @property
    def tokenizer(self):
        """Access the tokenizer (must call _get_or_load_tokenizer first via get_model)."""
        if self._tokenizer is not None:
            return self._tokenizer
        # Fallback: load from base if no model has been loaded yet
        return self._get_or_load_tokenizer(TOKENIZER_REPO_ID)[0]

    def _resolve_model_path(self, model_id: Optional[str], lang: str) -> str:
        """
        Resolve a profile model ID to a loadable path.

        Resolution order:
          1. Explicit model_map entry keyed by lang (e.g. model_map["vi"] = "/path/to/vi").
          2. Explicit model_map entry keyed by model_id (e.g. model_map["ufal/byt5-...-en"] = "...").
          3. The model_id itself (works directly for published HuggingFace repos).

        Raises RuntimeError if model_id is None and no model_map entry exists.
        """
        # 1. Check model_map by lang code
        if lang in self.model_map:
            return self.model_map[lang]
        # 2. Check model_map by model_id
        if model_id is not None and model_id in self.model_map:
            return self.model_map[model_id]
        # 3. Use model_id directly (works for published HF repos)
        if model_id is not None:
            return model_id
        # model_id is None and no override was provided
        raise RuntimeError(
            f"No checkpoint available for language '{lang}'. "
            f"The HuggingFace checkpoint for this language has not been published yet. "
            f"Provide a local path via model_map (e.g. Normalizer(lang='{lang}', backend='ufal', model_map={{'{lang}': '/path/to/checkpoint'}}))."
        )

    def resolve(self, model_id: Optional[str], lang: str) -> ResolvedCheckpoint:
        """
        The checkpoint, revision and convention this registry would use for
        *lang* — decided without loading anything.

        Raises:
            UfalConventionError: The checkpoint has no usable declaration, or
                its declaration conflicts with what the run loads.
            FileNotFoundError: ``model_map`` names a directory that does not
                exist.
        """
        return resolve_checkpoint(
            lang, model_id,
            model_map=self.model_map,
            compatibility_map=self.compatibility_map,
            allow_convention_override=self.allow_convention_override,
        )

    def get_model(self, model_id: Optional[str], lang: str) -> T5ForConditionalGeneration:
        """
        Get a model by its identifier, loading if necessary.

        The checkpoint, its revision and its convention are resolved first
        (:meth:`resolve`), before the weights cache is consulted or anything
        is loaded: a checkpoint without a usable declaration is refused
        without touching its weights. Uses LRU eviction when the cache is full.

        Args:
            model_id: Profile model ID (HF repo name or None for unpublished checkpoints).
            lang: Language code, used for model_map lookup and error messages.
        """
        resolved = self.resolve(model_id, lang)
        model_path = resolved.model
        revision = resolved.revision
        self._lang_paths[lang] = model_path

        cached = self._cache.get(model_path)
        if cached is not None:
            if (cached.compat.revision == revision
                    and cached.compat.convention_source == resolved.convention_source
                    and (cached.compat.whitespace, cached.compat.target_format,
                         cached.compat.sentinel_id_0_model)
                    == (resolved.convention.whitespace,
                        resolved.convention.target_format,
                        resolved.convention.sentinel_id_0_model)
                    and (cached.compat.tokenizer_fallback_repo,
                         cached.compat.tokenizer_fallback_revision)
                    == resolved.tokenizer_fallback):
                # Move to end (most recently used)
                self._cache.move_to_end(model_path)
                return cached.model
            # Same checkpoint name, but a different revision, convention or
            # base-tokenizer pin: the cached bundle is not the one this run
            # resolved (and recorded in its binding).
            self._cache.pop(model_path)
            self._bundles.pop(id(cached.model), None)
            del cached

        # Evict LRU if cache is full
        while len(self._cache) >= self.max_models:
            evicted_id, evicted_bundle = self._cache.popitem(last=False)
            self._bundles.pop(id(evicted_bundle.model), None)
            del evicted_bundle
            if self.device.startswith("cuda"):
                torch.cuda.empty_cache()
            logger.info(f"Evicted model '{evicted_id}' from cache")

        # Load new model
        logger.info(f"Loading model for '{lang}' from '{model_path}'")
        local_only = requires_local_only()
        try:
            model = T5ForConditionalGeneration.from_pretrained(
                model_path,
                cache_dir=self.cache_dir,
                revision=revision,
                local_files_only=local_only,
            )
        except OSError as exc:
            # Only a confirmed cache miss gets the "fetch it first" advice; a
            # local checkpoint that cannot be read, or a cached one that
            # fails for another reason, keeps its own error.
            offline = _network_off(local_only)
            if offline is None or not _hub_cache_miss(model_path, revision, self.cache_dir):
                raise
            if resolved.status == "supported" and not resolved.selected_explicitly:
                fetch = f"mlnorm download --backend ufal --lang {lang}"
            else:
                # mlnorm download offers only the checkpoints enabled through
                # the language profile.
                fetch = (f"huggingface_hub.snapshot_download('{model_path}', "
                         f"revision='{revision}')")
            raise FileNotFoundError(
                f"UFAL checkpoint {model_path} (revision {revision or 'default'}) "
                f"for '{lang}' is not in the local cache, and {offline}. Fetch "
                f"it first with: {fetch} (with network access), or point "
                f"model_map at a local checkpoint directory."
            ) from exc
        # Record in run manifest
        manifest = get_current_manifest()
        manifest.record_resource(
            resource_id=f"ufal.model.{lang}",
            repo_id=model_path,
            revision=revision or "unknown",
            local_path=self.cache_dir,
        )
        # Guard against tied-weight corruption: some fine-tuned checkpoints
        # have tie_word_embeddings=True in config but ship separate
        # shared.weight and lm_head.weight with different values (the LM head
        # diverged during fine-tuning). Newer transformers (>=5.0) detect this
        # and keep them separate automatically. Older versions (<5.0) follow
        # the config blindly, tying them — overwriting lm_head with shared
        # and destroying the output projection, which causes the model to
        # generate only empty/special tokens.
        #
        # Fix: if weights ended up tied but shouldn't be, reload lm_head.weight
        # from the checkpoint file directly.
        repaired = self._fix_tied_lm_head(model, model_path, revision)

        model.eval()
        model.to(self.device)

        # Build this checkpoint's conventions before anything can use it. The
        # bundle is published to the caches only after every step below
        # succeeds, so an exception here leaves no half-built entry behind.
        tokenizer, tokenizer_source = self._get_or_load_tokenizer(
            model_path, revision, resolved.tokenizer_fallback)
        compat = self._build_compatibility(
            model, model_path, revision, tokenizer, repaired,
            tokenizer_source=tokenizer_source, resolved=resolved,
        )
        bundle = ModelBundle(model=model, tokenizer=tokenizer, compat=compat)

        self._cache[model_path] = bundle
        self._bundles[id(model)] = bundle
        self._compat_history[model_path] = compat

        # Keep the registry-wide remap in step with the first model loaded, so
        # callers still using the old single-model API behave as before.
        if not hasattr(self, "_sentinel_remap_configured"):
            self._needs_sentinel_remap = compat.needs_sentinel_remap
            self._sentinel_remap_offset = compat.sentinel_remap_offset
            self._sentinel_id_min = compat.sentinel_id_min
            self._sentinel_id_max = compat.sentinel_id_max
            self._sentinel_remap_configured = True

        return model

    def _build_compatibility(
        self, model, model_path: str, revision: Optional[str], tokenizer,
        tied_lm_head_repaired: Optional[bool] = None,
        tokenizer_source: Optional[str] = None,
        resolved: Optional[ResolvedCheckpoint] = None,
    ) -> ModelCompatibility:
        """
        Establish how this checkpoint must be encoded for and decoded from.

        The convention comes from *resolved* — the declaration the resolver
        chose for this checkpoint and revision. Called without it (a caller
        that built the model itself), the caller's ``compatibility_map`` entry
        for *model_path* is used, else the shipped declaration for *model_path*
        at *revision*; with neither the checkpoint is refused. Nothing is read
        off ``vocab_size``: that says how many embeddings a checkpoint has, not
        how it was trained.

        The remap is the only derived part: the tokenizer's ``<extra_id_0>``
        against the model's declared one.
        """
        if resolved is not None:
            convention = resolved.convention
            convention_source = resolved.convention_source
            package_convention = (resolved.package_convention.to_dict()
                                  if resolved.convention_source == "override" else None)
            revision_source = resolved.revision_source
        else:
            explicit = validate_compatibility_map(self.compatibility_map).get(model_path)
            package = package_declaration(model_path, revision)
            if explicit is not None:
                convention, convention_source = explicit.convention, "explicit"
            elif package is not None:
                convention, convention_source = package.convention, "package"
            else:
                raise UfalConventionError(
                    f"UFAL checkpoint {model_path} (revision {revision or 'unpinned'}): "
                    f"no convention is declared for it. Declare its whitespace, "
                    f"target_format and sentinel_id_0_model in compatibility_map.")
            package_convention = None
            revision_source = None

        tok_id_0 = tokenizer.convert_tokens_to_ids("<extra_id_0>")
        model_id_0 = convention.sentinel_id_0_model
        source = tokenizer_source or self._tokenizer_source
        sources = self._tokenizer_sources(
            model_path, revision,
            resolved.tokenizer_fallback if resolved is not None else None)
        tokenizer_revision = dict(sources).get(source)
        fallback_repo, fallback_revision = sources[-1]

        needs_remap = tok_id_0 != model_id_0
        compat = ModelCompatibility(
            model_path=model_path,
            revision=revision,
            tokenizer_source=source,
            sentinel_id_0_tokenizer=tok_id_0,
            sentinel_id_0_model=model_id_0,
            needs_sentinel_remap=needs_remap,
            sentinel_remap_offset=(tok_id_0 + model_id_0) if needs_remap else 0,
            sentinel_id_min=min(tok_id_0, model_id_0),
            sentinel_id_max=max(tok_id_0, model_id_0),
            target_format=convention.target_format,
            whitespace=convention.whitespace,
            tied_lm_head_repaired=tied_lm_head_repaired,
            tokenizer_revision=tokenizer_revision,
            revision_source=revision_source,
            convention_source=convention_source,
            package_convention=package_convention,
            tokenizer_fallback_repo=fallback_repo,
            tokenizer_fallback_revision=fallback_revision,
        )
        if needs_remap:
            logger.info(
                "Sentinel ID mismatch for %s: tokenizer <extra_id_0>=%d, model "
                "expects %d. Remapping IDs in [%d, %d] via id -> %d - id",
                model_path, tok_id_0, model_id_0,
                compat.sentinel_id_min, compat.sentinel_id_max,
                compat.sentinel_remap_offset,
            )
        else:
            logger.info(
                "Sentinel IDs match for %s (both %d), no remapping needed",
                model_path, tok_id_0,
            )
        return compat

    def loaded_languages(self) -> list[str]:
        """Languages whose checkpoint this registry has resolved."""
        return sorted(self._lang_paths)

    def model_path_for_lang(self, lang: str) -> Optional[str]:
        """The checkpoint path serving *lang*, if one was resolved."""
        return self._lang_paths.get(lang)

    def loaded_models(self) -> dict[str, dict]:
        """
        Compatibility records for every checkpoint used in this run.

        Read from the history, not the weights cache: a model evicted to free
        memory was still used, and its provenance has to outlive it.
        """
        return {
            path: compat.to_dict()
            for path, compat in self._compat_history.items()
        }

    def cached_models(self) -> list[str]:
        """Checkpoints currently resident in the weights cache."""
        return list(self._cache)

        return model


class InferenceEngine:
    """
    Runs ÚFAL-style inference on model inputs (§8).

    Handles beam search generation, postprocessing, and result assembly.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        batch_size: int = 32,
        max_encoded_length: Optional[int] = None,
        decoder_retry_max_length: Optional[int] = None,
        generation_failures: str = "fail",
    ):
        if decoder_retry_max_length is not None and (
            type(decoder_retry_max_length) is not int or decoder_retry_max_length < 2
        ):
            raise ValueError("decoder_retry_max_length must be an integer >= 2 or None")
        # "fail": an invalid or unfinished selected candidate stops a strict
        # run. "record": it becomes a marked fallback and the run continues.
        # Under strict=False it is always a marked fallback.
        self.generation_failures = validate_generation_failures(generation_failures)
        # Called with one dict per decision on a model-generated slot (every
        # retry included) when set; the backend maps the ids to the caller's.
        self.trace_sink: Optional[Callable[[dict], None]] = None
        self.registry = registry
        self.batch_size = batch_size
        # Declared ceiling on encoded input length. None keeps the
        # historical warning: the practical limit depends on the model
        # and the hardware, so it is a decision to declare.
        self.max_encoded_length = max_encoded_length
        # Opt-in: preserve the profile's first pass, then double the budget
        # only for an incomplete selected candidate. Never return a prefix or
        # silently COPY when the finite ceiling is exhausted.
        self.decoder_retry_max_length = decoder_retry_max_length

    def run(
        self,
        inputs: list[ModelInput],
        profile: LangProfile,
        enhance: bool = False,
        dict_validator: Optional[DictValidator] = None,
        strict: bool = True,
    ) -> list[WordPrediction]:
        """
        Run inference on all model inputs for a given language (§8).

        1. Sort inputs by length for efficient padding.
        2. Batch and run beam-search generation.
        3. Apply postprocessor (alnum/none + bias).
        4. Apply safety rules (always) and enhanced cleanup (if enabled).
        5. Return predictions in original order.

        Args:
            inputs: Model inputs from Stage 3.
            profile: Language profile.
            enhance: Whether to apply dict validation and confidence triage
                after safety rules. Safety rules (false-merge,
                punctuation-only, hyphen-prefix, and casing-only for profiles
                that lowercase the input) always run regardless.
            dict_validator: Optional DictValidator for Tier-1 dictionary
                reranking (only used when enhance=True).

        Returns:
            List of WordPrediction, one per input, in the original input order.
        """
        if not inputs:
            return []

        model = self.registry.get_model(profile.model, profile.lang)
        tokenizer = self.registry.tokenizer_for(model)
        postprocessor = get_postprocessor(profile.postprocess, profile.bias)
        # Safety rules always run; dict validation and confidence triage
        # only run when enhance=True. The casing-only → COPY rule applies
        # only when the profile lowercases the model input: otherwise the
        # model saw the original casing and a case-only change is its
        # normalization (e.g. German noun capitalization), regardless of
        # enhance.
        cleanup = CleanupRules(
            profile.lang,
            dict_validator=dict_validator if enhance else None,
            revert_casing_only=profile.lowercase,
        )

        # Sort by length for efficient batching
        sorted_inputs, original_indices = sort_by_length(inputs)
        batches = batch_inputs(sorted_inputs, self.batch_size)

        # Collect predictions in sorted order
        sorted_predictions: list[WordPrediction] = []

        for batch in batches:
            batch_preds = self._run_batch(
                batch, model, tokenizer, profile, postprocessor, cleanup,
                enhance, strict=strict,
            )
            sorted_predictions.extend(batch_preds)

        # Restore original order
        predictions = [None] * len(inputs)
        for sorted_idx, orig_idx in enumerate(original_indices):
            predictions[orig_idx] = sorted_predictions[sorted_idx]

        return predictions  # type: ignore

    @staticmethod
    def _decode_span_target(output_ids, tokenizer) -> "DecodedOutput":
        """
        Read the first span of a sentinel-wrapped output sequence.

        Output format: ``<extra_id_0> content <extra_id_1> [extra] </s>``.
        Decoding with ``skip_special_tokens=True`` would concatenate *every*
        span's content, so only the first span is read.

        The state machine tracks span start and end separately from the
        content. Testing content alone cannot distinguish "no span found" from
        "first span was empty", and an empty first span is a legitimate
        prediction — the deletion/merge-tail label. Treating it as "not found"
        used to fall back to decoding the whole sequence and return a *later*
        span's text as if it were the first, inventing content for the slot.

        In ByT5, sentinel tokens have IDs >= 259 (both old and new tokenizer
        conventions). Byte tokens have IDs 3-258.
        """
        SENTINEL_MIN = 259
        content_ids: list[int] = []
        stray_ids: list[int] = []
        saw_span_start = False
        saw_span_end = False
        saw_eos = False
        ids = tuple(int(i) for i in output_ids.tolist())
        eos_index = next((p for p, i in enumerate(ids) if i == _EOS_ID), None)

        for tok_id in ids:
            if tok_id >= SENTINEL_MIN:
                if saw_span_start:
                    saw_span_end = True
                    break              # second sentinel closes the first span
                saw_span_start = True
            elif tok_id <= 2:          # pad, eos, unk
                if tok_id == 1:        # </s>
                    saw_eos = True
                if saw_span_start or saw_eos:
                    break
            elif saw_span_start:
                content_ids.append(tok_id)
            else:
                # Content before any sentinel. Kept, not dropped: this is a
                # plain-text target reaching a span reader.
                stray_ids.append(tok_id)

        if saw_span_start:
            text = tokenizer.decode(
                content_ids, skip_special_tokens=False,
            ).strip() if content_ids else ""
            utf8_valid, utf8_error = _utf8_status(content_ids)
            return DecodedOutput(
                text=text,
                complete=saw_span_end or saw_eos,
                saw_span_start=True,
                saw_span_end=saw_span_end,
                saw_eos=saw_eos,
                utf8_valid=utf8_valid,
                utf8_error=utf8_error,
                ids=ids,
                eos_index=eos_index,
            )

        # No span opened. Two very different cases live here, and collapsing
        # them is how a real prediction turns into a deletion:
        #   - nothing but EOS  -> a complete, empty prediction
        #   - content, no span -> the checkpoint emits plain text, and this
        #                         reader is the wrong one for it
        if stray_ids:
            utf8_valid, utf8_error = _utf8_status(stray_ids)
            return DecodedOutput(
                text=tokenizer.decode(
                    stray_ids, skip_special_tokens=False,
                ).strip(),
                complete=saw_eos,
                saw_span_start=False,
                saw_span_end=False,
                saw_eos=saw_eos,
                content_without_span=True,
                utf8_valid=utf8_valid,
                utf8_error=utf8_error,
                ids=ids,
                eos_index=eos_index,
            )

        return DecodedOutput(
            text="",
            complete=saw_eos,
            saw_span_start=False,
            saw_span_end=False,
            saw_eos=saw_eos,
            ids=ids,
            eos_index=eos_index,
        )

    @staticmethod
    def _decode_plain_target(output_ids, tokenizer) -> "DecodedOutput":
        """
        Read a plain-text target sequence — no sentinels expected.

        Used for checkpoints whose training targets are the bare normalized
        word. An EOS-only sequence decodes to ``""``: a complete prediction of
        the empty string, not a failure.

        ``text`` is still the tokenizer's decode, so beam selection sees the
        same strings as before. Whether those strings can be trusted is read
        from the IDs: the payload is the byte IDs between the decoder-start
        ID and the first EOS, checked as strict UTF-8. Padding is expected
        only as a trailing run (after EOS, or after an unfinished sequence
        shorter than the batch). Any other ID before EOS — UNK, a sentinel,
        padding followed by content — and anything but padding/EOS after it
        is recorded in ``unexpected_ids``: the tokenizer's decode would drop
        it silently and turn a malformed output into a valid-looking one.
        """
        ids = tuple(int(i) for i in output_ids.tolist())
        start = 1 if ids and ids[0] == _PAD_ID else 0      # decoder start
        end = len(ids)
        while end > start and ids[end - 1] == _PAD_ID:      # trailing padding
            end -= 1
        payload: list[int] = []
        unexpected: list[tuple[int, int]] = []
        eos_index: Optional[int] = None
        for pos in range(start, end):
            tok = ids[pos]
            if eos_index is None:
                if tok == _EOS_ID:
                    eos_index = pos
                elif _BYTE_ID_MIN <= tok <= _BYTE_ID_MAX:
                    payload.append(tok)
                else:
                    unexpected.append((pos, tok))
            elif tok not in (_PAD_ID, _EOS_ID):
                unexpected.append((pos, tok))
        saw_eos = eos_index is not None
        utf8_valid, utf8_error = _utf8_status(payload)
        text = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        return DecodedOutput(
            text=text,
            complete=saw_eos,
            saw_span_start=False,
            saw_span_end=False,
            saw_eos=saw_eos,
            utf8_valid=utf8_valid,
            utf8_error=utf8_error,
            unexpected_ids=tuple(unexpected),
            ids=ids,
            eos_index=eos_index,
        )

    @staticmethod
    def _extract_first_span(output_ids, tokenizer) -> str:
        """Backward-compatible wrapper returning only the span text."""
        return InferenceEngine._decode_span_target(output_ids, tokenizer).text

    def _decode_sequences(
        self, sequences, tokenizer, target_format: str = "span",
    ) -> list["DecodedOutput"]:
        """Decode a batch according to the checkpoint's target format."""
        decode = (
            self._decode_plain_target if target_format == "plain"
            else self._decode_span_target
        )
        return [decode(seq, tokenizer) for seq in sequences]

    @staticmethod
    def _check_selected_decode(
        decoded: "DecodedOutput",
        model_input: ModelInput,
        profile: LangProfile,
        target_format: str,
    ) -> None:
        """
        Refuse a selected candidate that the decoder could not read as a
        finished prediction.

        Checked in this order: a format problem (content outside a span, or
        IDs a plain target cannot hold), then an unfinished candidate, then
        bytes that are not valid UTF-8. A candidate cut short usually also
        stops in the middle of a character; it is reported as unfinished.

        Raises:
            UfalGenerationFailure: The chosen beam was cut short
                (``incomplete_generation``), or its bytes are not valid UTF-8
                (``invalid_utf8``).
            BackendContractError: The chosen beam carries content the
                configured target format cannot express.
        """
        where = (
            f"(sentence={model_input.sentence_id}, "
            f"token={model_input.word_id}, "
            f"raw={model_input.raw_token.text!r})"
        )
        if decoded.content_without_span:
            raise BackendContractError(
                f"ufal: the selected beam for {where} produced content with no "
                f"sentinel span, but this checkpoint is configured as "
                f"target_format={target_format!r}. Its targets look like plain "
                f"text; reading them as spans would report {decoded.text!r} as "
                f"an empty prediction. Declare target_format='plain' for this "
                f"checkpoint in compatibility_map."
            )
        if decoded.unexpected_ids:
            position, token_id = decoded.unexpected_ids[0]
            raise BackendContractError(
                f"ufal: the selected beam for {where} holds {len(decoded.unexpected_ids)} "
                f"ID(s) a {target_format!r} target cannot hold, first ID {token_id} "
                f"at position {position} (UNK, a sentinel, or padding inside the "
                f"sequence; or content after EOS). Decoding would drop them and "
                f"report a malformed output as a prediction."
            )
        if not decoded.complete:
            raise UfalGenerationFailure(
                f"ufal: the selected beam for {where} did not finish within "
                f"decoder_max_length={profile.decoder_max_length}. A truncated "
                f"decode is a prefix, not a normalization.",
                kind=GENERATION_FAILURE_INCOMPLETE,
                sentence_id=model_input.sentence_id, word_id=model_input.word_id,
                decoder_max_length=profile.decoder_max_length,
            )
        if not decoded.utf8_valid:
            raise UfalGenerationFailure(
                f"ufal: the selected beam for {where} ended (EOS) but its bytes "
                f"are not valid UTF-8 ({decoded.utf8_error}), at "
                f"decoder_max_length={profile.decoder_max_length}. The "
                f"tokenizer's decode would drop the invalid bytes and return a "
                f"different string than the model produced.",
                kind=GENERATION_FAILURE_INVALID_UTF8,
                sentence_id=model_input.sentence_id, word_id=model_input.word_id,
                decoder_max_length=profile.decoder_max_length,
            )

    @staticmethod
    def _postprocessor_index(postprocessor, raw_text, beam_pairs, output,
                             model_input: ModelInput) -> Optional[int]:
        """
        The index of the beam the postprocessor returned, or ``None``.

        ``None`` when the postprocessor cannot say (no ``select_index``) or
        when it used no beam (a passthrough). An index whose beam does not
        hold the string the postprocessor returned is a contract error: the
        two would then name different candidates.
        """
        select = getattr(postprocessor, "select_index", None)
        if not callable(select):
            return None
        index = select(raw_text, beam_pairs)
        if index is None:
            return None
        if not (isinstance(index, int) and 0 <= index < len(beam_pairs)
                and beam_pairs[index][0] == output):
            raise BackendContractError(
                f"ufal: the postprocessor returned {output!r} for "
                f"(sentence={model_input.sentence_id}, token={model_input.word_id}) "
                f"but names beam {index!r} as its choice; the selected beam "
                f"cannot be identified."
            )
        return index

    @staticmethod
    def _source_beam(selected_index, dict_choice, cleanup_source_known, output,
                     pre_cleanup, word_preds, word_decoded,
                     model_input: ModelInput) -> tuple[int, str]:
        """
        The beam the returned output rests on, and how it was identified.

        - The dictionary pass (``enhance``) returned a beam's string
          (*dict_choice*): the beams holding that string.
        - Otherwise the beam the postprocessor chose (*selected_index*), also
          when a safety rule rewrote its string or triage turned it into RAW:
          that beam fed the rule, and the final string may match another beam
          that played no part.
        - A postprocessor that gives no index: the beams holding its string.
        - A cleanup that cannot say what decided (``cleanup_source_known`` is
          false, ``enhance`` only): every beam the result could rest on — the
          postprocessor's pick and the beams holding the final string.

        When no beam holds the string, every beam is a candidate. If the
        candidates' decode states differ — say an unfinished beam and a
        finished one, or one with invalid bytes and a valid one — the source
        cannot be told and the call fails: picking whichever beam passes the
        check would let the guard be bypassed. Candidates in one state are
        interchangeable for the check; the lowest index is reported.

        Raises:
            BackendContractError: The source beam cannot be determined.
        """
        def holding(text):
            return {i for i, w in enumerate(word_preds) if w == text}

        if not cleanup_source_known:
            candidates = holding(output) | (
                {selected_index} if selected_index is not None else holding(pre_cleanup))
            how = "cleanup_unknown"
        elif dict_choice is not None:
            candidates, how = holding(dict_choice), "dict_rerank_text"
        elif selected_index is not None:
            return selected_index, "postprocessor_index"
        else:
            candidates, how = holding(pre_cleanup), "text"
        if not candidates:
            candidates, how = set(range(len(word_decoded))), "any_beam"

        def state(i):
            d = word_decoded[i]
            return (d.complete, d.utf8_valid, d.format_problem)

        if len({state(i) for i in candidates}) > 1:
            raise BackendContractError(
                f"ufal: cannot tell which beam produced {output!r} for "
                f"(sentence={model_input.sentence_id}, "
                f"token={model_input.word_id}, "
                f"raw={model_input.raw_token.text!r}): it may rest on beams "
                f"{sorted(candidates)}, which are in different states (finished "
                f"/ valid UTF-8 / format). No beam is chosen to pass the check."
            )
        return min(candidates), how

    def _trace_attempt(self, model_input: ModelInput, profile: LangProfile,
                       decision: str, *, final: bool, decoded=None,
                       source_beam=None, selection=None, same_text=None) -> None:
        """Hand one decision on a model-generated slot to the trace, if any."""
        if self.trace_sink is None:
            return
        record = {
            "sentence": model_input.sentence_id,
            "token": model_input.word_id,
            "raw": model_input.raw_token.text,
            "decoder_max_length": profile.decoder_max_length,
            "decision": decision,
            "final": final,
        }
        if decoded is not None:
            record.update(
                source_beam=source_beam,
                selection=selection,
                ids=list(decoded.ids),
                eos_index=decoded.eos_index,
                complete=decoded.complete,
                utf8_valid=decoded.utf8_valid,
                utf8_error=decoded.utf8_error,
                unexpected_ids=[list(p) for p in decoded.unexpected_ids],
                content_without_span=decoded.content_without_span,
                same_text_beams=same_text or [],
            )
        self.trace_sink(record)

    def _batch_extract_first_span(self, sequences, tokenizer) -> list[str]:
        """Extract first span from each sequence in a batch."""
        return [d.text for d in self._decode_sequences(sequences, tokenizer)]

    def _run_batch(
        self,
        batch: list[ModelInput],
        model: T5ForConditionalGeneration,
        tokenizer,
        profile: LangProfile,
        postprocessor,
        cleanup: CleanupRules,
        enhance: bool = False,
        strict: bool = True,
    ) -> list[WordPrediction]:
        """Run beam-search generation on a single batch.

        Under *strict* the generation output is checked for cardinality and
        completeness before it is zipped against the batch: ``zip`` silently
        stops at the shorter side, so a short or over-long set of sequences
        would drop or mis-pair predictions without any error.
        """
        if (self.decoder_retry_max_length is not None
                and self.decoder_retry_max_length < profile.decoder_max_length):
            raise ValueError(
                f"decoder_retry_max_length={self.decoder_retry_max_length} is below "
                f"the initial decoder_max_length={profile.decoder_max_length} "
                f"for {profile.lang}"
            )
        input_strings = [mi.input_str for mi in batch]

        # Tokenize
        encoded = tokenizer(
            input_strings,
            padding=True,
            truncation=False,
            pad_to_multiple_of=8,
            return_attention_mask=True,
            return_tensors="pt",
        )

        # truncation=False is intentional: truncating could clip the target or
        # its sentinels. That makes length a budget question rather than
        # something the tokenizer can absorb.
        max_len = encoded.input_ids.shape[1]
        if self.max_encoded_length is not None and max_len > self.max_encoded_length:
            # Attention scores grow with the square of this length, so the
            # cost of proceeding is not linear in the overrun. A declared
            # ceiling fails here rather than at allocation time.
            raise BackendContractError(
                f"ufal: an input encodes to {max_len} tokens, over the "
                f"declared max_encoded_length={self.max_encoded_length}. "
                f"Encoder attention scales with the square of this length "
                f"(~{6 * max_len * max_len * 4 / 2**30:.1f} GiB of scores per "
                f"input per layer at fp32). Split the record with a declared "
                f"context policy, or raise the ceiling deliberately."
            )
        if max_len > profile.encoder_max_length:
            logger.warning(
                "Batch contains inputs up to %d tokens, exceeding "
                "encoder_max_length=%d for %s. Attention cost grows with the "
                "square of this length (~%.1f GiB of scores per input per "
                "layer at fp32). This is a quality/'memory' warning, not a "
                "verified hard limit — set max_encoded_length to make it a "
                "refusal.",
                max_len, profile.encoder_max_length, profile.lang,
                6 * max_len * max_len * 4 / 2**30,
            )

        # Remap sentinel token IDs if tokenizer/model conventions differ
        input_ids = self.registry.remap_input_ids(
            encoded.input_ids, model,
        ).to(self.registry.device)
        attention_mask = encoded.attention_mask.to(self.registry.device)

        n_beams = profile.beams

        # Generate with beam search
        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                num_beams=n_beams,
                num_return_sequences=n_beams,
                repetition_penalty=1.0,
                length_penalty=1.0,
                max_length=profile.decoder_max_length,
                output_scores=True,
                return_dict_in_generate=True,
            )

        # Extract scores
        scores: list[float] = []
        if n_beams > 1:
            scores = outputs.sequences_scores.cpu().tolist()
            scores_grouped = [
                scores[i * n_beams:(i + 1) * n_beams]
                for i in range(len(batch))
            ]
        else:
            scores_grouped = [[0.0] for _ in range(len(batch))]

        # The generated sequences must line up with the batch exactly:
        # one group of n_beams per input, in order. zip() below would hide a
        # mismatch by stopping at the shorter side.
        expected_sequences = len(batch) * n_beams
        n_sequences = len(outputs.sequences)
        if strict and n_sequences != expected_sequences:
            raise BackendContractError(
                f"ufal: generation returned {n_sequences} sequence(s) for "
                f"{len(batch)} input(s) × {n_beams} beam(s) "
                f"(expected {expected_sequences})."
            )
        if strict and n_beams > 1 and len(scores) != expected_sequences:
            raise BackendContractError(
                f"ufal: generation returned {len(scores)} score(s) for "
                f"{expected_sequences} sequence(s)."
            )

        # Decode according to the checkpoint's target format. The model may
        # generate multiple spans, and skip_special_tokens=True would
        # concatenate every span's content, so only the first is read.
        target_format = self.registry.target_format(model)
        decoded_all = self._decode_sequences(
            outputs.sequences, tokenizer, target_format,
        )
        # Release vocabulary-sized GPU score buffers before retrying a target.
        del outputs

        # Completion is checked per *selected* candidate further down, not
        # here: beam 0 is only the model's first choice, and the postprocessor
        # or a cleanup rule may pick another beam. Checking beam 0 would clear
        # a truncated beam that then gets selected.
        decoded_groups = [
            decoded_all[i * n_beams:(i + 1) * n_beams]
            for i in range(len(batch))
        ]
        decoded = [d.text for d in decoded_all]
        decoded_grouped = [
            decoded[i * n_beams:(i + 1) * n_beams]
            for i in range(len(batch))
        ]

        # Postprocess each word
        predictions: list[WordPrediction] = []
        for mi, word_preds, word_scores, word_decoded in zip(
            batch, decoded_grouped, scores_grouped, decoded_groups,
        ):
            # Clean predictions (strip whitespace — the model sometimes appends
            # trailing spaces to byte-level output)
            word_preds = [w.replace("\n", "").replace("\t", " ").strip() for w in word_preds]
            beam_pairs = list(zip(word_preds, word_scores))

            # For lowercase languages, use the lowercased form for postprocessor
            # identity comparison (UFAL's postprocessor receives lowercased input
            # from the .norm.masked files). This ensures the bias rebalancing
            # correctly identifies the identity/copy candidate.
            raw_text = mi.raw_token.text
            if profile.lowercase:
                raw_text = raw_text.lower()

            # Apply postprocessor (AlnumPostprocessor may force copy for
            # multi-digit numbers and non-alphanumeric tokens).
            postprocessor_forced = postprocessor.is_passthrough(raw_text)
            output = postprocessor(raw_text, beam_pairs)
            # Which beam the postprocessor chose, by index: two beams can
            # decode to the same string (one unfinished or holding invalid
            # bytes, one valid), and only the index says which was chosen.
            selected_index = self._postprocessor_index(
                postprocessor, raw_text, beam_pairs, output, mi,
            )

            # Apply rule-based cleanup (uses original casing, not lowercased).
            # Safety rules (false-merge, punctuation-only, hyphen-prefix, and
            # casing-only for lowercasing profiles) always run. Dict
            # validation and confidence triage only run when enhance=True.
            pre_cleanup = output
            # Under enhance, which beam string the dictionary pass returned (or
            # None: the result rests on the postprocessor's pick). A cleanup
            # that cannot say leaves the source to _source_beam's caution.
            dict_choice: Optional[str] = None
            cleanup_source_known = True
            if enhance:
                clean_with_source = getattr(cleanup, "clean_with_source", None)
                if callable(clean_with_source):
                    output, dict_choice = clean_with_source(
                        mi.raw_token.text, output, beam_pairs)
                else:
                    output = cleanup.clean(mi.raw_token.text, output, beam_pairs)
                    cleanup_source_known = False
            else:
                output = cleanup.safety_clean(mi.raw_token.text, output)

            # A passthrough rule returns the RAW token without consulting the
            # beams — punctuation such as "..." or an emoticon such as ":)))"
            # under AlnumPostprocessor — so the prediction depends on no
            # generated sequence and there is no selected beam to validate.
            # Validating anyway means falling back to beam 0, a candidate the
            # output never used; when that beam is a degenerate, unfinished
            # repetition, retry doubles the decoder length to the ceiling and
            # then rejects a token whose output was fixed from the start.
            #
            # The exemption is keyed on the rule firing, never on
            # ``output == raw``: the model may legitimately choose COPY, and
            # that choice still rests on a beam that must be complete. It also
            # requires that nothing downstream consulted the beams:
            # ``safety_clean`` sees only (raw, output), but ``clean`` under
            # ``enhance`` reranks the beams and can return one of them, which
            # makes the output model-dependent again. The final check that the
            # postprocessor really returned the passthrough value guards
            # against a postprocessor whose ``is_passthrough`` and ``__call__``
            # disagree.
            passthrough_output = (
                postprocessor_forced
                and not enhance
                and pre_cleanup == raw_text
            )

            # Check the candidate that actually comes back. Cleanup — the
            # dictionary pass in particular — can select a *different* beam
            # than the postprocessor did, so validating the postprocessor's
            # pick would clear a truncated beam that then gets returned.
            # The source is the beam the postprocessor chose, also when a
            # safety rule rewrote its string (that beam fed the rule) — with or
            # without ``enhance``. When the dictionary pass returned another
            # beam's string, that string names the source; if it matches beams
            # in different states, the source cannot be told and the call
            # fails (see _source_beam).
            #
            # Two failures of the selected beam — it never finished, or its
            # bytes are not valid UTF-8 — are generation failures: an
            # unfinished beam first gets every configured retry; then a strict
            # run with generation_failures="fail" raises, and otherwise the
            # slot becomes a marked fallback (RAW text, source "fallback",
            # ``failure`` set). A format problem is not one of them: it raises
            # under strict, and keeps the historical best effort otherwise.
            if passthrough_output:
                self._trace_attempt(mi, profile, "passthrough", final=True)
            elif word_decoded:
                source_beam, selection = self._source_beam(
                    selected_index, dict_choice, cleanup_source_known,
                    output, pre_cleanup, word_preds, word_decoded, mi,
                )
                selected = word_decoded[source_beam]
                attempt = dict(
                    decoded=selected, source_beam=source_beam, selection=selection,
                    same_text=[
                        {"index": i, "complete": word_decoded[i].complete,
                         "utf8_valid": word_decoded[i].utf8_valid,
                         "format_problem": word_decoded[i].format_problem}
                        for i, w in enumerate(word_preds)
                        if w == word_preds[source_beam] and i != source_beam
                    ],
                )
                if selected.format_problem:
                    if strict:
                        self._trace_attempt(mi, profile, "format_error",
                                            final=True, **attempt)
                        self._check_selected_decode(
                            selected, mi, profile, target_format,
                        )
                    self._trace_attempt(mi, profile, "accepted_lenient",
                                        final=True, **attempt)
                else:
                    kind = (GENERATION_FAILURE_INCOMPLETE if not selected.complete
                            else GENERATION_FAILURE_INVALID_UTF8 if not selected.utf8_valid
                            else None)
                    if (kind == GENERATION_FAILURE_INCOMPLETE
                            and self.decoder_retry_max_length is not None
                            and profile.decoder_max_length < self.decoder_retry_max_length):
                        next_length = min(
                            profile.decoder_max_length * 2, self.decoder_retry_max_length,
                        )
                        logger.warning(
                            "UFAL retry: lang=%s sentence=%d token=%d selected beam "
                            "incomplete; decoder_max_length %d -> %d (ceiling %d)",
                            profile.lang, mi.sentence_id, mi.word_id,
                            profile.decoder_max_length, next_length,
                            self.decoder_retry_max_length,
                        )
                        self._trace_attempt(mi, profile, "retry", final=False, **attempt)
                        # Re-run selection/cleanup/validation for this target
                        # only. Keep completed neighbours and global IDs.
                        predictions.extend(self._run_batch(
                            [mi], model, tokenizer,
                            replace(profile, decoder_max_length=next_length),
                            postprocessor, cleanup, enhance=enhance, strict=strict,
                        ))
                        continue
                    if kind is not None:
                        self._trace_attempt(mi, profile, kind, final=True, **attempt)
                        if strict and self.generation_failures == "fail":
                            self._check_selected_decode(
                                selected, mi, profile, target_format,
                            )
                            raise BackendContractError(   # pragma: no cover
                                f"ufal: internal error: {kind} was not raised")
                        logger.warning(
                            "UFAL generation failure recorded: lang=%s sentence=%d "
                            "token=%d %s at decoder_max_length=%d",
                            profile.lang, mi.sentence_id, mi.word_id, kind,
                            profile.decoder_max_length,
                        )
                        predictions.append(WordPrediction(
                            sentence_id=mi.sentence_id,
                            word_id=mi.word_id,
                            raw_token_text=mi.raw_token.text,
                            output=mi.raw_token.text,
                            score=0.0,
                            all_beams=beam_pairs,
                            source=FALLBACK_SOURCE,
                            failure=kind,
                        ))
                        continue
                    self._trace_attempt(mi, profile, "accepted", final=True, **attempt)

            source = classify_source(postprocessor_forced, output, pre_cleanup)

            # Find the score of the actually selected output.
            # After postprocessor + cleanup, 'output' may differ from beam 0.
            # Using beam 0's score would give abstention/cascade the wrong
            # confidence signal.
            selected_score = next(
                (s for w, s in beam_pairs if w == output),
                beam_pairs[0][1] if beam_pairs else 0.0,
            )

            predictions.append(WordPrediction(
                sentence_id=mi.sentence_id,
                word_id=mi.word_id,
                raw_token_text=mi.raw_token.text,
                output=output,
                score=selected_score,
                all_beams=beam_pairs,
                source=source,
            ))

        return predictions
