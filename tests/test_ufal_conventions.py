"""Which UFAL checkpoint, revision and convention a run uses.

Covers the shipped declarations, the resolver every path shares (runtime,
``mlnorm download``, the preflight diagnostic), and what a run records:
manifest fields and the checkpoint binding. Nothing here loads weights,
downloads or touches the network: model, tokenizer and Hub calls are fakes
that record what they were asked for.
"""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from mlnorm.backends.ufal.conventions import (
    PACKAGE_DECLARATIONS,
    STATUS_EXPLICIT_ONLY,
    STATUS_SUPPORTED,
    UfalConventionError,
    resolve_checkpoint,
)
from mlnorm.profiles import get_profile
from mlnorm.resource_registry import (
    DEFAULT_LOCKFILE_NAME,
    LOCKFILE_SCHEMA_VERSION,
    TOKENIZER_REPO_ID,
    TOKENIZER_REVISION,
    UFAL_MODEL_REVISIONS,
    Lockfile,
    LockfileEntry,
    reset_active_lockfile,
    resolve_revision,
)

ORIG12 = ["da", "de", "en", "es", "hr", "it", "nl", "sl", "sr", "tr", "iden", "trde"]
UNDECLARED = ["ja", "ko", "th"]
# The code-switched checkpoints, declared for the revisions checked on their own.
CODE_SWITCHED = [("iden", "1c193cc1720deb17c99597efd841d3d630b0780a"),
                 ("trde", "63680a172c5e560df398b522a49a22828c4f3fd6")]
LEGACY = {"whitespace": "legacy", "target_format": "plain", "sentinel_id_0_model": 383}
SPACED = {"whitespace": "spaced", "target_format": "plain", "sentinel_id_0_model": 259}
DE = get_profile("de").model
EN = get_profile("en").model
JA = get_profile("ja").model       # no shipped convention: the undeclared example
VI = get_profile("vi").model
OTHER_REVISION = "b" * 40


def _model(lang):
    return get_profile(lang).model


@pytest.fixture(autouse=True)
def _no_lockfile(monkeypatch):
    """Each test sees no lockfile unless it installs one."""
    monkeypatch.setattr("mlnorm.resource_registry._find_lockfile", lambda *a, **k: None)
    reset_active_lockfile()
    yield
    reset_active_lockfile()


@pytest.fixture
def lockfile(tmp_path, monkeypatch):
    """Install a lockfile with the given ``{resource_id: (repo_id, revision)}``."""
    def install(entries):
        lf = Lockfile(schema_version=LOCKFILE_SCHEMA_VERSION, resources={
            rid: LockfileEntry(resource_id=rid, repo_id=repo, repo_type="model",
                               revision=rev)
            for rid, (repo, rev) in entries.items()})
        path = tmp_path / DEFAULT_LOCKFILE_NAME
        lf.save(path)
        monkeypatch.setattr("mlnorm.resource_registry._find_lockfile", lambda *a, **k: path)
        reset_active_lockfile()
        return path
    return install


# ---------------------------------------------------------------------------
# Shipped declarations
# ---------------------------------------------------------------------------

class TestShippedDeclarations:
    def test_each_declaration_is_for_the_revision_the_registry_pins(self):
        """Re-pinning a checkpoint must be paired with a new declaration."""
        for (model, revision), declaration in PACKAGE_DECLARATIONS.items():
            assert UFAL_MODEL_REVISIONS[model] == revision == declaration.revision

    def test_every_pin_is_a_commit(self):
        from mlnorm.backends.ufal.conventions import is_commit_sha

        assert all(is_commit_sha(rev) for rev in UFAL_MODEL_REVISIONS.values())
        assert is_commit_sha(TOKENIZER_REVISION)

    def test_original_family(self):
        for lang in ORIG12:
            declaration = PACKAGE_DECLARATIONS[(_model(lang), UFAL_MODEL_REVISIONS[_model(lang)])]
            assert declaration.convention.to_dict() == LEGACY
            assert declaration.status == STATUS_SUPPORTED

    @pytest.mark.parametrize("lang, revision", CODE_SWITCHED)
    def test_code_switched_checkpoints_carry_their_own_evidence(self, lang, revision):
        declaration = PACKAGE_DECLARATIONS[(_model(lang), revision)]
        assert declaration.convention.to_dict() == LEGACY
        assert declaration.status == STATUS_SUPPORTED
        family = PACKAGE_DECLARATIONS[(DE, UFAL_MODEL_REVISIONS[DE])].evidence
        assert declaration.evidence != family
        assert "Checked on its own on the first 50 sentences" in declaration.evidence

    def test_id_vi_are_declared_but_not_enabled_through_the_profile(self):
        for lang in ("id", "vi"):
            declaration = PACKAGE_DECLARATIONS[(_model(lang), UFAL_MODEL_REVISIONS[_model(lang)])]
            assert declaration.convention.to_dict() == SPACED
            assert declaration.status == STATUS_EXPLICIT_ONLY

    def test_no_declaration_for_checkpoints_without_evidence(self):
        declared = {model for model, _ in PACKAGE_DECLARATIONS}
        assert not declared & {_model(lang) for lang in UNDECLARED}


# ---------------------------------------------------------------------------
# The resolver
# ---------------------------------------------------------------------------

class TestResolver:
    @pytest.mark.parametrize("lang", ORIG12)
    def test_profile_default_uses_the_shipped_declaration(self, lang):
        resolved = resolve_checkpoint(lang, _model(lang))
        assert resolved.model == _model(lang)
        assert resolved.revision == UFAL_MODEL_REVISIONS[_model(lang)]
        assert resolved.revision_source == "registry"
        assert resolved.convention.to_dict() == LEGACY
        assert resolved.convention_source == "package"
        assert not resolved.selected_explicitly

    @pytest.mark.parametrize("lang, revision", CODE_SWITCHED)
    def test_code_switched_profiles_resolve_by_default(self, lang, revision):
        resolved = resolve_checkpoint(lang, _model(lang))
        assert (resolved.model, resolved.revision) == (_model(lang), revision)
        assert resolved.revision_source == "registry"
        assert resolved.convention_source == "package"
        assert resolved.convention.to_dict() == LEGACY

    @pytest.mark.parametrize("lang", UNDECLARED)
    def test_undeclared_checkpoint_is_refused_naming_revision_and_fields(self, lang):
        with pytest.raises(UfalConventionError) as exc:
            resolve_checkpoint(lang, _model(lang))
        message = str(exc.value)
        assert "no convention is declared" in message
        assert UFAL_MODEL_REVISIONS[_model(lang)] in message
        for field in ("whitespace", "target_format", "sentinel_id_0_model", "revision"):
            assert field in message

    @pytest.mark.parametrize("lang", ["id", "vi"])
    def test_explicit_only_needs_an_explicit_selection(self, lang):
        with pytest.raises(UfalConventionError, match="not enabled through the language profile"):
            resolve_checkpoint(lang, _model(lang))
        resolved = resolve_checkpoint(lang, _model(lang), model_map={lang: _model(lang)})
        assert resolved.selected_explicitly
        assert resolved.convention.to_dict() == SPACED
        assert resolved.convention_source == "package"

    def test_explicit_declaration_with_the_cached_revision(self):
        """How a checkpoint without a shipped convention is tried: declared for its revision."""
        revision = UFAL_MODEL_REVISIONS[JA]
        resolved = resolve_checkpoint(
            "ja", JA, compatibility_map={JA: {**SPACED, "revision": revision}})
        assert resolved.convention_source == "explicit"
        assert resolved.revision == revision and resolved.revision_source == "registry"
        assert resolved.convention.to_dict() == SPACED

    def test_explicit_declaration_must_name_the_revision(self):
        with pytest.raises(UfalConventionError, match="must also name the revision"):
            resolve_checkpoint("ja", JA, compatibility_map={JA: dict(SPACED)})

    def test_declaration_for_another_revision_is_refused(self):
        with pytest.raises(UfalConventionError, match="declared for revision"):
            resolve_checkpoint("ja", JA, compatibility_map={
                JA: {**SPACED, "revision": OTHER_REVISION}})

    def test_a_declaration_agreeing_with_the_shipped_one_is_accepted(self):
        resolved = resolve_checkpoint("de", DE, compatibility_map={DE: dict(LEGACY)})
        assert resolved.convention_source == "package"

    def test_conflicting_declaration_is_refused_without_the_flag(self):
        with pytest.raises(UfalConventionError, match="allow_convention_override") as exc:
            resolve_checkpoint("de", DE, compatibility_map={DE: dict(SPACED)})
        assert "mlnorm ships" in str(exc.value)

    def test_override_needs_the_revision(self):
        with pytest.raises(UfalConventionError, match="must name the revision"):
            resolve_checkpoint("de", DE, compatibility_map={DE: dict(SPACED)},
                               allow_convention_override=True)

    def test_override_with_flag_and_revision(self):
        revision = UFAL_MODEL_REVISIONS[DE]
        resolved = resolve_checkpoint(
            "de", DE, compatibility_map={DE: {**SPACED, "revision": revision}},
            allow_convention_override=True)
        assert resolved.convention_source == "override"
        assert resolved.convention.to_dict() == SPACED
        assert resolved.package_convention.to_dict() == LEGACY
        assert resolved.describe()["package_convention"] == LEGACY

    @pytest.mark.parametrize("value", ["true", 1, None, "yes"])
    def test_override_flag_must_be_a_boolean(self, value):
        with pytest.raises(UfalConventionError, match="must be true or false"):
            resolve_checkpoint("de", DE, allow_convention_override=value)

    def test_same_checkpoint_other_revision_has_no_shipped_declaration(self, lockfile):
        lockfile({"ufal.model.de": (DE, OTHER_REVISION)})
        with pytest.raises(UfalConventionError, match="no convention is declared"):
            resolve_checkpoint("de", DE)
        resolved = resolve_checkpoint(
            "de", DE, compatibility_map={DE: {**LEGACY, "revision": OTHER_REVISION}})
        assert resolved.revision == OTHER_REVISION
        assert resolved.revision_source == "lockfile"
        assert resolved.convention_source == "explicit"

    @pytest.mark.parametrize("lang", ["iden", "trde"])
    def test_code_switched_checkpoint_other_revision_is_refused(self, lockfile, lang):
        """The declaration holds for the checked revision only."""
        lockfile({f"ufal.model.{lang}": (_model(lang), OTHER_REVISION)})
        with pytest.raises(UfalConventionError, match="no convention is declared"):
            resolve_checkpoint(lang, _model(lang))

    def test_lockfile_entry_for_another_repository_is_not_applied(self, lockfile):
        """model_map loads en's repository for de: de's lockfile entry pins other weights."""
        lockfile({"ufal.model.de": (DE, OTHER_REVISION)})
        resolved = resolve_checkpoint("de", DE, model_map={"de": EN})
        assert resolved.model == EN
        assert resolved.revision == UFAL_MODEL_REVISIONS[EN]
        assert resolved.revision_source == "registry"
        # The shared helper applies the same rule.
        assert resolve_revision(EN, resource_id="ufal.model.de") == UFAL_MODEL_REVISIONS[EN]
        assert resolve_revision(DE, resource_id="ufal.model.de") == OTHER_REVISION

    def test_unpinned_hub_checkpoint_is_refused_unless_its_declaration_names_a_revision(self):
        with pytest.raises(UfalConventionError, match="no pinned revision"):
            resolve_checkpoint("de", DE, model_map={"de": "someone/ufal-de-ft"})
        resolved = resolve_checkpoint(
            "de", DE, model_map={"de": "someone/ufal-de-ft"},
            compatibility_map={"someone/ufal-de-ft": {**SPACED, "revision": OTHER_REVISION}})
        assert resolved.revision == OTHER_REVISION
        assert resolved.revision_source == "declaration"

    @pytest.mark.parametrize("revision", [
        "main", "refs/pr/1", "v1.0", UFAL_MODEL_REVISIONS[JA][:8],
        UFAL_MODEL_REVISIONS[JA].upper(), UFAL_MODEL_REVISIONS[JA] + "0"])
    def test_a_declared_revision_must_be_a_commit(self, revision):
        """A branch can move to other weights under the same name."""
        with pytest.raises(UfalConventionError, match="not a full commit SHA"):
            resolve_checkpoint("ja", JA, compatibility_map={
                JA: {**SPACED, "revision": revision}})

    def test_a_lockfile_branch_pin_is_refused(self, lockfile):
        lockfile({"ufal.model.de": (DE, "main")})
        with pytest.raises(UfalConventionError, match="lockfile pin ufal.model.de .* not a full commit SHA"):
            resolve_checkpoint("de", DE)

    def test_the_tokenizer_fallback_is_pinned_and_recorded(self, lockfile):
        default = resolve_checkpoint("de", DE)
        assert default.tokenizer_fallback == (TOKENIZER_REPO_ID, TOKENIZER_REVISION)
        assert default.identity()["tokenizer_fallback"] == {
            "repo": TOKENIZER_REPO_ID, "revision": TOKENIZER_REVISION}
        lockfile({"tokenizer.byt5-small": (TOKENIZER_REPO_ID, OTHER_REVISION)})
        pinned = resolve_checkpoint("de", DE)
        assert pinned.tokenizer_fallback == (TOKENIZER_REPO_ID, OTHER_REVISION)
        assert (pinned.model, pinned.revision) == (default.model, default.revision)
        assert pinned.identity() != default.identity()

    def test_a_tokenizer_branch_pin_is_refused(self, lockfile):
        lockfile({"tokenizer.byt5-small": (TOKENIZER_REPO_ID, "main")})
        with pytest.raises(UfalConventionError, match="base tokenizer .* not a full commit SHA"):
            resolve_checkpoint("de", DE)

    def test_local_checkpoint(self, tmp_path):
        ckpt = tmp_path / "ckpt"
        with pytest.raises(FileNotFoundError, match="does not exist"):
            resolve_checkpoint("de", DE, model_map={"de": str(ckpt)})
        ckpt.mkdir()
        with pytest.raises(UfalConventionError, match="no convention is declared for this checkpoint\\."):
            resolve_checkpoint("de", DE, model_map={"de": str(ckpt)})
        resolved = resolve_checkpoint("de", DE, model_map={"de": str(ckpt)},
                                      compatibility_map={str(ckpt): dict(SPACED)})
        assert resolved.local and resolved.revision is None
        assert resolved.revision_source == "local"
        assert resolved.convention_source == "explicit"
        with pytest.raises(UfalConventionError, match="has no revision"):
            resolve_checkpoint("de", DE, model_map={"de": str(ckpt)}, compatibility_map={
                str(ckpt): {**SPACED, "revision": OTHER_REVISION}})


# ---------------------------------------------------------------------------
# Runtime: what gets loaded, at which revision, with which convention
# ---------------------------------------------------------------------------

class _FakeModel:
    def __init__(self):
        weight = SimpleNamespace(data_ptr=lambda: 1)       # tied: the head is re-read
        self.lm_head = SimpleNamespace(weight=weight)
        self.shared = SimpleNamespace(weight=weight)
        self.config = SimpleNamespace(vocab_size=384, tie_word_embeddings=True)

    def eval(self):
        return self

    def to(self, device):
        return self


@pytest.fixture
def hub(monkeypatch):
    """Fake weights, tokenizer and Hub file reads; records every request."""
    torch = pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[ufal]'")  # noqa: F841
    import huggingface_hub

    from mlnorm.backends.ufal import inference

    calls = SimpleNamespace(weights=[], tokenizers=[], heads=[], no_tokenizer=set())

    def weights(path, cache_dir=None, revision=None, local_files_only=False):
        calls.weights.append((path, revision))
        return _FakeModel()

    def tokenizer(source, cache_dir=None, use_fast=False, revision=None,
                  local_files_only=False):
        calls.tokenizers.append((source, revision))
        if source in calls.no_tokenizer:
            raise OSError(f"{source} ships no tokenizer files")
        return SimpleNamespace(convert_tokens_to_ids=lambda token: 259, vocab_size=256)

    def head(repo, filename, cache_dir=None, revision=None, local_files_only=False):
        calls.heads.append((repo, revision))
        raise OSError("no weights in this test")

    monkeypatch.setattr(inference.T5ForConditionalGeneration, "from_pretrained", weights)
    monkeypatch.setattr(inference.AutoTokenizer, "from_pretrained", tokenizer)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", head)
    return calls


class TestRuntime:
    def test_undeclared_checkpoint_is_refused_before_its_weights_are_touched(self, hub):
        from mlnorm.backends.ufal.inference import ModelRegistry

        registry = ModelRegistry(device="cpu")
        with pytest.raises(UfalConventionError, match="no convention is declared"):
            registry.get_model(JA, "ja")
        assert hub.weights == [] and hub.tokenizers == [] and hub.heads == []

    def test_the_resolved_revision_reaches_weights_tokenizer_and_head(self, hub, lockfile):
        from mlnorm.backends.ufal.inference import ModelRegistry

        lockfile({"ufal.model.de": (DE, OTHER_REVISION)})
        registry = ModelRegistry(device="cpu", compatibility_map={
            DE: {**LEGACY, "revision": OTHER_REVISION}})
        model = registry.get_model(DE, "de")
        assert hub.weights == [(DE, OTHER_REVISION)]
        assert hub.tokenizers[0] == (DE, OTHER_REVISION)
        assert set(hub.heads) == {(DE, OTHER_REVISION)}
        compat = registry.compat_for(model)
        assert compat.revision == compat.tokenizer_revision == OTHER_REVISION
        assert compat.revision_source == "lockfile"
        assert (compat.whitespace, compat.target_format, compat.sentinel_id_0_model) == (
            "legacy", "plain", 383)
        assert compat.needs_sentinel_remap        # tokenizer 259 vs declared 383

    def test_the_fallback_tokenizer_is_loaded_at_the_resolved_commit(self, hub, lockfile):
        from mlnorm.backends.ufal.inference import ModelRegistry

        lockfile({"tokenizer.byt5-small": (TOKENIZER_REPO_ID, OTHER_REVISION)})
        hub.no_tokenizer.add(DE)
        registry = ModelRegistry(device="cpu")
        compat = registry.compat_for(registry.get_model(DE, "de"))
        assert hub.tokenizers == [(DE, UFAL_MODEL_REVISIONS[DE]),
                                  (TOKENIZER_REPO_ID, OTHER_REVISION)]
        assert (compat.tokenizer_source, compat.tokenizer_revision) == (
            TOKENIZER_REPO_ID, OTHER_REVISION)

    @pytest.mark.parametrize("own_tokenizer", [False, True],
                             ids=["fallback-used", "own-tokenizer"])
    def test_a_new_tokenizer_pin_is_not_served_from_a_cached_bundle(
            self, hub, lockfile, own_tokenizer):
        """Re-pinned base tokenizer mid-process: the bundle must follow the binding."""
        from mlnorm.backends.ufal.inference import ModelRegistry

        if not own_tokenizer:
            hub.no_tokenizer.add(DE)
        registry = ModelRegistry(device="cpu")
        first = registry.get_model(DE, "de")
        before = registry.compat_for(first)
        assert (before.tokenizer_fallback_repo, before.tokenizer_fallback_revision) == (
            TOKENIZER_REPO_ID, TOKENIZER_REVISION)
        lockfile({"tokenizer.byt5-small": (TOKENIZER_REPO_ID, OTHER_REVISION)})
        second = registry.get_model(DE, "de")
        assert second is not first
        after = registry.compat_for(second)
        assert (after.tokenizer_fallback_repo, after.tokenizer_fallback_revision) == (
            TOKENIZER_REPO_ID, OTHER_REVISION)
        if own_tokenizer:
            assert after.tokenizer_source == DE
        else:
            assert (after.tokenizer_source, after.tokenizer_revision) == (
                TOKENIZER_REPO_ID, OTHER_REVISION)
            assert hub.tokenizers[-1] == (TOKENIZER_REPO_ID, OTHER_REVISION)
        assert registry.get_model(DE, "de") is second     # and then cached as usual
        assert len(hub.weights) == 2

    def test_a_new_revision_of_a_cached_checkpoint_is_loaded_not_reused(self, hub, lockfile):
        from mlnorm.backends.ufal.inference import ModelRegistry

        registry = ModelRegistry(device="cpu")
        first = registry.get_model(DE, "de")              # registry pin, shipped declaration
        assert registry.compat_for(first).convention_source == "package"
        # Re-pinned mid-process, with a declaration for the new revision.
        lockfile({"ufal.model.de": (DE, OTHER_REVISION)})
        registry.compatibility_map = {DE: {**LEGACY, "revision": OTHER_REVISION}}
        second = registry.get_model(DE, "de")
        assert second is not first
        assert [rev for _, rev in hub.weights] == [UFAL_MODEL_REVISIONS[DE], OTHER_REVISION]
        assert registry.compat_for(second).revision == OTHER_REVISION
        assert registry.get_model(DE, "de") is second     # and then cached as usual
        assert len(hub.weights) == 2

    def test_two_conventions_alternate_in_one_process(self, hub):
        from mlnorm.backends.ufal.inference import ModelRegistry

        registry = ModelRegistry(device="cpu", model_map={"vi": VI})
        de, vi = registry.get_model(DE, "de"), registry.get_model(VI, "vi")
        for _ in range(2):
            assert registry.whitespace_mode(registry.get_model(DE, "de")) == "legacy"
            assert registry.whitespace_mode(registry.get_model(VI, "vi")) == "spaced"
        assert registry.compat_for(de).needs_sentinel_remap
        assert not registry.compat_for(vi).needs_sentinel_remap
        assert len(hub.weights) == 2

    def test_override_is_recorded_for_the_manifest(self, hub):
        from mlnorm.backends.ufal.backend import UfalBackend

        backend = UfalBackend(
            device="cpu", allow_convention_override=True,
            compatibility_map={DE: {**SPACED, "revision": UFAL_MODEL_REVISIONS[DE]}})
        backend.load("de")
        source = backend.describe_source("de")
        assert source["convention_source"] == "override"
        assert source["package_convention"] == LEGACY
        assert (source["whitespace"], source["sentinel_id_0_model"]) == ("spaced", 259)
        assert source["revision_source"] == "registry"
        assert source["tokenizer_revision"] == UFAL_MODEL_REVISIONS[DE]

    def test_shipped_convention_is_recorded_without_a_default_to_compare(self, hub):
        from mlnorm.backends.ufal.backend import UfalBackend

        backend = UfalBackend(device="cpu")
        backend.load("de")
        source = backend.describe_source("de")
        assert source["convention_source"] == "package"
        assert source["package_convention"] is None
        assert (source["whitespace"], source["target_format"], source["sentinel_id_0_model"]) \
            == ("legacy", "plain", 383)
        # The manifest carries the same base-tokenizer pair as the binding.
        assert source["tokenizer_fallback"] == {"repo": TOKENIZER_REPO_ID,
                                                "revision": TOKENIZER_REVISION}


# ---------------------------------------------------------------------------
# Preflight: refused before any input is read
# ---------------------------------------------------------------------------

class TestPreflight:
    def test_api_preflight_refuses_an_undeclared_checkpoint(self):
        pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[ufal]'")
        from mlnorm.normalizer import Normalizer

        # Pre-tokenized input: the check is about the checkpoint, not the
        # Japanese segmenter.
        with pytest.raises(UfalConventionError, match="no convention is declared"):
            Normalizer("ja", backend="ufal").check_requirements(input_is_tokenized=True)

    @pytest.mark.parametrize("lang", ["iden", "trde"])
    def test_api_preflight_accepts_the_code_switched_profiles(self, lang):
        pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[ufal]'")
        from mlnorm.normalizer import Normalizer

        Normalizer(lang, backend="ufal").check_requirements()

    def test_api_preflight_accepts_an_explicit_selection(self):
        pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[ufal]'")
        from mlnorm.normalizer import Normalizer

        with pytest.raises(UfalConventionError, match="not enabled"):
            Normalizer("vi", backend="ufal").check_requirements()
        Normalizer("vi", backend="ufal", model_map={"vi": VI}).check_requirements()

    @pytest.mark.parametrize("lang, needs", [("ja", "no convention is declared"),
                                             ("vi", "not enabled")])
    def test_cli_refuses_before_reading_input(self, tmp_path, capsys, lang, needs):
        pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[ufal]'")
        from mlnorm.cli import main

        with pytest.raises(SystemExit) as exc:
            main(["normalize-tokens", "--lang", lang, "--backend", "ufal",
                  "--input", str(tmp_path / "never-read.jsonl"),
                  "--output", str(tmp_path / "out.jsonl")])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert needs in err and "Traceback" not in err
        assert not (tmp_path / "out.jsonl").exists()


# ---------------------------------------------------------------------------
# Diagnostic and runtime agree
# ---------------------------------------------------------------------------

class TestDiagnosticMatchesRuntime:
    @pytest.mark.parametrize("backend_config", [
        {},
        {"compatibility_map": {DE: dict(LEGACY)}},
        {"compatibility_map": {DE: {**SPACED, "revision": UFAL_MODEL_REVISIONS[DE]}},
         "allow_convention_override": True},
    ], ids=["shipped", "agreeing", "override"])
    def test_same_checkpoint_and_convention(self, backend_config):
        from mlnorm.backends.ufal.backend import UfalBackend
        from mlnorm.diagnostics.ufal_preflight import resolve_effective_config

        config = resolve_effective_config(lang="de", backend_config=backend_config)
        runtime = UfalBackend(**backend_config).resolve_checkpoint("de")
        assert (config.model, config.revision) == (runtime.model, runtime.revision)
        assert {"whitespace": config.whitespace, "target_format": config.target_format,
                "sentinel_id_0_model": config.sentinel_id_0_model} == runtime.convention.to_dict()
        assert config.convention_source == runtime.convention_source

    def test_both_refuse_an_undeclared_checkpoint(self):
        from mlnorm.backends.ufal.backend import UfalBackend
        from mlnorm.diagnostics.ufal_preflight import PreflightError, resolve_effective_config

        with pytest.raises(PreflightError, match="no convention is declared"):
            resolve_effective_config(lang="ja", backend_config={})
        with pytest.raises(UfalConventionError, match="no convention is declared"):
            UfalBackend().resolve_checkpoint("ja")

    @pytest.mark.parametrize("lang, revision", CODE_SWITCHED)
    def test_both_use_the_shipped_code_switched_declarations(self, lang, revision):
        from mlnorm.backends.ufal.backend import UfalBackend
        from mlnorm.diagnostics.ufal_preflight import resolve_effective_config

        config = resolve_effective_config(lang=lang, backend_config={})
        runtime = UfalBackend().resolve_checkpoint(lang)
        assert (config.model, config.revision, config.convention_source) == (
            runtime.model, runtime.revision, runtime.convention_source) == (
            _model(lang), revision, "package")


# ---------------------------------------------------------------------------
# mlnorm download
# ---------------------------------------------------------------------------

@pytest.fixture
def downloader(monkeypatch):
    transformers = pytest.importorskip(
        "transformers", reason="needs transformers: pip install 'mlnorm-kit[ufal]'")
    import huggingface_hub

    monkeypatch.setenv("MLNORM_NETWORK_POLICY", "auto")
    calls = SimpleNamespace(snapshots=[], tokenizers=[])

    def snapshot(repo_id, revision=None, cache_dir=None, force_download=False):
        calls.snapshots.append((repo_id, revision))
        return "/nowhere"

    def tokenizer(repo_id, revision=None, use_fast=False, cache_dir=None, force_download=False):
        calls.tokenizers.append((repo_id, revision))
        return object()

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer)
    return calls


class TestDownload:
    @staticmethod
    def _run(*argv):
        from mlnorm.cli import main
        try:
            main(["download", "--backend", "ufal", *argv])
        except SystemExit as exc:
            return exc.code
        return 0

    @pytest.mark.parametrize("lang, reason", [
        ("ja", "no convention is declared"), ("ko", "no convention is declared"),
        ("th", "no convention is declared"), ("vi", "not enabled"), ("id", "not enabled"),
    ])
    def test_a_named_checkpoint_the_runtime_refuses_is_not_downloaded(
            self, downloader, capsys, lang, reason):
        assert self._run("--lang", "de", lang) == 1
        err = capsys.readouterr().err
        assert f"{lang}: {_model(lang)}: {reason}" in err
        assert downloader.snapshots == [] and downloader.tokenizers == []

    def test_a_named_declared_checkpoint_at_its_pinned_revision(self, downloader):
        from mlnorm.resource_registry import TOKENIZER_REPO_ID, TOKENIZER_REVISION

        assert self._run("--lang", "de") == 0
        assert downloader.snapshots == [(DE, UFAL_MODEL_REVISIONS[DE])]
        assert downloader.tokenizers == [(TOKENIZER_REPO_ID, TOKENIZER_REVISION)]

    def test_named_code_switched_checkpoints_at_their_declared_revisions(self, downloader):
        assert self._run("--lang", "iden", "trde") == 0
        assert downloader.snapshots == [(_model(lang), revision) for lang, revision in CODE_SWITCHED]

    def test_default_download_takes_only_what_the_profile_enables(self, downloader, capsys):
        assert self._run() == 0
        assert sorted(downloader.snapshots) == sorted(
            (_model(lang), UFAL_MODEL_REVISIONS[_model(lang)]) for lang in ORIG12)
        assert set(CODE_SWITCHED) <= {(r.rsplit("-", 1)[-1], v) for r, v in downloader.snapshots}
        out = capsys.readouterr().out
        for lang in UNDECLARED + ["id", "vi"]:
            assert f"Skipping {lang} ({_model(lang)})" in out
        assert all(revision != "main" for _, revision in downloader.snapshots)

    def test_the_tokenizer_is_fetched_at_the_pinned_commit(self, downloader, lockfile):
        lockfile({"tokenizer.byt5-small": (TOKENIZER_REPO_ID, OTHER_REVISION)})
        assert self._run("--lang", "de") == 0
        assert downloader.tokenizers == [(TOKENIZER_REPO_ID, OTHER_REVISION)]

    def test_a_tokenizer_branch_pin_stops_the_download(self, downloader, lockfile, capsys):
        lockfile({"tokenizer.byt5-small": (TOKENIZER_REPO_ID, "main")})
        assert self._run() == 1
        assert "not a full commit SHA" in capsys.readouterr().err
        assert downloader.snapshots == [] and downloader.tokenizers == []

    def test_a_lockfile_revision_without_a_declaration_is_not_downloaded(
            self, downloader, lockfile, capsys):
        lockfile({"ufal.model.de": (DE, OTHER_REVISION)})
        assert self._run("--lang", "de") == 1
        assert downloader.snapshots == []


# ---------------------------------------------------------------------------
# Checkpoint binding: resume only under the same checkpoint and convention
# ---------------------------------------------------------------------------

@pytest.fixture
def ufal_copy(monkeypatch):
    """UFAL with its real resolver, predicting each token unchanged."""
    pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[ufal]'")
    from mlnorm.backend import Candidate, TokenPrediction
    from mlnorm.backends.ufal.backend import UfalBackend

    calls = []

    def predict(self, sentences, lang, options, context=None):
        calls.append(len(sentences))
        return [[TokenPrediction(i, [Candidate(tok.text, 1.0, "model")], "ufal")
                 for i, tok in enumerate(sent)] for sent in sentences]

    monkeypatch.setattr(UfalBackend, "predict", predict)
    return calls


@pytest.fixture
def records(tmp_path):
    src = tmp_path / "in.jsonl"
    src.write_text("".join(json.dumps({"sentence_idx": i, "tokens": ["u", f"w{i}"]}) + "\n"
                           for i in range(3)), encoding="utf-8")
    return src


class TestCheckpointBinding:
    def test_identity_records_what_the_run_uses(self):
        from mlnorm.checkpoint import backend_identity
        from mlnorm.normalizer import Normalizer

        identity = backend_identity(Normalizer("de", backend="ufal"), lang="de")
        assert identity["effective"] == {
            "model": DE, "revision": UFAL_MODEL_REVISIONS[DE], **LEGACY,
            "convention_source": "package",
            "tokenizer_fallback": {"repo": TOKENIZER_REPO_ID, "revision": TOKENIZER_REVISION}}
        # Backends that cannot say what they will use add nothing.
        assert "effective" not in backend_identity(Normalizer("de", backend="mfr"), lang="de")

    def test_resume_under_the_same_checkpoint_and_convention(self, tmp_path, records, ufal_copy):
        from mlnorm.normalizer import Normalizer
        from mlnorm.runners import normalize_tokens_file

        normalize_tokens_file(Normalizer("de", backend="ufal"), str(records),
                              str(tmp_path / "a.jsonl"), checkpoint=str(tmp_path / "c1.jsonl"))
        calls = len(ufal_copy)
        normalize_tokens_file(Normalizer("de", backend="ufal"), str(records),
                              str(tmp_path / "a.jsonl"), checkpoint=str(tmp_path / "c2.jsonl"),
                              resume_checkpoint=str(tmp_path / "c1.jsonl"))
        assert len(ufal_copy) == calls                    # everything restored, nothing re-run

    def test_a_changed_convention_is_refused(self, tmp_path, records, ufal_copy):
        from mlnorm.checkpoint import CheckpointError
        from mlnorm.normalizer import Normalizer
        from mlnorm.runners import normalize_tokens_file

        normalize_tokens_file(Normalizer("de", backend="ufal"), str(records),
                              str(tmp_path / "a.jsonl"), checkpoint=str(tmp_path / "c1.jsonl"))
        override = Normalizer("de", backend="ufal", backend_config={
            "allow_convention_override": True,
            "compatibility_map": {DE: {**SPACED, "revision": UFAL_MODEL_REVISIONS[DE]}}})
        with pytest.raises(CheckpointError, match="incompatible.*effective"):
            normalize_tokens_file(override, str(records), str(tmp_path / "a.jsonl"),
                                  checkpoint=str(tmp_path / "c2.jsonl"),
                                  resume_checkpoint=str(tmp_path / "c1.jsonl"))
        assert not (tmp_path / "c2.jsonl").exists()

    def test_a_changed_fallback_tokenizer_is_refused(self, tmp_path, records, ufal_copy, lockfile):
        """Same checkpoint, revision and convention; another base-tokenizer commit."""
        from mlnorm.checkpoint import CheckpointError
        from mlnorm.normalizer import Normalizer
        from mlnorm.runners import normalize_tokens_file

        normalize_tokens_file(Normalizer("de", backend="ufal"), str(records),
                              str(tmp_path / "a.jsonl"), checkpoint=str(tmp_path / "c1.jsonl"))
        calls = len(ufal_copy)
        lockfile({"tokenizer.byt5-small": (TOKENIZER_REPO_ID, OTHER_REVISION)})
        with pytest.raises(CheckpointError,
                           match="incompatible.*identity.effective.tokenizer_fallback.revision"):
            normalize_tokens_file(Normalizer("de", backend="ufal"), str(records),
                                  str(tmp_path / "a.jsonl"), checkpoint=str(tmp_path / "c2.jsonl"),
                                  resume_checkpoint=str(tmp_path / "c1.jsonl"))
        assert len(ufal_copy) == calls and not (tmp_path / "c2.jsonl").exists()

    def test_a_checkpoint_without_the_record_is_refused_with_the_reason(
            self, tmp_path, records, ufal_copy):
        """Written before mlnorm recorded the checkpoint and convention: unverifiable."""
        from mlnorm.checkpoint import CheckpointError
        from mlnorm.normalizer import Normalizer
        from mlnorm.runners import normalize_tokens_file

        out = tmp_path / "a.jsonl"
        normalize_tokens_file(Normalizer("de", backend="ufal"), str(records), str(out),
                              checkpoint=str(tmp_path / "c1.jsonl"))
        lines = (tmp_path / "c1.jsonl").read_bytes().split(b"\n")
        header = json.loads(lines[0])
        del header["binding"]["identity"]["effective"]
        old = tmp_path / "old.jsonl"
        old.write_bytes(b"\n".join([json.dumps(header).encode()] + lines[1:]))
        before = out.read_bytes()
        with pytest.raises(CheckpointError, match="does not record which checkpoint") as exc:
            normalize_tokens_file(Normalizer("de", backend="ufal"), str(records), str(out),
                                  checkpoint=str(tmp_path / "c2.jsonl"),
                                  resume_checkpoint=str(old))
        assert "Start a fresh run" in str(exc.value)
        assert out.read_bytes() == before
        assert not (tmp_path / "c2.jsonl").exists()

    def test_an_api_checkpoint_without_its_configuration_is_refused_with_the_reason(
            self, tmp_path, records, ufal_copy):
        """Records the checkpoint and convention, but not the API run's arguments."""
        from mlnorm.checkpoint import CheckpointError
        from mlnorm.normalizer import Normalizer
        from mlnorm.runners import normalize_tokens_file

        out = tmp_path / "a.jsonl"
        normalize_tokens_file(Normalizer("de", backend="ufal"), str(records), str(out),
                              checkpoint=str(tmp_path / "c1.jsonl"))
        lines = (tmp_path / "c1.jsonl").read_bytes().split(b"\n")
        header = json.loads(lines[0])
        assert header["binding"]["identity"]["config"]["backend"]["batch_size"] == 32
        header["binding"]["identity"]["config"] = None
        old = tmp_path / "old.jsonl"
        old.write_bytes(b"\n".join([json.dumps(header).encode()] + lines[1:]))
        calls = len(ufal_copy)
        with pytest.raises(CheckpointError, match="recorded no configuration") as exc:
            normalize_tokens_file(Normalizer("de", backend="ufal"), str(records), str(out),
                                  checkpoint=str(tmp_path / "c2.jsonl"),
                                  resume_checkpoint=str(old))
        assert "'ufal' backend" in str(exc.value) and "Start a fresh run" in str(exc.value)
        assert len(ufal_copy) == calls and not (tmp_path / "c2.jsonl").exists()

    @pytest.mark.parametrize("resumed_with, resumes", [(256, True), (512, False)])
    def test_the_binding_records_what_the_built_backend_uses(
            self, tmp_path, records, ufal_copy, resumed_with, resumes):
        """
        The configuration dict is changed after the backend was built: the
        backend keeps 256, so the checkpoint records 256, and only a backend
        that uses 256 resumes it.
        """
        from mlnorm.checkpoint import CheckpointError
        from mlnorm.normalizer import Normalizer
        from mlnorm.runners import normalize_tokens_file

        cfg = {"max_encoded_length": 256}
        nz = Normalizer("de", backend="ufal", backend_config=cfg)
        nz._ensure_backend()
        cfg["max_encoded_length"] = 512
        assert nz._ensure_backend()._max_encoded_length == 256
        normalize_tokens_file(nz, str(records), str(tmp_path / "a.jsonl"),
                              checkpoint=str(tmp_path / "c1.jsonl"))
        header = json.loads((tmp_path / "c1.jsonl").read_text(encoding="utf-8").splitlines()[0])
        assert header["binding"]["identity"]["config"]["backend"]["max_encoded_length"] == 256
        calls = len(ufal_copy)
        fresh = Normalizer("de", backend="ufal", backend_config={"max_encoded_length": resumed_with})
        resume = dict(checkpoint=str(tmp_path / "c2.jsonl"),
                      resume_checkpoint=str(tmp_path / "c1.jsonl"))
        if resumes:
            normalize_tokens_file(fresh, str(records), str(tmp_path / "a.jsonl"), **resume)
        else:
            with pytest.raises(CheckpointError,
                               match="incompatible.*identity.config.backend.max_encoded_length"):
                normalize_tokens_file(fresh, str(records), str(tmp_path / "a.jsonl"), **resume)
            assert not (tmp_path / "c2.jsonl").exists()
        assert len(ufal_copy) == calls

    @pytest.mark.parametrize("initial", [{}, {"fr": "unused/checkpoint"}], ids=["empty", "non-empty"])
    def test_a_model_map_changed_after_the_build_changes_neither_the_run_nor_its_record(
            self, initial):
        """
        The engine is built, then the caller maps 'de' to the English checkpoint
        in its own dict. The backend, its registry and the binding all keep
        the German one: the backend holds a copy taken when it was built.
        """
        pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[ufal]'")
        from mlnorm.checkpoint import api_identity
        from mlnorm.normalizer import Normalizer

        model_map = dict(initial)
        nz = Normalizer("de", backend="ufal", backend_config={"model_map": model_map})
        backend = nz._ensure_backend()
        backend._ensure_engine()
        model_map["de"] = EN
        identity = api_identity(nz, lang="de")
        assert identity["effective"]["model"] == DE
        assert identity["config"]["backend"]["model_map"] == initial
        assert backend._registry._resolve_model_path(DE, "de") == DE

    def test_a_compatibility_map_changed_after_the_build_is_neither_used_nor_recorded(self):
        """A nested declaration is copied too: changing it afterwards changes nothing."""
        pytest.importorskip("torch", reason="needs torch: pip install 'mlnorm-kit[ufal]'")
        from mlnorm.checkpoint import api_identity
        from mlnorm.normalizer import Normalizer

        declaration = {**SPACED, "revision": UFAL_MODEL_REVISIONS[DE]}
        nz = Normalizer("de", backend="ufal", backend_config={
            "compatibility_map": {DE: declaration}, "allow_convention_override": True})
        backend = nz._ensure_backend()
        backend._ensure_engine()
        declaration["whitespace"] = "legacy"
        identity = api_identity(nz, lang="de")
        assert identity["effective"]["whitespace"] == "spaced"
        assert identity["config"]["backend"]["compatibility_map"][DE]["whitespace"] == "spaced"
        assert backend._registry.compatibility_map[DE]["whitespace"] == "spaced"

    def test_every_constructor_setting_is_recorded_but_device_and_cache(self):
        """A constructor argument added later must be recorded too, or this fails."""
        import inspect
        from mlnorm.backends.ufal.backend import UfalBackend

        arguments = set(inspect.signature(UfalBackend.__init__).parameters)
        assert set(UfalBackend().configuration_identity("de")) == (
            arguments - {"self", "device", "cache_dir"})

    @pytest.mark.parametrize("change, resumes", [
        ({"device": "cpu", "cache_dir": "/elsewhere"}, True),
        ({"backend_config": {"decoder_retry_max_length": 64}}, False),
        ({"batch_size": 8}, False),
    ], ids=["device-and-cache", "decoder-retry", "batch-size"])
    def test_api_arguments_are_compared_on_resume(self, tmp_path, records, ufal_copy,
                                                  change, resumes):
        from mlnorm.checkpoint import CheckpointError
        from mlnorm.normalizer import Normalizer
        from mlnorm.runners import normalize_tokens_file

        normalize_tokens_file(Normalizer("de", backend="ufal"), str(records),
                              str(tmp_path / "a.jsonl"), checkpoint=str(tmp_path / "c1.jsonl"))
        calls = len(ufal_copy)
        resume = dict(checkpoint=str(tmp_path / "c2.jsonl"),
                      resume_checkpoint=str(tmp_path / "c1.jsonl"))
        nz = Normalizer("de", backend="ufal", **change)
        if resumes:
            normalize_tokens_file(nz, str(records), str(tmp_path / "a.jsonl"), **resume)
        else:
            with pytest.raises(CheckpointError, match="incompatible.*identity.config.backend"):
                normalize_tokens_file(nz, str(records), str(tmp_path / "a.jsonl"), **resume)
            assert not (tmp_path / "c2.jsonl").exists()
        assert len(ufal_copy) == calls
