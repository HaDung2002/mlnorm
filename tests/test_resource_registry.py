"""Tests for the resource registry (§11)."""

import json
import os
import tempfile
from pathlib import Path
from unittest import mock

import pytest
from mlnorm.resource_registry import (
    DEFAULT_LOCKFILE_NAME,
    DISTRIBUTION_NAME,
    KNOWN_DATA_RESOURCES,
    LOCKFILE_SCHEMA_VERSION,
    RESOURCE_REPO_ID,
    RESOURCE_REPO_REVISION,
    TOKENIZER_REPO_ID,
    TOKENIZER_REVISION,
    UFAL_MODEL_REVISIONS,
    VERIFY_HASH_MISMATCH,
    VERIFY_MISSING,
    VERIFY_PARTIAL,
    VERIFY_UNVERIFIED,
    VERIFY_VERIFIED,
    Lockfile,
    LockfileEntry,
    NetworkPolicy,
    ResourceArtifact,
    RunManifest,
    VerifyResult,
    check_download_allowed,
    check_remote_api_allowed,
    get_all_model_artifacts,
    get_current_manifest,
    get_model_revision,
    get_network_policy,
    is_immutable_revision,
    requires_local_only,
    reset_active_lockfile,
    reset_manifest,
    resolve_revision,
    sha256_file,
    verify_resource,
)


# ---------------------------------------------------------------------------
# Immutable revision check
# ---------------------------------------------------------------------------

class TestImmutableRevision:
    def test_commit_hash_is_immutable(self):
        assert is_immutable_revision("b8f5714c7ba4e3aae248d7e8e7bdfabcd42b1742")

    def test_main_is_not_immutable(self):
        assert not is_immutable_revision("main")

    def test_master_is_not_immutable(self):
        assert not is_immutable_revision("master")

    def test_short_hash_is_not_immutable(self):
        assert not is_immutable_revision("b8f5714")

    def test_empty_is_not_immutable(self):
        assert not is_immutable_revision("")


# ---------------------------------------------------------------------------
# Network policy
# ---------------------------------------------------------------------------

class TestNetworkPolicy:
    def test_default_is_auto(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            os.environ.pop("MLNORM_NETWORK_POLICY", None)
            assert get_network_policy() == NetworkPolicy.AUTO

    def test_explicit(self):
        with mock.patch.dict(os.environ, {"MLNORM_NETWORK_POLICY": "explicit"}):
            assert get_network_policy() == NetworkPolicy.EXPLICIT

    def test_offline(self):
        with mock.patch.dict(os.environ, {"MLNORM_NETWORK_POLICY": "offline"}):
            assert get_network_policy() == NetworkPolicy.OFFLINE

    def test_invalid_raises_valueerror(self):
        """Fix 2: fail-closed on invalid policy values."""
        with mock.patch.dict(os.environ, {"MLNORM_NETWORK_POLICY": "offine"}):
            with pytest.raises(ValueError, match="Invalid"):
                get_network_policy()

    def test_requires_local_only_auto(self):
        assert requires_local_only(NetworkPolicy.AUTO) is False

    def test_requires_local_only_explicit(self):
        assert requires_local_only(NetworkPolicy.EXPLICIT) is True

    def test_requires_local_only_offline(self):
        assert requires_local_only(NetworkPolicy.OFFLINE) is True

    def test_check_download_allowed_auto(self):
        check_download_allowed(NetworkPolicy.AUTO)  # should not raise

    def test_check_download_allowed_explicit(self):
        check_download_allowed(NetworkPolicy.EXPLICIT)  # should not raise

    def test_check_download_allowed_offline_raises(self):
        with pytest.raises(RuntimeError, match="offline"):
            check_download_allowed(NetworkPolicy.OFFLINE)


# ---------------------------------------------------------------------------
# Fix 2: Remote API blocking
# ---------------------------------------------------------------------------

class TestRemoteApiBlocking:
    def test_auto_allows_remote_api(self):
        with mock.patch.dict(os.environ, {"MLNORM_NETWORK_POLICY": "auto"}):
            check_remote_api_allowed("OpenAI")  # should not raise

    def test_explicit_blocks_remote_api(self):
        with mock.patch.dict(os.environ, {"MLNORM_NETWORK_POLICY": "explicit"}):
            with pytest.raises(RuntimeError, match="OpenAI"):
                check_remote_api_allowed("OpenAI")

    def test_offline_blocks_remote_api(self):
        with mock.patch.dict(os.environ, {"MLNORM_NETWORK_POLICY": "offline"}):
            with pytest.raises(RuntimeError, match="Anthropic"):
                check_remote_api_allowed("Anthropic")


# ---------------------------------------------------------------------------
# Fix 1: Real commit hashes
# ---------------------------------------------------------------------------

class TestRevisionPinning:
    def test_all_ufal_revisions_are_immutable(self):
        """Every UFAL model must have a full commit hash, not 'main'."""
        for repo_id, rev in UFAL_MODEL_REVISIONS.items():
            assert is_immutable_revision(rev), (
                f"{repo_id} has mutable revision {rev!r} — "
                f"must be a 40-char hex commit hash"
            )

    def test_resource_repo_revision_is_immutable(self):
        assert is_immutable_revision(RESOURCE_REPO_REVISION), (
            f"RESOURCE_REPO_REVISION={RESOURCE_REPO_REVISION!r} is not immutable"
        )

    def test_tokenizer_revision_is_immutable(self):
        assert is_immutable_revision(TOKENIZER_REVISION), (
            f"TOKENIZER_REVISION={TOKENIZER_REVISION!r} is not immutable"
        )

    def test_all_profiles_have_immutable_revisions(self):
        """Every model in _PROFILES should have an immutable pinned revision."""
        from mlnorm.profiles import _PROFILES
        for lang, profile in _PROFILES.items():
            if profile.model is not None:
                rev = get_model_revision(profile.model)
                assert rev is not None, f"No revision for {profile.model} ({lang})"
                assert is_immutable_revision(rev), (
                    f"{profile.model} ({lang}) has mutable revision {rev!r}"
                )

    def test_known_model_has_revision(self):
        rev = get_model_revision("ufal/byt5-small-multilexnorm2021-en")
        assert rev is not None
        assert is_immutable_revision(rev)

    def test_unknown_model_returns_none(self):
        assert get_model_revision("some/unknown-model") is None


# ---------------------------------------------------------------------------
# Fix 3: Lockfile-aware resolver
# ---------------------------------------------------------------------------

class TestResolveRevision:
    def test_resolves_from_registry(self):
        reset_active_lockfile()
        rev = resolve_revision("ufal/byt5-small-multilexnorm2021-en")
        assert rev is not None
        assert is_immutable_revision(rev)

    def test_resolves_tokenizer(self):
        reset_active_lockfile()
        rev = resolve_revision(TOKENIZER_REPO_ID)
        assert rev == TOKENIZER_REVISION

    def test_resolves_resource_repo(self):
        reset_active_lockfile()
        rev = resolve_revision(RESOURCE_REPO_ID)
        assert rev == RESOURCE_REPO_REVISION

    def test_unknown_returns_none(self):
        reset_active_lockfile()
        rev = resolve_revision("some/unknown-repo")
        assert rev is None

    def test_lockfile_overrides_registry(self, tmp_path):
        """Lockfile revision takes precedence over hardcoded constants."""
        reset_active_lockfile()
        lockfile = Lockfile(
            schema_version=LOCKFILE_SCHEMA_VERSION,
            resources={
                "ufal.model.en": LockfileEntry(
                    resource_id="ufal.model.en",
                    repo_id="ufal/byt5-small-multilexnorm2021-en",
                    repo_type="model",
                    revision="aaaa" * 10,  # 40-char fake hash
                ),
            },
        )
        lockfile_path = tmp_path / DEFAULT_LOCKFILE_NAME
        lockfile.save(lockfile_path)

        # Patch _find_lockfile to return our test lockfile
        with mock.patch(
            "mlnorm.resource_registry._find_lockfile",
            return_value=lockfile_path,
        ):
            reset_active_lockfile()
            rev = resolve_revision(
                "ufal/byt5-small-multilexnorm2021-en",
                resource_id="ufal.model.en",
            )
            assert rev == "aaaa" * 10
        reset_active_lockfile()


# ---------------------------------------------------------------------------
# Resource artifacts
# ---------------------------------------------------------------------------

class TestResourceArtifacts:
    def test_known_data_resources_complete(self):
        expected = {"normdict", "dict", "hunspell", "wortschatz", "multilexnorm++"}
        assert set(KNOWN_DATA_RESOURCES.keys()) == expected

    def test_all_model_artifacts_includes_tokenizer(self):
        artifacts = get_all_model_artifacts()
        assert "tokenizer.byt5-small" in artifacts

    def test_all_model_artifacts_includes_all_ufal(self):
        artifacts = get_all_model_artifacts()
        for repo_id in UFAL_MODEL_REVISIONS:
            lang = repo_id.rsplit("-", 1)[-1]
            assert f"ufal.model.{lang}" in artifacts

    def test_model_licenses_follow_the_model_cards(self):
        """The twelve ufal/ cards declare apache-2.0 at the pinned revisions;
        the fine-tuned checkpoints declare none."""
        licenses = {a.repo_id: a.license for a in get_all_model_artifacts().values()}
        ufal = {r: l for r, l in licenses.items() if r.startswith("ufal/")}
        finetuned = {r: l for r, l in licenses.items() if r.startswith("hadung1802/")}
        assert len(ufal) == 12 and set(ufal.values()) == {"Apache-2.0"}
        assert len(finetuned) == 5 and set(finetuned.values()) == {"NOASSERTION"}

    def test_artifact_has_source_url(self):
        artifacts = get_all_model_artifacts()
        for aid, artifact in artifacts.items():
            assert artifact.source_url is not None
            assert artifact.source_url.startswith("https://")

    def test_artifact_revisions_are_immutable(self):
        artifacts = get_all_model_artifacts()
        for aid, artifact in artifacts.items():
            assert is_immutable_revision(artifact.revision), (
                f"Artifact {aid} has mutable revision {artifact.revision!r}"
            )


# ---------------------------------------------------------------------------
# Lockfile
# ---------------------------------------------------------------------------

class TestLockfile:
    def test_generate(self):
        lf = Lockfile.generate()
        assert lf.schema_version == LOCKFILE_SCHEMA_VERSION
        assert "normdict" in lf.resources
        assert "tokenizer.byt5-small" in lf.resources

    def test_generated_revisions_are_immutable(self):
        """Fix 3: lockfile must contain real commit hashes."""
        lf = Lockfile.generate()
        for rid, entry in lf.resources.items():
            assert is_immutable_revision(entry.revision), (
                f"Lockfile entry {rid} has mutable revision {entry.revision!r}"
            )

    def test_save_and_load_roundtrip(self, tmp_path):
        lf = Lockfile.generate()
        path = tmp_path / "test-lock.json"
        lf.save(path)

        loaded = Lockfile.load(path)
        assert loaded.schema_version == lf.schema_version
        assert set(loaded.resources.keys()) == set(lf.resources.keys())
        for rid in lf.resources:
            assert loaded.resources[rid].repo_id == lf.resources[rid].repo_id
            assert loaded.resources[rid].revision == lf.resources[rid].revision

    def test_lockfile_is_valid_json(self, tmp_path):
        lf = Lockfile.generate()
        path = tmp_path / "test-lock.json"
        lf.save(path)

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert "schema_version" in data
        assert "resources" in data

    def test_schema_version_validated_on_load(self, tmp_path):
        """Schema version must be validated when loading."""
        path = tmp_path / "bad-lock.json"
        with open(path, "w") as f:
            json.dump({"schema_version": 999, "resources": {}}, f)
        with pytest.raises(ValueError, match="schema_version"):
            Lockfile.load(path)

    def test_missing_schema_version_raises(self, tmp_path):
        path = tmp_path / "bad-lock.json"
        with open(path, "w") as f:
            json.dump({"resources": {}}, f)
        with pytest.raises(ValueError, match="schema_version"):
            Lockfile.load(path)

    def test_digest(self):
        lf = Lockfile.generate()
        d = lf.digest()
        assert isinstance(d, str)
        assert len(d) == 64  # SHA-256 hex

    def test_digest_deterministic(self):
        lf1 = Lockfile.generate()
        lf2 = Lockfile.generate()
        assert lf1.digest() == lf2.digest()

    def test_get_revision(self):
        lf = Lockfile.generate()
        rev = lf.get_revision("tokenizer.byt5-small")
        assert rev == TOKENIZER_REVISION


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

class TestVerification:
    def test_missing_resource(self):
        entry = LockfileEntry(
            resource_id="test", repo_id="r", repo_type="model", revision="abc",
        )
        result = verify_resource(entry, None)
        assert result.status == VERIFY_MISSING

    def test_empty_directory(self, tmp_path):
        entry = LockfileEntry(
            resource_id="test", repo_id="r", repo_type="model", revision="abc",
        )
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        result = verify_resource(entry, empty_dir)
        assert result.status == VERIFY_PARTIAL

    def test_unverified_no_hash(self, tmp_path):
        entry = LockfileEntry(
            resource_id="test", repo_id="r", repo_type="model", revision="abc",
        )
        resource_dir = tmp_path / "test"
        resource_dir.mkdir()
        (resource_dir / "data.txt").write_text("hello")
        result = verify_resource(entry, resource_dir)
        assert result.status == VERIFY_UNVERIFIED

    def test_verified_with_hash(self, tmp_path):
        test_file = tmp_path / "data.txt"
        test_file.write_text("hello")
        file_hash = sha256_file(test_file)

        entry = LockfileEntry(
            resource_id="test", repo_id="r", repo_type="model", revision="abc",
            sha256=file_hash, size=test_file.stat().st_size,
        )
        result = verify_resource(entry, test_file)
        assert result.status == VERIFY_VERIFIED

    def test_hash_mismatch(self, tmp_path):
        test_file = tmp_path / "data.txt"
        test_file.write_text("hello")

        entry = LockfileEntry(
            resource_id="test", repo_id="r", repo_type="model", revision="abc",
            sha256="0" * 64,
            size=test_file.stat().st_size,
        )
        result = verify_resource(entry, test_file)
        assert result.status == VERIFY_HASH_MISMATCH

    def test_quick_skips_hash(self, tmp_path):
        test_file = tmp_path / "data.txt"
        test_file.write_text("hello")

        entry = LockfileEntry(
            resource_id="test", repo_id="r", repo_type="model", revision="abc",
            sha256="wrong_hash", size=test_file.stat().st_size,
        )
        result = verify_resource(entry, test_file, quick=True)
        assert result.status != VERIFY_HASH_MISMATCH

    def test_sha256_file(self, tmp_path):
        test_file = tmp_path / "data.txt"
        test_file.write_text("hello")
        h = sha256_file(test_file)
        assert isinstance(h, str)
        assert len(h) == 64

    def test_file_entries_missing_file(self, tmp_path):
        resource_dir = tmp_path / "res"
        resource_dir.mkdir()
        (resource_dir / "a.txt").write_text("content")

        entry = LockfileEntry(
            resource_id="test", repo_id="r", repo_type="model", revision="abc",
            files={"a.txt": {"size": 7}, "b.txt": {"size": 5}},
        )
        result = verify_resource(entry, resource_dir)
        assert result.status == VERIFY_PARTIAL
        assert "b.txt" in result.message


# ---------------------------------------------------------------------------
# Run manifest
# ---------------------------------------------------------------------------

class TestRunManifest:
    def test_record_resource(self):
        reset_manifest()
        m = get_current_manifest()
        m.record_resource("test", "repo/test", "abc123", "/tmp/test")
        assert "test" in m.resources_used
        assert m.resources_used["test"]["repo_id"] == "repo/test"
        assert m.resources_used["test"]["revision"] == "abc123"
        reset_manifest()

    def test_populate_packages(self):
        reset_manifest()
        m = get_current_manifest()
        m.populate_packages()
        assert isinstance(m.python_packages, dict)
        reset_manifest()

    def test_populate_lockfile_digest(self, tmp_path):
        """Fix 7: lockfile_digest must be populated."""
        reset_manifest()
        reset_active_lockfile()

        lf = Lockfile.generate()
        lockfile_path = tmp_path / DEFAULT_LOCKFILE_NAME
        lf.save(lockfile_path)

        with mock.patch(
            "mlnorm.resource_registry._find_lockfile",
            return_value=lockfile_path,
        ):
            reset_active_lockfile()
            m = get_current_manifest()
            # Manifest should have populated lockfile_digest on creation
            assert m.lockfile_digest != ""
            assert len(m.lockfile_digest) == 64
        reset_manifest()
        reset_active_lockfile()

    def test_save_and_load(self, tmp_path):
        reset_manifest()
        m = get_current_manifest()
        m.record_resource("normdict", "hadung1802/mlnorm-resources",
                          RESOURCE_REPO_REVISION)
        m.languages = ["en", "vi"]

        path = tmp_path / "manifest.json"
        m.save(path)

        loaded = RunManifest.load(path)
        assert loaded.languages == ["en", "vi"]
        assert "normdict" in loaded.resources_used
        # Verify revision is an immutable hash, not "main" or "unknown"
        rev = loaded.resources_used["normdict"]["revision"]
        assert is_immutable_revision(rev)
        reset_manifest()

    def test_manifest_is_valid_json(self, tmp_path):
        reset_manifest()
        m = get_current_manifest()
        path = tmp_path / "manifest.json"
        m.save(path)

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert "toolkit_version" in data
        assert "resources_used" in data
        assert "python_packages" in data
        assert "lockfile_digest" in data
        reset_manifest()

    def test_singleton(self):
        reset_manifest()
        m1 = get_current_manifest()
        m2 = get_current_manifest()
        assert m1 is m2
        reset_manifest()

    def test_reset(self):
        reset_manifest()
        m1 = get_current_manifest()
        reset_manifest()
        m2 = get_current_manifest()
        assert m1 is not m2
        reset_manifest()


# ---------------------------------------------------------------------------
# Distribution name
# ---------------------------------------------------------------------------

class TestDistributionName:
    """
    mlnorm is distributed as ``mlnorm-kit``; the import package and the command
    stay ``mlnorm``. Versions come from the distribution's metadata, and a
    build still installed under the former name is never asked instead.
    """

    @pytest.fixture(autouse=True)
    def _fresh_manifest(self):
        reset_manifest()
        yield
        reset_manifest()

    @staticmethod
    def _installed(monkeypatch, versions: dict) -> list:
        """Make only *versions* installed; return the names looked up."""
        import importlib.metadata
        asked = []

        def version(name):
            asked.append(name)
            if name not in versions:
                raise importlib.metadata.PackageNotFoundError(name)
            return versions[name]
        monkeypatch.setattr(importlib.metadata, "version", version)
        return asked

    def test_recorded_versions_come_from_the_distribution(self, monkeypatch):
        from mlnorm.cli.commands.normalize_tokens import _version
        asked = self._installed(monkeypatch, {"mlnorm-kit": "9.9.9", "mlnorm": "0.0.1"})
        manifest = get_current_manifest()
        assert manifest.toolkit_version == "9.9.9"
        assert manifest.python_packages["mlnorm"] == "9.9.9"      # the recorded key is unchanged
        assert _version() == "9.9.9"
        assert "mlnorm" not in asked

    def test_the_former_name_is_not_a_fallback(self, monkeypatch):
        from mlnorm.cli.commands.normalize_tokens import _version
        asked = self._installed(monkeypatch, {"mlnorm": "0.0.1"})
        manifest = get_current_manifest()
        assert manifest.toolkit_version == "unknown"
        assert "mlnorm" not in manifest.python_packages
        assert _version() is None
        assert "mlnorm-kit" in asked and "mlnorm" not in asked

    def test_pyproject_renames_the_distribution_only(self):
        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        try:
            import tomllib
        except ImportError:          # Python < 3.11
            tomllib = pytest.importorskip("tomli", reason="needs tomli on Python < 3.11")
        project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
        assert project["name"] == DISTRIBUTION_NAME == "mlnorm-kit"
        assert project["scripts"] == {"mlnorm": "mlnorm.cli:main"}
        # An extra that includes others names this distribution, not another one.
        own = [requirement for extra in project["optional-dependencies"].values()
               for requirement in extra if requirement.startswith("mlnorm")]
        assert own and all(requirement.startswith("mlnorm-kit[") for requirement in own)

    def test_install_hints_name_the_distribution(self):
        import re

        import mlnorm
        former = re.compile(r"pip install [\"']?mlnorm(?!-kit)|(?<![\w.-])mlnorm\[[a-z]")
        assert former.search("pip install mlnorm[llm]") and former.search("needs mlnorm[ufal]")
        assert not former.search("pip install 'mlnorm-kit[llm]'")
        package = Path(mlnorm.__file__).parent
        stale = [f"{path.relative_to(package)}:{number}"
                 for path in sorted(package.rglob("*.py"))
                 for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
                 if former.search(line)]
        assert stale == []
