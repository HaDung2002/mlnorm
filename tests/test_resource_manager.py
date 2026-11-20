"""Tests for the resource manager (§11)."""

import os
from pathlib import Path
from unittest import mock

import pytest
from mlnorm.resource_manager import (
    KNOWN_RESOURCES,
    REPO_ID,
    _validate_resource_name,
    get_cache_dir,
    get_resource_dir,
)
from mlnorm.resource_registry import (
    RESOURCE_REPO_ID,
    RESOURCE_REPO_REVISION,
    is_immutable_revision,
)


class TestResourceManagerConstants:
    def test_repo_id_matches_registry(self):
        assert REPO_ID == RESOURCE_REPO_ID

    def test_known_resources_non_empty(self):
        assert len(KNOWN_RESOURCES) >= 5

    def test_resource_revision_is_immutable(self):
        """Fix 1: resource repo must use an immutable commit hash."""
        assert is_immutable_revision(RESOURCE_REPO_REVISION)


class TestValidateResourceName:
    def test_valid_name(self):
        _validate_resource_name("normdict")  # should not raise

    def test_invalid_name(self):
        with pytest.raises(ValueError, match="Unknown resource"):
            _validate_resource_name("nonexistent_resource")


class TestCacheDir:
    def test_returns_none_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            os.environ.pop("MLNORM_RESOURCES_DIR", None)
            assert get_cache_dir() is None

    def test_returns_path_when_set(self):
        with mock.patch.dict(os.environ, {"MLNORM_RESOURCES_DIR": "/tmp/test"}):
            result = get_cache_dir()
            assert result is not None
            assert result == Path("/tmp/test")


class TestGetResourceDirOffline:
    def test_explicit_policy_raises_when_not_installed(self):
        with mock.patch.dict(os.environ, {"MLNORM_NETWORK_POLICY": "explicit"}):
            with pytest.raises(FileNotFoundError, match="explicit"):
                get_resource_dir("normdict")

    def test_offline_policy_raises_when_not_installed(self):
        with mock.patch.dict(os.environ, {"MLNORM_NETWORK_POLICY": "offline"}):
            with pytest.raises(FileNotFoundError, match="offline"):
                get_resource_dir("normdict")

    def test_auto_download_false_raises(self):
        with mock.patch.dict(os.environ, {"MLNORM_NETWORK_POLICY": "auto"}):
            with pytest.raises(FileNotFoundError, match="not installed"):
                get_resource_dir("normdict", auto_download=False)

    def test_invalid_policy_raises_valueerror(self):
        """Fix 2: invalid policy must fail-closed, not silently fallback."""
        with mock.patch.dict(os.environ, {"MLNORM_NETWORK_POLICY": "offine"}):
            with pytest.raises(ValueError, match="Invalid"):
                get_resource_dir("normdict")
