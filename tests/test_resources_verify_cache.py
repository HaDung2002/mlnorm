"""
`mlnorm resources verify --backend ufal` against a Hugging Face cache built in
a temporary directory, and the cache lookup of data resources.

No network and no model: each test lays out the cache structure the
huggingface_hub SDK reads (``models--<org>--<name>/snapshots/<revision>/`` and
the ``.no_exist`` markers) and points the SDK's cache constant at it.

Regression: release 0.1.0 compared the lookup result with
``huggingface_hub.constants._CACHED_NO_EXIST``, a name that module does not
define; the ImportError was swallowed and a cached checkpoint was reported as
``missing`` instead of ``unverified``.
"""

from __future__ import annotations

import json

import pytest

hf_constants = pytest.importorskip("huggingface_hub.constants")
import huggingface_hub  # noqa: E402

from mlnorm.cli.main import main  # noqa: E402
from mlnorm.resource_registry import (  # noqa: E402
    RESOURCE_REPO_ID,
    RESOURCE_REPO_REVISION,
    get_all_model_artifacts,
)

EN = "ufal.model.en"
TOKENIZER = "tokenizer.byt5-small"


def _repo_dir(cache, repo_id, kind="models"):
    return cache / f"{kind}--{repo_id.replace('/', '--')}"


def _snapshot(cache, repo_id, revision, filename="config.json", kind="models"):
    path = _repo_dir(cache, repo_id, kind) / "snapshots" / revision / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}", encoding="utf-8")
    return path.parent


def _no_exist(cache, repo_id, revision, filename="config.json", kind="models"):
    """The marker huggingface_hub writes when a file is known to be absent."""
    path = _repo_dir(cache, repo_id, kind) / ".no_exist" / revision / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


@pytest.fixture
def cache(tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    hub.mkdir()
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(hub))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("MLNORM_RESOURCES_DIR", raising=False)
    # No mlnorm-lock.json in the working directory or above: registry pins apply.
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    return hub


@pytest.fixture
def pins():
    artifacts = get_all_model_artifacts()
    return {rid: (artifacts[rid].repo_id, artifacts[rid].revision) for rid in (EN, TOKENIZER)}


def _verify(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["resources", "verify", "--backend", "ufal", "--lang", "en", "--json"])
    out = capsys.readouterr().out
    results = json.loads(out[out.index("["):out.rindex("]") + 1])
    return exc.value.code, {r["resource_id"]: r for r in results}


def test_cached_checkpoint_at_the_pinned_revision_is_unverified(cache, pins, capsys):
    snapshots = {rid: _snapshot(cache, *pins[rid]) for rid in (EN, TOKENIZER)}
    code, results = _verify(capsys)
    assert code == 1
    for rid in (EN, TOKENIZER):
        assert results[rid]["status"] == "unverified", results[rid]
        assert results[rid]["path"] == str(snapshots[rid])


def test_nothing_cached_is_missing(cache, capsys):
    code, results = _verify(capsys)
    assert code == 1
    assert {r["status"] for r in results.values()} == {"missing"}


def test_the_does_not_exist_marker_is_not_a_location(cache, pins, capsys):
    for rid in (EN, TOKENIZER):
        _no_exist(cache, *pins[rid])
    # The SDK really returns its sentinel here, not None.
    sentinel = huggingface_hub.try_to_load_from_cache(
        pins[EN][0], filename="config.json", revision=pins[EN][1])
    assert sentinel is not None and not isinstance(sentinel, str)
    code, results = _verify(capsys)
    assert code == 1
    assert results[EN]["status"] == "missing" and results[EN]["path"] is None
    assert results[TOKENIZER]["status"] == "missing"


def test_a_snapshot_at_another_revision_does_not_count(cache, pins, capsys):
    repo, _ = pins[EN]
    _snapshot(cache, repo, "0" * 40)
    code, results = _verify(capsys)
    assert code == 1
    assert results[EN]["status"] == "missing"


def test_a_failed_lookup_is_missing_never_verified(cache, pins, capsys, monkeypatch):
    for rid in (EN, TOKENIZER):
        _snapshot(cache, *pins[rid])

    def broken(*args, **kwargs):
        raise OSError("cache unreadable")

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", broken)
    code, results = _verify(capsys)
    assert code == 1
    assert {r["status"] for r in results.values()} == {"missing"}


# Data resources: the same lookup pattern in mlnorm.resource_manager. Release
# 0.1 provides no managed data, so this only checks how an installed copy is
# found; nothing is downloaded.

def test_data_resource_marker_is_not_a_location(cache):
    from mlnorm.resource_manager import _locate_resource

    _no_exist(cache, RESOURCE_REPO_ID, RESOURCE_REPO_REVISION, filename="normdict", kind="datasets")
    assert _locate_resource("normdict") is None


def test_installed_data_resource_is_found_at_the_pinned_revision(cache):
    from mlnorm.resource_manager import _locate_resource

    snapshot = _snapshot(cache, RESOURCE_REPO_ID, RESOURCE_REPO_REVISION,
                         filename="normdict/en.normdict.json", kind="datasets")
    assert _locate_resource("normdict") == snapshot
