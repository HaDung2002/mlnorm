"""
The managed data resources are not provided by this release.

``hadung1802/mlnorm-resources`` stays pinned, but no path downloads its data
resources: not ``mlnorm download --resource``/``--all``, not the Python
download functions, not a lookup that finds no local copy (MFR, the vocabulary
sources of dict-build, UFAL dictionary validation). Files the user gives, and
copies already installed, keep working; UFAL checkpoints still download.

Every test isolates the resource directory and the Hugging Face cache, sets
the network policy to ``auto`` (the one that used to download), and replaces
``huggingface_hub.snapshot_download`` with a recorder, so a regression shows
up as a recorded call instead of a network request.
"""

from __future__ import annotations

import json
import logging
import os

import pytest

huggingface_hub = pytest.importorskip("huggingface_hub")
import huggingface_hub.constants as hf_constants  # noqa: E402  (lazy-loaded otherwise)

from mlnorm import resource_registry
from mlnorm.backend import PredictOptions
from mlnorm.backends.mfr import MfrBackend
from mlnorm.cli import main
from mlnorm.models import Token, TokenKind
from mlnorm.resource_manager import (
    KNOWN_RESOURCES,
    download_all,
    download_resource,
    get_resource_dir,
)
from mlnorm.resource_registry import (
    RESOURCE_REPO_ID,
    RESOURCE_REPO_REVISION,
    ManagedResourcesUnavailableError,
)

NAMES = sorted(KNOWN_RESOURCES)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """No installed copy anywhere, policy auto, every Hub download recorded."""
    monkeypatch.setenv("MLNORM_NETWORK_POLICY", "auto")
    monkeypatch.setenv("MLNORM_RESOURCES_DIR", str(tmp_path / "resources"))
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path / "hf-cache"))
    calls = []

    def snapshot(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        target = tmp_path / "snapshot"
        target.mkdir(exist_ok=True)
        return str(target)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    return calls


def _run(argv):
    try:
        main(argv)
    except SystemExit as exc:
        return exc.code
    return 0


def _token(text):
    return Token(text=text, kind=TokenKind.WORD, start=0, end=len(text), space_after=True)


def _write_norm(path, pairs="u\tyou\nr\tare\n\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pairs, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# The central guard
# ---------------------------------------------------------------------------

def test_this_release_does_not_provide_them():
    assert resource_registry.managed_resources_provided() is False
    # The pin itself is kept, so that earlier run records keep resolving.
    assert RESOURCE_REPO_REVISION == "a2a055bbeba481599d9014528109d018490a0de7"


@pytest.mark.parametrize("name", NAMES)
def test_download_resource_refuses_before_any_download(hub, name):
    with pytest.raises(ManagedResourcesUnavailableError) as exc:
        download_resource(name)
    assert "does not provide" in str(exc.value) and "nothing was downloaded" in str(exc.value)
    assert hub == []


def test_download_all_refuses_before_any_download(hub):
    with pytest.raises(ManagedResourcesUnavailableError):
        download_all()
    assert hub == []


@pytest.mark.parametrize("name", NAMES)
def test_a_lookup_without_a_local_copy_does_not_download(hub, name):
    with pytest.raises(FileNotFoundError) as exc:
        get_resource_dir(name)                 # auto_download=True, policy auto
    message = str(exc.value)
    assert f"Resource {name!r} is not installed" in message
    assert "does not provide" in message and "mlnorm download" not in message
    assert hub == []


@pytest.mark.parametrize("policy", ["explicit", "offline"])
def test_local_only_policies_no_longer_suggest_the_download(hub, monkeypatch, policy):
    monkeypatch.setenv("MLNORM_NETWORK_POLICY", policy)
    with pytest.raises(FileNotFoundError) as exc:
        get_resource_dir("normdict")
    assert f"network policy is {policy!r}" in str(exc.value)
    assert "mlnorm download" not in str(exc.value) and "normdict_paths" in str(exc.value)


def test_an_installed_copy_is_still_used(hub, tmp_path):
    installed = tmp_path / "resources" / "normdict"
    installed.mkdir(parents=True)
    (installed / "en.normdict.json").write_text("{}", encoding="utf-8")
    assert get_resource_dir("normdict") == installed
    assert hub == []


def test_reopening_is_the_flag_alone(hub, monkeypatch):
    """With the flag set, the download path is the one this release disabled."""
    monkeypatch.setattr(resource_registry, "MANAGED_DATA_RESOURCES_PROVIDED", True)
    download_resource("normdict")
    assert hub == [(RESOURCE_REPO_ID, {
        "repo_type": "dataset", "revision": RESOURCE_REPO_REVISION,
        "allow_patterns": ["normdict/**", "normdict/*"],
        "local_dir": os.environ["MLNORM_RESOURCES_DIR"], "force_download": False})]
    with pytest.raises(FileNotFoundError, match="mlnorm download --resource wortschatz"):
        get_resource_dir("wortschatz", auto_download=False)


# ---------------------------------------------------------------------------
# mlnorm download / resources
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", NAMES)
def test_download_resource_command_reports_and_fails(hub, capsys, name):
    assert _run(["download", "--resource", name]) == 1
    out, err = capsys.readouterr()
    assert "does not provide" in err and repr(name) in err
    assert "nothing was downloaded" in err and "Traceback" not in err
    assert "Downloading" not in out and "Done" not in out
    assert hub == []


def test_download_all_command_reports_and_fails(hub, capsys):
    assert _run(["download", "--all"]) == 1
    out, err = capsys.readouterr()
    assert "does not provide the managed data resources" in err
    assert "Downloading" not in out and "Done" not in out
    assert hub == []


def test_an_unknown_resource_is_still_named_as_unknown(hub, capsys):
    assert _run(["download", "--resource", "nonexistent"]) == 1
    assert "unknown resource 'nonexistent'" in capsys.readouterr().err
    assert hub == []


def test_download_help_says_they_are_not_provided(capsys):
    assert _run(["download", "--help"]) == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "Not provided by this release" in help_text


def test_ufal_checkpoints_still_download(hub, monkeypatch, capsys):
    transformers = pytest.importorskip(
        "transformers", reason="needs transformers: pip install 'mlnorm-kit[ufal]'")
    tokenizers = []
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        lambda repo, **kw: tokenizers.append((repo, kw["revision"])))
    assert _run(["download", "--backend", "ufal", "--lang", "en"]) == 0
    model = "ufal/byt5-small-multilexnorm2021-en"
    assert [(repo, kw["revision"]) for repo, kw in hub] == [
        (model, resource_registry.UFAL_MODEL_REVISIONS[model])]
    assert tokenizers == [(resource_registry.TOKENIZER_REPO_ID,
                           resource_registry.TOKENIZER_REVISION)]
    assert "does not provide" not in capsys.readouterr().err


def test_resources_lock_notes_it_and_keeps_the_format(hub, tmp_path, capsys):
    out_path = tmp_path / "mlnorm-lock.json"
    assert _run(["resources", "lock", "--output", str(out_path)]) == 0
    out, err = capsys.readouterr()
    assert "does not provide the managed data resources" in err
    assert "Lockfile written to" in out and "note:" not in out
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == resource_registry.LOCKFILE_SCHEMA_VERSION
    # Entries and revisions are unchanged: the note explains them, nothing more.
    assert data["resources"]["normdict"]["revision"] == RESOURCE_REPO_REVISION
    assert hub == []


def test_resources_list_notes_it_and_keeps_json_parseable(hub, capsys):
    assert _run(["resources", "list", "--json"]) == 0
    out, err = capsys.readouterr()
    assert {e["name"] for e in json.loads(out)} == set(NAMES)
    assert "does not provide the managed data resources" in err
    assert hub == []


# ---------------------------------------------------------------------------
# dict-build and its vocabulary sources
# ---------------------------------------------------------------------------

def _sources():
    from mlnorm.dict_sources.hunspell_vocab import HunspellVocabSource
    from mlnorm.dict_sources.llm_generated import LlmGeneratedSource
    from mlnorm.dict_sources.wortschatz import WortschatzFreqSource
    return {"hunspell": HunspellVocabSource, "wortschatz": WortschatzFreqSource,
            "llm_generated": LlmGeneratedSource}


@pytest.mark.parametrize("source", ["hunspell", "wortschatz", "llm_generated"])
def test_a_vocabulary_source_without_input_does_not_download(hub, source):
    with pytest.raises(FileNotFoundError, match="does not provide"):
        _sources()[source]()
    assert hub == []


@pytest.mark.parametrize("source, flag", [
    ("hunspell", "--hunspell-dir"), ("wortschatz", "--wortschatz-dir"),
    ("llm_generated", "--llm-dict-dir or --llm-dict"),
])
def test_dict_build_names_the_flag_instead_of_downloading(hub, tmp_path, capsys, source, flag):
    train = _write_norm(tmp_path / "train.norm")
    code = _run(["dict-build", "--lang", "en", "--sources", f"multilexnorm,{source}",
                 "--train", str(train), "--output", str(tmp_path / "en.normdict.json")])
    err = capsys.readouterr().err
    assert code == 2 and f"source '{source}' is not available" in err
    assert "does not provide" in err and f"Pass {flag}" in err and "Traceback" not in err
    assert not (tmp_path / "en.normdict.json").exists()
    assert hub == []


def test_dict_build_config_without_a_directory_fails_cleanly(hub, tmp_path, capsys):
    pytest.importorskip("yaml", reason="needs PyYAML: pip install 'mlnorm-kit[yaml]'")
    train = _write_norm(tmp_path / "train.norm")
    config = tmp_path / "build.yaml"
    config.write_text(json.dumps({"sources": {
        "multilexnorm": {"paths": {"en": [str(train)]}},
        "wortschatz": {"enabled": True},
    }}), encoding="utf-8")
    code = _run(["dict-build", "--lang", "en", "--config", str(config),
                 "--output", str(tmp_path / "en.normdict.json")])
    err = capsys.readouterr().err
    assert code == 1 and "does not provide" in err and "Traceback" not in err
    assert not (tmp_path / "en.normdict.json").exists()
    assert hub == []


def test_dict_build_with_own_files_needs_nothing_managed(hub, tmp_path, capsys):
    train = _write_norm(tmp_path / "train.norm")
    words = tmp_path / "ws" / "en"
    words.mkdir(parents=True)
    (words / "eng_test-words.txt").write_text("1\tyou\t50\n2\tare\t40\n", encoding="utf-8")
    out = tmp_path / "en.normdict.json"
    assert _run(["dict-build", "--lang", "en", "--train", str(train),
                 "--wortschatz-dir", str(tmp_path / "ws"), "--output", str(out)]) == 0
    assert out.is_file() and hub == []


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

def test_mfr_without_a_dictionary_says_how_to_supply_one(hub):
    with pytest.raises(FileNotFoundError) as exc:
        MfrBackend().predict([[_token("u")]], "en", PredictOptions())
    message = str(exc.value)
    assert "normdict_paths" in message and "mlnorm dict-build" in message
    assert "mlnorm download" not in message and "later release" in message
    assert hub == []


def test_mfr_message_offers_the_download_once_provided(hub, monkeypatch):
    monkeypatch.setattr(resource_registry, "MANAGED_DATA_RESOURCES_PROVIDED", True)
    with pytest.raises(FileNotFoundError, match="mlnorm download --resource normdict"):
        MfrBackend().predict([[_token("u")]], "en", PredictOptions())
    assert hub == []                          # MFR never downloads, either way


def test_mfr_reads_an_explicit_dictionary(hub, tmp_path):
    from mlnorm.dict_build import build_dict
    from mlnorm.dict_sources.multilexnorm import MultiLexNormSource
    train = _write_norm(tmp_path / "train.norm")
    path = tmp_path / "en.normdict.json"
    build_dict("en", [MultiLexNormSource(paths={"en": [str(train)]})]).save(str(path))
    pred = MfrBackend(normdict_paths={"en": str(path)}).predict(
        [[_token("u")]], "en", PredictOptions())[0][0]
    assert pred.output == "you" and hub == []


def test_mfr_still_reads_an_installed_copy(hub, tmp_path):
    from mlnorm.dict_build import build_dict
    from mlnorm.dict_sources.multilexnorm import MultiLexNormSource
    train = _write_norm(tmp_path / "train.norm")
    installed = tmp_path / "resources" / "normdict" / "en.normdict.json"
    installed.parent.mkdir(parents=True)
    build_dict("en", [MultiLexNormSource(paths={"en": [str(train)]})]).save(str(installed))
    backend = MfrBackend()
    assert backend.predict([[_token("u")]], "en", PredictOptions())[0][0].output == "you"
    assert hub == []


def test_dictionary_validation_without_files_is_off_and_says_so(hub, caplog):
    from mlnorm.dict_validator import load_dict_validator
    with caplog.at_level(logging.INFO, logger="mlnorm.dict_validator"):
        assert load_dict_validator("en") is None
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("dictionary validation is off" in m and "--freq-path" in m for m in warnings)
    assert hub == []


def test_dictionary_validation_uses_the_files_given(hub, tmp_path):
    from mlnorm.dict_validator import load_dict_validator
    freq = tmp_path / "en-words.txt"
    freq.write_text("1\tyou\t50\n", encoding="utf-8")
    validator = load_dict_validator("en", freq_path=str(freq))
    assert validator is not None and validator.is_known("you")
    assert hub == []                          # the absent dict file is not fetched


def test_llm_remote_calls_are_not_governed_by_the_resource_flag(monkeypatch):
    monkeypatch.setenv("MLNORM_NETWORK_POLICY", "auto")
    resource_registry.check_remote_api_allowed("openai")      # does not raise
    monkeypatch.setenv("MLNORM_NETWORK_POLICY", "explicit")
    with pytest.raises(RuntimeError, match="network access"):
        resource_registry.check_remote_api_allowed("openai")
