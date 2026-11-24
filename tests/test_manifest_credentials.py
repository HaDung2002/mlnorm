"""
T14: ``normalize-tokens`` records its backend config without credentials.

The manifest and the LLM trace header snapshot the backend config by content.
An inline key, or an endpoint carrying one, must not reach either, and the
raw file's checksum — a fingerprint of the key — is withheld with it. A clean
config keeps its checksum. A fake provider answers in-process; every key here
is a made-up string.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from mlnorm.backends.llm.providers import CompletionStatus, LlmProvider, LlmResponse
from mlnorm.cli.commands import normalize_tokens as cmd

KEY = "sk-test-THIS-MUST-NOT-BE-RECORDED"
LEX = {"u": "you", "r": "are"}
LIMITS = "context_window_tokens: 32768\nmax_output_tokens: 8192\n"


class Fake(LlmProvider):
    def complete(self, system, user, **kwargs):
        request = json.loads(user)
        items = [{"sid": s["sid"], "id": t["id"], "src": t["src"],
                  "out": LEX.get(t["src"], t["src"])}
                 for s in request["sentences"] for t in s["targets"]]
        return LlmResponse(text=json.dumps({"items": items}),
                           completion=CompletionStatus.COMPLETE, finish_reason="stop")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    """Run normalize-tokens with *config* (YAML text); return what it recorded."""
    import mlnorm.backends.llm.backend as backend_module
    from mlnorm.cli import main
    monkeypatch.setattr(backend_module, "make_provider", lambda *a, **k: Fake())
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps({"sentence_idx": 0, "tokens": ["u", "r", "late"]}) + "\n",
                   encoding="utf-8")

    def _run(config: str, *extra: str) -> dict:
        path = tmp_path / "llm.yaml"
        path.write_text(config, encoding="utf-8")
        manifest = tmp_path / "m.json"
        try:
            main(["normalize-tokens", "--lang", "en", "--backend", "llm",
                  "--backend-config", str(path), "--input", str(src),
                  "--output", str(tmp_path / "out.jsonl"),
                  "--manifest", str(manifest), *extra])
            code = 0
        except SystemExit as exc:
            code = exc.code
        out = capsys.readouterr()
        # A run refused before it starts writes no manifest.
        text = manifest.read_text(encoding="utf-8") if manifest.exists() else None
        return {"code": code, "text": text, "manifest": json.loads(text) if text else None,
                "snapshot": (json.loads(text)["command"]["resolved"]["backend_config"]
                             if text else None),
                "printed": out.out + out.err, "config": path,
                "output": ((tmp_path / "out.jsonl").read_text(encoding="utf-8")
                           if (tmp_path / "out.jsonl").exists() else None)}
    return _run


def test_inline_key_is_left_out_of_the_manifest_with_the_checksum(run):
    r = run(f"provider: openai\nmodel: gpt-x\nmode: token\napi_key: {KEY}\n"
            f"cache: none\n{LIMITS}")
    assert r["code"] == 0 and json.loads(r["output"])["tokens"] == ["you", "are", "late"]
    snap = r["snapshot"]
    assert KEY not in r["text"] and KEY not in r["printed"]
    assert _sha256(r["config"]) not in r["text"]
    assert "checksum" not in snap and "api_key" not in snap["content"]
    assert snap["redacted"]["fields"] == ["api_key"]
    assert snap["checksum_withheld"] == "the file holds a credential"
    # What a later run needs to repeat this one is still there.
    assert snap["content"] == {"provider": "openai", "model": "gpt-x", "mode": "token",
                               "cache": "none", "context_window_tokens": 32768,
                               "max_output_tokens": 8192}
    assert r["manifest"]["command"]["requested"]["backend_config"] == str(r["config"])


def test_clean_config_keeps_its_checksum(run, tmp_path):
    key_file = tmp_path / "key.txt"
    key_file.write_text(KEY, encoding="utf-8")
    r = run(f"provider: openai\nmodel: gpt-x\napi_key_file: {key_file}\n"
            f"api_key: null\ncache: none\n{LIMITS}")
    assert r["code"] == 0
    snap = r["snapshot"]
    assert snap["checksum"] == f"sha256:{_sha256(r['config'])}"
    assert "redacted" not in snap
    assert snap["content"]["api_key_file"] == str(key_file)   # a path, not a key
    assert KEY not in r["text"]


@pytest.mark.parametrize("endpoint", [
    f"http://user:{KEY}@localhost:9999/v1",
    f"http://localhost:9999/v1?key={KEY}",
    f"http://user:{KEY}@localhost:9999/v1?key={KEY}#{KEY}",
], ids=["user-info", "query-key", "both"])
def test_an_endpoint_carrying_credentials_is_refused_and_not_recorded(run, endpoint):
    """Refused while the backend is built: no output, no manifest, key not printed."""
    pytest.importorskip("yaml", reason="needs PyYAML: pip install 'mlnorm[yaml]'")
    r = run(f"provider: local\nmodel: m\nendpoint: {endpoint}\ncache: none\n{LIMITS}")
    assert r["code"] == 2
    assert "contains credentials" in r["printed"]
    assert KEY not in r["printed"] and "localhost:9999" not in r["printed"]
    assert "Traceback" not in r["printed"]
    assert r["text"] is None and r["output"] is None


def test_the_manifest_still_strips_endpoint_credentials(tmp_path):
    """The snapshot itself stays defensive, for a config read without a backend."""
    pytest.importorskip("yaml", reason="needs PyYAML: pip install 'mlnorm[yaml]'")
    path = tmp_path / "llm.yaml"
    path.write_text(f"provider: local\nmodel: m\n"
                    f"endpoint: http://user:{KEY}@localhost:9999/v1?key={KEY}#{KEY}\n"
                    f"cache: none\n{LIMITS}", encoding="utf-8")
    snap = cmd._manifest_backend_config(str(path))
    text = json.dumps(snap)
    assert KEY not in text and _sha256(path) not in text
    assert snap["content"]["endpoint"] == "http://localhost:9999/v1"
    assert snap["redacted"]["fields"] == ["endpoint"] and "checksum" not in snap


@pytest.mark.parametrize("inline_key", [True, False], ids=["inline-key", "clean"])
def test_trace_header_follows_the_same_checksum_rule(run, tmp_path, inline_key):
    from mlnorm.llm_trace import load_trace
    config = f"provider: openai\nmodel: gpt-x\ncache: none\n{LIMITS}"
    if inline_key:
        config += f"api_key: {KEY}\n"
    r = run(config, "--llm-trace-dir", str(tmp_path / "trace"))
    assert r["code"] == 0
    header, _ = load_trace(str(tmp_path / "trace"))
    if inline_key:
        assert header["backend_config_sha256"] is None
        assert header["backend_config_checksum_withheld"] == "the file holds a credential"
        for f in (tmp_path / "trace").iterdir():
            text = f.read_text(encoding="utf-8")
            assert KEY not in text and _sha256(r["config"]) not in text
    else:
        assert header["backend_config_sha256"] == _sha256(r["config"])
        assert "backend_config_checksum_withheld" not in header


def test_the_run_records_the_endpoint_it_used(run, tmp_path, monkeypatch):
    """
    L5: openai without an endpoint sends to the OpenAI API whatever
    OPENAI_BASE_URL says, and the trace and the checkpoint name that address.
    The manifest keeps the file as written.
    """
    pytest.importorskip("yaml", reason="needs PyYAML: pip install 'mlnorm[yaml]'")
    from mlnorm.llm_trace import load_trace
    monkeypatch.setenv("OPENAI_BASE_URL", "http://elsewhere.example/v1")
    r = run(f"provider: openai\nmodel: gpt-x\ncache: none\n{LIMITS}",
            "--llm-trace-dir", str(tmp_path / "trace"),
            "--checkpoint", str(tmp_path / "c1.jsonl"))
    assert r["code"] == 0, r["printed"]
    header, _ = load_trace(str(tmp_path / "trace"))
    assert header["backend_settings"]["endpoint"] == "https://api.openai.com/v1"
    binding = json.loads((tmp_path / "c1.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert binding["binding"]["identity"]["backend"]["config"]["endpoint"] == (
        "https://api.openai.com/v1")
    assert "endpoint" not in r["snapshot"]["content"]
    assert "elsewhere.example" not in r["text"]


def test_local_without_an_endpoint_is_refused_and_nothing_is_recorded(run):
    pytest.importorskip("yaml", reason="needs PyYAML: pip install 'mlnorm[yaml]'")
    r = run(f"provider: local\nmodel: m\ncache: none\n{LIMITS}")
    assert r["code"] == 2
    assert "provider 'local' needs an explicit endpoint" in r["printed"]
    assert "Traceback" not in r["printed"]
    assert r["text"] is None and r["output"] is None


# The parse shows only the final value of a key, and no comment. A key that
# is overridden, merged over or commented out is still in the file, so the
# file's checksum would still fingerprint it.
_HIDDEN_KEY = {
    "duplicate-key": (f"api_key: {KEY}\napi_key: null\n", "replaced by a duplicate key or a merge"),
    "merge-override": (f"<<: {{api_key: {KEY}}}\napi_key: null\n", "replaced by a duplicate key or a merge"),
    "comment": (f"# api_key: {KEY}\n", "has a '#' (a comment)"),
}


@pytest.mark.parametrize("case", list(_HIDDEN_KEY))
def test_a_key_the_parse_does_not_show_still_withholds_the_checksum(run, tmp_path, case):
    from mlnorm.llm_trace import load_trace
    extra, reason = _HIDDEN_KEY[case]
    r = run(f"provider: openai\nmodel: gpt-x\ncache: none\n{LIMITS}{extra}",
            "--llm-trace-dir", str(tmp_path / "trace"))
    assert r["code"] == 0
    snap = r["snapshot"]
    assert snap["content"].get("api_key") is None and "redacted" not in snap
    assert "checksum" not in snap and reason in snap["checksum_withheld"]
    header, _ = load_trace(str(tmp_path / "trace"))
    assert header["backend_config_sha256"] is None
    assert reason in header["backend_config_checksum_withheld"]
    digest = _sha256(r["config"])
    for text in [r["text"], r["printed"]] + [f.read_text(encoding="utf-8")
                                             for f in (tmp_path / "trace").iterdir()]:
        assert KEY not in text and digest not in text


def test_a_merge_that_replaces_nothing_keeps_the_checksum(tmp_path):
    path = tmp_path / "merge.yaml"
    path.write_text("base: &b {batch_size: 8}\nrun: {<<: *b, max_encoded_length: 512}\n",
                    encoding="utf-8")
    snap = cmd._manifest_backend_config(str(path))
    assert snap["checksum"] == f"sha256:{_sha256(path)}"
    assert snap["content"]["run"] == {"batch_size": 8, "max_encoded_length": 512}


class AuthenticationError(Exception):
    """Stands in for an SDK's 401 error, which can echo the rejected key."""
    status_code = 401


def test_a_provider_error_is_reported_without_its_message(run, monkeypatch):
    import mlnorm.backends.llm.backend as backend_module

    class Rejecting(LlmProvider):
        def complete(self, system, user, **kwargs):
            raise AuthenticationError(f"Incorrect API key provided: {KEY}")
    monkeypatch.setattr(backend_module, "make_provider", lambda *a, **k: Rejecting())
    r = run(f"provider: openai\nmodel: gpt-x\napi_key: {KEY}\ncache: none\n{LIMITS}")
    assert r["code"] == 1 and r["manifest"]["ok"] is False
    reason = r["manifest"]["reason"]
    assert reason.startswith(f"{__name__}.AuthenticationError, HTTP 401")
    assert reason in r["printed"]
    assert KEY not in r["text"] and KEY not in r["printed"]


class SdkOSError(OSError):
    """An OS-level error class as an SDK might raise it, with its own strerror."""


@pytest.mark.parametrize("errno_value", [13, None], ids=["errno", "no-errno"])
def test_a_foreign_os_error_is_described_by_errno_not_by_its_strerror(
        run, monkeypatch, errno_value):
    import os
    import mlnorm.backends.llm.backend as backend_module

    class Failing(LlmProvider):
        def complete(self, system, user, **kwargs):
            raise SdkOSError(errno_value, f"request with key {KEY} refused")
    monkeypatch.setattr(backend_module, "make_provider", lambda *a, **k: Failing())
    r = run(f"provider: openai\nmodel: gpt-x\ncache: none\n{LIMITS}")
    assert r["code"] == 1
    reason = r["manifest"]["reason"]
    expected = f"{__name__}.SdkOSError" + (f": {os.strerror(13)}" if errno_value else "")
    assert reason.startswith(expected + " (raised outside mlnorm")
    assert KEY not in r["text"] and KEY not in r["printed"]


def test_mlnorm_errors_keep_their_message(run, tmp_path):
    (tmp_path / "in.jsonl").write_text('{"sentence_idx": 0, "tokens": "not a list"}\n',
                                       encoding="utf-8")
    r = run(f"provider: openai\nmodel: gpt-x\ncache: none\n{LIMITS}")
    assert r["code"] == 1
    assert "tokens" in r["manifest"]["reason"]
    assert "raised outside mlnorm" not in r["manifest"]["reason"]


# ---------------------------------------------------------------------------
# The snapshot itself: nested settings and files that cannot be shown clean
# ---------------------------------------------------------------------------

def test_nested_stage_keys_are_redacted_in_both_stage_forms(tmp_path):
    path = tmp_path / "cascade.yaml"
    path.write_text(
        "stages:\n"
        "  - name: mfr\n    min_confidence: 0.9\n"
        f"  - name: llm\n    provider: openai\n    model: gpt-x\n    api_key: {KEY}\n"
        f"  - [llm, {{provider: local, model: m, endpoint: 'http://{KEY}@h:1/v1'}}]\n",
        encoding="utf-8")
    snap = cmd._manifest_backend_config(str(path))
    assert KEY not in json.dumps(snap) and "checksum" not in snap
    assert snap["redacted"]["fields"] == ["stages[1].api_key", "stages[2][1].endpoint"]
    assert snap["content"]["stages"][1] == {"name": "llm", "provider": "openai",
                                            "model": "gpt-x"}
    assert snap["content"]["stages"][2][1]["endpoint"] == "http://h:1/v1"


@pytest.mark.parametrize("case", ["invalid-yaml", "not-utf8", "bare-key", "unreadable",
                                  "no-pyyaml"])
def test_a_file_not_shown_clean_is_recorded_by_path_and_error_only(
        tmp_path, monkeypatch, case):
    import sys
    path = tmp_path / "llm.yaml"
    if case == "invalid-yaml":
        path.write_text(f"api_key: {KEY}\nmodel: [unclosed\n", encoding="utf-8")
    elif case == "not-utf8":
        path.write_bytes(f"api_key: {KEY}\n".encode() + b"\xff\n")
    elif case == "bare-key":
        path.write_text(f"{KEY}\n", encoding="utf-8")
    elif case == "unreadable":
        path = tmp_path / "missing.yaml"
    else:
        path.write_text(f"api_key: {KEY}\n", encoding="utf-8")
        monkeypatch.setitem(sys.modules, "yaml", None)
    snap = cmd._manifest_backend_config(str(path))
    assert set(snap) == {"path", "error"} and snap["path"] == str(path)
    assert KEY not in json.dumps(snap)
    if case == "invalid-yaml":
        assert snap["error"] == "not valid YAML at line 3, column 1"   # position only
