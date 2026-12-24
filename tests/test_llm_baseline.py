"""
Existing configurations keep the behaviour of the released mlnorm-kit 0.1.1.

``llm_baseline.py`` runs the same scenarios on this checkout and on the 0.1.1
wheel; the wheel's results are stored in ``data/llm_baseline_0_1_1.json``.
Scores, alignment and JSONL text, traces, checkpoints, cache tables and keys,
request bodies and the resolved configuration are compared; what may differ
between two runs of the same code is listed there by field name.

Offline: fake providers, and the OpenAI SDK over ``httpx.MockTransport``.
"""

from __future__ import annotations

import json
import socket
import sqlite3

import pytest

from tests import llm_baseline as baseline


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("MLNORM_NETWORK_POLICY", "offline")

    def refuse(*args, **kwargs):
        raise AssertionError("real network access attempted")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(scope="module")
def reference():
    stored = json.loads(baseline.REFERENCE.read_text(encoding="utf-8"))
    assert stored["mlnorm"] == baseline.REFERENCE_VERSION
    return stored["scenarios"]


def differences(expected, found, where=""):
    """The places where two JSON values differ, each with both values."""
    if isinstance(expected, dict) and isinstance(found, dict):
        for key in sorted(set(expected) | set(found)):
            if key not in expected or key not in found:
                yield f"{where}/{key}: only in {'0.1.1' if key in expected else 'this checkout'}"
            else:
                yield from differences(expected[key], found[key], f"{where}/{key}")
    elif isinstance(expected, list) and isinstance(found, list) and len(expected) == len(found):
        for i, (old, new) in enumerate(zip(expected, found)):
            yield from differences(old, new, f"{where}[{i}]")
    elif type(expected) is not type(found) or expected != found:
        yield f"{where}: {str(expected)[:200]!r} in 0.1.1, now {str(found)[:200]!r}"


@pytest.mark.parametrize("name", list(baseline.SCENARIOS))
def test_existing_configurations_behave_as_in_0_1_1(name, reference):
    if name in ("sdk", "command line"):      # the command checks for the SDK before it reads input
        pytest.importorskip("openai", reason="needs openai: pip install 'mlnorm-kit[llm]'")
    if name == "sdk":
        pytest.importorskip("httpx", reason="needs httpx (installed with openai): pip install 'mlnorm-kit[llm]'")
    found = list(differences(reference[name], baseline.run_scenario(name)))
    assert not found, "\n".join(found[:20])


def test_reference_covers_every_scenario(reference):
    assert set(reference) == set(baseline.SCENARIOS)


def test_cache_entries_written_by_0_1_1_are_replayed_and_left_alone(reference, tmp_path):
    stored = reference["cache"]["tables"]
    path = str(tmp_path / "from-0.1.1.sqlite")
    with sqlite3.connect(path) as conn:
        for name, table in stored.items():
            conn.execute(table["sql"])
            for row in table["rows"]:
                conn.execute(f"INSERT INTO {name} ({', '.join(row)}) "
                             f"VALUES ({', '.join('?' * len(row))})", list(row.values()))
    conn.close()
    replayed = [run for run in reference["cache"]["runs"] if run["calls"] == 0]
    assert [run["scoring"] for run in replayed] == ["logprobs", "none"]
    for run in replayed:
        provider = baseline.fake_provider(logprob=-9.0)
        nz = baseline.llm_normalizer(provider, scoring=run["scoring"], cache="sqlite",
                                     cache_path=path)
        result = json.loads(json.dumps(nz.normalize_tokens(baseline.SENTENCES)))
        nz._ensure_backend().unload("en")
        assert provider.calls == [] and result == run["result"]
    assert baseline.read_cache(path) == stored
