"""
Cache entries that keep the log-probability of every token.

A replayed entry must give every slot the same score, or the same reason for
having none, as the response it was stored from; a damaged one must give
neither. Entries and tables written by 0.1.1 are not read, changed or removed.
Offline, standard library only.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import random
import sqlite3
from types import SimpleNamespace

import pytest

from mlnorm.backends.llm.cache import TOKEN_LOGPROBS_DETAIL, LlmCache, _make_cache_key
from mlnorm.backends.llm.providers import CompletionStatus, LlmResponse
from mlnorm.backends.llm.slot_scores import (
    LITERAL_NOT_LOCATED, LOGPROB_NOT_REPORTED, SHARED_WITH_OTHER_VALUE,
    TOKEN_TEXT_MISMATCH, TokenLogprobs, score_slots,
)
from tests import llm_baseline as baseline
from tests.test_llm_slot_scores import random_reply, random_tokens

OLD_TABLE, NEW_TABLE = "completion_cache_v2", "completion_cache_slot_v1"

#: One request as get(), put() and delete() name it, without and with the tokens.
REQUEST = ("local", "model", "system", "user", 0.0, 0, 256)
PLAIN = {"endpoint": "http://localhost:1/v1", "logprobs": True, "protocol": "protocol",
         "completion": True, "request_format": "format"}
DETAILED = {**PLAIN, "logprob_detail": TOKEN_LOGPROBS_DETAIL}

#: A reply cut inside a character, with a token without text in the middle of the
#: answer and one at the end, a missing and a stand-in log-probability, and
#: numbers that a shorter notation or a REAL column would change.
TOKENS = [(b'\n {"items":[{"sid":0,"id":0,"src":"u', -0.0), (b'","out":"', 5e-324), (b"\xf0\x9f\x91", -0.1 - 0.2),
          (b"", -7.25), (b"\x8d", -1 / 3), (b'"}]}', -9999.0), (b" \n", None), (b"<|end|>", -1e-17), (b"", -2.5)]
A = (0, 0)


def respond(tokens=TOKENS, content=None, **fields):
    """The response an adapter builds from these tokens."""
    if content is None:
        content = b"".join(raw for raw, _ in tokens if not raw.startswith(b"<|")).decode("utf-8")
    return LlmResponse(**{
        "text": content.strip(), "logprob": -0.5, "prompt_tokens": 7, "completion_tokens": 9,
        "completion": CompletionStatus.COMPLETE, "finish_reason": "stop",
        "token_logprobs": TokenLogprobs.from_tokens(content, tokens), **fields})


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "cache.sqlite")


@contextlib.contextmanager
def opened(path):
    """A cache as a new process would open it."""
    cache = LlmCache(path)
    try:
        yield cache
    finally:
        cache.close()


def replay(path, response, request=REQUEST):
    """Store *response*, then read it back through a new connection."""
    with opened(path) as cache:
        assert cache.put(*request, response, **DETAILED) is True
    with opened(path) as cache:
        return cache.get(*request, **DETAILED)


def edit(path, statement, *values):
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        return conn.execute(statement, values).rowcount


# ---------------------------------------------------------------------------
# What was stored comes back
# ---------------------------------------------------------------------------

def test_everything_about_the_tokens_comes_back(path):
    response = respond()
    kept = response.token_logprobs
    assert kept.problem is None and kept.lengths.count(0) == 2           # both tokens without text
    replayed = replay(path, response)
    assert replayed == dataclasses.replace(response, source="cache")
    assert repr(replayed.token_logprobs) == repr(kept)                   # -0.0 and 0.0 are equal, not the same
    assert replayed.token_logprobs.logprobs[3] == -7.25 and replayed.token_logprobs.logprobs[-1] == -2.5
    assert replayed.token_logprobs.content.startswith("\n ")             # not the trimmed text


def test_a_token_without_text_is_stored_although_no_score_uses_it(path):
    replay(path, respond())
    with contextlib.closing(sqlite3.connect(path)) as conn:
        [(lengths, logprobs)] = conn.execute(f"SELECT token_lengths, token_logprobs FROM {NEW_TABLE}")
    lengths, logprobs = json.loads(lengths), json.loads(logprobs)
    assert len(lengths) == len(logprobs) == len(TOKENS)
    assert (lengths[3], logprobs[3]) == (0, -7.25) and (lengths[8], logprobs[8]) == (0, -2.5)


@pytest.mark.parametrize("seed", range(3))
def test_random_replies_give_the_same_scores_and_reasons(path, seed):
    rng = random.Random(seed)
    stored, outcomes = [], set()
    with opened(path) as cache:
        for n in range(60):
            text, _, _, answers = random_reply(rng)
            tokens = random_tokens(rng, text) + [(b"<|end|>", -.1)]
            if n % 10 == 0:
                tokens = tokens[1:]                                      # do not spell the reply
            response = respond(tokens, text.decode("utf-8"))
            request = (*REQUEST[:3], f"request {n}", *REQUEST[4:])
            assert cache.put(*request, response, **DETAILED)
            stored.append((request, answers, response))
    with opened(path) as cache:
        for request, answers, response in stored:
            replayed = cache.get(*request, **DETAILED)
            assert replayed == dataclasses.replace(response, source="cache")
            scores = score_slots(response.token_logprobs, answers)
            assert score_slots(replayed.token_logprobs, answers) == scores
            outcomes |= {slot.reason for slot in scores.values()}
    assert outcomes == {None, TOKEN_TEXT_MISMATCH, SHARED_WITH_OTHER_VALUE, LOGPROB_NOT_REPORTED}


@pytest.mark.parametrize("tokens, answers, reason", [
    pytest.param([(None, -.1)], {A: "you"}, TOKEN_TEXT_MISMATCH, id="mismatch"),
    pytest.param([(b'{"items":[{"sid":0,"id":0,"src":"u', -.1), (b'","out":"you"}]}', -.1)], {A: "other"},
                 LITERAL_NOT_LOCATED, id="not located"),
    pytest.param([(b'{"items":[{"sid":0,"id":0,"src":"u","out":"you"}]}', -.1)], {A: "you"},
                 SHARED_WITH_OTHER_VALUE, id="shared"),
    pytest.param([(b'{"items":[{"sid":0,"id":0,"src":"u', -.1), (b'","out":"you"}]}', float("nan"))], {A: "you"},
                 LOGPROB_NOT_REPORTED, id="not a number"),
])
def test_a_slot_without_a_score_keeps_its_reason(path, tokens, answers, reason):
    response = respond(tokens, '{"items":[{"sid":0,"id":0,"src":"u","out":"you"}]}')
    replayed = replay(path, response)
    before, after = (score_slots(r.token_logprobs, answers) for r in (response, replayed))
    assert before == after and after[A].reason == reason and after[A].score is None


def test_a_newer_response_replaces_the_entry(path):
    replay(path, respond())
    other = respond([(b"yo", -.1), (b"u", -.2)])
    assert replay(path, other) == dataclasses.replace(other, source="cache")
    assert len(baseline.read_cache(path)[NEW_TABLE]["rows"]) == 1


# ---------------------------------------------------------------------------
# What is not stored
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fields", [
    {"token_logprobs": None}, {"completion": CompletionStatus.TRUNCATED}, {"completion": CompletionStatus.UNKNOWN},
])
def test_a_response_that_cannot_serve_a_replay_is_not_stored(path, fields):
    with opened(path) as cache:
        assert cache.put(*REQUEST, respond(**fields), **DETAILED) is False
        assert cache.get(*REQUEST, **DETAILED) is None


def test_the_detail_needs_a_completion_gated_entry(path):
    request = {**DETAILED, "completion": False}
    with opened(path) as cache:
        with pytest.raises(ValueError, match="completion-gated"):
            cache.put(*REQUEST, respond(), **request)
        with pytest.raises(ValueError, match="completion-gated"):
            cache.get(*REQUEST, **request)


# ---------------------------------------------------------------------------
# Damaged entries
# ---------------------------------------------------------------------------

def swap(old, new):
    return f"replace({{column}}, '{old}', '{new}')"


@pytest.mark.parametrize("column, value", [
    ("token_logprobs", swap("-7.25", "-7.5")),                           # the unused token counts as well
    ("token_logprobs", swap("-9999.0", "-0.1")),
    ("token_logprobs", swap(",-2.5", "")),
    ("token_logprobs", "substr({column}, 1, 20)"),
    ("token_logprobs", "''"), ("token_logprobs", "'null'"), ("token_logprobs", "7"), ("token_logprobs", "x'ff'"),
    ("token_logprobs", "CAST(x'ff' AS TEXT)"),                           # cannot be fetched as text
    ("token_lengths", swap("3,0,1", "2,1,1")),                           # the same total
    ("token_lengths", swap("3,0,1", "3,1")),
    ("token_problem", "'token_text_mismatch'"),
    ("raw_content", swap("\n ", "")),
    ("raw_content", swap('"u"', '"r"')),
    ("response_text", swap('"u"', '"r"')),
    ("completion", "'truncated'"), ("finish_reason", "NULL"), ("completion_detail", "'x'"),
    ("checksum", "''"), ("checksum", "x'00'"),
    ("key_of_another_request", None),
])
def test_a_damaged_entry_is_a_miss_and_can_be_replaced(path, caplog, column, value):
    response = respond()
    replay(path, response)
    other = (*REQUEST[:3], "another request", *REQUEST[4:])
    if value is None:                                                    # an answer to something else
        key = _make_cache_key(*other, PLAIN["endpoint"], True, "protocol", 2, "format", TOKEN_LOGPROBS_DETAIL)
        assert edit(path, f"UPDATE {NEW_TABLE} SET key = ?", key) == 1
        request = other
    else:
        [before] = baseline.read_cache(path)[NEW_TABLE]["rows"] if "ff" not in value else [None]
        assert edit(path, f"UPDATE {NEW_TABLE} SET {column} = {value.format(column=column)}") == 1
        if before is not None:
            assert baseline.read_cache(path)[NEW_TABLE]["rows"] != [before]    # the edit changed something
        request = REQUEST
    with opened(path) as cache, caplog.at_level(logging.WARNING):
        assert cache.get(*request, **DETAILED) is None
    [message] = [r.getMessage() for r in caplog.records]
    assert "damaged" in message and response.text not in message
    assert replay(path, response, request) == dataclasses.replace(response, source="cache")


def test_a_damaged_entry_does_not_touch_the_others(path):
    other = (*REQUEST[:3], "another request", *REQUEST[4:])
    response = respond()
    replay(path, response)
    replay(path, response, other)
    edit(path, f"UPDATE {NEW_TABLE} SET token_lengths = '[]' WHERE key = (SELECT min(key) FROM {NEW_TABLE})")
    with opened(path) as cache:
        found = [cache.get(*request, **DETAILED) for request in (REQUEST, other)]
    assert sorted(f is None for f in found) == [False, True]


def test_a_file_that_is_not_a_database_is_an_error_and_kept(path):
    with open(path, "wb") as f:
        f.write(b"not a database, " * 100)
    with opened(path) as cache, pytest.raises(sqlite3.DatabaseError):
        cache.get(*REQUEST, **DETAILED)
    with open(path, "rb") as f:
        assert f.read() == b"not a database, " * 100


# ---------------------------------------------------------------------------
# Next to the entries of 0.1.1
# ---------------------------------------------------------------------------

@pytest.fixture
def old_file(path):
    """A cache file with the tables and rows that the 0.1.1 wheel wrote."""
    stored = json.loads(baseline.REFERENCE.read_text(encoding="utf-8"))["scenarios"]["cache"]["tables"]
    with contextlib.closing(sqlite3.connect(path)) as conn, conn:
        for name, table in stored.items():
            conn.execute(table["sql"])
            for row in table["rows"]:
                conn.execute(f"INSERT INTO {name} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                             list(row.values()))
    assert baseline.read_cache(path) == stored and stored[OLD_TABLE]["rows"]
    return stored


def test_an_entry_without_tokens_is_a_miss_and_stays(path):
    plain, detailed = respond(token_logprobs=None, logprob=-0.75), respond()
    with opened(path) as cache:
        assert cache.put(*REQUEST, plain, **PLAIN)
        assert cache.get(*REQUEST, **DETAILED) is None
        assert cache.put(*REQUEST, detailed, **DETAILED)
        assert cache.get(*REQUEST, **PLAIN) == dataclasses.replace(plain, source="cache")
        assert cache.get(*REQUEST, **DETAILED) == dataclasses.replace(detailed, source="cache")
        assert cache.delete(*REQUEST, **DETAILED) is True                # only the entry it names
        assert cache.delete(*REQUEST, **DETAILED) is False
        assert cache.get(*REQUEST, **PLAIN) is not None
        assert cache.put(*REQUEST, detailed, **DETAILED)
        assert cache.delete(*REQUEST, **PLAIN) is True
        assert cache.get(*REQUEST, **DETAILED) is not None


def test_storing_tokens_in_an_old_file_changes_none_of_its_tables(path, old_file):
    assert NEW_TABLE not in old_file
    replay(path, respond())
    with opened(path) as cache:
        cache.delete(*REQUEST, **DETAILED)
    replay(path, respond())
    after = baseline.read_cache(path)
    assert set(after) == {*old_file, NEW_TABLE}
    assert {name: after[name] for name in old_file} == old_file


def run_old_modes(path):
    """Every scoring value of 0.1.1 on the file: how many provider calls each made."""
    calls = {}
    for scoring in ("logprobs", "none"):
        provider = baseline.fake_provider(logprob=-0.25)
        nz = baseline.llm_normalizer(provider, scoring=scoring, cache="sqlite", cache_path=path)
        nz.normalize_tokens(baseline.SENTENCES)
        nz._ensure_backend().unload("en")
        calls[scoring] = len(provider.calls)
    return calls


def test_the_old_modes_neither_create_nor_read_the_new_table(path):
    assert run_old_modes(path) == {"logprobs": 1, "none": 1}
    assert set(baseline.read_cache(path)) == {"cache", OLD_TABLE}
    replay(path, respond())
    new = baseline.read_cache(path)[NEW_TABLE]
    assert run_old_modes(path) == {"logprobs": 0, "none": 0}
    assert baseline.read_cache(path)[NEW_TABLE] == new


# ---------------------------------------------------------------------------
# Keys, and the backend's use of them
# ---------------------------------------------------------------------------

def test_the_detail_is_part_of_the_key_only_when_set():
    args = (*REQUEST, PLAIN["endpoint"], True, "protocol", 2, "format")
    keys = [_make_cache_key(*args), _make_cache_key(*args, logprob_detail=TOKEN_LOGPROBS_DETAIL),
            _make_cache_key(*args, logprob_detail="token-logprobs/2")]
    assert _make_cache_key(*args, logprob_detail=None) == keys[0]
    assert len(set(keys)) == 3


def test_the_backend_looks_up_and_stores_with_the_detail(path):
    """What a mode that needs the tokens will pass; no configuration selects it yet."""
    call = dict(logprobs=True, protocol="protocol", completion_gated=True, request_format="format")
    response, logs = respond(), []

    def complete(**options):
        provider = baseline.fake_provider()
        provider.calls = []
        provider.complete = lambda *args, **kwargs: provider.calls.append(args) or response
        backend = baseline.llm_normalizer(provider, cache="sqlite", cache_path=path)._ensure_backend()
        logs.append([])
        found = backend._cached_complete("system", "user", call_log=logs[-1], **call, **options)
        backend.unload("en")
        return found, len(provider.calls)

    assert complete() == (response, 1)                                   # stored without the tokens
    assert complete()[1] == 0
    assert complete(logprob_detail=TOKEN_LOGPROBS_DETAIL) == (response, 1)
    replayed, calls = complete(logprob_detail=TOKEN_LOGPROBS_DETAIL)
    assert calls == 0 and replayed == dataclasses.replace(response, source="cache")
    tables = baseline.read_cache(path)
    [old], [new] = tables[OLD_TABLE]["rows"], tables[NEW_TABLE]["rows"]
    assert [log[0]["key"] for log in logs] == [old["key"]] * 2 + [new["key"]] * 2   # as the trace records it
    assert [log[0]["outcome"] for log in logs] == ["miss", "hit", "miss", "hit"]


def test_the_backend_stores_and_removes_the_entry_it_names(path):
    backend = baseline.llm_normalizer(baseline.fake_provider(), cache="sqlite", cache_path=path)._ensure_backend()
    request = SimpleNamespace(user_prompt="user", max_tokens=256, protocol="protocol", request_format="format")
    detail = {"logprob_detail": TOKEN_LOGPROBS_DETAIL}
    assert backend._cache_entry("put", "system", request, True, respond())
    assert backend._cache_entry("put", "system", request, True, respond(), **detail)
    assert backend._cache_entry("delete", "system", request, True, **detail)
    backend.unload("en")
    tables = baseline.read_cache(path)
    assert (len(tables[OLD_TABLE]["rows"]), len(tables[NEW_TABLE]["rows"])) == (1, 0)
