"""
SQLite response cache for LLM backend (SS11 of LLM_BACKEND_SPEC.md).

Persists every (provider, model, prompt-hash) -> response mapping so
re-runs are free, byte-identical, and offline.  The cache file is the
reproducibility artifact to archive with the paper.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
from typing import Optional

from mlnorm.backends.llm.providers import CompletionStatus, LlmResponse

logger = logging.getLogger(__name__)

#: What a completion-gated entry promises beyond its text: it was stored only
#: after the provider confirmed a complete generation, and it carries that
#: completion metadata. Versioned apart from the JSON wire protocol; part of
#: the key, and entries live in their own table, so nothing written before
#: this contract — which carries no completion status — can be read under it.
CACHE_CONTRACT = 2
_COMPLETION_TABLE = "completion_cache_v2"


# ---------------------------------------------------------------------------
# Cache key
# ---------------------------------------------------------------------------

def _make_cache_key(
    provider: str,
    model: str,
    system: str,
    user: str,
    temperature: float,
    seed: Optional[int],
    max_tokens: int,
    endpoint: Optional[str] = None,
    logprobs: bool = False,
    protocol: Optional[str] = None,
    contract: Optional[int] = None,
    request_format: Optional[str] = None,
) -> str:
    """Create a deterministic cache key from request parameters.

    Includes ``endpoint`` so that two local servers with the same model
    name don't share cached responses, and ``logprobs`` so that a
    response cached without logprobs is not replayed when logprobs are
    needed (which would silently lose score data).

    ``protocol`` names the response format the caller will validate against
    (token mode sets it). A response stored under one protocol can then never
    be replayed as an answer in another. It is left out of the key when
    unset, so string-mode keys — and the entries cached under them — are
    unchanged. ``contract`` likewise names the cache contract of
    completion-gated entries (``CACHE_CONTRACT``), and ``request_format``
    what shaped the request beyond its text — the prompt version and the
    provider-side response format (none, or a JSON Schema by hash) — so a
    reply produced without a schema is never replayed for a request that
    asked for one, or the reverse.
    """
    fields = {
        "provider": provider,
        "model": model,
        "system": system,
        "user": user,
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
        "endpoint": endpoint,
        "logprobs": logprobs,
    }
    if protocol is not None:
        fields["protocol"] = protocol
    if contract is not None:
        fields["cache_contract"] = contract
    if request_format is not None:
        fields["request_format"] = request_format
    payload = json.dumps(fields, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# SQLite cache
# ---------------------------------------------------------------------------

class LlmCache:
    """
    SQLite-backed LLM response cache (SS11 of LLM_BACKEND_SPEC.md).

    Provides record/replay for reproducibility.  Every unique prompt is
    stored and replayed on subsequent runs, making re-runs free, offline,
    and byte-identical.
    """

    def __init__(self, path: str, wal_mode: bool = False):
        self.path = path
        self._wal_mode = wal_mode
        self._conn: Optional[sqlite3.Connection] = None
        self._lock = threading.Lock()
        self._completion_table_ready = False

    def _ensure_completion_table(self, conn: sqlite3.Connection) -> None:
        """Create the completion-gated table on first use (not for string mode)."""
        if self._completion_table_ready:
            return
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {_COMPLETION_TABLE} (
                key               TEXT PRIMARY KEY,
                response_text     TEXT NOT NULL,
                logprob           REAL,
                prompt_tokens     INTEGER DEFAULT 0,
                completion_tokens INTEGER DEFAULT 0,
                completion        TEXT NOT NULL,
                finish_reason     TEXT,
                completion_detail TEXT,
                provider          TEXT,
                model             TEXT,
                protocol          TEXT,
                created_at        TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()
        self._completion_table_ready = True

    def _ensure_db(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(
                self.path, check_same_thread=False,
            )
            if self._wal_mode:
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache (
                    key            TEXT PRIMARY KEY,
                    response_text  TEXT NOT NULL,
                    logprob        REAL,
                    prompt_tokens  INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    provider       TEXT,
                    model          TEXT,
                    created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self._conn.commit()
        return self._conn

    def get(
        self,
        provider: str,
        model: str,
        system: str,
        user: str,
        temperature: float,
        seed: Optional[int],
        max_tokens: int,
        endpoint: Optional[str] = None,
        logprobs: bool = False,
        protocol: Optional[str] = None,
        completion: bool = False,
        request_format: Optional[str] = None,
    ) -> Optional[LlmResponse]:
        """Look up a cached response.  Returns ``None`` on cache miss.

        With *completion*, only the completion-gated table is consulted and
        the stored completion metadata comes back with the text. The caller
        still runs the response through the same completion gate and
        validator as a fresh one.
        """
        if completion:
            return self._get_completed(
                _make_cache_key(
                    provider, model, system, user, temperature, seed,
                    max_tokens, endpoint, logprobs, protocol, CACHE_CONTRACT,
                    request_format,
                )
            )
        key = _make_cache_key(
            provider, model, system, user, temperature, seed, max_tokens,
            endpoint, logprobs, protocol,
        )
        with self._lock:
            conn = self._ensure_db()
            row = conn.execute(
                "SELECT response_text, logprob, prompt_tokens, completion_tokens "
                "FROM cache WHERE key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        logger.debug("Cache HIT for key %s", key[:12])
        return LlmResponse(
            text=row[0],
            logprob=row[1],
            prompt_tokens=row[2],
            completion_tokens=row[3],
            source="cache",
        )

    def put(
        self,
        provider: str,
        model: str,
        system: str,
        user: str,
        temperature: float,
        seed: Optional[int],
        max_tokens: int,
        response: LlmResponse,
        endpoint: Optional[str] = None,
        logprobs: bool = False,
        protocol: Optional[str] = None,
        completion: bool = False,
        request_format: Optional[str] = None,
    ) -> bool:
        """Store a response in the cache (upsert); return whether it was stored.

        With *completion*, the response is stored — with its completion
        metadata, in the completion-gated table — only if its generation was
        confirmed complete. A truncated, refused, unsupported or unknown one is
        never stored, so it can never be replayed as a finished answer.
        """
        if completion:
            if response.completion is not CompletionStatus.COMPLETE:
                logger.debug(
                    "Cache SKIP: generation %s (%s) is not stored",
                    response.completion.value, response.finish_reason,
                )
                return False
            # The protocol column is informational: it also records the
            # request format, for tracing an entry back to prompt and schema.
            label = protocol if request_format is None else f"{protocol}; {request_format}"
            self._put_completed(
                _make_cache_key(
                    provider, model, system, user, temperature, seed,
                    max_tokens, endpoint, logprobs, protocol, CACHE_CONTRACT,
                    request_format,
                ),
                response, provider, model, label,
            )
            return True
        key = _make_cache_key(
            provider, model, system, user, temperature, seed, max_tokens,
            endpoint, logprobs, protocol,
        )
        with self._lock:
            conn = self._ensure_db()
            conn.execute(
                "INSERT OR REPLACE INTO cache "
                "(key, response_text, logprob, prompt_tokens, completion_tokens, "
                " provider, model) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    key,
                    response.text,
                    response.logprob,
                    response.prompt_tokens,
                    response.completion_tokens,
                    provider,
                    model,
                ),
            )
            conn.commit()
        logger.debug("Cache STORE for key %s", key[:12])
        return True

    def _get_completed(self, key: str) -> Optional[LlmResponse]:
        with self._lock:
            conn = self._ensure_db()
            self._ensure_completion_table(conn)
            row = conn.execute(
                f"SELECT response_text, logprob, prompt_tokens, completion_tokens, "
                f"completion, finish_reason, completion_detail "
                f"FROM {_COMPLETION_TABLE} WHERE key = ?",
                (key,),
            ).fetchone()
        if row is None:
            return None
        logger.debug("Cache HIT (completion-gated) for key %s", key[:12])
        return LlmResponse(
            text=row[0],
            logprob=row[1],
            prompt_tokens=row[2],
            completion_tokens=row[3],
            completion=CompletionStatus.parse(row[4]),
            finish_reason=row[5],
            completion_detail=row[6],
            source="cache",
        )

    def delete(
        self,
        provider: str,
        model: str,
        system: str,
        user: str,
        temperature: float,
        seed: Optional[int],
        max_tokens: int,
        endpoint: Optional[str] = None,
        logprobs: bool = False,
        protocol: Optional[str] = None,
        completion: bool = False,
        request_format: Optional[str] = None,
    ) -> bool:
        """
        Remove the one completion-gated entry these arguments name (same key
        as :meth:`get`); return whether an entry was removed.

        Token mode calls this for a cache hit that the completion gate or the
        validator rejects — an entry written before responses were validated
        before caching — so that no later run replays it again. Nothing else
        is touched. String-mode entries are never removed this way.
        """
        if not completion:
            return False
        key = _make_cache_key(
            provider, model, system, user, temperature, seed, max_tokens,
            endpoint, logprobs, protocol, CACHE_CONTRACT, request_format,
        )
        with self._lock:
            conn = self._ensure_db()
            self._ensure_completion_table(conn)
            cursor = conn.execute(
                f"DELETE FROM {_COMPLETION_TABLE} WHERE key = ?", (key,))
            conn.commit()
        logger.debug("Cache DISCARD (completion-gated) for key %s", key[:12])
        return cursor.rowcount > 0

    def _put_completed(
        self, key: str, response: LlmResponse, provider: str, model: str,
        protocol: Optional[str],
    ) -> None:
        with self._lock:
            conn = self._ensure_db()
            self._ensure_completion_table(conn)
            conn.execute(
                f"INSERT OR REPLACE INTO {_COMPLETION_TABLE} "
                f"(key, response_text, logprob, prompt_tokens, completion_tokens, "
                f" completion, finish_reason, completion_detail, provider, model, "
                f" protocol) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    key, response.text, response.logprob,
                    response.prompt_tokens, response.completion_tokens,
                    response.completion.value, response.finish_reason,
                    response.completion_detail, provider, model, protocol,
                ),
            )
            conn.commit()
        logger.debug("Cache STORE (completion-gated) for key %s", key[:12])

    def close(self) -> None:
        """Close the database connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None
            self._completion_table_ready = False


# ---------------------------------------------------------------------------
# No-op cache
# ---------------------------------------------------------------------------

class NoCache:
    """Dummy cache that never stores or retrieves (``cache="none"``)."""

    def get(self, *args, **kwargs) -> None:
        return None

    def put(self, *args, **kwargs) -> bool:
        return False

    def delete(self, *args, **kwargs) -> bool:
        return False

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_cache(
    cache_type: str,
    cache_path: str = ".mlnorm_llm_cache.sqlite",
    wal_mode: bool = False,
):
    """
    Factory for cache implementations.

    Args:
        cache_type: ``"sqlite"`` or ``"none"``.
        cache_path: File path for the SQLite database.
        wal_mode: Enable WAL journal mode for concurrent access.
    """
    if cache_type == "none":
        return NoCache()
    if cache_type == "sqlite":
        return LlmCache(cache_path, wal_mode=wal_mode)
    raise ValueError(
        f"Unknown cache type: {cache_type!r}. Use 'sqlite' or 'none'."
    )
