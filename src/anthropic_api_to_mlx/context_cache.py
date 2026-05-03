from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from .anthropic import token_hash


@dataclass
class PromptCacheEntry:
    cache_key: str
    session_scope: str
    prefix_tokens: tuple[int, ...]
    prefix_hash: str
    prompt_cache: Any
    created_at_ms: int
    last_seen_at_ms: int


@dataclass(frozen=True)
class CacheLookup:
    hit: bool
    reason: str
    entry: PromptCacheEntry | None


class ContextCache:
    def __init__(self, ttl_ms: int, max_sessions: int) -> None:
        self.ttl_ms = ttl_ms
        self.max_sessions = max_sessions
        self._entries: OrderedDict[str, PromptCacheEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @property
    def size(self) -> int:
        self._evict_expired()
        return len(self._entries)

    def session_key(self, explicit_session_id: str | None, full_tokens: list[int]) -> str:
        if explicit_session_id:
            return f"session:{explicit_session_id}"
        return "prefix:" + token_hash(full_tokens[: min(len(full_tokens), 2048)])

    def lookup(self, session_scope: str, prefix_tokens: list[int]) -> CacheLookup:
        now = _now_ms()
        self._evict_expired(now)
        key = self.cache_key(session_scope, prefix_tokens)
        entry = self._entries.get(key)
        if entry is None:
            has_session_entry = any(item.session_scope == session_scope for item in self._entries.values())
            self.misses += 1
            reason = "miss:tokenized_prefix_mismatch" if has_session_entry else "miss:no_session_entry"
            return CacheLookup(False, reason, None)
        if now - entry.last_seen_at_ms > self.ttl_ms:
            self._entries.pop(key, None)
            self.misses += 1
            return CacheLookup(False, "miss:expired", None)
        if tuple(prefix_tokens) != entry.prefix_tokens:
            self.misses += 1
            return CacheLookup(False, "miss:tokenized_prefix_mismatch", None)
        entry.last_seen_at_ms = now
        self._entries.move_to_end(key)
        self.hits += 1
        return CacheLookup(True, "hit:tokenized_prefix_exact", entry)

    def lookup_longest_prefix(self, session_scope: str, tokens: list[int]) -> CacheLookup:
        now = _now_ms()
        self._evict_expired(now)
        candidates = [
            entry
            for entry in self._entries.values()
            if entry.session_scope == session_scope and _starts_with(tokens, entry.prefix_tokens)
        ]
        if not candidates:
            has_session_entry = any(item.session_scope == session_scope for item in self._entries.values())
            self.misses += 1
            reason = "miss:no_cached_token_prefix" if has_session_entry else "miss:no_session_entry"
            return CacheLookup(False, reason, None)
        entry = max(candidates, key=lambda item: len(item.prefix_tokens))
        entry.last_seen_at_ms = now
        self._entries.move_to_end(entry.cache_key)
        self.hits += 1
        return CacheLookup(True, "hit:longest_tokenized_prefix", entry)

    def store(self, session_scope: str, prefix_tokens: list[int], prompt_cache: Any) -> PromptCacheEntry:
        now = _now_ms()
        key = self.cache_key(session_scope, prefix_tokens)
        entry = PromptCacheEntry(
            cache_key=key,
            session_scope=session_scope,
            prefix_tokens=tuple(prefix_tokens),
            prefix_hash=token_hash(prefix_tokens),
            prompt_cache=prompt_cache,
            created_at_ms=now,
            last_seen_at_ms=now,
        )
        self._entries[key] = entry
        self._entries.move_to_end(key)
        self._evict_lru()
        return entry

    def stats(self) -> dict[str, int]:
        session_scopes = {entry.session_scope for entry in self._entries.values()}
        return {
            "entries": self.size,
            "session_scopes": len(session_scopes),
            "hits": self.hits,
            "misses": self.misses,
        }

    def _evict_expired(self, now: int | None = None) -> None:
        now = now if now is not None else _now_ms()
        expired = [
            key for key, entry in self._entries.items() if now - entry.last_seen_at_ms > self.ttl_ms
        ]
        for key in expired:
            self._entries.pop(key, None)

    def _evict_lru(self) -> None:
        while len(self._entries) > self.max_sessions:
            self._entries.popitem(last=False)

    def cache_key(self, session_scope: str, prefix_tokens: list[int]) -> str:
        return f"{session_scope}:tokens:{token_hash(prefix_tokens)}"


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def header_session_id(headers: dict[str, str]) -> str | None:
    candidates = (
        "x-claude-code-session-id",
        "x-claude-session-id",
        "anthropic-session-id",
        "x-session-id",
    )
    lower = {key.lower(): value for key, value in headers.items()}
    for candidate in candidates:
        value = lower.get(candidate)
        if value:
            return value
    return None


def request_fingerprint(method: str, path: str, body: bytes) -> str:
    digest = sha256()
    digest.update(method.encode())
    digest.update(path.encode())
    digest.update(body)
    return digest.hexdigest()[:8]


def _starts_with(tokens: list[int], prefix: tuple[int, ...]) -> bool:
    return len(prefix) <= len(tokens) and tuple(tokens[: len(prefix)]) == prefix
