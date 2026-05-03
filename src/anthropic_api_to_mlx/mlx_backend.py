from __future__ import annotations

import json
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Iterator

from .anthropic import encode_tokens
from .config import Config
from .context_cache import ContextCache


@dataclass(frozen=True)
class GenerateResult:
    text: str
    input_tokens: int
    output_tokens: int
    stop_reason: str
    cache_hit: bool
    cache_reason: str
    cache_cached_tokens: int
    cache_rest_tokens: int
    prompt_tps: float | None
    generation_tps: float | None
    peak_memory: float | None


@dataclass
class SlotCacheEntry:
    tokens: list[int]
    prompt_cache: Any
    nbytes: int


class MlxBackend:
    def __init__(self, config: Config, context_cache: ContextCache) -> None:
        self.config = config
        self.context_cache = context_cache
        self.model: Any = None
        self.tokenizer: Any = None
        self.model_config: dict[str, Any] = {}
        self.prompt_cache_slots: OrderedDict[str, SlotCacheEntry] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0
        self.cache_nbytes = 0
        self.loaded = False
        self._lock = threading.Lock()

    def load(self) -> None:
        from mlx_lm import load

        tokenizer_config = {"trust_remote_code": self.config.trust_remote_code}
        loaded = load(
            self.config.expanded_model,
            tokenizer_config=tokenizer_config,
            return_config=True,
        )
        self.model, self.tokenizer, self.model_config = loaded
        self.loaded = True

    def cache_stats(self) -> dict[str, Any]:
        return {
            "entries": len(self.prompt_cache_slots),
            "session_slots": len(self.prompt_cache_slots),
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "nbytes": self.cache_nbytes,
            "nbytes_gb": round(self.cache_nbytes / (1024**3), 3),
        }

    def ensure_loaded(self) -> None:
        if not self.loaded:
            self.load()

    def count_tokens(self, text: str) -> int:
        self.ensure_loaded()
        return len(encode_tokens(self.tokenizer, text))

    def generate(
        self,
        *,
        session_key: str,
        full_prompt: str,
        cache_prompt: str,
        generation_suffix: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        prompt_cache_enabled: bool,
        request_id: str = "",
    ) -> GenerateResult:
        self.ensure_loaded()
        with self._lock:
            full_tokens = encode_tokens(self.tokenizer, full_prompt)

            prompt_cache = None
            cache_hit = False
            cache_reason = "disabled"
            cached_tokens = 0
            rest_tokens = len(full_tokens)
            prompt: list[int] | str = full_prompt
            if not prompt_cache_enabled:
                cache_reason = "disabled"
            elif full_tokens:
                slot_entry = self._lookup_slot_cache(session_key, full_tokens)
                if slot_entry is None:
                    from mlx_lm.models import cache

                    prompt_cache = cache.make_prompt_cache(self.model, max_kv_size=self.config.max_kv_size)
                    prompt = full_prompt
                    self.cache_misses += 1
                    cache_reason = "miss:no_session_slot_prefix"
                else:
                    prompt_cache = slot_entry.prompt_cache
                    cached_tokens = len(slot_entry.tokens)
                    rest = full_tokens[cached_tokens:]
                    rest_tokens = len(rest)
                    prompt = rest
                    cache_reason = "hit:session_slot_tokenized_prefix"
                    cache_hit = True
                    self.cache_hits += 1
            else:
                self.cache_misses += 1
                cache_reason = "miss:empty_prompt"

            generated, generated_tokens, prompt_cache, prompt_tps, generation_tps, peak_memory = self._generate_text(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                prompt_cache=prompt_cache,
                request_id=request_id,
                cached_tokens=cached_tokens,
                rest_tokens=rest_tokens,
            )
            if prompt_cache_enabled and prompt_cache is not None:
                store_token_count = max(len(full_tokens) - 1, 0)
                self._store_slot_cache(session_key, full_tokens[:store_token_count], prompt_cache)
            output_tokens = len(encode_tokens(self.tokenizer, generated))
            stop_reason = "max_tokens" if output_tokens >= max_tokens else "end_turn"
            return GenerateResult(
                text=generated,
                input_tokens=len(full_tokens),
                output_tokens=output_tokens,
                stop_reason=stop_reason,
                cache_hit=cache_hit,
                cache_reason=cache_reason,
                cache_cached_tokens=cached_tokens,
                cache_rest_tokens=rest_tokens,
                prompt_tps=prompt_tps,
                generation_tps=generation_tps,
                peak_memory=peak_memory,
            )

    def stream_generate(
        self,
        *,
        session_key: str,
        full_prompt: str,
        cache_prompt: str,
        generation_suffix: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        prompt_cache_enabled: bool,
        request_id: str = "",
    ) -> tuple[GenerateResult, Iterator[str]]:
        result = self.generate(
            session_key=session_key,
            full_prompt=full_prompt,
            cache_prompt=cache_prompt,
            generation_suffix=generation_suffix,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            prompt_cache_enabled=prompt_cache_enabled,
            request_id=request_id,
        )
        return result, iter([result.text])

    def _lookup_slot_cache(self, session_key: str, full_tokens: list[int]) -> SlotCacheEntry | None:
        entry = self.prompt_cache_slots.get(session_key)
        if entry is None:
            return None
        self.prompt_cache_slots.move_to_end(session_key)
        if not _starts_with(full_tokens, entry.tokens):
            return None
        return entry

    def _store_slot_cache(self, session_key: str, tokens: list[int], prompt_cache: Any) -> None:
        if not tokens:
            return
        if len(tokens) >= len(self.prompt_cache_slots.get(session_key, SlotCacheEntry([], None, 0)).tokens):
            self._remove_slot_cache(session_key)
            nbytes = _cache_nbytes(prompt_cache)
            self.prompt_cache_slots[session_key] = SlotCacheEntry(tokens[:], prompt_cache, nbytes)
            self.cache_nbytes += nbytes
            self.prompt_cache_slots.move_to_end(session_key)
            self._evict_slot_caches()

    def _remove_slot_cache(self, session_key: str) -> None:
        old = self.prompt_cache_slots.pop(session_key, None)
        if old is not None:
            self.cache_nbytes -= old.nbytes

    def _evict_slot_caches(self) -> None:
        while len(self.prompt_cache_slots) > self.config.context_max_sessions:
            _, old = self.prompt_cache_slots.popitem(last=False)
            self.cache_nbytes -= old.nbytes
        if self.config.prompt_cache_bytes <= 0:
            return
        while self.cache_nbytes > self.config.prompt_cache_bytes and self.prompt_cache_slots:
            _, old = self.prompt_cache_slots.popitem(last=False)
            self.cache_nbytes -= old.nbytes

    def _generate_text(
        self,
        prompt: list[int] | str,
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        prompt_cache: Any,
        request_id: str,
        cached_tokens: int,
        rest_tokens: int,
    ) -> tuple[str, list[int], Any, float | None, float | None, float | None]:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(temp=temperature, top_p=top_p)
        chunks: list[str] = []
        prompt_tps: float | None = None
        generation_tps: float | None = None
        peak_memory: float | None = None
        generated_tokens: list[int] = []
        expected_prompt_tokens = len(prompt) if isinstance(prompt, list) else len(encode_tokens(self.tokenizer, prompt))
        started_at = time.monotonic()
        last_prefill_log_at = 0.0
        last_decode_log_at = started_at
        last_decode_log_tokens = 0

        _progress_log(
            "start",
            request_id=request_id,
            cached_tokens=cached_tokens,
            rest_tokens=rest_tokens,
            prompt_tokens=expected_prompt_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        def capture_input_prompt_cache(processed: int, total: int) -> None:
            nonlocal last_prefill_log_at
            if prompt_cache is None or processed <= 0:
                return
            now = time.monotonic()
            if now - last_prefill_log_at >= 2.0 or processed >= total:
                _progress_log(
                    "prefill",
                    request_id=request_id,
                    processed=processed,
                    total=total,
                    elapsed_s=round(now - started_at, 3),
                )
                last_prefill_log_at = now
        for response in stream_generate(
            self.model,
            self.tokenizer,
            prompt,
            max_tokens=max_tokens,
            sampler=sampler,
            prompt_cache=prompt_cache,
            max_kv_size=self.config.max_kv_size,
            prefill_step_size=self.config.prefill_step_size,
            prompt_progress_callback=capture_input_prompt_cache,
        ):
            token = getattr(response, "token", None)
            token_int = _maybe_token_int(token)
            if token_int is not None:
                generated_tokens.append(token_int)
            text = getattr(response, "text", "")
            if text:
                chunks.append(text)
            prompt_tps = _maybe_float(getattr(response, "prompt_tps", None), prompt_tps)
            generation_tps = _maybe_float(getattr(response, "generation_tps", None), generation_tps)
            peak_memory = _maybe_float(getattr(response, "peak_memory", None), peak_memory)
            now = time.monotonic()
            if now - last_decode_log_at >= 5.0 or len(generated_tokens) == max_tokens:
                delta_tokens = len(generated_tokens) - last_decode_log_tokens
                delta_s = max(now - last_decode_log_at, 1e-9)
                _progress_log(
                    "decode",
                    request_id=request_id,
                    output_tokens=len(generated_tokens),
                    max_tokens=max_tokens,
                    recent_tps=round(delta_tokens / delta_s, 3),
                    generation_tps=generation_tps,
                    prompt_tps=prompt_tps,
                    peak_memory_gb=peak_memory,
                    elapsed_s=round(now - started_at, 3),
                    text_tail="".join(chunks)[-120:],
                )
                last_decode_log_at = now
                last_decode_log_tokens = len(generated_tokens)
        if prompt_cache is not None:
            _trim_prompt_cache_to(prompt_cache, max(cached_tokens + expected_prompt_tokens - 1, 0))
        _progress_log(
            "done",
            request_id=request_id,
            output_tokens=len(generated_tokens),
            elapsed_s=round(time.monotonic() - started_at, 3),
            prompt_tps=prompt_tps,
            generation_tps=generation_tps,
            peak_memory_gb=peak_memory,
        )
        return "".join(chunks), generated_tokens, prompt_cache, prompt_tps, generation_tps, peak_memory


def _starts_with(tokens: list[int], prefix: list[int]) -> bool:
    return len(prefix) <= len(tokens) and tokens[: len(prefix)] == prefix


def _cache_nbytes(prompt_cache: Any) -> int:
    try:
        return int(sum(getattr(item, "nbytes", 0) for item in prompt_cache))
    except TypeError:
        return 0


def _trim_prompt_cache_to(prompt_cache: Any, target_tokens: int) -> None:
    for item in prompt_cache:
        size_fn = getattr(item, "size", None)
        if callable(size_fn):
            current = int(size_fn())
        else:
            current = int(getattr(item, "offset", target_tokens))
        extra = current - target_tokens
        if extra <= 0:
            continue
        trim_fn = getattr(item, "trim", None)
        if callable(trim_fn):
            trim_fn(extra)


def _maybe_float(value: Any, fallback: float | None) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return fallback


def _maybe_token_int(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    if hasattr(value, "item"):
        try:
            item = value.item()
        except Exception:
            return None
        return int(item) if isinstance(item, (int, float)) else None
    return None


def _progress_log(phase: str, **payload: Any) -> None:
    payload = {"phase": phase, **payload}
    print("[progress] " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")), file=sys.stderr, flush=True)
