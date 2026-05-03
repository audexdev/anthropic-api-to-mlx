from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_MODEL = "~/llm/models/qwen3.6-27b-nvfp4"
DEFAULT_CONTEXT_TOKENS = 196608


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        parsed = int(value)
    except ValueError:
        return default
    return parsed if parsed >= 0 else default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Config:
    host: str
    port: int
    model: str
    auth_token: str
    max_tokens: int
    temperature: float
    top_p: float
    max_kv_size: int | None
    prompt_cache_enabled: bool
    prompt_cache_bytes: int
    prefill_step_size: int
    context_ttl_ms: int
    context_max_sessions: int
    expose_thinking: bool
    enable_thinking: bool
    trust_remote_code: bool
    anthropic_version: str
    debug_request_dir: str

    @property
    def expanded_model(self) -> str:
        return str(Path(self.model).expanduser())


def load_config() -> Config:
    max_kv_size = _env_int("MLX_MAX_KV_SIZE", DEFAULT_CONTEXT_TOKENS)
    return Config(
        host=os.getenv("HOST", "127.0.0.1"),
        port=_env_int("PORT", 8080),
        model=os.getenv("MLX_MODEL", DEFAULT_MODEL),
        auth_token=os.getenv("ANTHROPIC_AUTH_TOKEN", "sk-local"),
        max_tokens=_env_int("MLX_MAX_TOKENS", 8192),
        temperature=_env_float("MLX_TEMPERATURE", 0.3),
        top_p=_env_float("MLX_TOP_P", 0.95),
        max_kv_size=max_kv_size if max_kv_size > 0 else DEFAULT_CONTEXT_TOKENS,
        prompt_cache_enabled=_env_bool("PROMPT_CACHE", True),
        prompt_cache_bytes=_env_int("PROMPT_CACHE_BYTES", 0),
        prefill_step_size=_env_int("MLX_PREFILL_STEP_SIZE", 2048),
        context_ttl_ms=_env_int("CONTEXT_TTL_MS", 12 * 60 * 60 * 1000),
        context_max_sessions=_env_int("CONTEXT_MAX_SESSIONS", 500),
        expose_thinking=_env_bool("EXPOSE_THINKING", False),
        enable_thinking=_env_bool("MLX_ENABLE_THINKING", True),
        trust_remote_code=_env_bool("MLX_TRUST_REMOTE_CODE", True),
        anthropic_version=os.getenv("ANTHROPIC_VERSION", "2023-06-01"),
        debug_request_dir=os.getenv("DEBUG_REQUEST_DIR", ""),
    )
