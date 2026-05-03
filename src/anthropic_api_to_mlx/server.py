from __future__ import annotations

import json
import sys
import argparse
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from urllib.parse import unquote, urlparse

from .anthropic import (
    completion_content,
    encode_tokens,
    message_response,
    render_prompt,
)
from .config import Config, load_config
from .context_cache import ContextCache, header_session_id, request_fingerprint
from .debug_logging import write_request_debug
from .mlx_backend import MlxBackend


class AppState:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.context_cache = ContextCache(config.context_ttl_ms, config.context_max_sessions)
        self.backend = MlxBackend(config, self.context_cache)


def make_handler(state: AppState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        server_version = "anthropic-api-to-mlx/0.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[http] {self.address_string()} {fmt % args}", file=sys.stderr)

        def do_OPTIONS(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._cors()
            self.end_headers()

        def do_HEAD(self) -> None:
            self.send_response(HTTPStatus.NO_CONTENT)
            self._cors()
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "model": state.config.model,
                        "expanded_model": state.config.expanded_model,
                        "loaded": state.backend.loaded,
                        "max_kv_size": state.config.max_kv_size,
                        "enable_thinking": state.config.enable_thinking,
                        "prompt_cache_enabled": state.config.prompt_cache_enabled,
                        "prompt_cache_bytes": state.config.prompt_cache_bytes,
                        "prefill_step_size": state.config.prefill_step_size,
                        "cache": state.backend.cache_stats(),
                    },
                )
                return
            if parsed.path == "/v1/models":
                model = self._model_object(state.config.model)
                self._json(
                    HTTPStatus.OK,
                    {
                        "data": [model],
                        "first_id": model["id"],
                        "last_id": model["id"],
                        "has_more": False,
                    },
                )
                return
            if parsed.path.startswith("/v1/models/"):
                model_id = unquote(parsed.path.removeprefix("/v1/models/")) or state.config.model
                self._json(HTTPStatus.OK, self._model_object(model_id))
                return
            self._text(HTTPStatus.NOT_FOUND, "not found")

        def do_POST(self) -> None:
            try:
                parsed = urlparse(self.path)
                raw_body = self._read_body()
                request_id = request_fingerprint("POST", parsed.path, raw_body)
                print(f"[request] id={request_id} path={self.path} bytes={len(raw_body)}", file=sys.stderr)
                if not self._authorized():
                    self._error(HTTPStatus.UNAUTHORIZED, "invalid API key")
                    return
                try:
                    body = json.loads(raw_body.decode("utf-8") or "{}")
                except json.JSONDecodeError:
                    self._error(HTTPStatus.BAD_REQUEST, "request body must be valid JSON")
                    return
                if not isinstance(body, dict):
                    self._error(HTTPStatus.BAD_REQUEST, "request body must be a JSON object")
                    return
                print(
                    "[request] "
                    + json.dumps(
                        {
                            "id": request_id,
                            "keys": sorted(body.keys()),
                            "model": body.get("model"),
                            "stream": body.get("stream"),
                            "messages": len(body.get("messages", [])) if isinstance(body.get("messages"), list) else None,
                            "tools": len(body.get("tools", [])) if isinstance(body.get("tools"), list) else None,
                        },
                        ensure_ascii=False,
                    ),
                    file=sys.stderr,
                )

                if parsed.path == "/v1/messages/count_tokens":
                    self._handle_count_tokens(body)
                    return
                if parsed.path == "/v1/messages":
                    self._handle_messages(body, request_id)
                    return
                self._text(HTTPStatus.NOT_FOUND, "not found")
            except Exception as error:
                print("[error] POST request failed", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
                try:
                    self._error(HTTPStatus.INTERNAL_SERVER_ERROR, str(error))
                except Exception:
                    traceback.print_exc(file=sys.stderr)

        def _handle_count_tokens(self, body: dict[str, Any]) -> None:
            try:
                state.backend.ensure_loaded()
                rendered = render_prompt(body, state.backend.tokenizer, state.config.enable_thinking)
                tokens = len(encode_tokens(state.backend.tokenizer, rendered.full_prompt))
            except Exception as error:
                print("[error] message request failed", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
                self._error(HTTPStatus.INTERNAL_SERVER_ERROR, str(error))
                return
            self._json(HTTPStatus.OK, {"input_tokens": tokens})

        def _handle_messages(self, body: dict[str, Any], request_id: str) -> None:
            try:
                state.backend.ensure_loaded()
                rendered = render_prompt(body, state.backend.tokenizer, state.config.enable_thinking)
                full_tokens = encode_tokens(state.backend.tokenizer, rendered.full_prompt)
                session_key = state.context_cache.session_key(
                    header_session_id(dict(self.headers.items())),
                    full_tokens,
                )
                write_request_debug(
                    state.config.debug_request_dir,
                    request_id=request_id,
                    body=body,
                    rendered=rendered,
                    full_tokens=full_tokens,
                    cache_tokens=encode_tokens(state.backend.tokenizer, rendered.cache_prompt),
                    session_key=session_key,
                )
                max_tokens = _positive_int(body.get("max_tokens"), state.config.max_tokens)
                temperature = _number(body.get("temperature"), state.config.temperature)
                top_p = _number(body.get("top_p"), state.config.top_p)
                stream = bool(body.get("stream", False))
                result = state.backend.generate(
                    session_key=session_key,
                    full_prompt=rendered.full_prompt,
                    cache_prompt=rendered.cache_prompt,
                    generation_suffix=rendered.generation_suffix,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    prompt_cache_enabled=state.config.prompt_cache_enabled,
                    request_id=request_id,
                )
                print(
                    (
                        f"[cache] request={request_id} session={session_key} "
                        f"hit={str(result.cache_hit).lower()} reason={result.cache_reason} "
                        f"cached_tokens={result.cache_cached_tokens} rest_tokens={result.cache_rest_tokens}"
                    ),
                    file=sys.stderr,
                )
                print(
                    "[perf] "
                    + json.dumps(
                        {
                            "request": request_id,
                            "input_tokens": result.input_tokens,
                            "output_tokens": result.output_tokens,
                            "cached_tokens": result.cache_cached_tokens,
                            "rest_tokens": result.cache_rest_tokens,
                            "prompt_tps": result.prompt_tps,
                            "generation_tps": result.generation_tps,
                            "peak_memory_gb": result.peak_memory,
                        },
                        ensure_ascii=False,
                    ),
                    file=sys.stderr,
                )
                content = completion_content(result.text, state.config.expose_thinking)
                stop_reason = "max_tokens" if result.stop_reason == "max_tokens" else content.stop_reason
                response = message_response(
                    model=str(body.get("model") or state.config.model),
                    content=content.content,
                    stop_reason=stop_reason,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                )
                if stream:
                    self._anthropic_stream(response)
                else:
                    self._json(HTTPStatus.OK, response)
            except Exception as error:
                print("[error] message request failed", file=sys.stderr)
                traceback.print_exc(file=sys.stderr)
                self._error(HTTPStatus.INTERNAL_SERVER_ERROR, str(error))

        def _anthropic_stream(self, message: dict[str, Any]) -> None:
            self.send_response(HTTPStatus.OK)
            self._cors()
            self.send_header("content-type", "text/event-stream; charset=utf-8")
            self.send_header("cache-control", "no-cache")
            self.send_header("anthropic-version", state.config.anthropic_version)
            self.end_headers()

            message_start = {**message, "content": [], "stop_reason": None, "stop_sequence": None}
            self._sse("message_start", {"type": "message_start", "message": message_start})
            for index, block in enumerate(message["content"]):
                start_block = {key: value for key, value in block.items() if key != "text"}
                if block.get("type") == "text":
                    start_block = {"type": "text", "text": ""}
                elif block.get("type") == "tool_use":
                    start_block = {
                        "type": "tool_use",
                        "id": block.get("id"),
                        "name": block.get("name"),
                        "input": {},
                    }
                self._sse("content_block_start", {"type": "content_block_start", "index": index, "content_block": start_block})
                if block.get("type") == "text":
                    self._sse(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": index,
                            "delta": {"type": "text_delta", "text": block.get("text", "")},
                        },
                    )
                elif block.get("type") == "tool_use":
                    self._sse(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": index,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": json.dumps(block.get("input", {}), ensure_ascii=False, separators=(",", ":")),
                            },
                        },
                    )
                self._sse("content_block_stop", {"type": "content_block_stop", "index": index})
            self._sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": message["stop_reason"], "stop_sequence": None},
                    "usage": {"output_tokens": message["usage"]["output_tokens"]},
                },
            )
            self._sse("message_stop", {"type": "message_stop"})

        def _sse(self, event: str, data: dict[str, Any]) -> None:
            payload = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"
            self.wfile.write(payload.encode("utf-8"))
            self.wfile.flush()

        def _authorized(self) -> bool:
            expected = state.config.auth_token
            if not expected:
                return True
            auth = self.headers.get("authorization", "")
            api_key = self.headers.get("x-api-key", "")
            return auth == f"Bearer {expected}" or api_key == expected

        def _read_body(self) -> bytes:
            length = int(self.headers.get("content-length", "0") or "0")
            return self.rfile.read(length) if length > 0 else b"{}"

        def _json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self._cors()
            self.send_header("content-type", "application/json; charset=utf-8")
            self.send_header("content-length", str(len(data)))
            self.send_header("anthropic-version", state.config.anthropic_version)
            self.end_headers()
            self.wfile.write(data)

        def _error(self, status: HTTPStatus, message: str) -> None:
            self._json(
                status,
                {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error" if status.value < 500 else "api_error",
                        "message": message,
                    },
                },
            )

        def _text(self, status: HTTPStatus, text: str) -> None:
            data = text.encode("utf-8")
            self.send_response(status)
            self._cors()
            self.send_header("content-type", "text/plain; charset=utf-8")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _cors(self) -> None:
            self.send_header("access-control-allow-origin", "*")
            self.send_header("access-control-allow-headers", "*")
            self.send_header("access-control-allow-methods", "GET,POST,OPTIONS")

        def _model_object(self, model_id: str) -> dict[str, Any]:
            return {
                "id": model_id,
                "type": "model",
                "display_name": model_id,
                "created_at": "2026-01-01T00:00:00Z",
            }

    return Handler


def _positive_int(value: Any, default: int) -> int:
    if isinstance(value, int) and value > 0:
        return min(value, default) if default > 0 else value
    return default


def _number(value: Any, default: float) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return default


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Anthropic-compatible API server backed by mlx-lm.")
    parser.add_argument("--no-preload", action="store_true", help="Start HTTP server without loading the MLX model first.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config()
    state = AppState(config)
    if not args.no_preload:
        state.backend.ensure_loaded()
    server = HTTPServer((config.host, config.port), make_handler(state))
    print(f"anthropic-api-to-mlx listening on http://{config.host}:{config.port}", file=sys.stderr)
    print(f"mlx model: {config.expanded_model}", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
