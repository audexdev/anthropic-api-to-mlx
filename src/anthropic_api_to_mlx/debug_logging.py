from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .anthropic import RenderedPrompt, token_hash


def write_request_debug(
    debug_dir: str,
    *,
    request_id: str,
    body: dict[str, Any],
    rendered: RenderedPrompt,
    full_tokens: list[int],
    cache_tokens: list[int],
    session_key: str,
) -> None:
    if not debug_dir:
        return
    path = Path(debug_dir).expanduser()
    path.mkdir(parents=True, exist_ok=True)
    output = path / f"{int(time.time() * 1000)}-{request_id}.json"
    payload = {
        "request_id": request_id,
        "session_key": session_key,
        "raw_body": body,
        "anthropic": summarize_body(body),
        "qwen": {
            "messages": summarize_messages(rendered.messages),
            "tools": summarize_tools(rendered.tools),
            "full_chars": len(rendered.full_prompt),
            "cache_chars": len(rendered.cache_prompt),
            "generation_suffix": rendered.generation_suffix,
            "full_tokens": len(full_tokens),
            "cache_tokens": len(cache_tokens),
            "full_token_hash": token_hash(full_tokens),
            "cache_token_hash": token_hash(cache_tokens),
            "cache_is_full_prefix": full_tokens[: len(cache_tokens)] == cache_tokens,
            "full_head": rendered.full_prompt[:2000],
            "full_tail": rendered.full_prompt[-2000:],
            "cache_head": rendered.cache_prompt[:2000],
            "cache_tail": rendered.cache_prompt[-2000:],
            "full_prompt": rendered.full_prompt,
            "cache_prompt": rendered.cache_prompt,
            "full_token_head": full_tokens[:256],
            "full_token_tail": full_tokens[-256:],
            "cache_token_head": cache_tokens[:256],
            "cache_token_tail": cache_tokens[-256:],
        },
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def summarize_body(body: dict[str, Any]) -> dict[str, Any]:
    messages = body.get("messages")
    tools = body.get("tools")
    return {
        "keys": sorted(body.keys()),
        "model": body.get("model"),
        "stream": body.get("stream"),
        "max_tokens": body.get("max_tokens"),
        "thinking": body.get("thinking"),
        "output_config": body.get("output_config"),
        "system_summary": summarize_content(body.get("system")),
        "messages": summarize_anthropic_messages(messages if isinstance(messages, list) else []),
        "tools": summarize_anthropic_tools(tools if isinstance(tools, list) else []),
    }


def summarize_content(content: Any) -> dict[str, Any]:
    text = ""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        text = "\n".join(parts)
    return {"chars": len(text), "head": text[:500], "tail": text[-500:]}


def summarize_anthropic_messages(messages: list[Any]) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        blocks = content if isinstance(content, list) else []
        summary.append(
            {
                "index": index,
                "role": message.get("role"),
                "content_type": type(content).__name__,
                "content_summary": summarize_content(content),
                "block_types": [block.get("type") for block in blocks if isinstance(block, dict)],
            }
        )
    return summary


def summarize_anthropic_tools(tools: list[Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for index, tool in enumerate(tools):
        if isinstance(tool, dict):
            result.append(
                {
                    "index": index,
                    "name": tool.get("name"),
                    "description_chars": len(tool.get("description", "")) if isinstance(tool.get("description"), str) else 0,
                    "schema_keys": sorted(tool.get("input_schema", {}).keys()) if isinstance(tool.get("input_schema"), dict) else [],
                }
            )
    return result


def summarize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "index": index,
            "role": message.get("role"),
            "content_chars": len(str(message.get("content", ""))),
            "content_head": str(message.get("content", ""))[:300],
            "content_tail": str(message.get("content", ""))[-300:],
            "tool_calls": len(message.get("tool_calls", [])) if isinstance(message.get("tool_calls"), list) else 0,
        }
        for index, message in enumerate(messages)
    ]


def summarize_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "index": index,
            "name": tool.get("function", {}).get("name") if isinstance(tool.get("function"), dict) else None,
        }
        for index, tool in enumerate(tools)
    ]
