from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Iterable

JsonObject = dict[str, Any]

_THINK_RE = re.compile(r"<think(?:ing)?>(.*?)</think(?:ing)?>", re.DOTALL | re.IGNORECASE)
_TOOL_XML_RE = re.compile(r"<tool_use(?:\s+name=[\"'](?P<name>[^\"']+)[\"'])?>(?P<body>.*?)</tool_use>", re.DOTALL)
_TOOL_CALL_XML_RE = re.compile(r"<tool_call>(?P<body>.*?)</tool_call>", re.DOTALL)
_QWEN_FUNCTION_RE = re.compile(
    r"<function=(?P<name>[A-Za-z_][A-Za-z0-9_.-]*)>\s*(?P<body>.*?)\s*</function>",
    re.DOTALL,
)
_QWEN_PARAMETER_RE = re.compile(
    r"<parameter=(?P<name>[A-Za-z_][A-Za-z0-9_.-]*)>\s*(?P<value>.*?)\s*</parameter>",
    re.DOTALL,
)
_MALFORMED_TOOL_JSON_RE = re.compile(
    r'^\s*\{\s*"(?P<name>[A-Za-z_][A-Za-z0-9_.-]*)"\s*,\s*"input"\s*:\s*(?P<input>\{.*\})\s*\}\s*$',
    re.DOTALL,
)
_VOLATILE_SYSTEM_LINE_RE = re.compile(r"^x-anthropic-billing-header:.*$", re.MULTILINE)

TOOL_USE_INSTRUCTIONS = """Tool use instructions:
- You have access to the tools listed below.
- When you need to inspect files, run commands, or edit code, do not answer in prose.
- Instead, emit exactly one tool call and no surrounding text.
- Use this exact XML form:
<tool_use>{"name":"tool_name","input":{"arg":"value"}}</tool_use>
- The tool result will be sent back to you in a later user message.
- After receiving tool results, continue with the next needed tool call or final answer."""


@dataclass(frozen=True)
class RenderedPrompt:
    messages: list[JsonObject]
    tools: list[JsonObject]
    full_prompt: str
    cache_prompt: str
    generation_suffix: str


@dataclass(frozen=True)
class CompletionContent:
    content: list[JsonObject]
    stop_reason: str
    text_for_usage: str


def is_object(value: Any) -> bool:
    return isinstance(value, dict)


def normalize_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)

    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
            continue
        if not is_object(block):
            continue
        block_type = block.get("type")
        if block_type == "text":
            parts.append(str(block.get("text", "")))
        elif block_type == "tool_result":
            parts.append(format_tool_result(block))
        elif block_type == "tool_use":
            parts.append(format_tool_use(block))
    return "\n".join(part for part in parts if part)


def format_tool_result(block: JsonObject) -> str:
    payload = {
        "tool_use_id": block.get("tool_use_id"),
        "content": block.get("content", ""),
        "is_error": block.get("is_error", False),
    }
    return "<tool_result>" + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "</tool_result>"


def format_tool_use(block: JsonObject) -> str:
    payload = {
        "id": block.get("id"),
        "name": block.get("name"),
        "input": block.get("input", {}),
    }
    return "<tool_use>" + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "</tool_use>"


def anthropic_to_chat_messages(body: JsonObject) -> list[JsonObject]:
    messages: list[JsonObject] = []
    system_parts: list[str] = []
    system = body.get("system")
    if isinstance(system, str) and system:
        system_parts.append(system)
    elif isinstance(system, list):
        text = normalize_text_content(system)
        if text:
            system_parts.append(text)

    if system_parts:
        messages.append({"role": "system", "content": normalize_system_text("\n\n".join(system_parts))})

    for raw_message in body.get("messages", []):
        if not is_object(raw_message):
            continue
        role = raw_message.get("role")
        if role not in {"user", "assistant"}:
            continue
        append_anthropic_message(messages, role, raw_message.get("content"))
    return messages


def normalize_system_text(text: str) -> str:
    normalized = _VOLATILE_SYSTEM_LINE_RE.sub("", text)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def append_anthropic_message(messages: list[JsonObject], role: str, content: Any) -> None:
    if role == "user":
        if isinstance(content, list):
            text_parts: list[str] = []
            for block in content:
                if is_object(block) and block.get("type") == "tool_result":
                    if text_parts:
                        messages.append({"role": "user", "content": "\n".join(text_parts)})
                        text_parts = []
                    messages.append({"role": "tool", "content": normalize_tool_result_content(block)})
                else:
                    text = normalize_text_content([block])
                    if text:
                        text_parts.append(text)
            if text_parts:
                messages.append({"role": "user", "content": "\n".join(text_parts)})
            return
        messages.append({"role": "user", "content": normalize_text_content(content)})
        return

    text_parts: list[str] = []
    tool_calls: list[JsonObject] = []
    if isinstance(content, list):
        for block in content:
            if is_object(block) and block.get("type") == "tool_use":
                name = block.get("name")
                if isinstance(name, str) and name:
                    tool_input = block.get("input", {})
                    tool_calls.append({"function": {"name": name, "arguments": tool_input if is_object(tool_input) else {}}})
            else:
                text = normalize_text_content([block])
                if text:
                    text_parts.append(text)
    else:
        text = normalize_text_content(content)
        if text:
            text_parts.append(text)
    assistant_message: JsonObject = {"role": "assistant", "content": "\n".join(text_parts)}
    if tool_calls:
        assistant_message["tool_calls"] = tool_calls
    messages.append(assistant_message)


def normalize_tool_result_content(block: JsonObject) -> str:
    content = block.get("content", "")
    text = normalize_text_content(content)
    if block.get("is_error") is True and text:
        return "[tool error]\n" + text
    if block.get("is_error") is True:
        return "[tool error]"
    return text


def anthropic_tools_to_qwen_tools(body: JsonObject) -> list[JsonObject]:
    raw_tools = body.get("tools")
    if not isinstance(raw_tools, list):
        return []
    tools: list[JsonObject] = []
    for entry in raw_tools:
        if not is_object(entry):
            continue
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            continue
        function: JsonObject = {
            "name": name,
            "parameters": entry.get("input_schema") if is_object(entry.get("input_schema")) else {"type": "object"},
        }
        if isinstance(entry.get("description"), str):
            function["description"] = entry["description"]
        tools.append({"type": "function", "function": function})
    return tools


def render_with_tokenizer(
    tokenizer: Any,
    messages: list[JsonObject],
    tools: list[JsonObject],
    add_generation_prompt: bool,
    enable_thinking: bool = True,
) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        rendered = tokenizer.apply_chat_template(
            messages,
            tools=tools or None,
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
            enable_thinking=enable_thinking,
            preserve_thinking=False,
        )
        if isinstance(rendered, str):
            return rendered
    return render_fallback_chat(messages, add_generation_prompt)


def render_fallback_chat(messages: list[JsonObject], add_generation_prompt: bool) -> str:
    chunks: list[str] = []
    for message in messages:
        role = str(message.get("role", "user"))
        content = str(message.get("content", ""))
        chunks.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if add_generation_prompt:
        chunks.append("<|im_start|>assistant\n")
    return "".join(chunks)


def render_prompt(body: JsonObject, tokenizer: Any, enable_thinking: bool = True) -> RenderedPrompt:
    messages = anthropic_to_chat_messages(body)
    tools = anthropic_tools_to_qwen_tools(body)
    full_prompt = render_with_tokenizer(tokenizer, messages, tools, add_generation_prompt=True, enable_thinking=enable_thinking)
    cache_prompt = render_with_tokenizer(tokenizer, messages, tools, add_generation_prompt=False, enable_thinking=enable_thinking)

    if cache_prompt and full_prompt.startswith(cache_prompt):
        generation_suffix = full_prompt[len(cache_prompt) :]
    else:
        cache_prompt = ""
        generation_suffix = full_prompt

    return RenderedPrompt(messages=messages, tools=tools, full_prompt=full_prompt, cache_prompt=cache_prompt, generation_suffix=generation_suffix)


def encode_tokens(tokenizer: Any, text: str) -> list[int]:
    if text == "":
        return []
    encoded = tokenizer.encode(text)
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    return [int(token) for token in encoded]


def token_hash(tokens: Iterable[int]) -> str:
    digest = sha256()
    for token in tokens:
        digest.update(int(token).to_bytes(8, "big", signed=False))
    return digest.hexdigest()


def strip_or_extract_thinking(text: str, expose: bool) -> tuple[str, list[JsonObject]]:
    thinking_blocks: list[JsonObject] = []

    def replace(match: re.Match[str]) -> str:
        thinking = match.group(1).strip()
        if expose and thinking:
            thinking_blocks.append({"type": "thinking", "thinking": thinking})
        return ""

    stripped = _THINK_RE.sub(replace, text).strip()
    return stripped, thinking_blocks


def parse_tool_use(text: str) -> JsonObject | None:
    stripped = text.strip()
    malformed = parse_malformed_tool_json(stripped)
    if malformed is not None:
        return malformed

    candidates: list[tuple[str | None, str]] = []
    xml_match = _TOOL_XML_RE.search(stripped)
    if xml_match:
        candidates.append((xml_match.group("name"), xml_match.group("body").strip()))
    tool_call_match = _TOOL_CALL_XML_RE.search(stripped)
    if tool_call_match:
        qwen_tool = parse_qwen_tool_call(tool_call_match.group("body"))
        if qwen_tool is not None:
            return qwen_tool
        candidates.append((None, tool_call_match.group("body").strip()))
    candidates.append((None, stripped))

    for xml_name, candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not is_object(parsed):
            continue
        shorthand = parse_shorthand_tool_object(parsed)
        if shorthand is not None:
            return shorthand
        tool = parsed.get("tool_use") if is_object(parsed.get("tool_use")) else parsed
        if not is_object(tool):
            continue
        name = tool.get("name") or tool.get("tool") or tool.get("function") or xml_name
        if not isinstance(name, str) or not name:
            continue
        tool_input = tool.get("input", tool.get("arguments", tool.get("parameters", {})))
        if not is_object(tool_input):
            tool_input = {"value": tool_input}
        return {
            "type": "tool_use",
            "id": str(tool.get("id") or f"toolu_{sha256(str(time.time_ns()).encode()).hexdigest()[:24]}"),
            "name": name,
            "input": tool_input,
        }
    return None


def parse_qwen_tool_call(body: str) -> JsonObject | None:
    function_match = _QWEN_FUNCTION_RE.search(body)
    if not function_match:
        return None
    tool_input: JsonObject = {}
    for parameter in _QWEN_PARAMETER_RE.finditer(function_match.group("body")):
        value = parameter.group("value").strip()
        try:
            parsed_value = json.loads(value)
        except json.JSONDecodeError:
            parsed_value = value
        tool_input[parameter.group("name")] = parsed_value
    return build_tool_use(function_match.group("name"), tool_input)


def parse_malformed_tool_json(text: str) -> JsonObject | None:
    match = _MALFORMED_TOOL_JSON_RE.match(text)
    if not match:
        return None
    try:
        tool_input = json.loads(match.group("input"))
    except json.JSONDecodeError:
        return None
    if not is_object(tool_input):
        tool_input = {"value": tool_input}
    return build_tool_use(match.group("name"), tool_input)


def parse_shorthand_tool_object(parsed: JsonObject) -> JsonObject | None:
    if "input" in parsed:
        return None
    if len(parsed) != 1:
        return None
    [(name, value)] = parsed.items()
    if not isinstance(name, str) or not name:
        return None
    if not is_object(value):
        return None
    return build_tool_use(name, value)


def build_tool_use(name: str, tool_input: JsonObject) -> JsonObject:
    return {
        "type": "tool_use",
        "id": f"toolu_{sha256(str(time.time_ns()).encode()).hexdigest()[:24]}",
        "name": name,
        "input": tool_input,
    }


def completion_content(raw_text: str, expose_thinking: bool) -> CompletionContent:
    text, thinking_blocks = strip_or_extract_thinking(raw_text, expose_thinking)
    tool_use = parse_tool_use(text)
    if tool_use is not None:
        return CompletionContent(content=[*thinking_blocks, tool_use], stop_reason="tool_use", text_for_usage=text)
    return CompletionContent(content=[*thinking_blocks, {"type": "text", "text": text}], stop_reason="end_turn", text_for_usage=text)


def message_response(
    *,
    model: str,
    content: list[JsonObject],
    stop_reason: str,
    input_tokens: int,
    output_tokens: int,
) -> JsonObject:
    return {
        "id": f"msg_{sha256(str(time.time_ns()).encode()).hexdigest()[:24]}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
    }
