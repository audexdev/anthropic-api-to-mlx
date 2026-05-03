import json
import unittest

from anthropic_api_to_mlx.anthropic import anthropic_to_chat_messages, anthropic_tools_to_qwen_tools, completion_content, normalize_system_text, token_hash
from anthropic_api_to_mlx.anthropic import render_prompt
from anthropic_api_to_mlx.context_cache import ContextCache


class AnthropicHelpersTest(unittest.TestCase):
    def test_token_hash_distinguishes_token_boundaries(self):
        self.assertNotEqual(token_hash([1, 23]), token_hash([12, 3]))

    def test_tool_use_json_is_parsed(self):
        parsed = completion_content(json.dumps({"name": "read_file", "input": {"path": "a"}}), False)
        self.assertEqual(parsed.stop_reason, "tool_use")
        self.assertEqual(parsed.content[0]["type"], "tool_use")
        self.assertEqual(parsed.content[0]["name"], "read_file")

    def test_tool_call_xml_with_arguments_is_parsed(self):
        parsed = completion_content(
            '<tool_call>{"name":"read_file","arguments":{"path":"tasks/01-bugfix.md"}}</tool_call>',
            False,
        )
        self.assertEqual(parsed.stop_reason, "tool_use")
        self.assertEqual(parsed.content[0]["name"], "read_file")
        self.assertEqual(parsed.content[0]["input"], {"path": "tasks/01-bugfix.md"})

    def test_qwen_native_tool_call_xml_is_parsed(self):
        parsed = completion_content(
            "<tool_call>\n<function=Read>\n<parameter=file_path>\ntasks/01-bugfix.md\n</parameter>\n</function>\n</tool_call>",
            False,
        )
        self.assertEqual(parsed.stop_reason, "tool_use")
        self.assertEqual(parsed.content[0]["name"], "Read")
        self.assertEqual(parsed.content[0]["input"], {"file_path": "tasks/01-bugfix.md"})

    def test_malformed_tool_json_is_parsed(self):
        parsed = completion_content(
            '{"Read","input":{"file_path":"/tmp/bench-work/tasks/01-bugfix.md"}}',
            False,
        )
        self.assertEqual(parsed.stop_reason, "tool_use")
        self.assertEqual(parsed.content[0]["name"], "Read")
        self.assertEqual(parsed.content[0]["input"], {"file_path": "/tmp/bench-work/tasks/01-bugfix.md"})

    def test_shorthand_tool_object_is_parsed(self):
        parsed = completion_content('{"Read":{"file_path":"tasks/01-bugfix.md"}}', False)
        self.assertEqual(parsed.stop_reason, "tool_use")
        self.assertEqual(parsed.content[0]["name"], "Read")
        self.assertEqual(parsed.content[0]["input"], {"file_path": "tasks/01-bugfix.md"})

    def test_tool_parse_failure_falls_back_to_text(self):
        parsed = completion_content("<tool_use>{not-json}</tool_use>", False)
        self.assertEqual(parsed.stop_reason, "end_turn")
        self.assertEqual(parsed.content[0]["type"], "text")

    def test_thinking_is_stripped_by_default(self):
        parsed = completion_content("<think>secret</think>visible", False)
        self.assertEqual(parsed.content, [{"type": "text", "text": "visible"}])

    def test_system_and_tools_are_not_injected_into_system_message(self):
        messages = anthropic_to_chat_messages(
            {
                "system": "You are helpful.",
                "tools": [{"name": "read", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("You are helpful.", messages[0]["content"])
        self.assertNotIn("Available tools:", messages[0]["content"])
        self.assertEqual(messages[1], {"role": "user", "content": "hi"})
        self.assertEqual([message["role"] for message in messages].count("system"), 1)

    def test_anthropic_tools_convert_to_qwen_function_tools(self):
        tools = anthropic_tools_to_qwen_tools(
            {
                "tools": [
                    {
                        "name": "Read",
                        "description": "Read a file",
                        "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}},
                    }
                ]
            }
        )
        self.assertEqual(tools[0]["type"], "function")
        self.assertEqual(tools[0]["function"]["name"], "Read")
        self.assertEqual(tools[0]["function"]["parameters"]["type"], "object")

    def test_volatile_claude_header_is_removed_from_system_text(self):
        text = normalize_system_text("x-anthropic-billing-header: cc_version=1; cch=random;\nYou are Claude Code.")
        self.assertEqual(text, "You are Claude Code.")

    def test_initial_system_user_turn_caches_full_input_without_generation_suffix(self):
        class Tokenizer:
            def apply_chat_template(self, messages, tools, add_generation_prompt, tokenize, **kwargs):
                return "".join(f"{message['role']}:{message['content']}\n" for message in messages) + (
                    "assistant:" if add_generation_prompt else ""
                )

        rendered = render_prompt(
            {
                "system": "You are helpful.",
                "messages": [{"role": "user", "content": "hi"}],
            },
            Tokenizer(),
        )
        self.assertEqual(rendered.cache_prompt, "system:You are helpful.\nuser:hi\n")
        self.assertEqual(rendered.generation_suffix, "assistant:")


class ContextCacheTest(unittest.TestCase):
    def test_hit_requires_exact_tokenized_prefix(self):
        cache = ContextCache(ttl_ms=60_000, max_sessions=10)
        cache.store("session:a", [1, 2, 3], object())
        self.assertTrue(cache.lookup("session:a", [1, 2, 3]).hit)
        miss = cache.lookup("session:a", [1, 2, 4])
        self.assertFalse(miss.hit)
        self.assertEqual(miss.reason, "miss:tokenized_prefix_mismatch")

    def test_cache_key_uses_token_hash(self):
        cache = ContextCache(ttl_ms=60_000, max_sessions=10)
        key = cache.cache_key("session:a", [1, 2, 3])
        self.assertIn("tokens:", key)
        self.assertNotIn("1, 2, 3", key)

    def test_lru_eviction(self):
        cache = ContextCache(ttl_ms=60_000, max_sessions=1)
        cache.store("session:a", [1], object())
        cache.store("session:b", [2], object())
        self.assertFalse(cache.lookup("session:a", [1]).hit)
        self.assertTrue(cache.lookup("session:b", [2]).hit)

    def test_longest_prefix_lookup(self):
        cache = ContextCache(ttl_ms=60_000, max_sessions=10)
        first = object()
        second = object()
        cache.store("session:a", [1, 2], first)
        cache.store("session:a", [1, 2, 3, 4], second)
        hit = cache.lookup_longest_prefix("session:a", [1, 2, 3, 4, 5])
        self.assertTrue(hit.hit)
        self.assertIs(hit.entry.prompt_cache, second)


if __name__ == "__main__":
    unittest.main()
