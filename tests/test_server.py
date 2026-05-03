import json
import unittest
from dataclasses import replace
from http import HTTPStatus
from unittest.mock import Mock

from anthropic_api_to_mlx.anthropic import message_response
from anthropic_api_to_mlx.config import load_config
from anthropic_api_to_mlx.server import make_handler, AppState


class ServerShapeTest(unittest.TestCase):
    def test_stream_events_are_anthropic_named(self):
        config = replace(load_config(), auth_token="")
        state = AppState(config)
        handler_cls = make_handler(state)
        handler = object.__new__(handler_cls)
        handler.send_response = Mock()
        handler.send_header = Mock()
        handler.end_headers = Mock()
        handler.wfile = Mock()

        message = message_response(
            model="m",
            content=[{"type": "text", "text": "hello"}],
            stop_reason="end_turn",
            input_tokens=3,
            output_tokens=1,
        )
        handler._anthropic_stream(message)

        written = b"".join(call.args[0] for call in handler.wfile.write.call_args_list).decode()
        self.assertIn("event: message_start", written)
        self.assertIn("event: content_block_start", written)
        self.assertIn("event: content_block_delta", written)
        self.assertIn("event: content_block_stop", written)
        self.assertIn("event: message_delta", written)
        self.assertIn("event: message_stop", written)
        self.assertIn('"stop_reason":"end_turn"', written)
        handler.send_response.assert_called_with(HTTPStatus.OK)

    def test_stream_tool_use_uses_input_json_delta(self):
        config = replace(load_config(), auth_token="")
        state = AppState(config)
        handler_cls = make_handler(state)
        handler = object.__new__(handler_cls)
        handler.send_response = Mock()
        handler.send_header = Mock()
        handler.end_headers = Mock()
        handler.wfile = Mock()

        message = message_response(
            model="m",
            content=[
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "Read",
                    "input": {"file_path": "tasks/01-bugfix.md"},
                }
            ],
            stop_reason="tool_use",
            input_tokens=3,
            output_tokens=10,
        )
        handler._anthropic_stream(message)

        written = b"".join(call.args[0] for call in handler.wfile.write.call_args_list).decode()
        self.assertIn('"type":"tool_use"', written)
        self.assertIn('"name":"Read"', written)
        self.assertIn('"type":"input_json_delta"', written)
        self.assertIn('"partial_json":"{\\"file_path\\":\\"tasks/01-bugfix.md\\"}"', written)
        self.assertIn('"stop_reason":"tool_use"', written)


if __name__ == "__main__":
    unittest.main()
