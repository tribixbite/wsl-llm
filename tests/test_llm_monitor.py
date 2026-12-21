import importlib.util
import json
import pathlib
import unittest


SCRIPT = pathlib.Path(__file__).parents[1] / "scripts" / "llm-monitor.py"
SPEC = importlib.util.spec_from_file_location("llm_monitor", SCRIPT)
MONITOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MONITOR)


class ReasoningCompatibilityTests(unittest.TestCase):
    def test_full_chat_message_uses_reasoning_content(self):
        source = {
            "choices": [{"message": {
                "role": "assistant",
                "reasoning": "think separately",
                "content": "final answer",
            }}]
        }
        result = json.loads(MONITOR._compat_json_bytes(json.dumps(source).encode()))
        message = result["choices"][0]["message"]
        self.assertEqual(message["reasoning_content"], "think separately")
        self.assertEqual(message["content"], "final answer")
        self.assertNotIn("reasoning", message)

    def test_streaming_delta_uses_reasoning_content(self):
        source = {"choices": [{"delta": {"reasoning": "thinking"}}]}
        line = b"data: " + json.dumps(source).encode() + b"\n"
        result = MONITOR._compat_sse_line(line)
        payload = json.loads(result.decode().removeprefix("data: "))
        delta = payload["choices"][0]["delta"]
        self.assertEqual(delta, {"reasoning_content": "thinking"})

    def test_content_delta_and_done_are_unchanged(self):
        source = {"choices": [{"delta": {"content": "answer"}}]}
        line = b"data: " + json.dumps(source).encode() + b"\n"
        payload = json.loads(MONITOR._compat_sse_line(line).decode().removeprefix("data: "))
        self.assertEqual(payload["choices"][0]["delta"], {"content": "answer"})
        self.assertEqual(MONITOR._compat_sse_line(b"data: [DONE]\n"), b"data: [DONE]\n")

    def test_existing_reasoning_content_wins(self):
        source = {"choices": [{"message": {
            "reasoning": "new",
            "reasoning_content": "existing",
            "content": "answer",
        }}]}
        result = MONITOR._openai_reasoning_compat(source)
        self.assertEqual(result["choices"][0]["message"]["reasoning_content"], "existing")
        self.assertNotIn("reasoning", result["choices"][0]["message"])


if __name__ == "__main__":
    unittest.main()
